"""
app.py – Flask application entry point
"""

import os, json, csv, io, threading, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
from datetime import datetime

import pandas as pd
from flask import (
    Flask, render_template, request, jsonify,
    redirect, url_for, flash, send_file,
)

from config import (
    DATASET_PATH, DATASET_DIR, MODEL_DIR,
    HISTORY_PATH, METRICS_PATH, REPORTS_DIR,
    FEATURE_COLS, RANDOM_SEED, SECRET_KEY,
)
import train_model as tm
import predict as pr

app = Flask(__name__)
app.secret_key = SECRET_KEY

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ── Latest predictions (persist via JSON) ──
LATEST_PREDICTIONS_PATH = os.path.join(MODEL_DIR, "latest_predictions.json")


def _load_latest_predictions():
    if os.path.exists(LATEST_PREDICTIONS_PATH):
        with open(LATEST_PREDICTIONS_PATH) as f:
            return json.load(f)
    return []


def _record_prediction(entry: dict):
    preds = _load_latest_predictions()
    preds.insert(0, entry)
    with open(LATEST_PREDICTIONS_PATH, "w") as f:
        json.dump(preds[:10], f, indent=2)


# ── CSV helpers ───────────────────────────────────────────────
def _load_students() -> pd.DataFrame:
    if not os.path.exists(DATASET_PATH):
        return pd.DataFrame()
    return pd.read_csv(DATASET_PATH)


def _save_students(df: pd.DataFrame):
    df.to_csv(DATASET_PATH, index=False)


def _next_student_id(df: pd.DataFrame) -> int:
    if df.empty or "Student_ID" not in df.columns:
        return 1
    return int(df["Student_ID"].max()) + 1


# ═══════════════════════════════════════════════════════════════
# DASHBOARD
# ═══════════════════════════════════════════════════════════════
@app.route("/")
def dashboard():
    df    = _load_students()
    stats = {"total": 0, "at_risk": 0, "good": 0, "avg_pct": 0, "subjects": 0}
    trained= pr.model_is_trained()
    trained_at = None
    chart_labels, chart_values = [], []
    dist_labels  = ["Excellent", "Good", "Average", "Below Average", "At Risk"]
    dist_values  = [0, 0, 0, 0, 0]

    if not df.empty:
        stats["total"]    = df["Student_ID"].nunique()
        stats["subjects"] = df["Subject"].nunique() if "Subject" in df.columns else 0

        # Quick performance heuristic from midterm %
        if "Midterm_Marks" in df.columns and "Midterm_Max" in df.columns:
            df["mid_pct"] = (df["Midterm_Marks"] / df["Midterm_Max"].replace(0,1) * 100).clip(0,100)
            avg = df.groupby("Student_ID")["mid_pct"].mean()
            stats["avg_pct"]  = round(avg.mean(), 1)
            stats["at_risk"]  = int((avg < 40).sum())
            stats["good"]     = int((avg >= 70).sum())

            # Distribution
            bins = [85, 70, 55, 40, 0]
            for i, (lo, label) in enumerate(zip(bins, dist_labels)):
                dist_values[i] = int((avg >= lo).sum() - sum(dist_values[:i]))

        # Chart: student vs avg midterm pct (top 10)
        if "mid_pct" in df.columns:
            top = df.groupby("Student_Name")["mid_pct"].mean().sort_values(ascending=False).head(10)
            chart_labels = top.index.tolist()
            chart_values = [round(v, 1) for v in top.values.tolist()]

    actual_vs_pred = []
    if trained and os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            m = json.load(f)
        trained_at = m.get("trained_at", "Unknown")
        actual_vs_pred = m.get("actual_vs_pred", [])

    latest_predictions = _load_latest_predictions()

    return render_template(
        "dashboard.html",
        stats=stats,
        trained=trained,
        trained_at=trained_at,
        chart_labels=json.dumps(chart_labels),
        chart_values=json.dumps(chart_values),
        dist_labels=json.dumps(dist_labels),
        dist_values=json.dumps(dist_values),
        actual_vs_pred=json.dumps(actual_vs_pred),
        latest_predictions=latest_predictions,
    )


# ═══════════════════════════════════════════════════════════════
# STUDENT MANAGEMENT
# ═══════════════════════════════════════════════════════════════
@app.route("/students")
def students():
    df = _load_students()
    q  = request.args.get("q", "").strip().lower()
    records = []
    if not df.empty:
        grouped = df.groupby(["Student_ID", "Student_Name"])
        for (sid, sname), grp in grouped:
            dept  = str(grp["Department"].iloc[0]) if "Department" in grp and pd.notna(grp["Department"].iloc[0]) else ""
            sem   = str(grp["Semester"].iloc[0])   if "Semester" in grp   and pd.notna(grp["Semester"].iloc[0])   else ""
            email = str(grp["Email"].iloc[0])      if "Email" in grp      and pd.notna(grp["Email"].iloc[0])      else ""
            if q and q not in str(sid).lower() and q not in sname.lower() and q not in dept.lower() and q not in email.lower():
                continue
            records.append({
                "id":         sid,
                "name":       sname,
                "department": dept,
                "semester":   sem,
                "email":      email,
                "subjects":   grp["Subject"].tolist() if "Subject" in grp else [],
                "source":     grp["Data_Source"].iloc[0] if "Data_Source" in grp else "unknown",
            })
    return render_template("students.html", records=records, query=q)


@app.route("/students/add", methods=["GET","POST"])
def add_student():
    if request.method == "POST":
        df  = _load_students()
        sid = _next_student_id(df)
        name  = request.form.get("student_name", "").strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        dept  = request.form.get("department", "").strip()
        sem   = request.form.get("semester", "").strip()
        if not name:
            flash("Student name is required.", "danger")
            return redirect(url_for("add_student"))

        # Subjects come as repeated fields
        subjects_raw = request.form.getlist("subject[]")
        new_rows = []
        for i, subj in enumerate(subjects_raw):
            def _get(field):
                vals = request.form.getlist(f"{field}[]")
                return vals[i] if i < len(vals) else "0"

            try:
                row = {
                    "Student_ID":           sid,
                    "Student_Name":         name,
                    "Email":                email,
                    "Phone":                phone,
                    "Department":           dept,
                    "Semester":             sem,
                    "Subject":              subj,
                    "Attendance":           float(_get("attendance")),
                    "Quiz_Marks":           float(_get("quiz_marks")),
                    "Quiz_Max":             float(_get("quiz_max")),
                    "Assignment_Marks":     float(_get("assignment_marks")),
                    "Assignment_Max":       float(_get("assignment_max")),
                    "Previous_Exam_Marks":  float(_get("prev_marks")),
                    "Previous_Exam_Max":    float(_get("prev_max")),
                    "Midterm_Marks":        float(_get("mid_marks")),
                    "Midterm_Max":          float(_get("mid_max")),
                    "Assignments_Completed":int(float(_get("assigns_completed"))),
                    "Final_Exam_Marks":     float(_get("final_marks")),
                    "Final_Exam_Max":       float(_get("final_max")),
                    "Data_Source":          "real",
                }
                new_rows.append(row)
            except ValueError as e:
                flash(f"Invalid value: {e}", "danger")
                return redirect(url_for("add_student"))

        new_df = pd.DataFrame(new_rows)
        df = pd.concat([df, new_df], ignore_index=True)
        _save_students(df)
        flash(f"Student '{name}' (ID {sid}) added successfully!", "success")
        return redirect(url_for("students"))

    return render_template("add_student.html")


@app.route("/students/<int:sid>/edit", methods=["GET", "POST"])
def edit_student(sid):
    df = _load_students()
    sdf = df[df["Student_ID"] == sid]
    if sdf.empty:
        flash("Student not found.", "danger")
        return redirect(url_for("students"))

    if request.method == "POST":
        name  = request.form.get("student_name", "").strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        dept  = request.form.get("department", "").strip()
        sem   = request.form.get("semester", "").strip()
        if not name:
            flash("Student name is required.", "danger")
            return redirect(url_for("edit_student", sid=sid))

        subjects_raw = request.form.getlist("subject[]")
        if not subjects_raw:
            flash("At least one subject is required.", "danger")
            return redirect(url_for("edit_student", sid=sid))

        new_rows = []
        for i, subj in enumerate(subjects_raw):
            def _get(field):
                vals = request.form.getlist(f"{field}[]")
                return vals[i] if i < len(vals) else "0"

            try:
                new_rows.append({
                    "Student_ID":            sid,
                    "Student_Name":          name,
                    "Email":                 email,
                    "Phone":                 phone,
                    "Department":            dept,
                    "Semester":              sem,
                    "Subject":               subj,
                    "Attendance":            float(_get("attendance")),
                    "Quiz_Marks":            float(_get("quiz_marks")),
                    "Quiz_Max":              float(_get("quiz_max")),
                    "Assignment_Marks":      float(_get("assignment_marks")),
                    "Assignment_Max":        float(_get("assignment_max")),
                    "Previous_Exam_Marks":   float(_get("prev_marks")),
                    "Previous_Exam_Max":     float(_get("prev_max")),
                    "Midterm_Marks":         float(_get("mid_marks")),
                    "Midterm_Max":           float(_get("mid_max")),
                    "Assignments_Completed": int(float(_get("assigns_completed"))),
                    "Final_Exam_Marks":      float(_get("final_marks")),
                    "Final_Exam_Max":        float(_get("final_max")),
                    "Data_Source":           "real",
                })
            except ValueError as e:
                flash(f"Invalid value: {e}", "danger")
                return redirect(url_for("edit_student", sid=sid))

        df = df[df["Student_ID"] != sid]
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        _save_students(df)
        flash(f"Student '{name}' (ID {sid}) updated successfully!", "success")
        return redirect(url_for("view_student", sid=sid))

    def _opt(col):
        return str(sdf[col].iloc[0]) if col in sdf and pd.notna(sdf[col].iloc[0]) else ""

    name = sdf["Student_Name"].iloc[0]
    details = {
        "email":      _opt("Email"),
        "phone":      _opt("Phone"),
        "department": _opt("Department"),
        "semester":   _opt("Semester"),
    }
    subjects_data = [row.to_dict() for _, row in sdf.iterrows()]
    return render_template("edit_student.html", sid=sid, name=name, details=details, subjects=subjects_data)


@app.route("/students/<int:sid>/delete", methods=["POST"])
def delete_student(sid):
    df = _load_students()
    df = df[df["Student_ID"] != sid]
    _save_students(df)
    flash(f"Student {sid} deleted.", "info")
    return redirect(url_for("students"))


@app.route("/students/<int:sid>")
def view_student(sid):
    df = _load_students()
    sdf = df[df["Student_ID"] == sid]
    if sdf.empty:
        flash("Student not found.", "danger")
        return redirect(url_for("students"))
    def _opt(col):
        return str(sdf[col].iloc[0]) if col in sdf and pd.notna(sdf[col].iloc[0]) else ""

    name = sdf["Student_Name"].iloc[0]
    details = {
        "email":      _opt("Email"),
        "phone":      _opt("Phone"),
        "department": _opt("Department"),
        "semester":   _opt("Semester"),
    }
    subjects_data = []
    for _, row in sdf.iterrows():
        subjects_data.append(row.to_dict())
    return render_template("view_student.html", sid=sid, name=name, details=details, subjects=subjects_data)


@app.route("/students/dataset/clear", methods=["POST"])
def clear_dataset():
    if os.path.exists(DATASET_PATH):
        os.remove(DATASET_PATH)
        flash("Dataset removed successfully.", "info")
    else:
        flash("No dataset to remove.", "warning")
    return redirect(url_for("students"))


@app.route("/students/upload", methods=["POST"])
def upload_csv():
    f = request.files.get("csv_file")
    if not f:
        flash("No file selected.", "danger")
        return redirect(url_for("students"))
    required = ["Student_ID","Student_Name","Subject","Attendance",
                "Quiz_Marks","Quiz_Max","Assignment_Marks","Assignment_Max",
                "Previous_Exam_Marks","Previous_Exam_Max",
                "Midterm_Marks","Midterm_Max","Assignments_Completed",
                "Final_Exam_Marks","Final_Exam_Max"]
    try:
        new_df = pd.read_csv(io.StringIO(f.read().decode("utf-8")))
        missing = [c for c in required if c not in new_df.columns]
        if missing:
            flash(f"Missing columns: {', '.join(missing)}", "danger")
            return redirect(url_for("students"))
        if "Data_Source" not in new_df.columns:
            new_df["Data_Source"] = "real"
        old_df = _load_students()
        df = pd.concat([old_df, new_df], ignore_index=True)
        _save_students(df)
        flash(f"Uploaded {len(new_df)} rows successfully!", "success")
    except Exception as e:
        flash(f"Upload error: {e}", "danger")
    return redirect(url_for("students"))


# ═══════════════════════════════════════════════════════════════
# PREDICTION
# ═══════════════════════════════════════════════════════════════
@app.route("/prediction")
def prediction():
    df = _load_students()
    students_list = []
    if not df.empty:
        for sid, grp in df.groupby("Student_ID"):
            students_list.append({
                "id":   int(sid),
                "name": grp["Student_Name"].iloc[0],
                "subjects": grp["Subject"].tolist() if "Subject" in grp else [],
            })
    trained = pr.model_is_trained()
    return render_template("prediction.html", students=students_list, trained=trained)


@app.route("/api/student/<int:sid>/subject/<path:subject>")
def api_student_subject(sid, subject):
    """Return student+subject row as JSON for pre-filling the prediction form."""
    df = _load_students()
    row = df[(df["Student_ID"] == sid) & (df["Subject"] == subject)]
    if row.empty:
        return jsonify({"error": "not found"}), 404
    return jsonify(row.iloc[0].to_dict())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    if not pr.model_is_trained():
        return jsonify({"success": False, "errors": ["Model not trained. Please train first."]}), 400
    result = pr.predict_student(data)
    if result.get("success"):
        _record_prediction({
            "student_name":          data.get("student_name") or "Manual Entry",
            "subject":               result["subject"],
            "predicted_final_marks": result["predicted_final_marks"],
            "final_exam_max":        result["final_exam_max"],
            "expected_total_pct":    result["expected_total_pct"],
            "grade":                 result["grade"],
            "risk":                  result["risk"]["level"],
            "timestamp":             time.strftime("%Y-%m-%d %H:%M:%S"),
        })
    return jsonify(result)


# ═══════════════════════════════════════════════════════════════
# TRAINING API (used by Settings)
# ═══════════════════════════════════════════════════════════════
_train_thread = None


@app.route("/api/train", methods=["POST"])
def api_train():
    global _train_thread
    if tm.get_status()["running"]:
        return jsonify({"error": "Training already in progress"}), 409

    cfg = request.get_json(force=True) or {}

    def _run():
        try:
            tm.train_model(cfg)
        except Exception:
            pass

    _train_thread = threading.Thread(target=_run, daemon=True)
    _train_thread.start()
    return jsonify({"message": "Training started"})


@app.route("/api/train/status")
def api_train_status():
    return jsonify(tm.get_status())


# ═══════════════════════════════════════════════════════════════
# ANALYTICS
# ═══════════════════════════════════════════════════════════════
@app.route("/analytics")
def analytics():
    df = _load_students()
    subject_stats = []
    scatter_points = []
    risk_counts = {"Low": 0, "Medium": 0, "High": 0}

    if not df.empty:
        df["Quiz_Pct"]   = (df["Quiz_Marks"] / df["Quiz_Max"].replace(0, 1) * 100).clip(0, 100)
        df["Assign_Pct"] = (df["Assignment_Marks"] / df["Assignment_Max"].replace(0, 1) * 100).clip(0, 100)
        df["Mid_Pct"]    = (df["Midterm_Marks"] / df["Midterm_Max"].replace(0, 1) * 100).clip(0, 100)
        df["Final_Pct"]  = (df["Final_Exam_Marks"] / df["Final_Exam_Max"].replace(0, 1) * 100).clip(0, 100)

        for subj, grp in df.groupby("Subject"):
            subject_stats.append({
                "subject":   subj,
                "count":     int(len(grp)),
                "attendance":round(float(grp["Attendance"].mean()), 1),
                "quiz":      round(float(grp["Quiz_Pct"].mean()), 1),
                "assignment":round(float(grp["Assign_Pct"].mean()), 1),
                "midterm":   round(float(grp["Mid_Pct"].mean()), 1),
                "final":     round(float(grp["Final_Pct"].mean()), 1),
            })

        sample = df.head(100)
        for _, row in sample.iterrows():
            scatter_points.append({
                "x": round(float(row["Attendance"]), 1),
                "y": round(float(row["Final_Pct"]), 1),
            })

        for _, row in df.iterrows():
            if row["Final_Pct"] < 40 or row["Attendance"] < 75:
                risk_counts["High"] += 1
            elif row["Final_Pct"] < 55:
                risk_counts["Medium"] += 1
            else:
                risk_counts["Low"] += 1

    return render_template(
        "analytics.html",
        subject_stats=subject_stats,
        subject_stats_json=json.dumps(subject_stats),
        scatter_json=json.dumps(scatter_points),
        risk_json=json.dumps(risk_counts),
    )


# ═══════════════════════════════════════════════════════════════
# ABOUT
# ═══════════════════════════════════════════════════════════════
@app.route("/about")
def about():
    from config import GRADE_THRESHOLDS, WEIGHT_CONFIG, ATTENDANCE_LOW_THRESHOLD
    return render_template(
        "about.html",
        grades=GRADE_THRESHOLDS,
        weights=WEIGHT_CONFIG,
        att_threshold=ATTENDANCE_LOW_THRESHOLD,
    )


# ═══════════════════════════════════════════════════════════════
# SETTINGS
# ═══════════════════════════════════════════════════════════════
@app.route("/settings", methods=["GET", "POST"])
def settings():
    import config
    if request.method == "POST":
        try:
            w_mid   = float(request.form.get("w_midterm", 0.25))
            w_quiz  = float(request.form.get("w_quiz", 0.10))
            w_assign= float(request.form.get("w_assignment", 0.10))
            w_final = float(request.form.get("w_final", 0.55))
            total   = round(w_mid + w_quiz + w_assign + w_final, 2)
            if abs(total - 1.0) > 0.01:
                flash(f"Weights must sum to 1.0 (got {total}).", "danger")
                return redirect(url_for("settings"))
            att_thr = float(request.form.get("att_threshold", 75))
            config.WEIGHT_CONFIG["Midterm"]    = w_mid
            config.WEIGHT_CONFIG["Quiz"]       = w_quiz
            config.WEIGHT_CONFIG["Assignment"] = w_assign
            config.WEIGHT_CONFIG["Final_Exam"] = w_final
            config.ATTENDANCE_LOW_THRESHOLD    = att_thr
            flash("Settings updated successfully!", "success")
        except ValueError:
            flash("Please enter valid numeric values.", "danger")
        return redirect(url_for("settings"))

    trained = pr.model_is_trained()
    metrics = None
    if trained and os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
    return render_template(
        "settings.html",
        weights=config.WEIGHT_CONFIG,
        grades=config.GRADE_THRESHOLDS,
        att_threshold=config.ATTENDANCE_LOW_THRESHOLD,
        trained=trained,
        metrics=metrics,
    )


# ═══════════════════════════════════════════════════════════════
# REPORTS
# ═══════════════════════════════════════════════════════════════
@app.route("/reports")
def reports():
    df      = _load_students()
    trained = pr.model_is_trained()
    metrics = None
    if trained and os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
    students_list = []
    if not df.empty:
        for sid, grp in df.groupby("Student_ID"):
            students_list.append({"id": int(sid), "name": grp["Student_Name"].iloc[0]})
    return render_template("reports.html", students=students_list, trained=trained, metrics=metrics)


@app.route("/api/reports/csv")
def report_csv():
    df = _load_students()
    if df.empty:
        flash("No data to export.", "warning")
        return redirect(url_for("reports"))
    path = os.path.join(REPORTS_DIR, f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    df.to_csv(path, index=False)
    return send_file(path, as_attachment=True)


@app.route("/api/reports/pdf")
def report_pdf():
    """Generate a simple PDF report using fpdf2."""
    try:
        from fpdf import FPDF
    except ImportError:
        return "fpdf2 not installed. Run: pip install fpdf2", 500

    df = _load_students()
    metrics = None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Student Performance Prediction Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
    pdf.ln(5)

    if metrics:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Model Evaluation", ln=True)
        pdf.set_font("Helvetica", "", 10)
        ann = metrics.get("ann", {})
        lr  = metrics.get("baseline_lr", {})
        pdf.cell(0, 6, f"ANN - MAE: {ann.get('mae','N/A')}  MSE: {ann.get('mse','N/A')}  R2: {ann.get('r2','N/A')}", ln=True)
        pdf.cell(0, 6, f"Linear Regression - MAE: {lr.get('mae','N/A')}  R2: {lr.get('r2','N/A')}", ln=True)
        pdf.ln(4)

    if not df.empty:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Student Records", ln=True)
        pdf.set_font("Helvetica", "B", 9)
        cols  = ["ID", "Name", "Subject", "Attendance", "Midterm", "Final"]
        widths= [15,   50,    45,         25,            25,        25]
        for c, w in zip(cols, widths):
            pdf.cell(w, 7, c, border=1)
        pdf.ln()
        pdf.set_font("Helvetica", "", 9)
        for _, row in df.iterrows():
            pdf.cell(15, 6, str(row.get("Student_ID",""))[:5],   border=1)
            pdf.cell(50, 6, str(row.get("Student_Name",""))[:25], border=1)
            pdf.cell(45, 6, str(row.get("Subject",""))[:22],      border=1)
            pdf.cell(25, 6, str(row.get("Attendance",""))[:8],    border=1)
            pdf.cell(25, 6, f"{row.get('Midterm_Marks','')}/{row.get('Midterm_Max','')}"[:8], border=1)
            pdf.cell(25, 6, f"{row.get('Final_Exam_Marks','')}/{row.get('Final_Exam_Max','')}"[:8], border=1)
            pdf.ln()

    path = os.path.join(REPORTS_DIR, f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")
    pdf.output(path)
    return send_file(path, as_attachment=True)


if __name__ == "__main__":
    print("Starting Flask development server…")
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True, host="0.0.0.0", port=5000)
