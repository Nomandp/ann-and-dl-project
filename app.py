"""
app.py – Flask application entry point for StuAi
"""

import io
import json
import os
import shutil
import threading
import time
from datetime import datetime
from functools import wraps

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import pandas as pd
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import (
    LoginManager,
    UserMixin,
    current_user,
    login_required,
    login_user,
    logout_user,
)

import config
import predict as pr
import storage
from config import (
    ALL_CSV_COLUMNS,
    BACKUP_DIR,
    BASE_DIR,
    DATASET_DIR,
    DATASET_PATH,
    HISTORY_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    REPORTS_DIR,
    REQUIRED_CSV_COLUMNS,
    ROLL_COL,
    SCALER_PATH,
    SECRET_KEY,
    WEIGHTS_PATH,
)

app = Flask(__name__)
app.secret_key = SECRET_KEY

IS_VERCEL = bool(os.environ.get("VERCEL"))
TMP_DIR = os.path.join("/tmp", "stuai") if IS_VERCEL else BASE_DIR

if IS_VERCEL:
    REPORTS_DIR = os.path.join(TMP_DIR, "reports")
    LATEST_PREDICTIONS_PATH = os.path.join(TMP_DIR, "latest_predictions.json")
else:
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    LATEST_PREDICTIONS_PATH = os.path.join(MODEL_DIR, "latest_predictions.json")

os.makedirs(REPORTS_DIR, exist_ok=True)

_PRED_LOG_LOCK = threading.RLock()
_train_thread = None

# Initialize database, seed default admin, and load persisted settings
storage.init_db()
storage.get_runtime_settings()

# ── Flask-Login Configuration ────────────────────────────────────────────────
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "Please sign in to access this page."
login_manager.login_message_category = "warning"


class AuthUser(UserMixin):
    def __init__(self, row: dict):
        self.id = str(row["id"])
        self.username = row["username"]
        self.role = row["role"]
        self.student_id = row.get("student_id")
        self.full_name = row.get("full_name") or row["username"]
        self.email = row.get("email") or ""

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def is_student(self) -> bool:
        return self.role == "student"


@app.context_processor
def inject_globals():
    return {"university_name": config.UNIVERSITY_NAME}


@login_manager.user_loader
def load_user(user_id: str):
    try:
        row = storage.get_user_by_id(int(user_id))
        return AuthUser(row) if row else None
    except (ValueError, TypeError):
        return None


@login_manager.unauthorized_handler
def handle_unauthorized():
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": "Authentication required."}), 401
    flash("Please sign in to continue.", "warning")
    return redirect(url_for("login", next=request.url))


def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated:
            return handle_unauthorized()
        if not current_user.is_admin:
            if request.path.startswith("/api/"):
                return jsonify({"success": False, "error": "Administrator access required."}), 403
            flash("Access restricted to Administrators and Advisors.", "danger")
            return redirect(url_for("student_portal"))
        return fn(*args, **kwargs)

    return wrapper


# ── Helpers ──────────────────────────────────────────────────────────────────

def _load_latest_predictions():
    with _PRED_LOG_LOCK:
        if os.path.exists(LATEST_PREDICTIONS_PATH):
            try:
                with open(LATEST_PREDICTIONS_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return []
        return []


def _record_prediction(entry: dict):
    with _PRED_LOG_LOCK:
        preds = _load_latest_predictions()
        preds.insert(0, entry)
        with open(LATEST_PREDICTIONS_PATH, "w", encoding="utf-8") as f:
            json.dump(preds[:10], f, indent=2)


def _load_students() -> pd.DataFrame:
    return storage.load_students_df()


def _save_students(df: pd.DataFrame):
    storage.save_students_df(df)


def _pdf_safe(text) -> str:
    """Ensure text uses Latin-1 characters supported by built-in PDF fonts."""
    if text is None:
        return ""
    s = str(text)
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2192": "->",
        "\u2022": "*",
        "\u00b2": "2",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def _get_backup_info_lightweight():
    b_model = os.path.join(BACKUP_DIR, "student_ann.keras")
    b_scaler = os.path.join(BACKUP_DIR, "scaler.pkl")
    if not (os.path.exists(b_model) and os.path.exists(b_scaler)):
        return None
    meta_path = os.path.join(BACKUP_DIR, "backup_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "backed_up_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(b_model))),
        "ann": {},
        "trained_at": "Unknown",
    }


def _restore_model_backup():
    info = _get_backup_info_lightweight()
    if not info:
        raise FileNotFoundError("No model backup available to restore.")

    backup_files = [
        ("student_ann.keras", MODEL_PATH),
        ("scaler.pkl", SCALER_PATH),
        ("ann_weights.json", WEIGHTS_PATH),
        ("history.json", HISTORY_PATH),
        ("metrics.json", METRICS_PATH),
    ]
    restored = []
    for fname, dst in backup_files:
        src = os.path.join(BACKUP_DIR, fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            restored.append(fname)

    if "ann_weights.json" not in restored:
        import train_model as tm
        return tm.rollback_model()

    return {"restored": restored, "backup_info": info}


def _load_metrics():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def _safe_float(val, default=0.0):
    try:
        v = float(val)
        return default if pd.isna(v) else v
    except (ValueError, TypeError):
        return default


# ═══════════════════════════════════════════════════════════════
# AUTHENTICATION ROUTES (ADMIN & STUDENT ROLL NUMBER)
# ═══════════════════════════════════════════════════════════════

@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard") if current_user.is_admin else url_for("student_portal"))

    mode = request.args.get("mode", "student")
    prefill_roll = request.args.get("roll", "")

    if request.method == "POST":
        role = request.form.get("login_role", "student").strip().lower()
        identifier = request.form.get("identifier", "").strip()
        password = request.form.get("password", "")

        if role not in ("admin", "student"):
            role = "student"

        if not identifier or not password:
            flash("Please enter both your ID/Username and Password.", "danger")
            return render_template("login.html", mode=role, prefill_roll=identifier)

        if role == "student":
            roll = storage.normalize_roll_no(identifier)
            if not storage.student_exists_in_csv(roll):
                flash(
                    f"Roll Number '{roll}' was not found in the student dataset ({ROLL_COL}).",
                    "danger",
                )
                return render_template("login.html", mode="student", prefill_roll=roll)

            existing = storage.get_user_by_username(roll, role="student")
            if not existing:
                flash(
                    f"Roll Number '{roll}' is verified in the dataset, but no password is set yet. "
                    "Please complete your one-time registration below.",
                    "info",
                )
                return redirect(url_for("register", roll=roll))

            user_row = storage.verify_user_credentials(roll, password, role="student")
            if not user_row:
                flash("Incorrect password for this Roll Number.", "danger")
                return render_template("login.html", mode="student", prefill_roll=roll)

            login_user(AuthUser(user_row))
            flash(f"Welcome back, {user_row.get('full_name') or 'Student'}!", "success")
            return redirect(url_for("student_portal"))

        # Admin login
        user_row = storage.verify_user_credentials(identifier, password, role="admin")
        if not user_row:
            flash("Invalid administrator username or password.", "danger")
            return render_template("login.html", mode="admin", prefill_roll="")

        login_user(AuthUser(user_row))
        next_url = request.args.get("next")
        flash("Signed in as Administrator.", "success")
        return redirect(next_url or url_for("dashboard"))

    return render_template("login.html", mode=mode, prefill_roll=prefill_roll)


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard") if current_user.is_admin else url_for("student_portal"))

    prefill_roll = request.args.get("roll", "")
    if request.method == "POST":
        roll = storage.normalize_roll_no(request.form.get("roll_number", ""))
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not roll:
            flash(f"Please enter your Roll Number ({ROLL_COL}).", "danger")
            return render_template("register.html", prefill_roll=roll)

        profile = storage.get_student_profile_from_csv(roll)
        if not profile:
            flash(
                f"Roll Number '{roll}' does not match any record in dataset/students.csv.",
                "danger",
            )
            return render_template("register.html", prefill_roll=roll)

        if storage.get_user_by_username(roll, role="student"):
            flash("An account already exists for this Roll Number. Please sign in.", "warning")
            return redirect(url_for("login", mode="student", roll=roll))

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("register.html", prefill_roll=roll)

        if password != confirm:
            flash("Passwords do not match.", "danger")
            return render_template("register.html", prefill_roll=roll)

        user_row = storage.create_student_user(
            roll_no=roll,
            full_name=profile["name"] or f"Student {roll}",
            email=profile["email"],
            password=password,
        )
        login_user(AuthUser(user_row))
        flash(
            f"Account activated for {profile['name']} (Roll No: {roll})!",
            "success",
        )
        return redirect(url_for("student_portal"))

    return render_template("register.html", prefill_roll=prefill_roll)


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("login"))


# ═══════════════════════════════════════════════════════════════
# DASHBOARD (ADMIN)
# ═══════════════════════════════════════════════════════════════

@app.route("/")
@app.route("/dashboard")
@login_required
def dashboard():
    if current_user.is_student:
        return redirect(url_for("student_portal"))

    df = _load_students()
    settings = storage.get_runtime_settings()
    stats = {
        "total": 0,
        "at_risk": 0,
        "medium_risk": 0,
        "good": 0,
        "avg_pct": 0,
        "subjects": 0,
    }
    trained = pr.model_is_trained()
    trained_at = None
    chart_labels, chart_values = [], []
    dist_labels = ["Excellent", "Good", "Average", "Below Average", "At Risk"]
    dist_values = [0, 0, 0, 0, 0]
    watchlist = []

    if not df.empty:
        pred_df = pr.predict_cohort_df(df, settings=settings)
        stats["total"] = int(pred_df[ROLL_COL].nunique())
        stats["subjects"] = int(pred_df["Subject"].nunique()) if "Subject" in pred_df.columns else 0

        # Aggregate per student across enrolled subjects
        risk_rank = {"High": 3, "Medium": 2, "Low": 1}
        pred_df["_risk_rank"] = pred_df["Risk_Level"].map(risk_rank).fillna(1)
        interventions_map = storage.get_latest_interventions_map()

        student_agg = []
        for sid, grp in pred_df.groupby(ROLL_COL):
            worst_idx = grp["_risk_rank"].idxmax()
            worst_row = grp.loc[worst_idx]
            avg_exp = float(grp["Expected_Total_Pct"].mean())
            student_agg.append(
                {
                    "id": sid,
                    "name": str(grp["Student_Name"].iloc[0]),
                    "department": str(grp["Department"].iloc[0]) if "Department" in grp else "",
                    "avg_expected": avg_exp,
                    "worst_risk": str(worst_row["Risk_Level"]),
                    "worst_subject": str(worst_row["Subject"]),
                    "worst_pred_final": float(worst_row["Predicted_Final_Pct"]),
                    "min_attendance": float(grp["Attendance"].min()),
                    "max_risk_prob": float(grp["Risk_Probability"].max()),
                    "low_att_flag": bool(grp["Low_Attendance_Flag"].any()),
                }
            )

        agg_df = pd.DataFrame(student_agg)
        if not agg_df.empty:
            stats["avg_pct"] = round(float(agg_df["avg_expected"].mean()), 1)
            stats["at_risk"] = int((agg_df["worst_risk"] == "High").sum())
            stats["medium_risk"] = int((agg_df["worst_risk"] == "Medium").sum())
            stats["good"] = int((agg_df["avg_expected"] >= 70).sum())

            bins = [85, 70, 55, 40, 0]
            for i, lo in enumerate(bins):
                dist_values[i] = int((agg_df["avg_expected"] >= lo).sum() - sum(dist_values[:i]))

            # Top 10 students by average expected score
            top = agg_df.sort_values("avg_expected", ascending=False).head(10)
            chart_labels = top["name"].tolist()
            chart_values = [round(v, 1) for v in top["avg_expected"].tolist()]

            # High-Risk Watchlist (top 8 highest risk probability)
            high_risk_rows = agg_df[agg_df["worst_risk"] == "High"].sort_values(
                ["max_risk_prob", "avg_expected"], ascending=[False, True]
            )
            for _, w in high_risk_rows.head(8).iterrows():
                iv = interventions_map.get(str(w["id"]))
                watchlist.append(
                    {
                        "id": w["id"],
                        "name": w["name"],
                        "department": w["department"],
                        "subject": w["worst_subject"],
                        "attendance": round(w["min_attendance"], 1),
                        "predicted_final": round(w["worst_pred_final"], 1),
                        "risk_prob": round(w["max_risk_prob"], 1),
                        "low_attendance": w["low_att_flag"],
                        "intervention_status": iv["follow_up_status"] if iv else "None Logged",
                        "intervention_count": iv["count"] if iv else 0,
                    }
                )

    actual_vs_pred = []
    m = _load_metrics() if trained else None
    if m:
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
        watchlist=watchlist,
        settings=settings,
    )


# ═══════════════════════════════════════════════════════════════
# STUDENT PORTAL (RESTRICTED SELF-VIEW + WHAT-IF SIMULATOR)
# ═══════════════════════════════════════════════════════════════

@app.route("/student/portal")
@login_required
def student_portal():
    if current_user.is_student:
        sid = current_user.student_id
    else:
        sid = storage.normalize_roll_no(request.args.get("sid", ""))
        if not sid:
            df = _load_students()
            if not df.empty:
                sid = str(df[ROLL_COL].iloc[0])

    profile = storage.get_student_profile_from_csv(sid) if sid else None
    if not profile:
        flash("No academic record found for your Roll Number.", "warning")
        return render_template("student_portal.html", profile=None, subject_results=[], interventions=[])

    settings = storage.get_runtime_settings()
    means = pr.get_dataset_feature_means()
    trained = pr.model_is_trained()

    subject_results = []
    for row in profile["subjects"]:
        inp = pr.row_to_input_dict(row)
        pred = pr.predict_student(inp, settings=settings, dataset_means=means) if trained else None
        subject_results.append({"raw": row, "input": inp, "prediction": pred})

    interventions = storage.get_interventions(sid)
    return render_template(
        "student_portal.html",
        profile=profile,
        subject_results=subject_results,
        interventions=interventions,
        trained=trained,
        settings=settings,
    )


# ═══════════════════════════════════════════════════════════════
# STUDENT MANAGEMENT (ADMIN)
# ═══════════════════════════════════════════════════════════════

@app.route("/students")
@admin_required
def students():
    df = _load_students()
    settings = storage.get_runtime_settings()
    q = request.args.get("q", "").strip().lower()
    risk_filter = request.args.get("risk", "all").strip().lower()
    records = []
    risk_summary = {"High": 0, "Medium": 0, "Low": 0}

    if not df.empty:
        pred_df = pr.predict_cohort_df(df, settings=settings)
        risk_rank = {"High": 3, "Medium": 2, "Low": 1}
        pred_df["_risk_rank"] = pred_df["Risk_Level"].map(risk_rank).fillna(1)
        interventions_map = storage.get_latest_interventions_map()

        for sid, grp in pred_df.groupby(ROLL_COL):
            sname = str(grp["Student_Name"].iloc[0])
            dept = str(grp["Department"].iloc[0]) if "Department" in grp and pd.notna(grp["Department"].iloc[0]) else ""
            sem = str(grp["Semester"].iloc[0]) if "Semester" in grp and pd.notna(grp["Semester"].iloc[0]) else ""
            email = str(grp["Email"].iloc[0]) if "Email" in grp and pd.notna(grp["Email"].iloc[0]) else ""

            worst_row = grp.loc[grp["_risk_rank"].idxmax()]
            risk_level = str(worst_row["Risk_Level"])
            risk_summary[risk_level] = risk_summary.get(risk_level, 0) + 1

            if q and (
                q not in str(sid).lower()
                and q not in sname.lower()
                and q not in dept.lower()
                and q not in email.lower()
            ):
                continue
            if risk_filter in ("high", "medium", "low") and risk_level.lower() != risk_filter:
                continue

            iv = interventions_map.get(str(sid))
            records.append(
                {
                    "id": sid,
                    "name": sname,
                    "department": dept,
                    "semester": sem,
                    "email": email,
                    "subjects": grp["Subject"].tolist() if "Subject" in grp else [],
                    "source": grp["Data_Source"].iloc[0] if "Data_Source" in grp else "unknown",
                    "risk_level": risk_level,
                    "risk_prob": round(float(grp["Risk_Probability"].max()), 1),
                    "low_attendance": bool(grp["Low_Attendance_Flag"].any()),
                    "avg_expected": round(float(grp["Expected_Total_Pct"].mean()), 1),
                    "intervention_count": iv["count"] if iv else 0,
                    "intervention_status": iv["follow_up_status"] if iv else None,
                }
            )

    return render_template(
        "students.html",
        records=records,
        query=q,
        risk_filter=risk_filter,
        risk_summary=risk_summary,
        settings=settings,
    )


@app.route("/students/add", methods=["GET", "POST"])
@admin_required
def add_student():
    df = _load_students()
    suggested_id = storage.next_student_id(df)

    if request.method == "POST":
        custom_sid = storage.normalize_roll_no(request.form.get("student_id", ""))
        sid = custom_sid if custom_sid else suggested_id

        if not df.empty and sid in set(df[ROLL_COL].astype(str).str.strip()):
            flash(f"Roll Number '{sid}' already exists. Use Edit or choose another Roll Number.", "danger")
            return redirect(url_for("add_student"))

        name = request.form.get("student_name", "").strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        dept = request.form.get("department", "").strip()
        sem = request.form.get("semester", "").strip()
        if not name:
            flash("Student name is required.", "danger")
            return redirect(url_for("add_student"))

        subjects_raw = request.form.getlist("subject[]")
        if not subjects_raw:
            flash("At least one subject record is required.", "danger")
            return redirect(url_for("add_student"))

        new_rows = []
        for i, subj in enumerate(subjects_raw):
            def _get(field):
                vals = request.form.getlist(f"{field}[]")
                return vals[i] if i < len(vals) else "0"

            try:
                row = {
                    "Student_ID": sid,
                    "Student_Name": name,
                    "Email": email,
                    "Phone": phone,
                    "Department": dept,
                    "Semester": sem,
                    "Subject": subj,
                    "Attendance": float(_get("attendance")),
                    "Quiz_Marks": float(_get("quiz_marks")),
                    "Quiz_Max": float(_get("quiz_max")),
                    "Assignment_Marks": float(_get("assignment_marks")),
                    "Assignment_Max": float(_get("assignment_max")),
                    "Previous_Exam_Marks": float(_get("prev_marks")),
                    "Previous_Exam_Max": float(_get("prev_max")),
                    "Midterm_Marks": float(_get("mid_marks")),
                    "Midterm_Max": float(_get("mid_max")),
                    "Assignments_Completed": int(float(_get("assigns_completed"))),
                    "Final_Exam_Marks": float(_get("final_marks")),
                    "Final_Exam_Max": float(_get("final_max")),
                    "Data_Source": "real",
                }
                new_rows.append(row)
            except ValueError as e:
                flash(f"Invalid numeric value: {e}", "danger")
                return redirect(url_for("add_student"))

        new_df = pd.DataFrame(new_rows)
        df = pd.concat([df, new_df], ignore_index=True)
        _save_students(df)
        flash(f"Student '{name}' (Roll No: {sid}) added successfully!", "success")
        return redirect(url_for("view_student", sid=sid))

    return render_template("add_student.html", suggested_id=suggested_id)


@app.route("/students/<sid>/edit", methods=["GET", "POST"])
@admin_required
def edit_student(sid):
    roll = storage.normalize_roll_no(sid)
    df = _load_students()
    sdf = df[df[ROLL_COL] == roll]
    if sdf.empty:
        flash("Student not found.", "danger")
        return redirect(url_for("students"))

    if request.method == "POST":
        name = request.form.get("student_name", "").strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        dept = request.form.get("department", "").strip()
        sem = request.form.get("semester", "").strip()
        if not name:
            flash("Student name is required.", "danger")
            return redirect(url_for("edit_student", sid=roll))

        subjects_raw = request.form.getlist("subject[]")
        if not subjects_raw:
            flash("At least one subject is required.", "danger")
            return redirect(url_for("edit_student", sid=roll))

        new_rows = []
        for i, subj in enumerate(subjects_raw):
            def _get(field):
                vals = request.form.getlist(f"{field}[]")
                return vals[i] if i < len(vals) else "0"

            try:
                new_rows.append(
                    {
                        "Student_ID": roll,
                        "Student_Name": name,
                        "Email": email,
                        "Phone": phone,
                        "Department": dept,
                        "Semester": sem,
                        "Subject": subj,
                        "Attendance": float(_get("attendance")),
                        "Quiz_Marks": float(_get("quiz_marks")),
                        "Quiz_Max": float(_get("quiz_max")),
                        "Assignment_Marks": float(_get("assignment_marks")),
                        "Assignment_Max": float(_get("assignment_max")),
                        "Previous_Exam_Marks": float(_get("prev_marks")),
                        "Previous_Exam_Max": float(_get("prev_max")),
                        "Midterm_Marks": float(_get("mid_marks")),
                        "Midterm_Max": float(_get("mid_max")),
                        "Assignments_Completed": int(float(_get("assigns_completed"))),
                        "Final_Exam_Marks": float(_get("final_marks")),
                        "Final_Exam_Max": float(_get("final_max")),
                        "Data_Source": "real",
                    }
                )
            except ValueError as e:
                flash(f"Invalid value: {e}", "danger")
                return redirect(url_for("edit_student", sid=roll))

        df = df[df[ROLL_COL] != roll]
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        _save_students(df)
        flash(f"Student '{name}' (Roll No: {roll}) updated successfully!", "success")
        return redirect(url_for("view_student", sid=roll))

    def _opt(col):
        return str(sdf[col].iloc[0]) if col in sdf and pd.notna(sdf[col].iloc[0]) else ""

    name = str(sdf["Student_Name"].iloc[0])
    details = {
        "email": _opt("Email"),
        "phone": _opt("Phone"),
        "department": _opt("Department"),
        "semester": _opt("Semester"),
    }
    subjects_data = [row.to_dict() for _, row in sdf.iterrows()]
    return render_template("edit_student.html", sid=roll, name=name, details=details, subjects=subjects_data)


@app.route("/students/<sid>/delete", methods=["POST"])
@admin_required
def delete_student(sid):
    roll = storage.normalize_roll_no(sid)
    df = _load_students()
    df = df[df[ROLL_COL] != roll]
    _save_students(df)
    flash(f"Student {roll} deleted.", "info")
    return redirect(url_for("students"))


@app.route("/students/<sid>")
@login_required
def view_student(sid):
    roll = storage.normalize_roll_no(sid)
    if current_user.is_student and roll != current_user.student_id:
        flash("You can only view your own academic profile.", "danger")
        return redirect(url_for("student_portal"))

    profile = storage.get_student_profile_from_csv(roll)
    if not profile:
        flash("Student not found.", "danger")
        return redirect(url_for("students") if current_user.is_admin else url_for("student_portal"))

    settings = storage.get_runtime_settings()
    means = pr.get_dataset_feature_means()
    trained = pr.model_is_trained()

    subjects_enriched = []
    for row in profile["subjects"]:
        inp = pr.row_to_input_dict(row)
        pred = pr.predict_student(inp, settings=settings, dataset_means=means) if trained else None
        subjects_enriched.append({"raw": row, "prediction": pred})

    interventions = storage.get_interventions(roll)
    return render_template(
        "view_student.html",
        sid=roll,
        name=profile["name"],
        details={
            "email": profile["email"],
            "phone": profile["phone"],
            "department": profile["department"],
            "semester": profile["semester"],
        },
        subjects=profile["subjects"],
        subjects_enriched=subjects_enriched,
        interventions=interventions,
        trained=trained,
        settings=settings,
        today_date=datetime.now().strftime("%Y-%m-%d"),
    )


@app.route("/students/<sid>/interventions", methods=["POST"])
@admin_required
def add_student_intervention(sid):
    roll = storage.normalize_roll_no(sid)
    if not storage.student_exists_in_csv(roll):
        flash("Student not found.", "danger")
        return redirect(url_for("students"))

    idate = request.form.get("intervention_date", "").strip()
    subject = request.form.get("subject", "").strip()
    action_taken = request.form.get("action_taken", "").strip()
    advisor_note = request.form.get("advisor_note", "").strip()
    follow_up_status = request.form.get("follow_up_status", "Pending").strip()

    if not action_taken or not advisor_note:
        flash("Action Taken and Advisor Note are required.", "danger")
        return redirect(url_for("view_student", sid=roll))

    storage.add_intervention(
        student_id=roll,
        action_taken=action_taken,
        advisor_note=advisor_note,
        follow_up_status=follow_up_status,
        advisor_name=current_user.full_name or current_user.username,
        subject=subject,
        intervention_date=idate,
    )
    flash("Intervention log recorded.", "success")
    return redirect(url_for("view_student", sid=roll))


@app.route("/interventions/<int:iid>/status", methods=["POST"])
@admin_required
def update_intervention_status_route(iid):
    status = request.form.get("follow_up_status", "").strip()
    sid = storage.normalize_roll_no(request.form.get("student_id", ""))
    if status in ("Pending", "In Progress", "Scheduled", "Resolved"):
        storage.update_intervention_status(iid, status)
        flash("Follow-up status updated.", "success")
    if sid:
        return redirect(url_for("view_student", sid=sid))
    return redirect(url_for("students"))


@app.route("/students/dataset/clear", methods=["POST"])
@admin_required
def clear_dataset():
    target = storage.RUNTIME_DATASET_PATH
    if os.path.exists(target):
        os.remove(target)
        flash("Dataset removed successfully.", "info")
    else:
        flash("No dataset to remove.", "warning")
    return redirect(url_for("students"))


@app.route("/students/upload", methods=["POST"])
@admin_required
def upload_csv():
    f = request.files.get("csv_file") or request.files.get("cohort_file")
    if not f or not f.filename:
        flash("No file selected.", "danger")
        return redirect(request.referrer or url_for("students"))

    filename = f.filename.lower()
    duplicate_mode = request.form.get("duplicate_mode", "skip").strip().lower()
    if duplicate_mode not in ("skip", "update"):
        duplicate_mode = "skip"

    try:
        raw_bytes = f.read()
        if filename.endswith(".xlsx") or filename.endswith(".xls"):
            new_df = pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")
        elif filename.endswith(".csv"):
            new_df = pd.read_csv(io.BytesIO(raw_bytes))
        else:
            flash("Unsupported file type. Please upload a .csv or .xlsx file.", "danger")
            return redirect(request.referrer or url_for("students"))

        new_df.columns = [str(c).strip() for c in new_df.columns]
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in new_df.columns]
        if missing:
            flash(f"Missing required columns: {', '.join(missing)}", "danger")
            return redirect(request.referrer or url_for("students"))

        new_df[ROLL_COL] = new_df[ROLL_COL].apply(storage.normalize_roll_no)
        new_df = new_df[new_df[ROLL_COL] != ""].copy()
        if new_df.empty:
            flash("Uploaded file contained no valid Student_ID rows.", "warning")
            return redirect(request.referrer or url_for("students"))

        # Validate numeric columns
        numeric_cols = [
            "Attendance",
            "Quiz_Marks",
            "Quiz_Max",
            "Assignment_Marks",
            "Assignment_Max",
            "Previous_Exam_Marks",
            "Previous_Exam_Max",
            "Midterm_Marks",
            "Midterm_Max",
            "Assignments_Completed",
            "Final_Exam_Marks",
            "Final_Exam_Max",
        ]
        for col in numeric_cols:
            new_df[col] = pd.to_numeric(new_df[col], errors="coerce")
        if new_df[numeric_cols].isna().any().any():
            bad_cols = [c for c in numeric_cols if new_df[c].isna().any()]
            flash(f"Invalid or missing numeric values in columns: {', '.join(bad_cols)}", "danger")
            return redirect(request.referrer or url_for("students"))

        for col in ["Email", "Phone", "Department", "Semester"]:
            if col not in new_df.columns:
                new_df[col] = ""
        if "Data_Source" not in new_df.columns:
            new_df["Data_Source"] = "bulk_upload"

        # Ensure standard column order
        for col in ALL_CSV_COLUMNS:
            if col not in new_df.columns:
                new_df[col] = ""
        new_df = new_df[ALL_CSV_COLUMNS]

        old_df = _load_students()
        existing_ids = set(old_df[ROLL_COL].tolist()) if not old_df.empty else set()
        incoming_ids = set(new_df[ROLL_COL].tolist())
        overlap_ids = existing_ids.intersection(incoming_ids)

        skipped_count = 0
        updated_count = 0
        added_count = 0

        if duplicate_mode == "skip":
            to_add = new_df[~new_df[ROLL_COL].isin(existing_ids)].copy()
            skipped_count = int(len(new_df) - len(to_add))
            added_count = int(len(to_add))
            merged_df = pd.concat([old_df, to_add], ignore_index=True)
            processed_df = to_add
        else:
            # Update: replace existing rows matching uploaded Roll Numbers
            kept_old = old_df[~old_df[ROLL_COL].isin(overlap_ids)].copy() if not old_df.empty else old_df
            updated_count = int(new_df[new_df[ROLL_COL].isin(overlap_ids)].shape[0])
            added_count = int(new_df[~new_df[ROLL_COL].isin(overlap_ids)].shape[0])
            merged_df = pd.concat([kept_old, new_df], ignore_index=True)
            processed_df = new_df

        _save_students(merged_df)

        # Batch ANN prediction summary on processed rows
        risk_msg = ""
        if not processed_df.empty and pr.model_is_trained():
            batch_pred = pr.predict_cohort_df(processed_df)
            high_n = int((batch_pred["Risk_Level"] == "High").sum())
            med_n = int((batch_pred["Risk_Level"] == "Medium").sum())
            risk_msg = f" Batch ANN scan: {high_n} High-Risk, {med_n} Medium-Risk."

        flash(
            f"Bulk upload complete — {added_count} added, {updated_count} updated, "
            f"{skipped_count} duplicate rows skipped.{risk_msg}",
            "success",
        )
    except Exception as e:
        flash(f"Upload error: {e}", "danger")

    return redirect(url_for("students"))


# ═══════════════════════════════════════════════════════════════
# PREDICTION & INTERACTIVE WHAT-IF SIMULATOR
# ═══════════════════════════════════════════════════════════════

@app.route("/prediction")
@admin_required
def prediction():
    df = _load_students()
    students_list = []
    if not df.empty:
        for sid, grp in df.groupby(ROLL_COL):
            students_list.append(
                {
                    "id": str(sid),
                    "name": str(grp["Student_Name"].iloc[0]),
                    "subjects": grp["Subject"].tolist() if "Subject" in grp else [],
                }
            )
    trained = pr.model_is_trained()
    return render_template("prediction.html", students=students_list, trained=trained)


@app.route("/api/student/<sid>/subject/<path:subject>")
@admin_required
def api_student_subject(sid, subject):
    """Return student+subject row as JSON for pre-filling the prediction form."""
    roll = storage.normalize_roll_no(sid)
    df = _load_students()
    row = df[(df[ROLL_COL] == roll) & (df["Subject"] == subject)]
    if row.empty:
        return jsonify({"error": "not found"}), 404
    rec = row.iloc[0].where(pd.notna(row.iloc[0]), None).to_dict()
    return jsonify(rec)


@app.route("/api/predict", methods=["POST"])
@admin_required
def api_predict():
    data = request.get_json(force=True) or {}
    if not pr.model_is_trained():
        return jsonify({"success": False, "errors": ["Model not trained. Please train first."]}), 400
    result = pr.predict_student(data)
    if result.get("success"):
        _record_prediction(
            {
                "student_name": data.get("student_name") or "Manual Entry",
                "subject": result["subject"],
                "predicted_final_marks": result["predicted_final_marks"],
                "final_exam_max": result["final_exam_max"],
                "expected_total_pct": result["expected_total_pct"],
                "grade": result["grade"],
                "risk": result["risk"]["level"],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    return jsonify(result)


@app.route("/api/simulate", methods=["POST"])
@login_required
def api_simulate():
    """
    Real-time What-If simulation endpoint.
    Runs ANN inference & XAI without modifying saved student records or prediction logs.
    """
    data = request.get_json(force=True) or {}
    if not pr.model_is_trained():
        return jsonify({"success": False, "errors": ["Model not trained. Please train first."]}), 400

    result = pr.predict_student(data)
    if result.get("success"):
        baseline_final = data.get("baseline_final_pct")
        baseline_total = data.get("baseline_expected_pct")
        if baseline_final is not None:
            try:
                result["delta_final_pct"] = round(
                    result["predicted_final_pct"] - float(baseline_final), 2
                )
            except (ValueError, TypeError):
                pass
        if baseline_total is not None:
            try:
                result["delta_expected_pct"] = round(
                    result["expected_total_pct"] - float(baseline_total), 2
                )
            except (ValueError, TypeError):
                pass
    return jsonify(result)


# ═══════════════════════════════════════════════════════════════
# MODEL LIFECYCLE: TRAINING & ROLLBACK (ADMIN)
# ═══════════════════════════════════════════════════════════════

@app.route("/api/train", methods=["POST"])
@admin_required
def api_train():
    global _train_thread
    try:
        import train_model as tm
    except ImportError:
        return jsonify(
            {"error": "Model retraining requires TensorFlow and is only available locally."}
        ), 400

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
    return jsonify({"message": "Previous model backed up. Training started…"})


@app.route("/api/train/status")
@admin_required
def api_train_status():
    try:
        import train_model as tm
        return jsonify(tm.get_status())
    except ImportError:
        return jsonify({"running": False, "done": False, "message": "Idle"})


@app.route("/api/model/rollback", methods=["POST"])
@admin_required
def api_model_rollback():
    try:
        res = _restore_model_backup()
        return jsonify(
            {
                "success": True,
                "message": "Rolled back to previous model backup successfully.",
                "restored": res.get("restored", []),
            }
        )
    except FileNotFoundError as e:
        return jsonify({"success": False, "error": str(e)}), 404
    except Exception as e:
        return jsonify({"success": False, "error": f"Rollback failed: {e}"}), 500


# ═══════════════════════════════════════════════════════════════
# ANALYTICS & ABOUT
# ═══════════════════════════════════════════════════════════════

@app.route("/analytics")
@admin_required
def analytics():
    df = _load_students()
    settings = storage.get_runtime_settings()
    subject_stats = []
    scatter_points = []
    risk_counts = {"Low": 0, "Medium": 0, "High": 0}

    if not df.empty:
        df["Quiz_Pct"] = (df["Quiz_Marks"] / df["Quiz_Max"].replace(0, 1) * 100).clip(0, 100)
        df["Assign_Pct"] = (df["Assignment_Marks"] / df["Assignment_Max"].replace(0, 1) * 100).clip(0, 100)
        df["Mid_Pct"] = (df["Midterm_Marks"] / df["Midterm_Max"].replace(0, 1) * 100).clip(0, 100)
        df["Final_Pct"] = (df["Final_Exam_Marks"] / df["Final_Exam_Max"].replace(0, 1) * 100).clip(0, 100)

        for subj, grp in df.groupby("Subject"):
            subject_stats.append(
                {
                    "subject": subj,
                    "count": int(len(grp)),
                    "attendance": round(float(grp["Attendance"].mean()), 1),
                    "quiz": round(float(grp["Quiz_Pct"].mean()), 1),
                    "assignment": round(float(grp["Assign_Pct"].mean()), 1),
                    "midterm": round(float(grp["Mid_Pct"].mean()), 1),
                    "final": round(float(grp["Final_Pct"].mean()), 1),
                }
            )

        sample = df.head(100)
        for _, row in sample.iterrows():
            scatter_points.append(
                {
                    "x": round(float(row["Attendance"]), 1),
                    "y": round(float(row["Final_Pct"]), 1),
                }
            )

        pred_df = pr.predict_cohort_df(df, settings=settings)
        vc = pred_df["Risk_Level"].value_counts().to_dict()
        risk_counts["Low"] = int(vc.get("Low", 0))
        risk_counts["Medium"] = int(vc.get("Medium", 0))
        risk_counts["High"] = int(vc.get("High", 0))

    return render_template(
        "analytics.html",
        subject_stats=subject_stats,
        subject_stats_json=json.dumps(subject_stats),
        scatter_json=json.dumps(scatter_points),
        risk_json=json.dumps(risk_counts),
    )


@app.route("/about")
@login_required
def about():
    settings = storage.get_runtime_settings()
    return render_template(
        "about.html",
        grades=config.GRADE_THRESHOLDS,
        weights=settings["weights"],
        att_threshold=settings["att_threshold"],
        risk_high_threshold=settings["risk_high_threshold"],
        risk_medium_threshold=settings["risk_medium_threshold"],
    )


# ═══════════════════════════════════════════════════════════════
# SETTINGS (ADMIN)
# ═══════════════════════════════════════════════════════════════

@app.route("/settings", methods=["GET", "POST"])
@admin_required
def settings():
    if request.method == "POST":
        try:
            w_mid = float(request.form.get("w_midterm", 0.25))
            w_quiz = float(request.form.get("w_quiz", 0.10))
            w_assign = float(request.form.get("w_assignment", 0.10))
            w_final = float(request.form.get("w_final", 0.55))
            total = round(w_mid + w_quiz + w_assign + w_final, 2)
            if abs(total - 1.0) > 0.01:
                flash(f"Weights must sum to 1.0 (got {total}).", "danger")
                return redirect(url_for("settings"))

            att_thr = float(request.form.get("att_threshold", 75))
            risk_high_thr = float(request.form.get("risk_high_threshold", 40))
            risk_med_thr = float(request.form.get("risk_medium_threshold", 55))
            if risk_high_thr >= risk_med_thr:
                flash("High-risk threshold must be strictly lower than Medium-risk threshold.", "danger")
                return redirect(url_for("settings"))

            storage.save_runtime_settings(
                weights={
                    "Midterm": w_mid,
                    "Quiz": w_quiz,
                    "Assignment": w_assign,
                    "Final_Exam": w_final,
                },
                att_threshold=att_thr,
                risk_high_threshold=risk_high_thr,
                risk_medium_threshold=risk_med_thr,
            )
            flash("Settings saved and applied across predictions & risk alerts!", "success")
        except ValueError:
            flash("Please enter valid numeric values.", "danger")
        return redirect(url_for("settings"))

    current_settings = storage.get_runtime_settings()
    trained = pr.model_is_trained()
    metrics = _load_metrics() if trained else None
    backup_info = _get_backup_info_lightweight()

    accuracy_dropped = False
    if metrics and backup_info and backup_info.get("ann"):
        prev_r2 = backup_info["ann"].get("r2")
        curr_r2 = metrics.get("ann", {}).get("r2")
        prev_mae = backup_info["ann"].get("mae")
        curr_mae = metrics.get("ann", {}).get("mae")
        if prev_r2 is not None and curr_r2 is not None and curr_r2 < prev_r2:
            accuracy_dropped = True
        elif prev_mae is not None and curr_mae is not None and curr_mae > prev_mae:
            accuracy_dropped = True

    return render_template(
        "settings.html",
        weights=current_settings["weights"],
        grades=config.GRADE_THRESHOLDS,
        att_threshold=current_settings["att_threshold"],
        risk_high_threshold=current_settings["risk_high_threshold"],
        risk_medium_threshold=current_settings["risk_medium_threshold"],
        trained=trained,
        metrics=metrics,
        backup_info=backup_info,
        accuracy_dropped=accuracy_dropped,
    )


# ═══════════════════════════════════════════════════════════════
# REPORTS & EXPORT
# ═══════════════════════════════════════════════════════════════

def _filter_cohort_by_risk(df: pd.DataFrame, risk_param: str) -> pd.DataFrame:
    r = (risk_param or "all").strip().lower()
    if r == "high":
        return df[df["Risk_Level"] == "High"]
    if r == "medium":
        return df[df["Risk_Level"] == "Medium"]
    if r == "low":
        return df[df["Risk_Level"] == "Low"]
    if r == "at_risk":
        return df[df["Risk_Level"].isin(["High", "Medium"])]
    return df


@app.route("/reports")
@admin_required
def reports():
    df = _load_students()
    settings = storage.get_runtime_settings()
    trained = pr.model_is_trained()
    metrics = _load_metrics() if trained else None
    students_list = []
    risk_counts = {"High": 0, "Medium": 0, "Low": 0}

    if not df.empty:
        pred_df = pr.predict_cohort_df(df, settings=settings)
        risk_rank = {"High": 3, "Medium": 2, "Low": 1}
        pred_df["_risk_rank"] = pred_df["Risk_Level"].map(risk_rank).fillna(1)
        for sid, grp in pred_df.groupby(ROLL_COL):
            worst_row = grp.loc[grp["_risk_rank"].idxmax()]
            rlevel = str(worst_row["Risk_Level"])
            risk_counts[rlevel] = risk_counts.get(rlevel, 0) + 1
            students_list.append(
                {
                    "id": str(sid),
                    "name": str(grp["Student_Name"].iloc[0]),
                    "department": str(grp["Department"].iloc[0]) if "Department" in grp else "",
                    "risk_level": rlevel,
                    "risk_prob": round(float(grp["Risk_Probability"].max()), 1),
                    "avg_expected": round(float(grp["Expected_Total_Pct"].mean()), 1),
                }
            )

    return render_template(
        "reports.html",
        students=students_list,
        trained=trained,
        metrics=metrics,
        risk_counts=risk_counts,
    )


@app.route("/api/reports/csv")
@admin_required
def report_csv():
    df = _load_students()
    if df.empty:
        flash("No data to export.", "warning")
        return redirect(url_for("reports"))

    risk_filter = request.args.get("risk", "all").strip().lower()
    settings = storage.get_runtime_settings()
    pred_df = pr.predict_cohort_df(df, settings=settings)
    filtered = _filter_cohort_by_risk(pred_df, risk_filter)

    tag = risk_filter if risk_filter in ("high", "medium", "low", "at_risk") else "all"
    path = os.path.join(
        REPORTS_DIR, f"cohort_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    filtered.to_csv(path, index=False)
    with open(path, "rb") as f:
        buf = io.BytesIO(f.read())
    buf.seek(0)
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name=os.path.basename(path))


@app.route("/api/reports/pdf")
@admin_required
def report_pdf():
    """Generate a filtered Cohort Summary PDF report using fpdf2."""
    try:
        from fpdf import FPDF
    except ImportError:
        return "fpdf2 not installed. Run: pip install fpdf2", 500

    df = _load_students()
    risk_filter = request.args.get("risk", "all").strip().lower()
    settings = storage.get_runtime_settings()
    metrics = _load_metrics()

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _pdf_safe(f"{config.UNIVERSITY_NAME} - Cohort Academic & Early Warning Report"), ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        _pdf_safe(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Filter: {risk_filter.upper()}"
        ),
        ln=True,
        align="C",
    )
    pdf.ln(5)

    if metrics:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "ANN Model Evaluation", ln=True)
        pdf.set_font("Helvetica", "", 10)
        ann = metrics.get("ann", {})
        lr = metrics.get("baseline_lr", {})
        pdf.cell(
            0,
            6,
            _pdf_safe(
                f"ANN - MAE: {ann.get('mae','N/A')}  MSE: {ann.get('mse','N/A')}  R2: {ann.get('r2','N/A')}"
            ),
            ln=True,
        )
        pdf.cell(
            0,
            6,
            _pdf_safe(f"Linear Regression Baseline - MAE: {lr.get('mae','N/A')}  R2: {lr.get('r2','N/A')}"),
            ln=True,
        )
        pdf.ln(4)

    if not df.empty:
        pred_df = pr.predict_cohort_df(df, settings=settings)
        filtered = _filter_cohort_by_risk(pred_df, risk_filter)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, _pdf_safe(f"Student Records ({len(filtered)} rows)"), ln=True)
        pdf.set_font("Helvetica", "B", 8)
        cols = ["Roll", "Name", "Subject", "Attend%", "PredFinal%", "Total%", "Risk"]
        widths = [16, 45, 36, 20, 24, 22, 24]
        for c, w in zip(cols, widths):
            pdf.cell(w, 7, c, border=1)
        pdf.ln()
        pdf.set_font("Helvetica", "", 8)
        for _, row in filtered.iterrows():
            pdf.cell(16, 6, _pdf_safe(row.get(ROLL_COL, ""))[:8], border=1)
            pdf.cell(45, 6, _pdf_safe(row.get("Student_Name", ""))[:22], border=1)
            pdf.cell(36, 6, _pdf_safe(row.get("Subject", ""))[:18], border=1)
            pdf.cell(20, 6, f"{_safe_float(row.get('Attendance')):.1f}%", border=1)
            pdf.cell(24, 6, f"{_safe_float(row.get('Predicted_Final_Pct')):.1f}%", border=1)
            pdf.cell(22, 6, f"{_safe_float(row.get('Expected_Total_Pct')):.1f}%", border=1)
            pdf.cell(24, 6, _pdf_safe(row.get("Risk_Level", "")), border=1)
            pdf.ln()

    path = os.path.join(
        REPORTS_DIR, f"cohort_{risk_filter}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    )
    pdf.output(path)
    with open(path, "rb") as f:
        buf = io.BytesIO(f.read())
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name=os.path.basename(path))


@app.route("/api/reports/student/<sid>/pdf")
@login_required
def report_student_pdf(sid):
    """Generate an Individual Student Academic & Early Warning PDF summary report."""
    roll = storage.normalize_roll_no(sid)
    if current_user.is_student and roll != current_user.student_id:
        flash("Access denied: you may only download your own academic report.", "danger")
        return redirect(url_for("student_portal"))

    try:
        from fpdf import FPDF
    except ImportError:
        return "fpdf2 not installed. Run: pip install fpdf2", 500

    profile = storage.get_student_profile_from_csv(roll)
    if not profile:
        flash("Student not found.", "danger")
        return redirect(url_for("reports") if current_user.is_admin else url_for("student_portal"))

    settings = storage.get_runtime_settings()
    means = pr.get_dataset_feature_means()
    interventions = storage.get_interventions(roll)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _pdf_safe(f"{config.UNIVERSITY_NAME} - Student Academic & Early Warning Report"), ln=True, align="C")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, _pdf_safe(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"), ln=True, align="C")
    pdf.ln(4)

    # Profile Box
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, _pdf_safe(f"Student Profile: {profile['name']} (Roll No: {roll})"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        _pdf_safe(
            f"Department: {profile['department'] or 'N/A'}   |   Semester: {profile['semester'] or 'N/A'}"
        ),
        ln=True,
    )
    pdf.cell(
        0,
        6,
        _pdf_safe(f"Email: {profile['email'] or 'N/A'}   |   Phone: {profile['phone'] or 'N/A'}"),
        ln=True,
    )
    pdf.ln(4)

    # Subject predictions + XAI
    for row in profile["subjects"]:
        inp = pr.row_to_input_dict(row)
        pred = pr.predict_student(inp, settings=settings, dataset_means=means) if pr.model_is_trained() else None

        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, _pdf_safe(f"Subject: {row.get('Subject', 'N/A')}"), ln=True)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(
            0,
            6,
            _pdf_safe(
                f"Attendance: {row.get('Attendance')}%  |  Quiz: {row.get('Quiz_Marks')}/{row.get('Quiz_Max')}  |  "
                f"Assignment: {row.get('Assignment_Marks')}/{row.get('Assignment_Max')}  |  "
                f"Midterm: {row.get('Midterm_Marks')}/{row.get('Midterm_Max')}  |  "
                f"Completed: {row.get('Assignments_Completed')}/10"
            ),
            ln=True,
        )
        if pred and pred.get("success"):
            r = pred["risk"]
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(
                0,
                6,
                _pdf_safe(
                    f"ANN Prediction -> Final: {pred['predicted_final_marks']}/{pred['final_exam_max']} "
                    f"({pred['predicted_final_pct']}%)  |  Expected Total: {pred['expected_total_pct']}%  |  "
                    f"Grade: {pred['grade']}  |  Risk: {r['level']} ({r['risk_probability']}%)"
                ),
                ln=True,
            )
            pdf.set_font("Helvetica", "", 9)
            if pred.get("xai_drivers"):
                pdf.set_x(pdf.l_margin)
                pdf.cell(pdf.epw, 6, "Top Explainable AI (XAI) Drivers:", new_x="LMARGIN", new_y="NEXT")
                for drv in pred["xai_drivers"]:
                    pdf.set_x(pdf.l_margin)
                    pdf.multi_cell(pdf.epw, 5, _pdf_safe(f"  * {drv['explanation']}"), new_x="LMARGIN", new_y="NEXT")
            if pred.get("improvement_areas"):
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(
                    pdf.epw,
                    5,
                    _pdf_safe("Recommended Actions: " + "; ".join(pred["improvement_areas"])),
                    new_x="LMARGIN",
                    new_y="NEXT",
                )
        pdf.ln(3)

    # Intervention History
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "Advisor Intervention & Counseling History", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    if interventions:
        for iv in interventions:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                pdf.epw,
                5,
                _pdf_safe(
                    f"[{iv['intervention_date']}] {iv['action_taken']} ({iv['follow_up_status']}) - "
                    f"Advisor: {iv['advisor_name']}\n  Note: {iv['advisor_note']}"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(1)
    else:
        pdf.set_x(pdf.l_margin)
        pdf.cell(pdf.epw, 6, "No interventions logged for this student.", new_x="LMARGIN", new_y="NEXT")

    path = os.path.join(
        REPORTS_DIR, f"student_{roll}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    )
    pdf.output(path)
    with open(path, "rb") as f:
        buf = io.BytesIO(f.read())
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name=os.path.basename(path))


if __name__ == "__main__":
    print("Starting Flask development server…")
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True, host="0.0.0.0", port=5000)
