"""
predict.py
----------
Loads the saved ANN and scaler, validates inputs, computes batch predictions,
risk assessments, and per-student Explainable AI (XAI) feature drivers.

Usage (standalone):
    python predict.py

Or import and call predict_student() / predict_cohort_df() from app.py.
"""

import json
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import config
from config import (
    FEATURE_COLS,
    GRADE_THRESHOLDS,
    MODEL_PATH,
    PERFORMANCE_CATEGORIES,
    SCALER_PATH,
    WEIGHTS_PATH,
)

# Feature display metadata for XAI
FEATURE_META = {
    "Attendance_Pct": {"label": "Attendance", "unit": "%", "max": 100.0},
    "Quiz_Pct": {"label": "Quiz Score", "unit": "%", "max": 100.0},
    "Assignment_Pct": {"label": "Assignment Score", "unit": "%", "max": 100.0},
    "Previous_Exam_Pct": {"label": "Previous Exam", "unit": "%", "max": 100.0},
    "Midterm_Pct": {"label": "Midterm Score", "unit": "%", "max": 100.0},
    "Assignments_Completed": {"label": "Assignments Completed", "unit": "/10", "max": 10.0},
}

_DEFAULT_MEANS = {
    "Attendance_Pct": 88.0,
    "Quiz_Pct": 60.0,
    "Assignment_Pct": 60.0,
    "Previous_Exam_Pct": 55.0,
    "Midterm_Pct": 55.0,
    "Assignments_Completed": 6.0,
}

_MEANS_CACHE: Dict[str, Any] = {"mtime": None, "means": None}


def model_is_trained() -> bool:
    """Check if exported weights JSON or Keras model + scaler exist."""
    return os.path.exists(WEIGHTS_PATH) or (
        os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)
    )


def _predict_batch_raw(X_raw: np.ndarray) -> np.ndarray:
    """Vectorized MLP forward pass using pure NumPy (ann_weights.json), falling back to Keras."""
    X_arr = np.asarray(X_raw, dtype="float64")
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    if os.path.exists(WEIGHTS_PATH):
        with open(WEIGHTS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        mean = np.array(data["scaler_mean"], dtype="float64")
        scale = np.array(data["scaler_scale"], dtype="float64")
        scale = np.where(scale == 0, 1.0, scale)
        x = (X_arr - mean) / scale
        for layer in data["layers"]:
            w = np.array(layer["weights"], dtype="float64")
            b = np.array(layer["bias"], dtype="float64")
            x = x @ w + b
            act = layer.get("activation", "linear")
            if act == "relu":
                x = np.maximum(0.0, x)
            elif act == "tanh":
                x = np.tanh(x)
            elif act == "sigmoid":
                x = 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
        return x[:, 0]

    import joblib
    from tensorflow import keras

    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        raise FileNotFoundError("Model not found. Please train the model first.")
    model = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    preds = model.predict(scaler.transform(X_arr), verbose=0)
    return preds.flatten()


def _predict_raw(X_raw: np.ndarray) -> float:
    return float(_predict_batch_raw(X_raw)[0])


def _active_settings(settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if settings is not None:
        return settings
    try:
        import storage

        return storage.get_runtime_settings()
    except Exception:
        return {
            "weights": dict(config.WEIGHT_CONFIG),
            "att_threshold": float(config.ATTENDANCE_LOW_THRESHOLD),
            "risk_high_threshold": float(config.RISK_HIGH_FINAL_THRESHOLD),
            "risk_medium_threshold": float(config.RISK_MEDIUM_FINAL_THRESHOLD),
        }


def get_dataset_feature_means(df: Optional[pd.DataFrame] = None) -> Dict[str, float]:
    """Compute cohort averages for the 6 ANN features from dataset/students.csv."""
    if df is None:
        csv_path = config.DATASET_PATH
        try:
            import storage

            csv_path = (
                storage.RUNTIME_DATASET_PATH
                if os.path.exists(storage.RUNTIME_DATASET_PATH)
                else config.DATASET_PATH
            )
            mtime = os.path.getmtime(csv_path) if os.path.exists(csv_path) else None
            if _MEANS_CACHE["means"] is not None and _MEANS_CACHE["mtime"] == mtime:
                return dict(_MEANS_CACHE["means"])
            df = storage.load_students_df()
        except Exception:
            df = pd.DataFrame()
            mtime = None
    else:
        mtime = None

    if df is None or df.empty:
        return dict(_DEFAULT_MEANS)

    try:
        means = {
            "Attendance_Pct": float(pd.to_numeric(df["Attendance"], errors="coerce").clip(0, 100).mean()),
            "Quiz_Pct": float(
                (
                    pd.to_numeric(df["Quiz_Marks"], errors="coerce")
                    / pd.to_numeric(df["Quiz_Max"], errors="coerce").replace(0, 1)
                    * 100
                )
                .clip(0, 100)
                .mean()
            ),
            "Assignment_Pct": float(
                (
                    pd.to_numeric(df["Assignment_Marks"], errors="coerce")
                    / pd.to_numeric(df["Assignment_Max"], errors="coerce").replace(0, 1)
                    * 100
                )
                .clip(0, 100)
                .mean()
            ),
            "Previous_Exam_Pct": float(
                (
                    pd.to_numeric(df["Previous_Exam_Marks"], errors="coerce")
                    / pd.to_numeric(df["Previous_Exam_Max"], errors="coerce").replace(0, 1)
                    * 100
                )
                .clip(0, 100)
                .mean()
            ),
            "Midterm_Pct": float(
                (
                    pd.to_numeric(df["Midterm_Marks"], errors="coerce")
                    / pd.to_numeric(df["Midterm_Max"], errors="coerce").replace(0, 1)
                    * 100
                )
                .clip(0, 100)
                .mean()
            ),
            "Assignments_Completed": float(
                pd.to_numeric(df["Assignments_Completed"], errors="coerce").clip(0, 10).mean()
            ),
        }
        for k, v in means.items():
            if math.isnan(v) or math.isinf(v):
                means[k] = _DEFAULT_MEANS[k]
            else:
                means[k] = round(v, 2)
        if mtime is not None:
            _MEANS_CACHE["mtime"] = mtime
            _MEANS_CACHE["means"] = dict(means)
        return means
    except Exception:
        return dict(_DEFAULT_MEANS)


def _get_grade(pct: float) -> str:
    for grade, threshold in GRADE_THRESHOLDS.items():
        if pct >= threshold:
            return grade
    return "F"


def _get_category(pct: float) -> str:
    for cat, threshold in PERFORMANCE_CATEGORIES.items():
        if pct >= threshold:
            return cat
    return "At Risk"


def compute_risk_probability(
    predicted_final_pct: float,
    attendance_pct: float,
    att_threshold: float,
    high_threshold: float,
    med_threshold: float,
) -> float:
    """Compute a smooth risk probability (1–99%) aligned with configurable thresholds."""
    score_margin = (med_threshold - predicted_final_pct) / max(med_threshold - high_threshold, 5.0)
    score_risk = 1.0 / (1.0 + math.exp(-2.2 * (score_margin - 0.5)))

    att_margin = (att_threshold - attendance_pct) / 10.0
    att_risk = 1.0 / (1.0 + math.exp(-2.5 * att_margin))

    combined = max(score_risk, att_risk * 0.92)
    if predicted_final_pct < high_threshold or attendance_pct < att_threshold:
        combined = max(combined, 0.72)
    elif predicted_final_pct < med_threshold:
        combined = max(combined, 0.42)
    else:
        combined = min(combined, 0.34)
    return round(float(np.clip(combined * 100.0, 1.0, 99.0)), 1)


def _get_risk(
    predicted_final_pct: float,
    attendance_pct: float,
    att_threshold: Optional[float] = None,
    high_threshold: Optional[float] = None,
    med_threshold: Optional[float] = None,
) -> dict:
    """
    Risk level using configurable thresholds:
      High   → predicted_final_pct < high_threshold OR attendance < att_threshold
      Medium → high_threshold <= predicted_final_pct < med_threshold
      Low    → otherwise
    """
    if att_threshold is None or high_threshold is None or med_threshold is None:
        s = _active_settings()
        att_threshold = s["att_threshold"] if att_threshold is None else att_threshold
        high_threshold = s["risk_high_threshold"] if high_threshold is None else high_threshold
        med_threshold = s["risk_medium_threshold"] if med_threshold is None else med_threshold

    low_attend = attendance_pct < att_threshold
    if predicted_final_pct < high_threshold or low_attend:
        level = "High"
    elif predicted_final_pct < med_threshold:
        level = "Medium"
    else:
        level = "Low"

    prob = compute_risk_probability(
        predicted_final_pct, attendance_pct, att_threshold, high_threshold, med_threshold
    )
    return {
        "level": level,
        "low_attendance_flag": bool(low_attend),
        "risk_probability": prob,
        "att_threshold": att_threshold,
        "high_threshold": high_threshold,
        "med_threshold": med_threshold,
    }


def explain_prediction(
    features_pct: Dict[str, float],
    dataset_means: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Compute per-student Explainable AI (XAI) drivers via counterfactual sensitivity
    against cohort averages:
      impact_i = ANN(student) - ANN(student with feature i replaced by cohort average)
    Returns all 6 drivers sorted by |impact| descending.
    """
    if not model_is_trained():
        return []

    means = dataset_means or get_dataset_feature_means()
    base_vec = np.array([[float(features_pct[f]) for f in FEATURE_COLS]], dtype="float64")
    cf_vecs = []
    for idx, fname in enumerate(FEATURE_COLS):
        v = base_vec.copy()
        v[0, idx] = float(means.get(fname, _DEFAULT_MEANS[fname]))
        cf_vecs.append(v[0])

    batch = np.vstack([base_vec, np.array(cf_vecs, dtype="float64")])
    preds = np.clip(_predict_batch_raw(batch), 0.0, 100.0)
    pred_student = float(preds[0])

    drivers = []
    for idx, fname in enumerate(FEATURE_COLS):
        meta = FEATURE_META[fname]
        val = float(features_pct[fname])
        avg = float(means.get(fname, _DEFAULT_MEANS[fname]))
        pred_cf = float(preds[idx + 1])
        impact = round(pred_student - pred_cf, 2)

        # If model impact is near-zero (e.g. flat region), compute small local slope as tie-breaker
        direction = "positive" if impact >= 0 else "negative"
        unit = meta["unit"]
        val_fmt = f"{val:.1f}{unit}" if unit == "%" else f"{int(round(val))}{unit}"
        avg_fmt = f"{avg:.1f}{unit}" if unit == "%" else f"{avg:.1f}{unit}"
        pts = abs(impact)

        if abs(impact) < 0.15:
            relation = "aligned with"
            effect = "having minimal net impact on the predicted final score"
        elif impact > 0:
            relation = "above" if val >= avg else "helping relative to"
            effect = f"boosting predicted final score by +{pts:.1f} pts"
        else:
            relation = "below" if val <= avg else "weighing relative to"
            effect = f"reducing predicted final score by -{pts:.1f} pts"

        explanation = (
            f"{meta['label']} ({val_fmt}) is {relation} the cohort average "
            f"({avg_fmt}), {effect}."
        )
        drivers.append(
            {
                "feature_key": fname,
                "feature": meta["label"],
                "student_value": round(val, 1),
                "student_value_fmt": val_fmt,
                "dataset_avg": round(avg, 1),
                "dataset_avg_fmt": avg_fmt,
                "impact": impact,
                "abs_impact": round(abs(impact), 2),
                "direction": direction,
                "explanation": explanation,
            }
        )

    drivers.sort(key=lambda d: d["abs_impact"], reverse=True)
    return drivers


def _improvement_areas(features_pct: dict) -> list:
    """Return sorted list of features the student should improve."""
    pct_items = {
        "Attendance": features_pct["Attendance_Pct"],
        "Quiz": features_pct["Quiz_Pct"],
        "Assignment": features_pct["Assignment_Pct"],
        "Previous Exam": features_pct["Previous_Exam_Pct"],
        "Midterm": features_pct["Midterm_Pct"],
    }
    sorted_areas = sorted(pct_items.items(), key=lambda x: x[1])
    areas = []
    for area, val in sorted_areas:
        if val < 60:
            areas.append(f"Improve {area} (currently {val:.1f}%)")
        elif val < 75:
            areas.append(f"Strengthen {area} ({val:.1f}%)")
    return areas if areas else ["Keep up the good work – all areas are strong!"]


def predict_student(
    input_data: dict,
    settings: Optional[Dict[str, Any]] = None,
    dataset_means: Optional[Dict[str, float]] = None,
) -> dict:
    """
    Validate input_data, run ANN forward pass, compute risk, grade, and XAI drivers.
    """
    errors = []

    def _parse_float(val, label):
        if val is None or str(val).strip() == "":
            errors.append(f"{label}: missing value")
            return None
        try:
            f = float(val)
            if np.isnan(f) or np.isinf(f):
                errors.append(f"{label}: invalid number")
                return None
            return f
        except (ValueError, TypeError):
            errors.append(f"{label}: must be a number")
            return None

    def _clamp_check(val, mx, label):
        v = _parse_float(val, f"{label} obtained")
        m = _parse_float(mx, f"{label} max")
        if v is None or m is None:
            return None, None
        if m <= 0:
            errors.append(f"{label}: max must be > 0")
        elif v < 0 or v > m:
            errors.append(f"{label}: {v} out of range [0, {m}]")
        return v, m

    attendance = _parse_float(input_data.get("attendance"), "Attendance")
    if attendance is not None and not (0 <= attendance <= 100):
        errors.append("Attendance must be between 0 and 100")

    quiz_marks, quiz_max = _clamp_check(
        input_data.get("quiz_marks"), input_data.get("quiz_max"), "Quiz"
    )
    assign_marks, assign_max = _clamp_check(
        input_data.get("assignment_marks"), input_data.get("assignment_max"), "Assignment"
    )
    prev_marks, prev_max = _clamp_check(
        input_data.get("previous_exam_marks"),
        input_data.get("previous_exam_max"),
        "Previous Exam",
    )
    mid_marks, mid_max = _clamp_check(
        input_data.get("midterm_marks"), input_data.get("midterm_max"), "Midterm"
    )

    final_max = _parse_float(input_data.get("final_exam_max", 100), "Final Exam Max")
    if final_max is not None and final_max <= 0:
        errors.append("Final Exam Max must be > 0")

    assigns_val = _parse_float(
        input_data.get("assignments_completed", 0), "Assignments Completed"
    )
    assigns_completed = int(round(assigns_val)) if assigns_val is not None else 0
    if assigns_val is not None and not (0 <= assigns_completed <= 10):
        errors.append("Assignments Completed must be between 0 and 10")

    if errors:
        return {"success": False, "errors": errors}

    quiz_pct = (quiz_marks / quiz_max) * 100.0
    assign_pct = (assign_marks / assign_max) * 100.0
    prev_pct = (prev_marks / prev_max) * 100.0
    mid_pct = (mid_marks / mid_max) * 100.0

    features_pct = {
        "Attendance_Pct": attendance,
        "Quiz_Pct": quiz_pct,
        "Assignment_Pct": assign_pct,
        "Previous_Exam_Pct": prev_pct,
        "Midterm_Pct": mid_pct,
        "Assignments_Completed": assigns_completed,
    }
    X_raw = np.array([[features_pct[f] for f in FEATURE_COLS]], dtype="float64")

    predicted_final_pct = float(np.clip(_predict_raw(X_raw), 0, 100))
    predicted_final_marks = round(predicted_final_pct / 100.0 * final_max, 1)

    cfg_settings = _active_settings(settings)
    wt = cfg_settings["weights"]
    expected_total_pct = (
        wt["Midterm"] * mid_pct
        + wt["Quiz"] * quiz_pct
        + wt["Assignment"] * assign_pct
        + wt["Final_Exam"] * predicted_final_pct
    )

    grade = _get_grade(expected_total_pct)
    category = _get_category(expected_total_pct)
    risk = _get_risk(
        predicted_final_pct,
        attendance,
        att_threshold=cfg_settings["att_threshold"],
        high_threshold=cfg_settings["risk_high_threshold"],
        med_threshold=cfg_settings["risk_medium_threshold"],
    )

    contributions = {
        "Attendance": round(attendance, 1),
        "Quiz": round(quiz_pct, 1),
        "Assignment": round(assign_pct, 1),
        "Previous Exam": round(prev_pct, 1),
        "Midterm": round(mid_pct, 1),
        "Assignments Completed": assigns_completed,
    }

    all_drivers = explain_prediction(features_pct, dataset_means=dataset_means)
    improvement = _improvement_areas(features_pct)

    return {
        "success": True,
        "subject": input_data.get("subject", "N/A"),
        "predicted_final_pct": round(predicted_final_pct, 2),
        "predicted_final_marks": predicted_final_marks,
        "final_exam_max": final_max,
        "expected_total_pct": round(expected_total_pct, 2),
        "grade": grade,
        "category": category,
        "risk": risk,
        "contributions": contributions,
        "xai_drivers": all_drivers[:3],
        "xai_all": all_drivers,
        "improvement_areas": improvement,
        "disclaimer": (
            "This is a prediction based on past academic data, "
            "not a guarantee of actual results."
        ),
        "weight_config": wt,
    }


def row_to_input_dict(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a CSV/DataFrame student row dict to predict_student input format."""
    return {
        "subject": row.get("Subject", "N/A"),
        "attendance": row.get("Attendance", 0),
        "quiz_marks": row.get("Quiz_Marks", 0),
        "quiz_max": row.get("Quiz_Max", 20),
        "assignment_marks": row.get("Assignment_Marks", 0),
        "assignment_max": row.get("Assignment_Max", 20),
        "previous_exam_marks": row.get("Previous_Exam_Marks", 0),
        "previous_exam_max": row.get("Previous_Exam_Max", 100),
        "midterm_marks": row.get("Midterm_Marks", 0),
        "midterm_max": row.get("Midterm_Max", 50),
        "assignments_completed": row.get("Assignments_Completed", 0),
        "final_exam_max": row.get("Final_Exam_Max", 100),
    }


def predict_cohort_df(
    df: pd.DataFrame, settings: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """
    Vectorized batch ANN prediction on a cohort DataFrame.
    Returns a copy of df enriched with:
      Predicted_Final_Pct, Predicted_Final_Marks, Expected_Total_Pct,
      Predicted_Grade, Performance_Category, Risk_Level, Risk_Probability,
      Low_Attendance_Flag.
    """
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()

    out = df.copy()
    cfg_settings = _active_settings(settings)
    wt = cfg_settings["weights"]
    att_thr = cfg_settings["att_threshold"]
    high_thr = cfg_settings["risk_high_threshold"]
    med_thr = cfg_settings["risk_medium_threshold"]

    att = pd.to_numeric(out["Attendance"], errors="coerce").fillna(0).clip(0, 100)
    quiz_pct = (
        pd.to_numeric(out["Quiz_Marks"], errors="coerce").fillna(0)
        / pd.to_numeric(out["Quiz_Max"], errors="coerce").replace(0, 1).fillna(1)
        * 100.0
    ).clip(0, 100)
    assign_pct = (
        pd.to_numeric(out["Assignment_Marks"], errors="coerce").fillna(0)
        / pd.to_numeric(out["Assignment_Max"], errors="coerce").replace(0, 1).fillna(1)
        * 100.0
    ).clip(0, 100)
    prev_pct = (
        pd.to_numeric(out["Previous_Exam_Marks"], errors="coerce").fillna(0)
        / pd.to_numeric(out["Previous_Exam_Max"], errors="coerce").replace(0, 1).fillna(1)
        * 100.0
    ).clip(0, 100)
    mid_pct = (
        pd.to_numeric(out["Midterm_Marks"], errors="coerce").fillna(0)
        / pd.to_numeric(out["Midterm_Max"], errors="coerce").replace(0, 1).fillna(1)
        * 100.0
    ).clip(0, 100)
    assigns_comp = (
        pd.to_numeric(out["Assignments_Completed"], errors="coerce").fillna(0).clip(0, 10)
    )
    final_max = pd.to_numeric(out["Final_Exam_Max"], errors="coerce").fillna(100).replace(0, 100)

    X_raw = np.column_stack(
        [
            att.to_numpy(),
            quiz_pct.to_numpy(),
            assign_pct.to_numpy(),
            prev_pct.to_numpy(),
            mid_pct.to_numpy(),
            assigns_comp.to_numpy(),
        ]
    )

    if model_is_trained():
        pred_final_pct = np.clip(_predict_batch_raw(X_raw), 0.0, 100.0)
    else:
        pred_final_pct = mid_pct.to_numpy()

    expected_total = (
        wt["Midterm"] * mid_pct.to_numpy()
        + wt["Quiz"] * quiz_pct.to_numpy()
        + wt["Assignment"] * assign_pct.to_numpy()
        + wt["Final_Exam"] * pred_final_pct
    )

    out["Predicted_Final_Pct"] = np.round(pred_final_pct, 2)
    out["Predicted_Final_Marks"] = np.round(pred_final_pct / 100.0 * final_max.to_numpy(), 1)
    out["Expected_Total_Pct"] = np.round(expected_total, 2)
    out["Predicted_Grade"] = [ _get_grade(v) for v in expected_total ]
    out["Performance_Category"] = [ _get_category(v) for v in expected_total ]

    risk_levels = []
    risk_probs = []
    low_flags = []
    for p_final, a_val in zip(pred_final_pct, att.to_numpy()):
        r = _get_risk(float(p_final), float(a_val), att_thr, high_thr, med_thr)
        risk_levels.append(r["level"])
        risk_probs.append(r["risk_probability"])
        low_flags.append(r["low_attendance_flag"])

    out["Risk_Level"] = risk_levels
    out["Risk_Probability"] = risk_probs
    out["Low_Attendance_Flag"] = low_flags
    return out


if __name__ == "__main__":
    sample = {
        "attendance": 80,
        "quiz_marks": 14,
        "quiz_max": 20,
        "assignment_marks": 16,
        "assignment_max": 20,
        "previous_exam_marks": 72,
        "previous_exam_max": 100,
        "midterm_marks": 35,
        "midterm_max": 50,
        "assignments_completed": 8,
        "final_exam_max": 100,
        "subject": "Mathematics",
    }
    result = predict_student(sample)
    print(json.dumps(result, indent=2))
