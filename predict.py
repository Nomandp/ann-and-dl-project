"""
predict.py
----------
Loads the saved ANN and scaler, validates inputs,
and returns a full prediction result dict.

Usage (standalone):
    python predict.py
    
Or import and call predict_student() from app.py.
"""

import os, json, joblib
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
from tensorflow import keras

from config import (
    MODEL_PATH, SCALER_PATH, METRICS_PATH,
    FEATURE_COLS,
    GRADE_THRESHOLDS, PERFORMANCE_CATEGORIES,
    WEIGHT_CONFIG, ATTENDANCE_LOW_THRESHOLD,
)


def model_is_trained() -> bool:
    """Check if the model and scaler files both exist."""
    return os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)


def _load_model_and_scaler():
    """Load model and scaler. Raises FileNotFoundError if not trained."""
    if not model_is_trained():
        raise FileNotFoundError(
            "Model not found. Please train the model first (Training page)."
        )
    model  = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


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


def _get_risk(predicted_final_pct: float, attendance_pct: float) -> dict:
    """
    Risk level:
      High   → predicted_final_pct < 40  OR  attendance < 75
      Medium → 40 ≤ predicted_final_pct < 55  OR  75 ≤ attendance < 80
      Low    → otherwise
    """
    low_attend = attendance_pct < ATTENDANCE_LOW_THRESHOLD
    if predicted_final_pct < 40 or low_attend:
        level = "High"
    elif predicted_final_pct < 55:
        level = "Medium"
    else:
        level = "Low"
    return {"level": level, "low_attendance_flag": low_attend}


def _improvement_areas(features_pct: dict) -> list:
    """Return sorted list of features the student should improve."""
    # Exclude Assignments_Completed (not a percentage)
    pct_items = {
        "Attendance":    features_pct["Attendance_Pct"],
        "Quiz":          features_pct["Quiz_Pct"],
        "Assignment":    features_pct["Assignment_Pct"],
        "Previous Exam": features_pct["Previous_Exam_Pct"],
        "Midterm":       features_pct["Midterm_Pct"],
    }
    # Sort ascending – weakest areas first
    sorted_areas = sorted(pct_items.items(), key=lambda x: x[1])
    areas = []
    for area, val in sorted_areas:
        if val < 60:
            areas.append(f"Improve {area} (currently {val:.1f}%)")
        elif val < 75:
            areas.append(f"Strengthen {area} ({val:.1f}%)")
    return areas if areas else ["Keep up the good work – all areas are strong!"]


def predict_student(input_data: dict) -> dict:
    """
    input_data keys:
      attendance          – percentage (float 0-100)
      quiz_marks          – obtained
      quiz_max            – maximum
      assignment_marks    – obtained
      assignment_max      – maximum
      previous_exam_marks – obtained
      previous_exam_max   – maximum
      midterm_marks       – obtained
      midterm_max         – maximum
      assignments_completed – integer 0-10
      final_exam_max      – maximum for final exam (for converting % back)
      subject             – string label (not used by model)

    Returns a dict with all prediction details.
    """
    # ── Validate ─────────────────────────────────────────────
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

    quiz_marks,   quiz_max   = _clamp_check(input_data.get("quiz_marks"),          input_data.get("quiz_max"),          "Quiz")
    assign_marks, assign_max = _clamp_check(input_data.get("assignment_marks"),    input_data.get("assignment_max"),    "Assignment")
    prev_marks,   prev_max   = _clamp_check(input_data.get("previous_exam_marks"), input_data.get("previous_exam_max"), "Previous Exam")
    mid_marks,    mid_max    = _clamp_check(input_data.get("midterm_marks"),       input_data.get("midterm_max"),       "Midterm")

    final_max = _parse_float(input_data.get("final_exam_max", 100), "Final Exam Max")
    if final_max is not None and final_max <= 0:
        errors.append("Final Exam Max must be > 0")

    assigns_val = _parse_float(input_data.get("assignments_completed", 0), "Assignments Completed")
    assigns_completed = int(assigns_val) if assigns_val is not None else 0
    if assigns_val is not None and not (0 <= assigns_completed <= 10):
        errors.append("Assignments Completed must be between 0 and 10")

    if errors:
        return {"success": False, "errors": errors}

    # ── Compute percentage features ───────────────────────────
    quiz_pct   = (quiz_marks  / quiz_max)   * 100
    assign_pct = (assign_marks/ assign_max) * 100
    prev_pct   = (prev_marks  / prev_max)   * 100
    mid_pct    = (mid_marks   / mid_max)    * 100

    features_pct = {
        "Attendance_Pct":    attendance,
        "Quiz_Pct":          quiz_pct,
        "Assignment_Pct":    assign_pct,
        "Previous_Exam_Pct": prev_pct,
        "Midterm_Pct":       mid_pct,
        "Assignments_Completed": assigns_completed,
    }
    X_raw = np.array([[features_pct[f] for f in FEATURE_COLS]], dtype="float32")

    # ── Load model & predict ─────────────────────────────────
    model, scaler = _load_model_and_scaler()
    X_scaled = scaler.transform(X_raw)
    predicted_final_pct = float(np.clip(model.predict(X_scaled, verbose=0)[0][0], 0, 100))

    # Convert % back to actual marks
    predicted_final_marks = round(predicted_final_pct / 100 * final_max, 1)

    # ── Expected total (weighted) ─────────────────────────────
    expected_total_pct = (
        WEIGHT_CONFIG["Midterm"]    * mid_pct +
        WEIGHT_CONFIG["Quiz"]       * quiz_pct +
        WEIGHT_CONFIG["Assignment"] * assign_pct +
        WEIGHT_CONFIG["Final_Exam"] * predicted_final_pct
    )

    # ── Grade, category, risk ────────────────────────────────
    grade    = _get_grade(expected_total_pct)
    category = _get_category(expected_total_pct)
    risk     = _get_risk(predicted_final_pct, attendance)

    # ── Feature contributions (simple explanation) ───────────
    contributions = {
        "Attendance":    round(attendance, 1),
        "Quiz":          round(quiz_pct, 1),
        "Assignment":    round(assign_pct, 1),
        "Previous Exam": round(prev_pct, 1),
        "Midterm":       round(mid_pct, 1),
        "Assignments Completed": assigns_completed,
    }

    improvement = _improvement_areas(features_pct)

    return {
        "success":               True,
        "subject":               input_data.get("subject", "N/A"),
        "predicted_final_pct":   round(predicted_final_pct, 2),
        "predicted_final_marks": predicted_final_marks,
        "final_exam_max":        final_max,
        "expected_total_pct":    round(expected_total_pct, 2),
        "grade":                 grade,
        "category":              category,
        "risk":                  risk,
        "contributions":         contributions,
        "improvement_areas":     improvement,
        "disclaimer":            (
            "This is a prediction based on past academic data, "
            "not a guarantee of actual results."
        ),
        "weight_config":         WEIGHT_CONFIG,
    }


if __name__ == "__main__":
    sample = {
        "attendance": 80,
        "quiz_marks": 14, "quiz_max": 20,
        "assignment_marks": 16, "assignment_max": 20,
        "previous_exam_marks": 72, "previous_exam_max": 100,
        "midterm_marks": 35, "midterm_max": 50,
        "assignments_completed": 8,
        "final_exam_max": 100,
        "subject": "Mathematics",
    }
    result = predict_student(sample)
    print(json.dumps(result, indent=2))
