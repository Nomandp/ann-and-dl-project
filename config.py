# ============================================================
# config.py – Central configuration for the entire project
# ============================================================

import os

# ── Paths ────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

DATASET_PATH = os.path.join(DATASET_DIR, "students.csv")
MODEL_PATH   = os.path.join(MODEL_DIR, "student_ann.keras")
SCALER_PATH  = os.path.join(MODEL_DIR, "scaler.pkl")
HISTORY_PATH = os.path.join(MODEL_DIR, "history.json")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

# ── Feature columns (percentages – always 6) ─────────────────
FEATURE_COLS = [
    "Attendance_Pct",
    "Quiz_Pct",
    "Assignment_Pct",
    "Previous_Exam_Pct",
    "Midterm_Pct",
    "Assignments_Completed",
]
TARGET_COL = "Final_Exam_Pct"   # percentage – we convert back to marks later

# ── Default ANN hyper-parameters ────────────────────────────
DEFAULT_EPOCHS      = 100
DEFAULT_BATCH_SIZE  = 32
DEFAULT_LR          = 0.001
DEFAULT_OPTIMIZER   = "adam"
DEFAULT_PATIENCE    = 10        # Early Stopping patience

# ── Grade thresholds (based on overall expected %) ───────────
GRADE_THRESHOLDS = {
    "A": 85,
    "B": 70,
    "C": 55,
    "D": 40,
    # below 40 → F
}

# ── Performance categories (overall expected %) ─────────────
PERFORMANCE_CATEGORIES = {
    "Excellent":     85,
    "Good":          70,
    "Average":       55,
    "Below Average": 40,
    # below 40 → At Risk
}

# ── Weightings for expected final total ─────────────────────
WEIGHT_CONFIG = {
    "Midterm":    0.25,   # 25 %
    "Quiz":       0.10,   # 10 %
    "Assignment": 0.10,   # 10 %
    "Final_Exam": 0.55,   # 55 %
}

# ── Attendance flag ──────────────────────────────────────────
ATTENDANCE_LOW_THRESHOLD = 75   # below this → flag in risk assessment

# ── Random seed (for reproducibility) ───────────────────────
RANDOM_SEED = 42

# ── Flask secret ────────────────────────────────────────────
SECRET_KEY = "ann-student-performance-2024"
