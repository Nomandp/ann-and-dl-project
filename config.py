# ============================================================
# config.py – Central configuration for the entire project
# ============================================================

import os
from dotenv import load_dotenv

load_dotenv()

# ── Paths ────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
BACKUP_DIR  = os.path.join(MODEL_DIR, "backup")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

DATASET_PATH = os.path.join(DATASET_DIR, "students.csv")
MODEL_PATH   = os.path.join(MODEL_DIR, "student_ann.keras")
SCALER_PATH  = os.path.join(MODEL_DIR, "scaler.pkl")
WEIGHTS_PATH = os.path.join(MODEL_DIR, "ann_weights.json")
HISTORY_PATH = os.path.join(MODEL_DIR, "history.json")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
DB_PATH      = os.path.join(BASE_DIR, "database.db")

# ── Dataset Schema (exact columns in dataset/students.csv) ───
ROLL_COL = "Student_ID"

REQUIRED_CSV_COLUMNS = [
    "Student_ID",
    "Student_Name",
    "Subject",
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

ALL_CSV_COLUMNS = [
    "Student_ID",
    "Student_Name",
    "Email",
    "Phone",
    "Department",
    "Semester",
    "Subject",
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
    "Data_Source",
]

# ── Feature columns (percentages – always 6) ─────────────────
FEATURE_COLS = [
    "Attendance_Pct",
    "Quiz_Pct",
    "Assignment_Pct",
    "Previous_Exam_Pct",
    "Midterm_Pct",
    "Assignments_Completed",
]
TARGET_COL = "Final_Exam_Pct"   # percentage – converted back to marks on inference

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

# ── Early Warning Risk Thresholds ───────────────────────────
ATTENDANCE_LOW_THRESHOLD    = 75.0   # below this → High Risk attendance flag
RISK_HIGH_FINAL_THRESHOLD   = 40.0   # predicted final % below this → High Risk
RISK_MEDIUM_FINAL_THRESHOLD = 55.0   # predicted final % below this → Medium Risk

# ── Random seed (for reproducibility) ───────────────────────
RANDOM_SEED = 42

# ── Flask & Authentication Settings ─────────────────────────
SECRET_KEY      = os.environ.get("SECRET_KEY", "ann-student-performance-2024")
ADMIN_USERNAME  = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD  = os.environ.get("ADMIN_PASSWORD", "admin")
ADMIN_EMAIL     = os.environ.get("ADMIN_EMAIL", "admin@students.duet.edu.pk")
UNIVERSITY_NAME = os.environ.get("UNIVERSITY_NAME", "Dawood University")
