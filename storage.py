"""
storage.py
----------
Thread-safe persistence layer combining:
  - SQLite (`database.db`) for user accounts (Admin & Student Roll Numbers),
    advisor intervention logs, and persisted system settings.
  - Synchronized CSV I/O (`dataset/students.csv`) protected by a re-entrant lock
    and atomic file replacement so `train_model.py` and `predict.py` remain compatible.
"""

import json
import os
import sqlite3
import tempfile
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from werkzeug.security import check_password_hash, generate_password_hash

import config

_CSV_LOCK = threading.RLock()
_DB_LOCK = threading.RLock()

IS_VERCEL = bool(os.environ.get("VERCEL"))
TMP_DIR = os.path.join("/tmp", "stuai") if IS_VERCEL else config.BASE_DIR

RUNTIME_DATASET_PATH = (
    os.path.join(TMP_DIR, "students.csv") if IS_VERCEL else config.DATASET_PATH
)
RUNTIME_DB_PATH = (
    os.path.join(TMP_DIR, "database.db") if IS_VERCEL else config.DB_PATH
)


def normalize_roll_no(val: Any) -> str:
    """Normalize Roll Number / Student_ID values cleanly (e.g., 1.0 -> '1')."""
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    s = str(val).strip()
    if s.lower() == "nan":
        return ""
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    if s.upper().startswith("24F-AI-"):
        s = s.upper()
    return s


def _get_conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(RUNTIME_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(RUNTIME_DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    """Create tables if missing and seed the default admin account."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    username      TEXT UNIQUE NOT NULL,
                    role          TEXT NOT NULL CHECK (role IN ('admin', 'student')),
                    student_id    TEXT,
                    full_name     TEXT,
                    email         TEXT,
                    password_hash TEXT NOT NULL,
                    created_at    TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS interventions (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id        TEXT NOT NULL,
                    subject           TEXT DEFAULT '',
                    intervention_date TEXT NOT NULL,
                    action_taken      TEXT NOT NULL,
                    advisor_note      TEXT NOT NULL,
                    follow_up_status  TEXT NOT NULL DEFAULT 'Pending',
                    advisor_name      TEXT NOT NULL,
                    created_at        TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_interventions_sid
                    ON interventions(student_id);

                CREATE TABLE IF NOT EXISTS app_settings (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            # Seed or sync default admin account
            row = conn.execute(
                "SELECT id, password_hash FROM users WHERE username = ? AND role = 'admin'",
                (config.ADMIN_USERNAME,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO users (username, role, student_id, full_name, email, password_hash, created_at)
                    VALUES (?, 'admin', NULL, 'System Administrator', ?, ?, ?)
                    """,
                    (
                        config.ADMIN_USERNAME,
                        config.ADMIN_EMAIL,
                        generate_password_hash(config.ADMIN_PASSWORD),
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ),
                )
            elif not check_password_hash(row["password_hash"], config.ADMIN_PASSWORD):
                conn.execute(
                    "UPDATE users SET password_hash = ? WHERE id = ?",
                    (generate_password_hash(config.ADMIN_PASSWORD), row["id"]),
                )

            # Seed student accounts for batch roll numbers (e.g. 24F-AI-001 to 24F-AI-204)
            # where default username == password == Roll Number
            csv_path = RUNTIME_DATASET_PATH if os.path.exists(RUNTIME_DATASET_PATH) else config.DATASET_PATH
            if os.path.exists(csv_path):
                df_csv = pd.read_csv(csv_path, usecols=lambda c: c in (config.ROLL_COL, "Student_Name", "Email"))
                if not df_csv.empty and config.ROLL_COL in df_csv.columns:
                    df_csv[config.ROLL_COL] = df_csv[config.ROLL_COL].apply(normalize_roll_no)
                    batch_df = df_csv[df_csv[config.ROLL_COL].str.startswith("24F-AI-", na=False)].drop_duplicates(
                        subset=[config.ROLL_COL]
                    )
                    if not batch_df.empty:
                        existing_users = {
                            r["username"]
                            for r in conn.execute("SELECT username FROM users WHERE role = 'student'").fetchall()
                        }
                        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        to_insert = []
                        for _, srow in batch_df.iterrows():
                            roll = srow[config.ROLL_COL]
                            if roll and roll not in existing_users:
                                fname = str(srow["Student_Name"]) if "Student_Name" in srow and pd.notna(srow["Student_Name"]) else f"Student {roll}"
                                email = str(srow["Email"]) if "Email" in srow and pd.notna(srow["Email"]) else ""
                                to_insert.append(
                                    (
                                        roll,
                                        "student",
                                        roll,
                                        fname,
                                        email,
                                        generate_password_hash(roll, method="pbkdf2:sha256:100000"),
                                        now,
                                    )
                                )
                        if to_insert:
                            conn.executemany(
                                """
                                INSERT INTO users (username, role, student_id, full_name, email, password_hash, created_at)
                                VALUES (?, ?, ?, ?, ?, ?, ?)
                                """,
                                to_insert,
                            )
            conn.commit()
        finally:
            conn.close()


# ── User Account Operations ──────────────────────────────────────────────────

def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    with _DB_LOCK:
        conn = _get_conn()
        try:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


def get_user_by_username(username: str, role: Optional[str] = None) -> Optional[Dict[str, Any]]:
    uname = str(username).strip()
    with _DB_LOCK:
        conn = _get_conn()
        try:
            if role:
                row = conn.execute(
                    "SELECT * FROM users WHERE username = ? AND role = ?", (uname, role)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM users WHERE username = ?", (uname,)
                ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


def create_student_user(roll_no: str, full_name: str, email: str, password: str) -> Dict[str, Any]:
    roll = normalize_roll_no(roll_no)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pw_hash = generate_password_hash(password)
    with _DB_LOCK:
        conn = _get_conn()
        try:
            cur = conn.execute(
                """
                INSERT INTO users (username, role, student_id, full_name, email, password_hash, created_at)
                VALUES (?, 'student', ?, ?, ?, ?, ?)
                """,
                (roll, roll, full_name, email, pw_hash, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)
        finally:
            conn.close()


def verify_user_credentials(username: str, password: str, role: str) -> Optional[Dict[str, Any]]:
    key = normalize_roll_no(username) if role == "student" else str(username).strip()
    user = get_user_by_username(key, role=role)
    if not user:
        return None
    if not check_password_hash(user["password_hash"], password):
        return None
    return user


# ── Thread-Safe CSV Student Dataset Operations ───────────────────────────────

def load_students_df() -> pd.DataFrame:
    """Thread-safe load of student records CSV."""
    with _CSV_LOCK:
        path = RUNTIME_DATASET_PATH if os.path.exists(RUNTIME_DB_PATH) and os.path.exists(RUNTIME_DATASET_PATH) else config.DATASET_PATH
        if not os.path.exists(path):
            return pd.DataFrame(columns=config.ALL_CSV_COLUMNS)
        df = pd.read_csv(path)
        if not df.empty and config.ROLL_COL in df.columns:
            df[config.ROLL_COL] = df[config.ROLL_COL].apply(normalize_roll_no)
        return df


def save_students_df(df: pd.DataFrame) -> None:
    """Thread-safe atomic write of student records CSV."""
    with _CSV_LOCK:
        target = RUNTIME_DATASET_PATH
        os.makedirs(os.path.dirname(target), exist_ok=True)
        out = df.copy()
        if not out.empty and config.ROLL_COL in out.columns:
            out[config.ROLL_COL] = out[config.ROLL_COL].apply(normalize_roll_no)
        fd, tmp_path = tempfile.mkstemp(
            prefix="students_", suffix=".csv", dir=os.path.dirname(target)
        )
        os.close(fd)
        try:
            out.to_csv(tmp_path, index=False)
            os.replace(tmp_path, target)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise


def get_student_rows(sid: Any) -> pd.DataFrame:
    roll = normalize_roll_no(sid)
    df = load_students_df()
    if df.empty or config.ROLL_COL not in df.columns:
        return pd.DataFrame()
    return df[df[config.ROLL_COL] == roll].copy()


def student_exists_in_csv(sid: Any) -> bool:
    return not get_student_rows(sid).empty


def get_student_profile_from_csv(sid: Any) -> Optional[Dict[str, Any]]:
    sdf = get_student_rows(sid)
    if sdf.empty:
        return None

    def _opt(col: str) -> str:
        if col in sdf.columns and pd.notna(sdf[col].iloc[0]):
            return str(sdf[col].iloc[0])
        return ""

    return {
        "student_id": normalize_roll_no(sid),
        "name": _opt("Student_Name"),
        "email": _opt("Email"),
        "phone": _opt("Phone"),
        "department": _opt("Department"),
        "semester": _opt("Semester"),
        "subjects": [row.to_dict() for _, row in sdf.iterrows()],
    }


def next_student_id(df: pd.DataFrame) -> str:
    if df.empty or config.ROLL_COL not in df.columns:
        return "24F-AI-001"
    sids = df[config.ROLL_COL].astype(str).str.strip()
    ai_nums = sids[sids.str.startswith("24F-AI-")].str.replace("24F-AI-", "", regex=False)
    ai_nums = pd.to_numeric(ai_nums, errors="coerce").dropna()
    if not ai_nums.empty:
        return f"24F-AI-{int(ai_nums.max()) + 1:03d}"
    nums = pd.to_numeric(sids, errors="coerce").dropna()
    if nums.empty:
        return str(len(df) + 1)
    return str(int(nums.max()) + 1)


# ── Intervention & Counseling Logs ───────────────────────────────────────────

def add_intervention(
    student_id: Any,
    action_taken: str,
    advisor_note: str,
    follow_up_status: str = "Pending",
    advisor_name: str = "Admin",
    subject: str = "",
    intervention_date: Optional[str] = None,
) -> int:
    roll = normalize_roll_no(student_id)
    idate = (intervention_date or "").strip() or datetime.now().strftime("%Y-%m-%d")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _DB_LOCK:
        conn = _get_conn()
        try:
            cur = conn.execute(
                """
                INSERT INTO interventions
                    (student_id, subject, intervention_date, action_taken, advisor_note, follow_up_status, advisor_name, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    roll,
                    subject.strip(),
                    idate,
                    action_taken.strip(),
                    advisor_note.strip(),
                    follow_up_status.strip() or "Pending",
                    advisor_name.strip() or "Admin",
                    now,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()


def get_interventions(student_id: Optional[Any] = None) -> List[Dict[str, Any]]:
    with _DB_LOCK:
        conn = _get_conn()
        try:
            if student_id is not None:
                roll = normalize_roll_no(student_id)
                rows = conn.execute(
                    """
                    SELECT * FROM interventions
                    WHERE student_id = ?
                    ORDER BY intervention_date DESC, id DESC
                    """,
                    (roll,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM interventions ORDER BY intervention_date DESC, id DESC"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def get_latest_interventions_map() -> Dict[str, Dict[str, Any]]:
    """Map student_id -> latest intervention dict + total count."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM interventions ORDER BY intervention_date DESC, id DESC"
            ).fetchall()
            result: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                d = dict(r)
                sid = d["student_id"]
                if sid not in result:
                    d["count"] = 1
                    result[sid] = d
                else:
                    result[sid]["count"] += 1
            return result
        finally:
            conn.close()


def update_intervention_status(intervention_id: int, status: str) -> bool:
    with _DB_LOCK:
        conn = _get_conn()
        try:
            cur = conn.execute(
                "UPDATE interventions SET follow_up_status = ? WHERE id = ?",
                (status.strip(), int(intervention_id)),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


# ── Persistent System Settings ───────────────────────────────────────────────

def get_runtime_settings() -> Dict[str, Any]:
    """Load persisted settings merged with config.py defaults."""
    defaults = {
        "weights": dict(config.WEIGHT_CONFIG),
        "att_threshold": float(config.ATTENDANCE_LOW_THRESHOLD),
        "risk_high_threshold": float(config.RISK_HIGH_FINAL_THRESHOLD),
        "risk_medium_threshold": float(config.RISK_MEDIUM_FINAL_THRESHOLD),
    }
    with _DB_LOCK:
        conn = _get_conn()
        try:
            rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
            for r in rows:
                k, v = r["key"], r["value"]
                try:
                    if k == "weights":
                        defaults["weights"] = json.loads(v)
                    elif k in ("att_threshold", "risk_high_threshold", "risk_medium_threshold"):
                        defaults[k] = float(v)
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass
        finally:
            conn.close()

    # Keep config module synchronized in memory
    config.WEIGHT_CONFIG.update(defaults["weights"])
    config.ATTENDANCE_LOW_THRESHOLD = defaults["att_threshold"]
    config.RISK_HIGH_FINAL_THRESHOLD = defaults["risk_high_threshold"]
    config.RISK_MEDIUM_FINAL_THRESHOLD = defaults["risk_medium_threshold"]
    return defaults


def save_runtime_settings(
    weights: Dict[str, float],
    att_threshold: float,
    risk_high_threshold: float,
    risk_medium_threshold: float,
) -> Dict[str, Any]:
    with _DB_LOCK:
        conn = _get_conn()
        try:
            pairs = [
                ("weights", json.dumps(weights)),
                ("att_threshold", str(float(att_threshold))),
                ("risk_high_threshold", str(float(risk_high_threshold))),
                ("risk_medium_threshold", str(float(risk_medium_threshold))),
            ]
            for k, v in pairs:
                conn.execute(
                    """
                    INSERT INTO app_settings (key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (k, v),
                )
            conn.commit()
        finally:
            conn.close()

    return get_runtime_settings()
