"""
train_model.py
--------------
Trains the ANN (Keras MLP) on the student dataset.

Steps:
  1. Load & preprocess CSV → compute percentage features
  2. Split 80/20 (train/test) with fixed seed
  3. StandardScaler fitted on train only (no data leakage)
  4. Build Keras MLP  →  train with Early Stopping
  5. Baseline: also train a Linear Regression for comparison
  6. Save model, scaler, history, and metrics

Run:  python train_model.py
      or call train_model(config_dict) from app.py
"""

import os, json, joblib, time, math, shutil
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow import keras
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    DATASET_PATH, MODEL_DIR, BACKUP_DIR,
    MODEL_PATH, SCALER_PATH, WEIGHTS_PATH, HISTORY_PATH, METRICS_PATH,
    FEATURE_COLS, TARGET_COL,
    DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_LR,
    DEFAULT_OPTIMIZER, DEFAULT_PATIENCE, RANDOM_SEED,
)

# ── Global training status (polled by Flask) ─────────────────
_status = {
    "running":   False,
    "epoch":     0,
    "total_epochs": 0,
    "loss":      None,
    "val_loss":  None,
    "message":   "Not started",
    "done":      False,
    "error":     None,
}

def get_status():
    return dict(_status)


def _pct(col, max_col, df):
    """Convert raw mark to percentage, clamped 0–100."""
    return (df[col] / df[max_col].replace(0, 1) * 100).clip(0, 100)


def load_and_preprocess(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load CSV, compute the 6 percentage features, return clean frame."""
    try:
        import storage
        df = storage.load_students_df() if path == DATASET_PATH else pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path)

    df["Attendance_Pct"]    = pd.to_numeric(df["Attendance"], errors="coerce").clip(0, 100)
    df["Quiz_Pct"]          = _pct("Quiz_Marks",         "Quiz_Max",          df)
    df["Assignment_Pct"]    = _pct("Assignment_Marks",   "Assignment_Max",    df)
    df["Previous_Exam_Pct"] = _pct("Previous_Exam_Marks","Previous_Exam_Max", df)
    df["Midterm_Pct"]       = _pct("Midterm_Marks",      "Midterm_Max",       df)
    df["Final_Exam_Pct"]    = _pct("Final_Exam_Marks",   "Final_Exam_Max",    df)

    return df.dropna(subset=FEATURE_COLS + [TARGET_COL])


_BACKUP_FILES = [
    ("student_ann.keras", MODEL_PATH),
    ("scaler.pkl",        SCALER_PATH),
    ("ann_weights.json",  WEIGHTS_PATH),
    ("history.json",      HISTORY_PATH),
    ("metrics.json",      METRICS_PATH),
]


def _export_weights_json(model: keras.Model, scaler: StandardScaler, out_path: str = WEIGHTS_PATH) -> None:
    layers_data = []
    for layer in model.layers:
        if isinstance(layer, keras.layers.Dense):
            w, b = layer.get_weights()
            layers_data.append({
                "weights": w.tolist(),
                "bias": b.tolist(),
                "activation": layer.activation.__name__,
            })
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "layers": layers_data,
        }, f)


def backup_current_model() -> dict:
    """Back up active model artifacts into models/backup/ before retraining."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        return {"backed_up": False, "reason": "No existing model to back up."}

    os.makedirs(BACKUP_DIR, exist_ok=True)
    copied = []
    for fname, src in _BACKUP_FILES:
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(BACKUP_DIR, fname))
            copied.append(fname)

    prev_metrics = None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            prev_metrics = json.load(f)

    meta = {
        "backed_up_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "files": copied,
        "ann": prev_metrics.get("ann", {}) if prev_metrics else {},
        "trained_at": prev_metrics.get("trained_at", "Unknown") if prev_metrics else "Unknown",
    }
    with open(os.path.join(BACKUP_DIR, "backup_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return {"backed_up": True, **meta}


def get_backup_info() -> dict | None:
    """Return backup metadata if a valid model + scaler backup exists."""
    b_model = os.path.join(BACKUP_DIR, "student_ann.keras")
    b_scaler = os.path.join(BACKUP_DIR, "scaler.pkl")
    if not (os.path.exists(b_model) and os.path.exists(b_scaler)):
        return None
    meta_path = os.path.join(BACKUP_DIR, "backup_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "backed_up_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(b_model))),
        "ann": {},
        "trained_at": "Unknown",
    }


def rollback_model() -> dict:
    """Restore model, scaler, weights, history, and metrics from models/backup/."""
    info = get_backup_info()
    if not info:
        raise FileNotFoundError("No model backup found to roll back to.")

    os.makedirs(MODEL_DIR, exist_ok=True)
    restored = []
    for fname, dst in _BACKUP_FILES:
        src = os.path.join(BACKUP_DIR, fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            restored.append(fname)

    # Ensure pure-NumPy weights stay synchronized with restored Keras + scaler
    if "ann_weights.json" not in restored and os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = keras.models.load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        _export_weights_json(model, scaler, WEIGHTS_PATH)
        restored.append("ann_weights.json")

    return {"restored": restored, "backup_info": info}


def build_model(
    hidden_layers: list = None,  # list of (units, activation) tuples
    optimizer_name: str = DEFAULT_OPTIMIZER,
    learning_rate: float = DEFAULT_LR,
    dropout: float = 0.0,
) -> keras.Model:
    """Build the Keras MLP. Default: 64 ReLU → 32 ReLU → 1 Linear."""
    if hidden_layers is None:
        hidden_layers = [(64, "relu"), (32, "relu")]

    optimizers = {
        "adam":    keras.optimizers.Adam(learning_rate=learning_rate),
        "sgd":     keras.optimizers.SGD(learning_rate=learning_rate),
        "rmsprop": keras.optimizers.RMSprop(learning_rate=learning_rate),
    }
    opt = optimizers.get(optimizer_name.lower(), keras.optimizers.Adam(learning_rate=learning_rate))

    model = keras.Sequential(name="StudentANN")
    model.add(keras.layers.Input(shape=(len(FEATURE_COLS),), name="input"))

    for i, (units, act) in enumerate(hidden_layers):
        model.add(keras.layers.Dense(units, activation=act, name=f"hidden_{i+1}"))
        if dropout > 0:
            model.add(keras.layers.Dropout(dropout, name=f"dropout_{i+1}"))

    model.add(keras.layers.Dense(1, activation="linear", name="output"))

    model.compile(optimizer=opt, loss="mse", metrics=["mae"])
    return model


class _EpochCallback(keras.callbacks.Callback):
    """Updates _status every epoch so the Flask endpoint can poll it."""
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        _status["epoch"]    = epoch + 1
        _status["loss"]     = round(float(logs.get("loss", 0)), 4)
        _status["val_loss"] = round(float(logs.get("val_loss", 0)), 4)
        _status["message"]  = f"Epoch {epoch+1}/{_status['total_epochs']}"


def train_model(cfg: dict = None) -> dict:
    """
    Main training function.  cfg keys (all optional):
      hidden_layers, optimizer, learning_rate, epochs,
      batch_size, dropout, patience
    Returns metrics dict.
    """
    global _status
    _status.update({"running": True, "done": False, "error": None, "epoch": 0, "message": "Loading data…"})

    try:
        cfg = cfg or {}
        epochs     = int(cfg.get("epochs",     DEFAULT_EPOCHS))
        batch_size = int(cfg.get("batch_size", DEFAULT_BATCH_SIZE))
        lr         = float(cfg.get("learning_rate", DEFAULT_LR))
        opt_name   = str(cfg.get("optimizer",  DEFAULT_OPTIMIZER)).lower()
        patience   = int(cfg.get("patience",   DEFAULT_PATIENCE))
        dropout    = float(cfg.get("dropout",  0.0))

        # Support flexible hidden layer config from the UI
        raw_layers = cfg.get("hidden_layers", [(64, "relu"), (32, "relu")])
        if isinstance(raw_layers, str):
            raw_layers = json.loads(raw_layers)
        hidden_layers = [(int(u), str(a)) for u, a in raw_layers]

        _status["total_epochs"] = epochs

        # ── 1. Backup existing model & load data ────────────
        _status["message"] = "Backing up current model…"
        backup_current_model()

        _status["message"] = "Loading and preprocessing data…"
        df = load_and_preprocess()

        X = df[FEATURE_COLS].values.astype("float32")
        y = df[TARGET_COL].values.astype("float32")

        # ── 2. Split ─────────────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_SEED
        )
        # Validation from training portion (10 % of original)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.125, random_state=RANDOM_SEED
        )

        # ── 3. Scale (fit on train only!) ────────────────────
        _status["message"] = "Fitting scaler…"
        scaler = StandardScaler()
        X_tr_s  = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)
        X_test_s= scaler.transform(X_test)

        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)

        # ── 4. Build & train ANN ─────────────────────────────
        _status["message"] = "Building model…"
        tf.random.set_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

        model = build_model(
            hidden_layers=hidden_layers,
            optimizer_name=opt_name,
            learning_rate=lr,
            dropout=dropout,
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                patience=patience, restore_best_weights=True, monitor="val_loss"
            ),
            _EpochCallback(),
        ]

        _status["message"] = "Training…"
        history = model.fit(
            X_tr_s, y_tr,
            validation_data=(X_val_s, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0,
        )

        # ── 5. Evaluate ANN ─────────────────────────────────
        y_pred_ann = model.predict(X_test_s, verbose=0).flatten()
        ann_mae  = float(mean_absolute_error(y_test, y_pred_ann))
        ann_mse  = float(mean_squared_error(y_test, y_pred_ann))
        ann_r2   = float(r2_score(y_test, y_pred_ann))

        # ── 6. Baseline: Linear Regression ──────────────────
        _status["message"] = "Training baseline (Linear Regression)…"
        lr_model = LinearRegression()
        lr_model.fit(X_tr_s, y_tr)
        y_pred_lr = lr_model.predict(X_test_s)
        lr_mae = float(mean_absolute_error(y_test, y_pred_lr))
        lr_mse = float(mean_squared_error(y_test, y_pred_lr))
        lr_r2  = float(r2_score(y_test, y_pred_lr))

        # ── 7. Save model & artifacts ────────────────────────
        _status["message"] = "Saving model…"
        model.save(MODEL_PATH)

        # Also export lightweight pure-NumPy weights JSON for fast inference
        _export_weights_json(model, scaler, WEIGHTS_PATH)

        # Count parameters
        total_params     = int(model.count_params())
        trainable_params = sum(np.prod(v.shape) for v in model.trainable_weights)

        hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        with open(HISTORY_PATH, "w") as f:
            json.dump(hist_dict, f)

        iterations_per_epoch = math.ceil(len(X_tr) / batch_size)
        final_loss     = float(history.history["loss"][-1])
        final_val_loss = float(history.history["val_loss"][-1])

        # Sample of actual vs predicted on test set for Dashboard chart
        sample_n = min(40, len(y_test))
        actual_vs_pred = [
            {"actual": round(float(y_test[i]), 2), "predicted": round(float(y_pred_ann[i]), 2)}
            for i in range(sample_n)
        ]

        metrics = {
            "ann": {
                "mae": round(ann_mae, 4),
                "mse": round(ann_mse, 4),
                "r2":  round(ann_r2, 4),
                "final_loss":     round(final_loss, 4),
                "final_val_loss": round(final_val_loss, 4),
            },
            "baseline_lr": {
                "mae": round(lr_mae, 4),
                "mse": round(lr_mse, 4),
                "r2":  round(lr_r2, 4),
            },
            "architecture": {
                "hidden_layers":        hidden_layers,
                "dropout":              dropout,
                "optimizer":            opt_name,
                "learning_rate":        lr,
                "epochs_trained":       len(history.history["loss"]),
                "epochs_config":        epochs,
                "batch_size":           batch_size,
                "iterations_per_epoch": iterations_per_epoch,
                "total_params":         total_params,
                "trainable_params":     int(trainable_params),
            },
            "actual_vs_pred": actual_vs_pred,
            "trained_at":     time.strftime("%Y-%m-%d %H:%M:%S"),
            "train_samples":  len(X_tr),
            "test_samples":   len(X_test),
        }
        with open(METRICS_PATH, "w") as f:
            json.dump(metrics, f, indent=2)

        _status.update({
            "running": False,
            "done": True,
            "message": "Training complete!",
            "error": None,
        })
        return metrics

    except Exception as exc:
        _status.update({
            "running": False,
            "done": True,
            "error": str(exc),
            "message": f"Error: {exc}",
        })
        raise


if __name__ == "__main__":
    print("Starting training…")
    m = train_model()
    print("\n=== ANN ===")
    print(f"  MAE : {m['ann']['mae']}")
    print(f"  MSE : {m['ann']['mse']}")
    print(f"  R²  : {m['ann']['r2']}")
    print("\n=== Baseline (Linear Regression) ===")
    print(f"  MAE : {m['baseline_lr']['mae']}")
    print(f"  MSE : {m['baseline_lr']['mse']}")
    print(f"  R²  : {m['baseline_lr']['r2']}")
    print("\n✅  Model saved to models/")
