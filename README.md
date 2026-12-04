# StuAi – Student Performance Prediction System

An AI-powered academic analytics and student performance prediction web application built with **Flask**, **TensorFlow/Keras (MLP)**, **scikit-learn**, **Bootstrap 5**, and **Chart.js**.

### Group Members
- **Noman Ali** (`24F-AI-202`)(Team Leader)
- **Muhammad Ibrahim** (`24F-AI-201`)
- **Ali Muhammad** (`24F-AI-203`)
- **Muhammad Gulab** (`24-AI-204`)

---

## 1. Quick Start

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain the model from the command line
python train_model.py

# 4. Run the web application
python app.py
# Open http://127.0.0.1:5000 in your browser
```

---

## 2. Requirements

| Package | Version | Purpose |
|---|---|---|
| `flask` | >= 3.0.0 | Web framework & REST API |
| `tensorflow` | >= 2.17.0 | Keras MLP neural network |
| `scikit-learn` | >= 1.5.0 | `StandardScaler`, train/test split, metrics, Linear Regression baseline |
| `pandas` | >= 2.1.0 | CSV dataset management |
| `numpy` | >= 1.24.0 | Numerical computation |
| `fpdf2` | >= 2.7.0 | PDF report generation |
| `joblib` | >= 1.3.0 | Scaler serialization |

Supports **Python 3.10–3.13** (TensorFlow 2.21.0+ supports Python 3.13 on Windows).

---

## 3. Project Structure

```
student_performance_system/
├── app.py                    ← Flask web server & API routes
├── config.py                 ← File paths, feature columns, thresholds, weights, seed
├── train_model.py            ← ANN + Linear Regression baseline training pipeline
├── predict.py                ← Input validation, inference, grade/category/risk logic
├── requirements.txt          ← Python dependencies
├── README.md                 ← Project documentation
├── dataset/
│   └── students.csv          ← Student performance dataset (1,044 records)
├── models/
│   ├── student_ann.keras     ← Trained Keras MLP model
│   ├── scaler.pkl            ← Fitted StandardScaler (fit on training split only)
│   ├── history.json          ← Training & validation loss curves
│   └── metrics.json          ← ANN vs Linear Regression evaluation metrics
├── templates/                ← Jinja2 HTML templates
│   ├── base.html             ← Sidebar layout & navigation
│   ├── dashboard.html        ← Overview stats, charts, latest predictions
│   ├── students.html         ← Student directory, search, CSV upload, remove dataset
│   ├── add_student.html      ← Add student profile & dynamic subject marks
│   ├── edit_student.html     ← Edit student profile & subjects
│   ├── view_student.html     ← Individual student subject breakdown
│   ├── prediction.html       ← AI final exam prediction & improvement areas
│   ├── analytics.html        ← Subject-wise charts, risk breakdown, attendance scatter
│   ├── reports.html          ← Model evaluation summary & CSV/PDF export
│   ├── about.html            ← Platform overview, grading scale & FAQ
│   └── settings.html         ← Weightings, attendance threshold & model refresh
├── static/
│   ├── css/style.css         ← Custom Bootstrap 5 theme
│   └── js/main.js            ← Sidebar toggle & alert auto-dismiss
└── reports/                  ← Exported CSV and PDF reports
```

---

## 4. Website Pages & Features

1. **Dashboard (`/`)**
   - Total students, average midterm score, at-risk count, good performers, model status, top student scores chart, performance distribution doughnut chart, actual vs predicted scatter chart, and latest predictions table.
2. **Students (`/students`)**
   - Add, edit, view, delete, and search students (including **Email**, **Phone**, **Department**, **Semester**, and dynamic subject records with per-component obtained/max marks).
   - **CSV Upload** with column validation and a **Remove Dataset** button.
3. **Prediction (`/prediction`)**
   - Select any student and subject (or enter marks manually) to predict **Final Exam Marks**, **Expected Total %**, **Grade** (`A`–`F`), **Category**, **Risk Level** (`Low`/`Medium`/`High`, flagging attendance < 75%), feature contributions chart, and improvement areas.
4. **Analytics (`/analytics`)**
   - Subject-wise average performance comparison, overall risk breakdown, Attendance vs Final Exam scatter plot, and subject summary table.
5. **Reports (`/reports`)**
   - Displays ANN vs Linear Regression evaluation metrics and exports full reports to **CSV** and **PDF** (saved in `reports/`).
6. **About (`/about`)**
   - Platform overview, grading scale, expected total formula, and FAQ.
7. **Settings (`/settings`)**
   - Configure expected total weights (default: Midterm `25%`, Quiz `10%`, Assignment `10%`, Final Exam `55%`), low-attendance threshold (`75%`), view model metrics, and retrain/refresh the model in the background.

---

## 5. Dataset & Using Your Own Data

The included `dataset/students.csv` contains **1,044 records** from the **UCI / Kaggle Student Performance Dataset** (`dskagglemt/student-performance-data-set`, covering `Mathematics` and `Portuguese`).

To use your own CSV via **Students → CSV Upload** (or by replacing `dataset/students.csv`), include these required columns:

| Column | Description |
|---|---|
| `Student_ID` | Integer student ID |
| `Student_Name` | Full name |
| `Subject` | Subject label (string; not used as a model input) |
| `Attendance` | Attendance percentage (`0–100`) |
| `Quiz_Marks` / `Quiz_Max` | Obtained & maximum quiz marks |
| `Assignment_Marks` / `Assignment_Max` | Obtained & maximum assignment marks |
| `Previous_Exam_Marks` / `Previous_Exam_Max` | Obtained & maximum previous exam marks |
| `Midterm_Marks` / `Midterm_Max` | Obtained & maximum midterm marks |
| `Assignments_Completed` | Integer (`0–10`) |
| `Final_Exam_Marks` / `Final_Exam_Max` | Obtained & maximum final exam marks |

Optional profile columns: `Email`, `Phone`, `Department`, `Semester`, `Data_Source`.

After uploading or replacing the dataset, go to **Settings → Retrain / Refresh Prediction Model** (or run `python train_model.py`).

---

## 6. Model Architecture & Evaluation

| Setting | Value |
|---|---|
| Input Features (6) | `Attendance_Pct`, `Quiz_Pct`, `Assignment_Pct`, `Previous_Exam_Pct`, `Midterm_Pct`, `Assignments_Completed` |
| Architecture | `Input(6) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Linear)` |
| Loss / Optimizer | MSE / Adam (`lr = 0.001`) |
| Regularization | Early Stopping (`patience = 10`, `restore_best_weights = True`) |
| Split & Scaling | 80% Train / 20% Test (`seed = 42`), `StandardScaler` fit on training data only |
| ANN Test Metrics | MAE: `5.8847` · MSE: `104.7368` · R²: `0.6545` |
| Baseline (Linear Regression) | MAE: `6.4286` · MSE: `121.1229` · R²: `0.6005` |

---

## 7. Windows Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'tensorflow'` | Run `pip install -r requirements.txt` |
| `DLL load failed` on Windows | Install [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| `fpdf2` import error | Run `pip install fpdf2` |
| Port `5000` already in use | Change `port=5000` in `app.py` to `port=5001` |

---

## 8. Limitations

- **Feature scope:** Predictions rely on 6 academic/attendance indicators and do not capture external personal or socio-economic factors.
- **Probabilistic estimate:** Output is a statistical prediction based on past academic data, not a guaranteed final grade.
- **Local storage:** Uses local CSV and JSON files rather than a multi-user database.
