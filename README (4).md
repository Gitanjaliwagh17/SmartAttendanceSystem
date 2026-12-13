# Smart Attendance System (Face Recognition + Web Dashboard)

A webcam-based attendance system. It recognises students' faces with
[InsightFace](https://github.com/deepinsight/insightface) (`buffalo_l` model, CPU),
marks them **Present** in a daily CSV file, and shows the results in a Flask web dashboard.

> **Status:** local prototype. It has **no login/authentication**, and the similarity
> threshold (`0.45`) is provisional. Do not expose it to the public internet or use it
> for official biometric decisions.

---

## Features

- Face enrolment from photo folders (one folder per student) into a single embeddings file
- Real-time recognition from the webcam, one "Present" entry per student per day
- Flask dashboard: summary cards, live camera feed, searchable attendance records by date, 7-day chart
- Two ways to take attendance: a desktop OpenCV window **or** the web dashboard
- Helper scripts to validate the dataset and match folder names to the official student list

## Project structure

```
SmartAttendanceSystem/
├── dashboard_app.py              # Flask dashboard + live camera attendance
├── smart_attendance.py           # Standalone attendance (OpenCV window)
├── generate_embeddings.py        # Builds models/student_embeddings.pkl from the dataset
├── validate_dataset.py           # Checks photos (face count, size) -> reports/
├── rename_folders.py             # Suggests folder names -> rename_plan.csv (renames nothing)
├── test_camera.py                # Webcam sanity check
├── test_face_model.py            # InsightFace model sanity check
├── verified_student_mapping.csv  # Folder_Name <-> Roll No. / PRN / Name (used for enrolment)
├── students.csv                  # Official student list
├── requirements-dashboard.txt    # Flask only (see Installation for the rest)
├── run_project.bat               # Windows: run standalone attendance
├── run_dashboard.bat             # Windows: run dashboard
├── dataset/
│   ├── studentrecord_boys/<Folder_Name>/*.jpg
│   └── studentrecord_girls/<Folder_Name>/*.jpg
├── models/student_embeddings.pkl # Generated face embeddings
├── attendance/attendance_YYYY-MM-DD.csv
├── reports/dataset_validation.csv
├── templates/                    # dashboard.html, live.html, records.html, base.html
└── static/css/style.css
```

## Requirements

- Python 3.10+ (the project was last run with Python 3.13)
- A working webcam
- Windows, macOS or Linux (the `.bat` helpers are Windows-only)
- Packages: `flask`, `opencv-python`, `numpy`, `pandas`, `insightface`, `onnxruntime`

> If `insightface` fails to install on Windows, install the
> [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
> and retry, or try Python 3.10–3.12, which have the widest prebuilt-wheel support.
> The model files (~300 MB) are downloaded automatically on first run, so the first start needs internet.

## Installation

Open a terminal **inside the `SmartAttendanceSystem` folder**.

**Windows (Command Prompt)**

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dashboard.txt
python -m pip install opencv-python numpy pandas onnxruntime insightface
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dashboard.txt
python -m pip install opencv-python numpy pandas onnxruntime insightface
```

## How to run

### Step 1 – (Optional) sanity checks

```bash
python test_camera.py        # webcam window opens; press Q to quit
python test_face_model.py    # downloads/loads InsightFace, prints "Model loaded successfully!"
```

### Step 2 – Generate face embeddings

Required the first time, and again whenever you add/change student photos or edit
`verified_student_mapping.csv`.

```bash
python generate_embeddings.py
```

This reads `dataset/studentrecord_girls` and `dataset/studentrecord_boys`, matches each
folder name against `verified_student_mapping.csv`, and writes `models/student_embeddings.pkl`.

### Step 3 – Take attendance (pick ONE option)

**Option A: Web dashboard (recommended)**

```bash
python dashboard_app.py
```

Open **http://127.0.0.1:5000** in Chrome, then go to **Live Attendance → Start attendance**
and allow camera access. The first start can take a while because InsightFace loads in the background.
Click **Stop** before closing the terminal.

Windows shortcut: double-click `run_dashboard.bat`.

**Option B: Standalone OpenCV window**

```bash
python smart_attendance.py
```

Press **Q** in the video window to quit.

Windows shortcut: double-click `run_project.bat`.

> ⚠️ **Do not run Option A and Option B at the same time.** Both need exclusive access to webcam 0.

### Dashboard pages

| URL        | Description                                             |
| ---------- | ------------------------------------------------------- |
| `/`        | Summary: register size, enrolled, present, not yet marked, rate, 7-day chart |
| `/live`    | Live camera feed with Start / Stop controls             |
| `/records` | Attendance records, filter by date and search by name / roll no. |

## Dataset preparation

1. Create one folder per student under `dataset/studentrecord_boys/` or `dataset/studentrecord_girls/`,
   containing several clear, front-facing photos with **exactly one face** per image.
2. Add a row for each folder in `verified_student_mapping.csv`:

   ```csv
   Folder_Name,ROLL NO.,PRN NO.,NAME OF STUDENTS
   Aditi_Hade,AI2303,2502533111995172,HADE ADITI RAMESHWAR
   ```

   `Folder_Name` must match the folder name exactly.
3. Re-run `python generate_embeddings.py`.

Optional helpers:

```bash
python validate_dataset.py   # face-count report -> reports/dataset_validation.csv (girls' dataset)
python rename_folders.py     # suggests folder-to-student matches -> rename_plan.csv (does not rename anything)
```

## Attendance output

Each day gets a file `attendance/attendance_YYYY-MM-DD.csv`:

```csv
Roll No.,PRN No.,Name,Date,Time,Status,Similarity
AI2301,2502533111995169,KOLTE ABHISHEK GANESH,2026-11-14,15:49:04,Present,0.671
```

A student is recorded once per day. **"Not yet marked"** on the dashboard means
*face-enrolled students not yet recorded today*. It is **not** an official absent count.

## Configuration

| Setting                | Where                                              | Default |
| ---------------------- | -------------------------------------------------- | ------- |
| Similarity threshold   | `SIMILARITY_THRESHOLD` in `smart_attendance.py`, `THRESHOLD` in `dashboard_app.py` | `0.45` |
| Camera index           | `cv2.VideoCapture(0)` in both scripts              | `0`     |
| Dashboard host / port  | last line of `dashboard_app.py`                    | `127.0.0.1:5000` |
| Detection size         | `det_size=(640, 640)`                              | CPU mode |

Keep the two threshold values in sync if you change one.

## Troubleshooting

| Problem | Fix |
| ------- | --- |
| `Could not open webcam` | Close Zoom/Teams/other camera apps; stop the other attendance mode; try camera index `1`. |
| `Run generate_embeddings.py first` / `student_embeddings.pkl not found` | Run `python generate_embeddings.py`. |
| `NOT ENROLLED (no mapping)` | The folder name is missing/misspelled in `verified_student_mapping.csv`. |
| `Skipped ...: N faces` | Replace that photo with one containing exactly one face. |
| Dashboard won't start with `No module named flask` | Activate the venv, then `python -m pip install -r requirements-dashboard.txt`. |
| Port 5000 already in use | Change `port=5000` at the bottom of `dashboard_app.py`. |
| Very slow first start | InsightFace is downloading/loading the model; wait for it to finish. |

## Privacy and security notes

- The `dataset/` folder contains personal photos and `students.csv` / `attendance/` contain personal data.
  Do not publish them in a public repository; add them to `.gitignore`.
- The dashboard has no authentication and binds to `127.0.0.1` only. Keep it that way.
- Validate the threshold with genuine and impostor tests before relying on the results.

## Tech stack

Python · Flask · OpenCV · InsightFace (ONNX Runtime) · NumPy · pandas · HTML/CSS (Jinja templates)
