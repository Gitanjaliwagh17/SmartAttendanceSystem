from pathlib import Path
from datetime import datetime
import csv, pickle, threading, time
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent
ATTENDANCE = ROOT / "attendance"
EMBEDDINGS = ROOT / "models" / "student_embeddings.pkl"
MAPPING = ROOT / "verified_student_mapping.csv"
THRESHOLD = 0.45  # provisional; validate with genuine/impostor tests
COLUMNS = ["Roll No.", "PRN No.", "Name", "Date", "Time", "Status", "Similarity"]

app = Flask(__name__)
camera_lock = threading.Lock()
camera_state = {"running": False, "thread": None, "camera": None, "frame": None,
                "message": "Camera is stopped", "stop": False, "marked": set()}

def read_students():
    rows = []
    if MAPPING.exists():
        with open(MAPPING, newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("ROLL NO.") or "").strip()]
    return rows

def today_path():
    ATTENDANCE.mkdir(exist_ok=True)
    return ATTENDANCE / f"attendance_{datetime.now():%Y-%m-%d}.csv"

def read_attendance(path=None):
    path = path or today_path()
    if not path.exists(): return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def available_dates():
    return sorted([p.stem.replace("attendance_", "") for p in ATTENDANCE.glob("attendance_*.csv")], reverse=True)

def load_embeddings():
    if not EMBEDDINGS.exists():
        raise FileNotFoundError("models/student_embeddings.pkl not found. Run generate_embeddings.py.")
    with open(EMBEDDINGS, "rb") as f: return pickle.load(f)

def camera_worker():
    from insightface.app import FaceAnalysis
    try:
        students = load_embeddings()
        known = np.asarray([s["embedding"] for s in students], dtype=np.float32)
        app_model = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app_model.prepare(ctx_id=-1, det_size=(640, 640))
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            camera_state["message"] = "Could not open webcam. Close other camera apps."
            return
        camera_state["camera"] = cap
        camera_state["message"] = "Camera running"
        path = today_path()
        for row in read_attendance(path):
            if row.get("Status") == "Present": camera_state["marked"].add(row.get("Roll No.", ""))
        while not camera_state["stop"]:
            ok, frame = cap.read()
            if not ok: time.sleep(.05); continue
            frame = cv2.flip(frame, 1)
            faces = app_model.get(frame)
            for face in faces:
                x1,y1,x2,y2 = map(int, face.bbox)
                label, color = "Unknown", (0,0,255)
                emb = face.normed_embedding
                if emb is not None:
                    scores = known @ np.asarray(emb, dtype=np.float32)
                    idx = int(np.argmax(scores)); score = float(scores[idx]); student = students[idx]
                    if score >= THRESHOLD:
                        label = f'{student["roll_no"]} | {student["name"]} ({score:.2f})'
                        color = (0,170,70)
                        roll = student["roll_no"]
                        if roll not in camera_state["marked"]:
                            now = datetime.now()
                            exists = path.exists() and path.stat().st_size > 0
                            with open(path, "a", newline="", encoding="utf-8") as f:
                                w = csv.DictWriter(f, fieldnames=COLUMNS)
                                if not exists: w.writeheader()
                                w.writerow({"Roll No.": roll, "PRN No.": student.get("prn_no",""),
                                    "Name": student["name"], "Date": now.strftime("%Y-%m-%d"),
                                    "Time": now.strftime("%H:%M:%S"), "Status": "Present",
                                    "Similarity": f"{score:.3f}"})
                            camera_state["marked"].add(roll)
                    else: label = f"Unknown ({score:.2f})"
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                cv2.putText(frame,label[:60],(x1,max(24,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.48,color,2)
            with camera_lock:
                camera_state["frame"] = cv2.imencode(".jpg", frame)[1].tobytes()
        cap.release()
    except Exception as e:
        camera_state["message"] = f"Camera error: {e}"
    finally:
        cap = camera_state.get("camera")
        if cap is not None: cap.release()
        camera_state["camera"] = None
        camera_state["running"] = False
        camera_state["stop"] = False
        if camera_state["message"] == "Camera running": camera_state["message"] = "Camera stopped"

def start_camera():
    if camera_state["running"]: return
    camera_state.update(running=True, stop=False, marked=set(), message="Starting camera...")
    t = threading.Thread(target=camera_worker, daemon=True)
    camera_state["thread"] = t
    t.start()

def stop_camera():
    camera_state["stop"] = True
    camera_state["message"] = "Stopping camera..."

def mjpeg():
    while True:
        with camera_lock: frame = camera_state["frame"]
        if frame:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        else: time.sleep(.1)

@app.route("/")
def dashboard():
    students = read_students()
    enrolled = load_embeddings()
    records = read_attendance()
    present = {r.get("Roll No.") for r in records if r.get("Status") == "Present"}
    enrolled_rolls = {s["roll_no"] for s in enrolled}
    recent = sorted(records, key=lambda r: r.get("Time",""), reverse=True)[:8]
    return render_template("dashboard.html", total=len(students), enrolled=len(enrolled),
        present=len(present), pending=max(len(enrolled_rolls-present),0),
        rate=round(len(present)/len(enrolled_rolls)*100) if enrolled_rolls else 0,
        recent=recent, dates=available_dates(), today=datetime.now().strftime("%d %b %Y"))

@app.route("/live")
def live(): return render_template("live.html", running=camera_state["running"], message=camera_state["message"])

@app.post("/camera/start")
def camera_start():
    start_camera()
    return jsonify(ok=True, message="Camera starting")

@app.post("/camera/stop")
def camera_stop():
    stop_camera()
    return jsonify(ok=True, message="Camera stopping")

@app.get("/camera/status")
def camera_status():
    return jsonify(running=camera_state["running"], message=camera_state["message"])

@app.get("/video")
def video(): return Response(mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/records")
def records():
    date = request.args.get("date", datetime.now().strftime("%Y-%m-%d"))
    path = ATTENDANCE / f"attendance_{date}.csv"
    rows = read_attendance(path)
    q = request.args.get("q","").strip().lower()
    if q: rows = [r for r in rows if q in (r.get("Name","")+" "+r.get("Roll No.","")).lower()]
    return render_template("records.html", rows=sorted(rows,key=lambda r:r.get("Time",""),reverse=True),
                           dates=available_dates(), selected=date, query=request.args.get("q",""))

@app.get("/api/chart")
def chart():
    labels=[]; values=[]
    for date in list(reversed(available_dates()))[-7:]:
        labels.append(date[5:])
        rows=read_attendance(ATTENDANCE/f"attendance_{date}.csv")
        values.append(len({r.get("Roll No.") for r in rows if r.get("Status")=="Present"}))
    return jsonify(labels=labels, values=values)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
