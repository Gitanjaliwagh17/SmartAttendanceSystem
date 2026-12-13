from pathlib import Path
from datetime import datetime
import csv
import pickle
import cv2
import numpy as np
from insightface.app import FaceAnalysis

PROJECT_DIR = Path(__file__).resolve().parent
EMBEDDINGS_FILE = PROJECT_DIR / "models" / "student_embeddings.pkl"
ATTENDANCE_DIR = PROJECT_DIR / "attendance"

# Provisional only. Calibrate with known students and unknown faces.
SIMILARITY_THRESHOLD = 0.45

COLUMNS = ["Roll No.", "PRN No.", "Name", "Date", "Time", "Status", "Similarity"]


def prepare_csv(path):
    if not path.exists():
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=COLUMNS).writeheader()
        return

    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        old_rows = list(reader)
        old_columns = reader.fieldnames or []

    if old_columns == COLUMNS:
        return

    # Preserve any records from the older Name/Date/Time/Status format.
    migrated = [{
        "Roll No.": row.get("Roll No.", ""),
        "PRN No.": row.get("PRN No.", ""),
        "Name": row.get("Name", ""),
        "Date": row.get("Date", ""),
        "Time": row.get("Time", ""),
        "Status": row.get("Status", ""),
        "Similarity": row.get("Similarity", ""),
    } for row in old_rows]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(migrated)
    print("Migrated existing attendance CSV and preserved old records.")


def main():
    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError("Run generate_embeddings.py first.")
    with open(EMBEDDINGS_FILE, "rb") as f:
        students = pickle.load(f)
    if not students:
        raise ValueError("No enrolled student embeddings found.")

    required = {"roll_no", "name", "embedding"}
    for i, student in enumerate(students):
        missing = required - set(student)
        if missing:
            raise ValueError(
                f"Embedding record {i} missing {sorted(missing)}. "
                "Regenerate embeddings with the updated script."
            )

    known_embeddings = np.asarray([s["embedding"] for s in students], dtype=np.float32)
    ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    csv_path = ATTENDANCE_DIR / f"attendance_{today}.csv"
    prepare_csv(csv_path)

    marked = set()
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("Status") == "Present":
                roll = (row.get("Roll No.") or "").strip()
                if roll:
                    marked.add(roll)
                else:
                    # Recover old records that stored only the folder/student name.
                    old_name = (row.get("Name") or "").strip()
                    for student in students:
                        if student["name"] == old_name:
                            marked.add(student["roll_no"])

    print("Loading InsightFace...")
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    print(f"Enrolled students: {len(students)}")
    print(f"Attendance file: {csv_path}")
    print(f"Threshold: {SIMILARITY_THRESHOLD:.2f} (provisional)")
    print("Press Q to quit.")

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam. Close other camera apps.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read frame from webcam.")
                break
            frame = cv2.flip(frame, 1)
            faces = app.get(frame)

            for face in faces:
                x1, y1, x2, y2 = map(int, face.bbox)
                label, color = "Unknown", (0, 0, 255)
                current = face.normed_embedding

                if current is not None:
                    current = np.asarray(current, dtype=np.float32)
                    scores = known_embeddings @ current
                    best_index = int(np.argmax(scores))
                    score = float(scores[best_index])
                    student = students[best_index]

                    if score >= SIMILARITY_THRESHOLD:
                        roll = student["roll_no"]
                        label = f"{roll} {student['name']} ({score:.2f})"
                        color = (0, 180, 0)

                        if roll not in marked:
                            now = datetime.now()
                            record = {
                                "Roll No.": roll,
                                "PRN No.": student.get("prn_no", ""),
                                "Name": student["name"],
                                "Date": now.strftime("%Y-%m-%d"),
                                "Time": now.strftime("%H:%M:%S"),
                                "Status": "Present",
                                "Similarity": f"{score:.3f}",
                            }
                            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                                csv.DictWriter(f, fieldnames=COLUMNS).writerow(record)
                            marked.add(roll)
                            print(f"Attendance marked: {roll} | {student['name']} | {score:.3f}")
                    else:
                        label = f"Unknown ({score:.2f})"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, label[:65], (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )

            cv2.imshow("Smart Attendance System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Session ended. Attendance saved to: {csv_path}")


if __name__ == "__main__":
    main()
