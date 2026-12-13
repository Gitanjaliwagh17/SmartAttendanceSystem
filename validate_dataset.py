
from pathlib import Path

import cv2
import pandas as pd

dataset_path = Path("dataset/studentrecord_girls")
reports_path = Path("reports")
reports_path.mkdir(parents=True, exist_ok=True)

if not dataset_path.exists():
    print("ERROR: Dataset folder not found:")
    print(dataset_path.resolve())
    raise SystemExit

student_folders = sorted(
    folder for folder in dataset_path.iterdir()
    if folder.is_dir()
)

print("Dataset validation started")
print("Student folders found:", len(student_folders))

records = []
extensions = {".jpg", ".jpeg", ".png", ".bmp"}

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

for folder in student_folders:
    images = [
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    ]

    print(f"\n{folder.name}: {len(images)} images")

    for image_path in images:
        image = cv2.imread(str(image_path))

        if image is None:
            status = "Unreadable"
            face_count = 0
            width = height = 0
        else:
            height, width = image.shape[:2]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            faces = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60)
            )

            face_count = len(faces)

            if face_count == 1:
                status = "One face detected"
            elif face_count == 0:
                status = "No face detected"
            else:
                status = "Multiple faces detected"

        records.append({
            "student": folder.name,
            "image": image_path.name,
            "width": width,
            "height": height,
            "face_count": face_count,
            "status": status
        })

df = pd.DataFrame(records)
output_path = reports_path / "dataset_validation.csv"
df.to_csv(output_path, index=False)

print("\n========== SUMMARY ==========")
print("Student folders:", len(student_folders))
print("Total images:", len(df))
print("\nImage counts by student:")
if not df.empty:
    print(df.groupby("student").size().to_string())
    print("\nFace detection results:")
    print(df["status"].value_counts().to_string())

print("\nCSV report saved to:", output_path.resolve())
