from pathlib import Path
import csv
import pickle
import cv2
import numpy as np
from insightface.app import FaceAnalysis

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIRS = [
    PROJECT_DIR / "dataset" / "studentrecord_girls",
    PROJECT_DIR / "dataset" / "studentrecord_boys",
]
MAPPING_FILE = PROJECT_DIR / "verified_student_mapping.csv"
OUTPUT_DIR = PROJECT_DIR / "models"
OUTPUT_FILE = OUTPUT_DIR / "student_embeddings.pkl"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_mapping():
    if not MAPPING_FILE.exists():
        raise FileNotFoundError(
            f"Mapping CSV not found: {MAPPING_FILE}. "
            "Copy verified_student_mapping.csv into the project root."
        )
    mapping = {}
    with open(MAPPING_FILE, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"Folder_Name", "ROLL NO.", "PRN NO.", "NAME OF STUDENTS"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing columns: {sorted(missing)}")
        for row in reader:
            folder = (row.get("Folder_Name") or "").strip()
            if not folder:
                continue
            if folder in mapping:
                raise ValueError(f"Duplicate folder mapping: {folder}")
            roll = (row.get("ROLL NO.") or "").strip()
            name = (row.get("NAME OF STUDENTS") or "").strip()
            if not roll or not name:
                raise ValueError(f"Incomplete official details for {folder}")
            mapping[folder] = {
                "roll_no": roll,
                "prn_no": (row.get("PRN NO.") or "").strip(),
                "name": name,
            }
    if not mapping:
        raise ValueError("No folder mappings found in CSV.")
    return mapping


def main():
    mapping = load_mapping()
    datasets = [p for p in DATASET_DIRS if p.is_dir()]
    for p in DATASET_DIRS:
        if not p.is_dir():
            print(f"NOTE: Dataset folder not found; skipping: {p}")
    if not datasets:
        raise FileNotFoundError("Neither boys' nor girls' dataset folder exists.")

    print("Loading InsightFace model...")
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    print("Model loaded. Processing both datasets...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    enrolled, image_count, skipped, folders_found = [], 0, 0, 0
    unmapped = []

    for dataset_dir in datasets:
        for folder in sorted(dataset_dir.iterdir()):
            if not folder.is_dir():
                continue
            folders_found += 1
            folder_name = folder.name
            if folder_name not in mapping:
                unmapped.append(f"{dataset_dir.name}/{folder_name}")
                print(f"NOT ENROLLED (no mapping): {folder_name}")
                continue

            photos = []
            for image_path in sorted(folder.iterdir()):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                image = cv2.imread(str(image_path))
                if image is None:
                    print(f"Unreadable: {folder_name}/{image_path.name}")
                    skipped += 1
                    continue
                faces = app.get(image)
                if len(faces) != 1:
                    print(f"Skipped {folder_name}/{image_path.name}: {len(faces)} faces")
                    skipped += 1
                    continue
                embedding = faces[0].normed_embedding
                if embedding is None:
                    skipped += 1
                    continue
                photos.append(np.asarray(embedding, dtype=np.float32))
                image_count += 1

            if not photos:
                print(f"WARNING: No usable photos for {folder_name}")
                continue

            mean_embedding = np.mean(photos, axis=0)
            norm = np.linalg.norm(mean_embedding)
            if norm <= 0:
                print(f"WARNING: Invalid embedding for {folder_name}")
                continue
            mean_embedding = mean_embedding / norm
            details = mapping[folder_name]
            enrolled.append({
                "folder_name": folder_name,
                "roll_no": details["roll_no"],
                "prn_no": details["prn_no"],
                "name": details["name"],
                "embedding": mean_embedding.astype(np.float32),
                "images_used": len(photos),
            })
            print(f"Enrolled: {details['roll_no']} | {details['name']} ({len(photos)} photos)")

    rolls = [s["roll_no"] for s in enrolled]
    if len(rolls) != len(set(rolls)):
        raise ValueError("Duplicate roll numbers among enrolled students. Check CSV.")

    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(enrolled, f)

    print("\n--- Enrollment Summary ---")
    print(f"Dataset folders found: {folders_found}")
    print(f"Students enrolled: {len(enrolled)}")
    print(f"Usable photos: {image_count}")
    print(f"Skipped photos: {skipped}")
    print(f"Unmapped folders: {len(unmapped)}")
    if unmapped:
        print("Unmapped:", ", ".join(unmapped))
    print(f"Saved to: {OUTPUT_FILE}")
    if not enrolled:
        raise RuntimeError("No embeddings generated.")


if __name__ == "__main__":
    main()
