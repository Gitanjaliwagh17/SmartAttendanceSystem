
from pathlib import Path
import pandas as pd
import re
from difflib import SequenceMatcher

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIRS = [
    PROJECT_DIR / "dataset" / "studentrecord_girls",
    PROJECT_DIR / "dataset" / "studentrecord_boys"
]

STUDENTS_FILE = PROJECT_DIR / "students.csv"
OUTPUT_FILE = PROJECT_DIR / "rename_plan.csv"


def normalize(name):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(name).lower()
    )


def match_score(folder_name, official_name):
    folder = normalize(folder_name)
    official = normalize(official_name)

    if not folder or not official:
        return 0

    return SequenceMatcher(
        None, folder, official
    ).ratio()


# Read your actual CSV
df = pd.read_csv(STUDENTS_FILE, dtype=str).fillna("")

required_columns = [
    "Folder_Name",
    "ROLL NO.",
    "PRN NO.",
    "NAME OF STUDENTS"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing CSV column: {column}")

# Collect dataset folders
folders = []

for dataset_dir in DATASET_DIRS:
    if dataset_dir.exists():
        for folder in dataset_dir.iterdir():
            if folder.is_dir():
                folders.append(folder)

plan = []
used_rolls = set()

for folder in folders:
    old_name = folder.name
    candidates = []

    for _, student in df.iterrows():
        official_name = student["NAME OF STUDENTS"]
        roll = student["ROLL NO."]

        if not official_name.strip() or not roll.strip():
            continue

        score = match_score(old_name, official_name)
        candidates.append((score, student))

    candidates.sort(key=lambda x: x[0], reverse=True)

    if not candidates:
        plan.append({
            "Dataset": folder.parent.name,
            "Old_Folder_Name": old_name,
            "Suggested_Name": "",
            "Roll_Number": "",
            "Official_Name": "",
            "Match_Score": 0,
            "Status": "MANUAL_REVIEW"
        })
        continue

    best_score, best = candidates[0]
    second_score = candidates[1][0] if len(candidates) > 1 else 0

    roll = best["ROLL NO."]
    official_name = best["NAME OF STUDENTS"]

    if (
        best_score >= 0.55
        and best_score - second_score >= 0.10
        and roll not in used_rolls
    ):
        status = "REVIEW"
        used_rolls.add(roll)
        suggested_name = official_name.replace(" ", "_")
    else:
        status = "MANUAL_REVIEW"
        suggested_name = ""
        roll = ""

    plan.append({
        "Dataset": folder.parent.name,
        "Old_Folder_Name": old_name,
        "Suggested_Name": suggested_name,
        "Roll_Number": roll,
        "Official_Name": official_name,
        "Match_Score": round(best_score, 2),
        "Status": status
    })

pd.DataFrame(plan).to_csv(OUTPUT_FILE, index=False)

print("\nFolder matching plan generated!")
print("Folders found:", len(folders))
print("Output:", OUTPUT_FILE)
print("No folders have been renamed.")
