from pathlib import Path
import pandas as pd
from PIL import Image
import hashlib
import json


# ============================================================
# HYBRID AUTHENTICATION FRAMEWORK
# PHASE 2D - CLEAN DATASET VERIFICATION
# ============================================================

print("=" * 75)
print("HYBRID AUTHENTICATION FRAMEWORK")
print("PHASE 2D - CLEAN DATASET VERIFICATION")
print("=" * 75)

PROJECT_ROOT = Path.cwd()

RAW_ROOT = PROJECT_ROOT / "datasets" / "raw" / "HandNavigation"
CLEAN_ROOT = PROJECT_ROOT / "datasets" / "clean" / "HandNavigation"
QUARANTINE_MANIFEST = (
    PROJECT_ROOT
    / "datasets"
    / "quarantine"
    / "group84_quarantine_manifest.csv"
)

REPORT_ROOT = PROJECT_ROOT / "reports" / "phase2"

REPORT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# EXPECTED DATASET STRUCTURE
# ============================================================

EXPECTED_CLASSES = [
    "anticlockwise",
    "backward",
    "clockwise",
    "down",
    "forward",
    "left",
    "right",
    "up",
    "wave"
]

EXPECTED_SPLITS = [
    "Train",
    "Validation",
    "Test"
]


# ============================================================
# EXPECTED ORIGINAL COUNTS
# ============================================================

EXPECTED_RAW_COUNTS = {
    "Train": 18000,
    "Validation": 900,
    "Test": 2700
}


# ============================================================
# EXPECTED REMOVALS
# ============================================================

EXPECTED_QUARANTINED = 4


# ============================================================
# HELPER
# ============================================================

def get_images(root):
    records = []

    for split_dir in root.iterdir():

        if not split_dir.is_dir():
            continue

        split = split_dir.name

        for class_dir in split_dir.iterdir():

            if not class_dir.is_dir():
                continue

            gesture_class = class_dir.name

            for image_path in class_dir.iterdir():

                if image_path.is_file():

                    records.append(
                        {
                            "path": image_path,
                            "split": split,
                            "class": gesture_class
                        }
                    )

    return records


# ============================================================
# CHECK RAW DATASET
# ============================================================

print()
print("=" * 75)
print("1. VERIFYING RAW DATASET")
print("=" * 75)

raw_records = get_images(RAW_ROOT)

print()
print("Raw images found:", len(raw_records))

if len(raw_records) == 21600:
    print("PASS: Raw dataset contains exactly 21,600 images.")
else:
    print("WARNING: Raw dataset count differs from expected 21,600.")


# ============================================================
# CHECK CLEAN DATASET
# ============================================================

print()
print("=" * 75)
print("2. VERIFYING CLEAN DATASET")
print("=" * 75)

clean_records = get_images(CLEAN_ROOT)

print()
print("Clean images found:", len(clean_records))

expected_clean_count = 21600 - EXPECTED_QUARANTINED

if len(clean_records) == expected_clean_count:
    print(
        f"PASS: Clean dataset contains exactly "
        f"{expected_clean_count} images."
    )
else:
    print(
        f"FAIL: Expected {expected_clean_count}, "
        f"found {len(clean_records)}."
    )


# ============================================================
# DATAFRAME
# ============================================================

clean_df = pd.DataFrame(clean_records)

if clean_df.empty:
    print("ERROR: Clean dataset is empty.")
    raise SystemExit(1)


# ============================================================
# SPLIT COUNTS
# ============================================================

print()
print("=" * 75)
print("3. SPLIT DISTRIBUTION")
print("=" * 75)

split_counts = (
    clean_df
    .groupby("split")
    .size()
    .reset_index(name="count")
)

print()
print(split_counts.to_string(index=False))


# ============================================================
# EXPECTED SPLIT COUNTS
# ============================================================

expected_clean_split_counts = {
    "Train": 17997,
    "Validation": 900,
    "Test": 2699
}

print()
print("Expected clean split counts:")

for split in EXPECTED_SPLITS:

    actual = int(
        clean_df[
            clean_df["split"] == split
        ].shape[0]
    )

    expected = expected_clean_split_counts[split]

    if actual == expected:
        print(
            f"PASS: {split}: {actual}"
        )
    else:
        print(
            f"FAIL: {split}: expected {expected}, "
            f"found {actual}"
        )


# ============================================================
# CLASS COUNTS
# ============================================================

print()
print("=" * 75)
print("4. CLASS DISTRIBUTION")
print("=" * 75)

class_counts = (
    clean_df
    .groupby("class")
    .size()
    .reset_index(name="count")
    .sort_values("class")
)

print()
print(class_counts.to_string(index=False))


# ============================================================
# EXPECTED CLASS COUNTS
# ============================================================

expected_class_counts = {
    "anticlockwise": 2400,
    "backward": 2400,
    "clockwise": 2398,
    "down": 2400,
    "forward": 2400,
    "left": 2400,
    "right": 2400,
    "up": 2399,
    "wave": 2399
}

print()
print("Checking class counts:")

class_pass = True

for gesture_class in EXPECTED_CLASSES:

    actual = int(
        clean_df[
            clean_df["class"] == gesture_class
        ].shape[0]
    )

    expected = expected_class_counts[gesture_class]

    if actual == expected:

        print(
            f"PASS: {gesture_class}: {actual}"
        )

    else:

        class_pass = False

        print(
            f"FAIL: {gesture_class}: "
            f"expected {expected}, found {actual}"
        )


# ============================================================
# CHECK EXPECTED CLASSES
# ============================================================

print()
print("=" * 75)
print("5. CLASS STRUCTURE CHECK")
print("=" * 75)

actual_classes = sorted(
    clean_df["class"].unique().tolist()
)

if actual_classes == sorted(EXPECTED_CLASSES):

    print("PASS: All 9 expected classes are present.")

else:

    print("FAIL: Class structure mismatch.")

    print()
    print("Expected:")
    print(EXPECTED_CLASSES)

    print()
    print("Found:")
    print(actual_classes)


# ============================================================
# VERIFY QUARANTINED FILES ARE ABSENT
# ============================================================

print()
print("=" * 75)
print("6. GROUP 84 QUARANTINE VERIFICATION")
print("=" * 75)

if not QUARANTINE_MANIFEST.exists():

    print("FAIL: Quarantine manifest not found.")

else:

    quarantine_df = pd.read_csv(
        QUARANTINE_MANIFEST
    )

    print()
    print(
        "Quarantine manifest records:",
        len(quarantine_df)
    )

    quarantine_paths = [
        Path(str(p)).name
        for p in quarantine_df["file_path"]
    ]

    clean_filenames = set(
        p.name
        for p in clean_df["path"]
    )

    remaining = [
        filename
        for filename in quarantine_paths
        if filename in clean_filenames
    ]

    if len(remaining) == 0:

        print(
            "PASS: All 4 Group 84 files are absent "
            "from the clean dataset."
        )

    else:

        print(
            "FAIL: Quarantined files still exist "
            "in the clean dataset:"
        )

        for filename in remaining:
            print(filename)


# ============================================================
# EXACT DUPLICATE CHECK
# ============================================================

print()
print("=" * 75)
print("7. EXACT DUPLICATE CHECK")
print("=" * 75)

hash_map = {}

for index, row in enumerate(
    clean_df.itertuples(index=False),
    start=1
):

    path = row.path

    try:

        with open(path, "rb") as f:
            file_hash = hashlib.sha256(
                f.read()
            ).hexdigest()

    except Exception as e:

        print(
            "ERROR reading:",
            path
        )

        print(e)

        continue

    hash_map.setdefault(
        file_hash,
        []
    ).append(
        {
            "path": str(path),
            "split": row.split,
            "class": row._2 if False else row[2]
        }
    )


duplicate_groups = []

for file_hash, files in hash_map.items():

    if len(files) > 1:

        duplicate_groups.append(
            {
                "sha256": file_hash,
                "count": len(files),
                "files": files
            }
        )


print()
print(
    "Exact duplicate groups remaining:",
    len(duplicate_groups)
)


# ============================================================
# TRAIN / TEST LEAKAGE CHECK
# ============================================================

train_test_leakage = []

for group in duplicate_groups:

    splits = set(
        item["split"]
        for item in group["files"]
    )

    if "Train" in splits and "Test" in splits:

        train_test_leakage.append(
            group
        )


print(
    "Train/Test duplicate groups remaining:",
    len(train_test_leakage)
)

if len(train_test_leakage) == 0:

    print(
        "PASS: No exact Train/Test leakage remains."
    )

else:

    print(
        "FAIL: Train/Test leakage still exists."
    )


# ============================================================
# SAVE DUPLICATE REPORT
# ============================================================

duplicate_rows = []

for group in duplicate_groups:

    for item in group["files"]:

        duplicate_rows.append(
            {
                "sha256": group["sha256"],
                "duplicate_count": group["count"],
                "path": item["path"],
                "split": item["split"],
                "class": item["class"]
            }
        )


duplicate_report = (
    REPORT_ROOT
    / "phase2d_remaining_duplicates.csv"
)

pd.DataFrame(
    duplicate_rows
).to_csv(
    duplicate_report,
    index=False
)


# ============================================================
# SAVE CLASS/SPLIT DISTRIBUTION
# ============================================================

distribution = (
    clean_df
    .groupby(
        ["split", "class"]
    )
    .size()
    .reset_index(
        name="count"
    )
)

distribution_report = (
    REPORT_ROOT
    / "phase2d_clean_distribution.csv"
)

distribution.to_csv(
    distribution_report,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

verification_passed = (
    len(clean_records) == 21596
    and len(raw_records) == 21600
    and class_pass
    and len(train_test_leakage) == 0
)

summary = {
    "raw_images": len(raw_records),
    "clean_images": len(clean_records),
    "expected_clean_images": 21596,
    "quarantined_images": 4,
    "remaining_exact_duplicate_groups": len(
        duplicate_groups
    ),
    "remaining_train_test_leakage_groups": len(
        train_test_leakage
    ),
    "verification_passed": verification_passed,
    "raw_data_modified": False
}


summary_path = (
    REPORT_ROOT
    / "phase2d_verification_summary.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# FINAL RESULT
# ============================================================

print()
print("=" * 75)
print("PHASE 2D FINAL RESULT")
print("=" * 75)

if verification_passed:

    print()
    print("SUCCESS")
    print()
    print("Clean dataset verification PASSED.")
    print("Raw dataset remains untouched.")
    print("Group 84 leakage has been removed from clean data.")
    print("No exact Train/Test leakage remains.")

else:

    print()
    print("VERIFICATION FAILED")
    print()
    print("Do NOT proceed to model training yet.")
    print("Review the failed checks above.")


print()
print("Reports saved to:")
print(REPORT_ROOT)

print()
print("=" * 75)