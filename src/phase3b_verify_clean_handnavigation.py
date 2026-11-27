from pathlib import Path
from PIL import Image
import pandas as pd
import hashlib
import json


# ============================================================
# HYBRID AUTHENTICATION FRAMEWORK
# PHASE 3B
# VERIFIED CLEAN HANDNAVIGATION AUDIT
# ============================================================

print("=" * 75)
print("HYBRID AUTHENTICATION FRAMEWORK")
print("PHASE 3B - VERIFIED CLEAN HANDNAVIGATION AUDIT")
print("=" * 75)

PROJECT_ROOT = Path.cwd()

RAW_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "HandNavigation"
)

CLEAN_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "clean"
    / "HandNavigation"
)

REPORT_ROOT = (
    PROJECT_ROOT
    / "reports"
    / "phase3"
)

REPORT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# EXPECTED VALUES
# ============================================================

EXPECTED_RAW = 21600
EXPECTED_CLEAN = 21596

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
# IMAGE EXTENSIONS
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# SCAN FUNCTION
# ============================================================

def scan_dataset(root):

    records = []

    for path in root.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        ):

            parts = path.parts

            try:

                hn_index = parts.index(
                    "HandNavigation"
                )

                split = parts[
                    hn_index + 1
                ]

                gesture_class = parts[
                    hn_index + 2
                ]

            except (
                ValueError,
                IndexError
            ):

                split = "Unknown"
                gesture_class = "Unknown"


            try:

                with Image.open(path) as img:

                    img.load()

                    valid = True
                    width, height = img.size
                    mode = img.mode
                    fmt = img.format

            except Exception as e:

                valid = False
                width = None
                height = None
                mode = None
                fmt = None


            records.append(
                {
                    "path": str(path),
                    "split": split,
                    "class": gesture_class,
                    "valid": valid,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": fmt
                }
            )

    return pd.DataFrame(records)


# ============================================================
# RAW DATASET CHECK
# ============================================================

print()
print("=" * 75)
print("1. RAW DATASET CHECK")
print("=" * 75)

raw_df = scan_dataset(
    RAW_ROOT
)

print(
    "Raw images:",
    len(raw_df)
)

if len(raw_df) == EXPECTED_RAW:

    print(
        "PASS: Raw dataset = 21,600"
    )

else:

    print(
        "FAIL: Raw dataset count mismatch"
    )


# ============================================================
# CLEAN DATASET CHECK
# ============================================================

print()
print("=" * 75)
print("2. CLEAN DATASET CHECK")
print("=" * 75)

clean_df = scan_dataset(
    CLEAN_ROOT
)

print(
    "Clean images:",
    len(clean_df)
)

if len(clean_df) == EXPECTED_CLEAN:

    print(
        "PASS: Clean dataset = 21,596"
    )

else:

    print(
        "FAIL: Clean dataset count mismatch"
    )


# ============================================================
# VALIDITY
# ============================================================

print()
print("=" * 75)
print("3. IMAGE VALIDITY")
print("=" * 75)

invalid = clean_df[
    clean_df["valid"] == False
]

print(
    "Invalid clean images:",
    len(invalid)
)

if len(invalid) == 0:

    print(
        "PASS: All clean images are valid."
    )

else:

    print(
        "FAIL: Invalid images detected."
    )


# ============================================================
# IMAGE FORMAT
# ============================================================

print()
print("=" * 75)
print("4. IMAGE FORMAT")
print("=" * 75)

print(
    clean_df[
        "format"
    ].value_counts()
)


print()
print("Image modes:")

print(
    clean_df[
        "mode"
    ].value_counts()
)


# ============================================================
# DIMENSIONS
# ============================================================

print()
print("=" * 75)
print("5. IMAGE DIMENSIONS")
print("=" * 75)

dimensions = (
    clean_df
    .groupby(
        [
            "width",
            "height"
        ]
    )
    .size()
    .reset_index(
        name="count"
    )
    .sort_values(
        "count",
        ascending=False
    )
)

print(
    dimensions.to_string(
        index=False
    )
)


# ============================================================
# SPLIT DISTRIBUTION
# ============================================================

print()
print("=" * 75)
print("6. CLEAN SPLIT DISTRIBUTION")
print("=" * 75)

split_counts = (
    clean_df
    .groupby("split")
    .size()
)

print(
    split_counts
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("=" * 75)
print("7. CLEAN CLASS DISTRIBUTION")
print("=" * 75)

class_counts = (
    clean_df
    .groupby("class")
    .size()
    .sort_index()
)

print(
    class_counts
)


# ============================================================
# CHECK ALL CLASSES
# ============================================================

actual_classes = sorted(
    clean_df[
        "class"
    ].unique()
)

if actual_classes == sorted(
    EXPECTED_CLASSES
):

    print()
    print(
        "PASS: All 9 gesture classes present."
    )

else:

    print()
    print(
        "FAIL: Gesture class mismatch."
    )

    print(
        "Expected:",
        EXPECTED_CLASSES
    )

    print(
        "Found:",
        actual_classes
    )


# ============================================================
# CHECK SPLITS
# ============================================================

actual_splits = sorted(
    clean_df[
        "split"
    ].unique()
)

if actual_splits == sorted(
    EXPECTED_SPLITS
):

    print(
        "PASS: Train/Validation/Test "
        "splits present."
    )

else:

    print(
        "FAIL: Split structure mismatch."
    )


# ============================================================
# CROSS-SPLIT EXACT DUPLICATE CHECK
# ============================================================

print()
print("=" * 75)
print("8. FINAL EXACT DUPLICATE CHECK")
print("=" * 75)

hashes = {}

for row in clean_df.itertuples(
    index=False
):

    path = Path(
        row.path
    )

    try:

        with open(
            path,
            "rb"
        ) as f:

            digest = hashlib.sha256(
                f.read()
            ).hexdigest()

    except Exception:

        continue


    hashes.setdefault(
        digest,
        []
    ).append(
        {
            "path": str(path),
            "split": row.split,
            "class": row[2]
        }
    )


duplicate_groups = []

train_test_groups = []

for digest, files in hashes.items():

    if len(files) <= 1:
        continue

    duplicate_groups.append(
        {
            "sha256": digest,
            "files": files
        }
    )

    splits = {
        x["split"]
        for x in files
    }

    if (
        "Train" in splits
        and "Test" in splits
    ):

        train_test_groups.append(
            {
                "sha256": digest,
                "files": files
            }
        )


print(
    "Exact duplicate groups:",
    len(duplicate_groups)
)

print(
    "Train/Test leakage groups:",
    len(train_test_groups)
)

if len(train_test_groups) == 0:

    print(
        "PASS: No Train/Test leakage."
    )

else:

    print(
        "FAIL: Train/Test leakage remains."
    )


# ============================================================
# SAVE REPORT
# ============================================================

report_path = (
    REPORT_ROOT
    / "phase3b_clean_handnavigation_audit.csv"
)

clean_df.to_csv(
    report_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = {

    "raw_images": int(
        len(raw_df)
    ),

    "clean_images": int(
        len(clean_df)
    ),

    "expected_clean_images": EXPECTED_CLEAN,

    "invalid_clean_images": int(
        len(invalid)
    ),

    "classes": int(
        clean_df["class"].nunique()
    ),

    "splits": int(
        clean_df["split"].nunique()
    ),

    "exact_duplicate_groups": int(
        len(duplicate_groups)
    ),

    "train_test_leakage_groups": int(
        len(train_test_groups)
    ),

    "raw_data_modified": False,

    "status": (
        "PASS"
        if (
            len(clean_df) == EXPECTED_CLEAN
            and len(invalid) == 0
            and len(train_test_groups) == 0
        )
        else "FAIL"
    )
}


summary_path = (
    REPORT_ROOT
    / "phase3b_summary.json"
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
# FINAL
# ============================================================

print()
print("=" * 75)
print("PHASE 3B FINAL RESULT")
print("=" * 75)

if summary["status"] == "PASS":

    print()
    print("SUCCESS")
    print()
    print(
        "The verified 21,596-image "
        "HandNavigation clean dataset "
        "is ready for preprocessing."
    )

else:

    print()
    print("VERIFICATION FAILED.")
    print(
        "Do not begin gesture model training."
    )


print()
print("Report:")
print(report_path)

print()
print("Summary:")
print(summary_path)

print()
print("RAW DATA WAS NOT MODIFIED.")

print("=" * 75)