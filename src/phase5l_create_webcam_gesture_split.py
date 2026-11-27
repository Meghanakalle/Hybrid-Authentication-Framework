from pathlib import Path
import shutil
import csv
import json
from datetime import datetime


# ============================================================
# PHASE 5L — LEAKAGE-SAFE WEBCAM GESTURE SPLIT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "webcam_gestures"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "clean"
    / "webcam_gestures_split"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase5"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "gesture"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


CLASSES = [
    "anticlockwise",
    "backward",
    "clockwise",
    "down",
    "forward",
    "left",
    "right",
    "up",
    "wave",
]

EXPECTED_PER_CLASS = 200

TRAIN_COUNT = 140
VAL_COUNT = 30
TEST_COUNT = 30

EXPECTED_TOTAL = 1800


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 5L — LEAKAGE-SAFE WEBCAM GESTURE SPLIT")
print("=" * 70)

print(f"\nSource dataset:")
print(SOURCE_DIR)

print(f"\nOutput dataset:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print("Original raw dataset will NOT be modified.")
print("Files will only be COPIED into the split dataset.")


# ============================================================
# VERIFY SOURCE
# ============================================================

if not SOURCE_DIR.exists():
    print("\nERROR: Source dataset does not exist.")
    raise SystemExit(1)


# ============================================================
# VERIFY SOURCE CLASS STRUCTURE
# ============================================================

print("\n--- SOURCE DATASET CHECK ---")

source_counts = {}

for class_name in CLASSES:

    class_dir = SOURCE_DIR / class_name

    if not class_dir.exists():
        print(f"ERROR: Missing class: {class_name}")
        raise SystemExit(1)

    files = sorted(
        [
            p for p in class_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg"}
        ]
    )

    source_counts[class_name] = len(files)

    print(
        f"{class_name:<15} : "
        f"{len(files)}"
    )

    if len(files) != EXPECTED_PER_CLASS:
        print(
            f"\nERROR: {class_name} has "
            f"{len(files)} images instead of "
            f"{EXPECTED_PER_CLASS}."
        )

        raise SystemExit(1)


total_source = sum(source_counts.values())

print(f"\nTotal source images: {total_source}")

if total_source != EXPECTED_TOTAL:
    print(
        f"\nERROR: Expected {EXPECTED_TOTAL}, "
        f"found {total_source}."
    )

    raise SystemExit(1)


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

print("\n--- CREATING SPLIT DIRECTORIES ---")

splits = {
    "train": TRAIN_COUNT,
    "validation": VAL_COUNT,
    "test": TEST_COUNT,
}

for split_name in splits:

    for class_name in CLASSES:

        output_class_dir = (
            OUTPUT_DIR
            / split_name
            / class_name
        )

        output_class_dir.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# COPY FILES USING TEMPORAL ORDER
# ============================================================

print("\n--- TEMPORAL SPLIT ---")

manifest_rows = []

summary_counts = {
    "train": {},
    "validation": {},
    "test": {},
}


for class_name in CLASSES:

    source_class_dir = SOURCE_DIR / class_name

    files = sorted(
        [
            p for p in source_class_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg"}
        ]
    )

    # --------------------------------------------------------
    # TEMPORAL BLOCKS
    # --------------------------------------------------------

    train_files = files[:TRAIN_COUNT]

    validation_files = files[
        TRAIN_COUNT:
        TRAIN_COUNT + VAL_COUNT
    ]

    test_files = files[
        TRAIN_COUNT + VAL_COUNT:
    ]

    split_files = {
        "train": train_files,
        "validation": validation_files,
        "test": test_files,
    }

    for split_name, selected_files in split_files.items():

        summary_counts[split_name][class_name] = (
            len(selected_files)
        )

        for source_index, source_file in enumerate(
            selected_files,
            start=1
        ):

            destination = (
                OUTPUT_DIR
                / split_name
                / class_name
                / source_file.name
            )

            shutil.copy2(
                source_file,
                destination
            )

            manifest_rows.append({
                "class": class_name,
                "split": split_name,
                "source_filename": source_file.name,
                "source_path": str(source_file),
                "destination_path": str(destination),
                "temporal_order": (
                    files.index(source_file) + 1
                ),
            })


    print(
        f"{class_name:<15} : "
        f"Train={len(train_files):3d} | "
        f"Val={len(validation_files):2d} | "
        f"Test={len(test_files):2d}"
    )


# ============================================================
# VERIFY SPLIT COUNTS
# ============================================================

print("\n--- SPLIT VERIFICATION ---")

split_totals = {}

for split_name in splits:

    total = 0

    for class_name in CLASSES:

        count = summary_counts[
            split_name
        ][class_name]

        total += count

        expected = splits[split_name]

        if count != expected:

            print(
                f"ERROR: {split_name}/"
                f"{class_name}: "
                f"{count} != {expected}"
            )

            raise SystemExit(1)

    split_totals[split_name] = total

    print(
        f"{split_name:<12} : "
        f"{total}"
    )


expected_split_totals = {
    "train": 9 * TRAIN_COUNT,
    "validation": 9 * VAL_COUNT,
    "test": 9 * TEST_COUNT,
}

for split_name in splits:

    if (
        split_totals[split_name]
        != expected_split_totals[split_name]
    ):

        print(
            f"\nERROR: Incorrect total for "
            f"{split_name}."
        )

        raise SystemExit(1)


total_split_images = sum(
    split_totals.values()
)

print(
    f"\nTotal split images: "
    f"{total_split_images}"
)

if total_split_images != EXPECTED_TOTAL:

    print(
        "\nERROR: Split total does not match "
        "source total."
    )

    raise SystemExit(1)


# ============================================================
# VERIFY NO OVERLAP
# ============================================================

print("\n--- SPLIT OVERLAP CHECK ---")

split_filenames = {
    "train": set(),
    "validation": set(),
    "test": set(),
}

for row in manifest_rows:

    split_filenames[
        row["split"]
    ].add(
        (
            row["class"],
            row["source_filename"]
        )
    )


train_val_overlap = (
    split_filenames["train"]
    & split_filenames["validation"]
)

train_test_overlap = (
    split_filenames["train"]
    & split_filenames["test"]
)

val_test_overlap = (
    split_filenames["validation"]
    & split_filenames["test"]
)

print(
    "Train / Validation overlap:",
    len(train_val_overlap)
)

print(
    "Train / Test overlap:",
    len(train_test_overlap)
)

print(
    "Validation / Test overlap:",
    len(val_test_overlap)
)

if (
    train_val_overlap
    or train_test_overlap
    or val_test_overlap
):

    print(
        "\nERROR: Split overlap detected."
    )

    raise SystemExit(1)


# ============================================================
# TEMPORAL BOUNDARY CHECK
# ============================================================

print("\n--- TEMPORAL BOUNDARY CHECK ---")

boundary_results = {}

for class_name in CLASSES:

    train_end = TRAIN_COUNT
    val_start = TRAIN_COUNT + 1
    val_end = TRAIN_COUNT + VAL_COUNT
    test_start = TRAIN_COUNT + VAL_COUNT + 1

    boundary_results[class_name] = {
        "train_images": f"1-{train_end}",
        "validation_images":
            f"{val_start}-{val_end}",
        "test_images":
            f"{test_start}-{EXPECTED_PER_CLASS}",
    }

    print(
        f"{class_name:<15} : "
        f"Train 1-{train_end}, "
        f"Val {val_start}-{val_end}, "
        f"Test {test_start}-{EXPECTED_PER_CLASS}"
    )


# ============================================================
# SAVE MANIFEST
# ============================================================

manifest_path = (
    REPORT_DIR
    / "phase5l_webcam_gesture_split_manifest.csv"
)

with open(
    manifest_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "class",
            "split",
            "source_filename",
            "source_path",
            "destination_path",
            "temporal_order",
        ],
    )

    writer.writeheader()
    writer.writerows(manifest_rows)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {

    "phase": "5L",

    "timestamp":
        datetime.now().isoformat(),

    "source_dataset":
        str(SOURCE_DIR),

    "output_dataset":
        str(OUTPUT_DIR),

    "split_strategy":
        "Contiguous temporal block split",

    "split_definition": {
        "train": "images 1-140",
        "validation": "images 141-170",
        "test": "images 171-200",
    },

    "classes": CLASSES,

    "images_per_class": {
        "source": EXPECTED_PER_CLASS,
        "train": TRAIN_COUNT,
        "validation": VAL_COUNT,
        "test": TEST_COUNT,
    },

    "totals": {
        "source": total_source,
        "train": split_totals["train"],
        "validation":
            split_totals["validation"],
        "test": split_totals["test"],
        "combined":
            total_split_images,
    },

    "class_counts": summary_counts,

    "overlap_check": {
        "train_validation":
            len(train_val_overlap),
        "train_test":
            len(train_test_overlap),
        "validation_test":
            len(val_test_overlap),
    },

    "temporal_boundaries":
        boundary_results,

    "raw_dataset_modified": False,

    "result": "PASS",
}


summary_path = (
    RESULT_DIR
    / "phase5l_webcam_gesture_split_summary.json"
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

print("\n" + "=" * 70)
print("PHASE 5L FINAL RESULT")
print("=" * 70)

print("\nSource:")
print(f"  {total_source} images")

print("\nSplit:")
print(
    f"  Train      : "
    f"{split_totals['train']}"
)

print(
    f"  Validation : "
    f"{split_totals['validation']}"
)

print(
    f"  Test       : "
    f"{split_totals['test']}"
)

print(
    f"\nTotal       : "
    f"{total_split_images}"
)

print("\nOverlap:")
print(
    f"  Train-Val  : "
    f"{len(train_val_overlap)}"
)

print(
    f"  Train-Test : "
    f"{len(train_test_overlap)}"
)

print(
    f"  Val-Test   : "
    f"{len(val_test_overlap)}"
)

print("\nRaw dataset modified: NO")

print("\nRESULT: PASS")

print("\nReports:")
print(
    f"1. {manifest_path}"
)

print(
    f"2. {summary_path}"
)

print("=" * 70)