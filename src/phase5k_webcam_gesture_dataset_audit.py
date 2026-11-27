from pathlib import Path
from PIL import Image
import hashlib
import csv
import json
from collections import defaultdict, Counter
from datetime import datetime


# ============================================================
# PHASE 5K — WEBCAM GESTURE DATASET AUDIT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "datasets" / "raw" / "webcam_gestures"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase5"
RESULT_DIR = PROJECT_ROOT / "results" / "gesture"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CLASSES = [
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

EXPECTED_IMAGES_PER_CLASS = 200
EXPECTED_TOTAL = 1800

EXPECTED_WIDTH = 448
EXPECTED_HEIGHT = 384

VALID_EXTENSIONS = {".jpg", ".jpeg"}


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def inspect_image(path):
    try:
        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode
            fmt = img.format

            # Force decoding to detect truncated/corrupt files
            img.load()

            return {
                "valid": True,
                "width": width,
                "height": height,
                "mode": mode,
                "format": fmt,
                "error": "",
            }

    except Exception as e:
        return {
            "valid": False,
            "width": None,
            "height": None,
            "mode": None,
            "format": None,
            "error": str(e),
        }


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 5K — WEBCAM GESTURE DATASET AUDIT")
print("=" * 70)

print(f"\nProject root : {PROJECT_ROOT}")
print(f"Dataset      : {DATASET_DIR}")

if not DATASET_DIR.exists():
    print("\nERROR: Dataset directory does not exist.")
    raise SystemExit(1)


# ============================================================
# INVENTORY
# ============================================================

class_dirs = [
    d for d in DATASET_DIR.iterdir()
    if d.is_dir()
]

unexpected_classes = sorted(
    d.name for d in class_dirs
    if d.name not in EXPECTED_CLASSES
)

missing_classes = sorted(
    c for c in EXPECTED_CLASSES
    if not (DATASET_DIR / c).exists()
)


all_files = []

for class_name in EXPECTED_CLASSES:

    class_dir = DATASET_DIR / class_name

    if not class_dir.exists():
        continue

    for path in sorted(class_dir.iterdir()):

        if path.is_file():
            all_files.append((class_name, path))


# ============================================================
# BASIC COUNTS
# ============================================================

class_counts = Counter()

for class_name, path in all_files:
    class_counts[class_name] += 1


print("\n--- CLASS COUNTS ---")

for class_name in EXPECTED_CLASSES:
    print(
        f"{class_name:<15} : "
        f"{class_counts[class_name]}"
    )

print(f"\nTotal files: {len(all_files)}")


# ============================================================
# IMAGE VALIDATION
# ============================================================

print("\n--- IMAGE VALIDATION ---")

records = []

valid_count = 0
invalid_count = 0

extension_counts = Counter()
format_counts = Counter()
mode_counts = Counter()
dimension_counts = Counter()

invalid_files = []
unexpected_extension_files = []

hash_to_files = defaultdict(list)

for index, (class_name, path) in enumerate(all_files, start=1):

    extension = path.suffix.lower()

    extension_counts[extension] += 1

    if extension not in VALID_EXTENSIONS:
        unexpected_extension_files.append(str(path))

    info = inspect_image(path)

    record = {
        "class": class_name,
        "filename": path.name,
        "path": str(path),
        "extension": extension,
        "valid": info["valid"],
        "width": info["width"],
        "height": info["height"],
        "mode": info["mode"],
        "format": info["format"],
        "sha256": "",
        "error": info["error"],
    }

    if info["valid"]:

        valid_count += 1

        format_counts[str(info["format"])] += 1
        mode_counts[str(info["mode"])] += 1
        dimension_counts[
            f"{info['width']}x{info['height']}"
        ] += 1

        file_hash = sha256_file(path)

        record["sha256"] = file_hash

        hash_to_files[file_hash].append(
            {
                "class": class_name,
                "filename": path.name,
                "path": str(path),
            }
        )

    else:

        invalid_count += 1
        invalid_files.append(
            {
                "class": class_name,
                "filename": path.name,
                "path": str(path),
                "error": info["error"],
            }
        )

    records.append(record)

    if index % 200 == 0 or index == len(all_files):
        print(
            f"Processed {index}/{len(all_files)}"
        )


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

print("\n--- EXACT DUPLICATE ANALYSIS ---")

duplicate_groups = []

for file_hash, files in hash_to_files.items():

    if len(files) > 1:

        classes = sorted(
            set(item["class"] for item in files)
        )

        duplicate_groups.append(
            {
                "sha256": file_hash,
                "count": len(files),
                "classes": classes,
                "files": files,
            }
        )


duplicate_groups.sort(
    key=lambda x: x["count"],
    reverse=True
)

duplicate_images = sum(
    group["count"]
    for group in duplicate_groups
)

cross_class_duplicate_groups = [
    group
    for group in duplicate_groups
    if len(group["classes"]) > 1
]

within_class_duplicate_groups = [
    group
    for group in duplicate_groups
    if len(group["classes"]) == 1
]

print(
    f"Duplicate groups              : "
    f"{len(duplicate_groups)}"
)

print(
    f"Images in duplicate groups    : "
    f"{duplicate_images}"
)

print(
    f"Within-class duplicate groups : "
    f"{len(within_class_duplicate_groups)}"
)

print(
    f"Cross-class duplicate groups  : "
    f"{len(cross_class_duplicate_groups)}"
)


# ============================================================
# FILENAME / SEQUENCE CHECK
# ============================================================

print("\n--- FILENAME SEQUENCE CHECK ---")

sequence_results = {}

for class_name in EXPECTED_CLASSES:

    class_dir = DATASET_DIR / class_name

    files = sorted(
        p for p in class_dir.iterdir()
        if p.is_file()
    ) if class_dir.exists() else []

    numbers = []

    for path in files:

        stem = path.stem

        try:
            number = int(stem.rsplit("_", 1)[1])
            numbers.append(number)

        except Exception:
            pass

    numbers.sort()

    expected = list(
        range(1, EXPECTED_IMAGES_PER_CLASS + 1)
    )

    sequence_ok = numbers == expected

    sequence_results[class_name] = {
        "file_count": len(files),
        "numeric_filenames": len(numbers),
        "sequence_ok": sequence_ok,
        "min_number": min(numbers) if numbers else None,
        "max_number": max(numbers) if numbers else None,
        "missing_numbers": sorted(
            set(expected) - set(numbers)
        ),
        "extra_numbers": sorted(
            set(numbers) - set(expected)
        ),
    }

    print(
        f"{class_name:<15} : "
        f"{'PASS' if sequence_ok else 'REVIEW'}"
    )


# ============================================================
# DIMENSION / FORMAT CHECKS
# ============================================================

print("\n--- FORMAT / DIMENSION CHECK ---")

dimension_ok = (
    len(dimension_counts) == 1
    and f"{EXPECTED_WIDTH}x{EXPECTED_HEIGHT}"
    in dimension_counts
)

format_ok = (
    set(format_counts.keys()) <= {"JPEG"}
)

mode_ok = (
    set(mode_counts.keys()) <= {"RGB"}
)

print("Expected dimensions:", f"{EXPECTED_WIDTH}x{EXPECTED_HEIGHT}")
print("Observed dimensions :", dict(dimension_counts))

print("\nFormats:", dict(format_counts))
print("Modes  :", dict(mode_counts))

print(
    "\nDimension check:",
    "PASS" if dimension_ok else "REVIEW"
)

print(
    "Format check:",
    "PASS" if format_ok else "REVIEW"
)

print(
    "RGB check:",
    "PASS" if mode_ok else "REVIEW"
)


# ============================================================
# CLASS BALANCE CHECK
# ============================================================

class_balance_ok = all(
    class_counts[class_name] == EXPECTED_IMAGES_PER_CLASS
    for class_name in EXPECTED_CLASSES
)

print("\n--- CLASS BALANCE ---")

print(
    "Class balance:",
    "PASS" if class_balance_ok else "REVIEW"
)


# ============================================================
# TOTAL CHECK
# ============================================================

total_ok = len(all_files) == EXPECTED_TOTAL

print(
    "Total image count:",
    "PASS" if total_ok else "REVIEW"
)


# ============================================================
# EXPECTED CLASS CHECK
# ============================================================

classes_ok = (
    not missing_classes
    and not unexpected_classes
    and len(class_dirs) == len(EXPECTED_CLASSES)
)

print(
    "Class structure:",
    "PASS" if classes_ok else "REVIEW"
)

if missing_classes:
    print("Missing classes:", missing_classes)

if unexpected_classes:
    print("Unexpected classes:", unexpected_classes)


# ============================================================
# RAW DATASET INTEGRITY
# ============================================================

# We only read files in this script.
# No deletion, movement, renaming, or modification occurs.

raw_modified = False


# ============================================================
# OVERALL RESULT
# ============================================================

basic_checks_pass = all([
    total_ok,
    classes_ok,
    class_balance_ok,
    valid_count == EXPECTED_TOTAL,
    len(unexpected_extension_files) == 0,
    dimension_ok,
    format_ok,
    mode_ok,
    not invalid_files,
    all(
        result["sequence_ok"]
        for result in sequence_results.values()
    ),
])


# Duplicate groups are reported separately.
# They do NOT automatically fail the raw audit because
# consecutive webcam frames can naturally be identical.

overall_result = (
    "PASS_WITH_DUPLICATES_REVIEW"
    if basic_checks_pass and duplicate_groups
    else "PASS"
    if basic_checks_pass
    else "REVIEW_REQUIRED"
)


print("\n" + "=" * 70)
print("PHASE 5K FINAL RESULT")
print("=" * 70)

print(f"\nTotal images       : {len(all_files)}")
print(f"Valid images       : {valid_count}")
print(f"Invalid images     : {invalid_count}")
print(f"Duplicate groups   : {len(duplicate_groups)}")
print(f"Cross-class groups : {len(cross_class_duplicate_groups)}")
print(f"Overall result     : {overall_result}")


# ============================================================
# SAVE MANIFEST
# ============================================================

manifest_path = (
    REPORT_DIR /
    "phase5k_webcam_gesture_audit_manifest.csv"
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
            "filename",
            "path",
            "extension",
            "valid",
            "width",
            "height",
            "mode",
            "format",
            "sha256",
            "error",
        ],
    )

    writer.writeheader()
    writer.writerows(records)


# ============================================================
# SAVE DUPLICATE REPORT
# ============================================================

duplicate_path = (
    REPORT_DIR /
    "phase5k_webcam_duplicate_report.csv"
)

with open(
    duplicate_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "sha256",
        "duplicate_count",
        "classes",
        "filename",
        "path",
    ])

    for group in duplicate_groups:

        for item in group["files"]:

            writer.writerow([
                group["sha256"],
                group["count"],
                ";".join(group["classes"]),
                item["filename"],
                item["path"],
            ])


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "phase": "5K",
    "timestamp": datetime.now().isoformat(),

    "dataset_directory": str(DATASET_DIR),

    "expected": {
        "total_images": EXPECTED_TOTAL,
        "images_per_class": EXPECTED_IMAGES_PER_CLASS,
        "classes": EXPECTED_CLASSES,
        "width": EXPECTED_WIDTH,
        "height": EXPECTED_HEIGHT,
    },

    "observed": {
        "total_files": len(all_files),
        "valid_images": valid_count,
        "invalid_images": invalid_count,
        "class_counts": dict(class_counts),
        "dimensions": dict(dimension_counts),
        "formats": dict(format_counts),
        "modes": dict(mode_counts),
        "extensions": dict(extension_counts),
    },

    "duplicates": {
        "duplicate_groups": len(duplicate_groups),
        "duplicate_images": duplicate_images,
        "within_class_duplicate_groups":
            len(within_class_duplicate_groups),
        "cross_class_duplicate_groups":
            len(cross_class_duplicate_groups),
    },

    "sequence_check": sequence_results,

    "missing_classes": missing_classes,
    "unexpected_classes": unexpected_classes,
    "unexpected_extension_files":
        unexpected_extension_files,
    "invalid_files": invalid_files,

    "raw_dataset_modified": raw_modified,

    "result": overall_result,

    "basic_checks": {
        "total_count": total_ok,
        "classes": classes_ok,
        "class_balance": class_balance_ok,
        "valid_images": valid_count == EXPECTED_TOTAL,
        "extensions":
            len(unexpected_extension_files) == 0,
        "dimensions": dimension_ok,
        "format": format_ok,
        "rgb": mode_ok,
        "sequence":
            all(
                result["sequence_ok"]
                for result in sequence_results.values()
            ),
    },
}

summary_path = (
    RESULT_DIR /
    "phase5k_webcam_gesture_audit_summary.json"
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
# COMPLETE
# ============================================================

print("\nReports created:")

print(
    f"1. {manifest_path}"
)

print(
    f"2. {duplicate_path}"
)

print(
    f"3. {summary_path}"
)

print("\nRaw dataset was NOT modified.")
print("=" * 70)