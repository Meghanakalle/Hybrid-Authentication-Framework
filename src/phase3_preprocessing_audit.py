from pathlib import Path
from PIL import Image
import csv
import json
from collections import Counter


# ============================================================
# HYBRID AUTHENTICATION FRAMEWORK
# PHASE 3A - DATASET PREPROCESSING AUDIT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_ROOT = PROJECT_ROOT / "datasets" / "raw"
REPORT_ROOT = PROJECT_ROOT / "reports" / "phase3"

REPORT_ROOT.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff"
}


# ------------------------------------------------------------
# Dataset locations
# ------------------------------------------------------------

DATASETS = {
    "VGGFace2": RAW_ROOT / "VGGFace2",
    "LFW": RAW_ROOT / "LFW",
    "HandNavigation": RAW_ROOT / "HandNavigation",
    "custom_faces": RAW_ROOT / "custom" / "faces",
    "custom_gestures": RAW_ROOT / "custom" / "gestures",
}


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def find_images(folder):
    """Recursively find all supported image files."""
    if not folder.exists():
        return []

    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def audit_image(image_path):
    """Check image validity, mode and dimensions."""

    try:
        with Image.open(image_path) as img:

            # Force PIL to verify image integrity
            img.verify()

        # Re-open after verify()
        with Image.open(image_path) as img:

            return {
                "valid": True,
                "mode": img.mode,
                "width": img.width,
                "height": img.height,
                "format": img.format,
            }

    except Exception as e:

        return {
            "valid": False,
            "mode": "INVALID",
            "width": None,
            "height": None,
            "format": None,
            "error": str(e),
        }


def detect_label(dataset_name, image_path, dataset_root):

    try:
        relative = image_path.relative_to(dataset_root)
        parts = relative.parts
    except ValueError:
        parts = image_path.parts

    # --------------------------------------------------------
    # Custom datasets
    # custom/faces/Dakshu/image.jpg
    # custom/gestures/Dakshu/image.jpg
    # --------------------------------------------------------

    if dataset_name in {"custom_faces", "custom_gestures"}:

        if len(parts) >= 2:
            return parts[0]

        return "UNKNOWN"

    # --------------------------------------------------------
    # HandNavigation
    # HandNavigation/Train/clockwise/image.jpg
    # --------------------------------------------------------

    if dataset_name == "HandNavigation":

        if len(parts) >= 3:
            return parts[-2]

        return "UNKNOWN"

    # --------------------------------------------------------
    # VGGFace2
    # VGGFace2/train/n000002/image.jpg
    # VGGFace2/val/n000001/image.jpg
    # --------------------------------------------------------

    if dataset_name == "VGGFace2":

        if len(parts) >= 3:
            return parts[-2]

        return "UNKNOWN"

    # --------------------------------------------------------
    # LFW
    # LFW/.../person/image.jpg
    # --------------------------------------------------------

    if dataset_name == "LFW":

        if len(parts) >= 2:
            return parts[-2]

        return "UNKNOWN"

    return "UNKNOWN"


def detect_split(dataset_name, image_path, dataset_root):

    try:
        relative = image_path.relative_to(dataset_root)
        parts_lower = [p.lower() for p in relative.parts]
    except ValueError:
        parts_lower = [p.lower() for p in image_path.parts]

    if dataset_name == "VGGFace2":

        if "train" in parts_lower:
            return "Train"

        if "val" in parts_lower:
            return "Validation"

        return "Unknown"

    if dataset_name == "HandNavigation":

        if "train" in parts_lower:
            return "Train"

        if "validation" in parts_lower:
            return "Validation"

        if "test" in parts_lower:
            return "Test"

        return "Unknown"

    if dataset_name == "LFW":
        return "Unknown"

    if dataset_name in {"custom_faces", "custom_gestures"}:
        return "Registered_User_Data"

    return "Unknown"


# ------------------------------------------------------------
# Main audit
# ------------------------------------------------------------

print("=" * 75)
print("HYBRID AUTHENTICATION FRAMEWORK")
print("PHASE 3A - DATASET PREPROCESSING AUDIT")
print("=" * 75)


all_records = []

total_images = 0
total_valid = 0
total_invalid = 0


for dataset_name, dataset_root in DATASETS.items():

    print()
    print("=" * 75)
    print(f"DATASET: {dataset_name}")
    print("=" * 75)

    if not dataset_root.exists():

        print(f"NOT FOUND:")
        print(dataset_root)

        continue

    image_files = find_images(dataset_root)

    if not image_files:

        print("No image files found.")

        continue

    print(f"Images found: {len(image_files)}")

    mode_counter = Counter()
    dimension_counter = Counter()
    format_counter = Counter()
    label_counter = Counter()
    split_counter = Counter()

    valid_count = 0
    invalid_count = 0

    for image_path in image_files:

        result = audit_image(image_path)

        label = detect_label(
            dataset_name,
            image_path,
            dataset_root
        )

        split = detect_split(
            dataset_name,
            image_path,
            dataset_root
        )

        record = {
            "dataset": dataset_name,
            "path": str(image_path),
            "label": label,
            "split": split,
            "valid": result["valid"],
            "mode": result["mode"],
            "width": result["width"],
            "height": result["height"],
            "format": result["format"],
        }

        all_records.append(record)

        if result["valid"]:

            valid_count += 1

            mode_counter[result["mode"]] += 1

            dimension_counter[
                f"{result['width']}x{result['height']}"
            ] += 1

            format_counter[
                result["format"]
            ] += 1

            label_counter[label] += 1
            split_counter[split] += 1

        else:

            invalid_count += 1

    total_images += len(image_files)
    total_valid += valid_count
    total_invalid += invalid_count

    print(f"Valid images: {valid_count}")
    print(f"Invalid images: {invalid_count}")

    print()
    print("Image Modes:")

    for mode, count in mode_counter.items():
        print(f"  {mode}: {count}")

    print()
    print("Formats:")

    for fmt, count in format_counter.items():
        print(f"  {fmt}: {count}")

    print()
    print("Splits:")

    for split, count in split_counter.items():
        print(f"  {split}: {count}")

    print()
    print("Classes / Users:")

    for label, count in sorted(label_counter.items()):
        print(f"  {label}: {count}")

    print()
    print("Top Image Dimensions:")

    for dimension, count in dimension_counter.most_common(15):
        print(f"  {dimension}: {count}")


# ============================================================
# Save detailed CSV
# ============================================================

csv_path = REPORT_ROOT / "phase3a_image_audit.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    fieldnames = [
        "dataset",
        "path",
        "label",
        "split",
        "valid",
        "mode",
        "width",
        "height",
        "format",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(all_records)


# ============================================================
# Dataset summary
# ============================================================

dataset_summary = {}

for dataset_name in DATASETS:

    records = [
        r for r in all_records
        if r["dataset"] == dataset_name
    ]

    valid_records = [
        r for r in records
        if r["valid"]
    ]

    dataset_summary[dataset_name] = {
        "images_found": len(records),
        "valid_images": len(valid_records),
        "invalid_images": len(records) - len(valid_records),
        "classes_or_users": len(
            set(r["label"] for r in valid_records)
        ),
        "splits": dict(
            Counter(
                r["split"]
                for r in valid_records
            )
        )
    }


json_path = REPORT_ROOT / "phase3a_dataset_summary.json"

with open(
    json_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            "total_images": total_images,
            "total_valid": total_valid,
            "total_invalid": total_invalid,
            "datasets": dataset_summary,
        },
        f,
        indent=4
    )


# ============================================================
# Final result
# ============================================================

print()
print("=" * 75)
print("PHASE 3A COMPLETED")
print("=" * 75)

print(f"Total images scanned: {total_images}")
print(f"Valid images: {total_valid}")
print(f"Invalid images: {total_invalid}")

print()
print("Reports:")
print(REPORT_ROOT)

print()
print("Generated:")
print(csv_path)
print(json_path)

print()
print("RAW DATA WAS NOT MODIFIED.")
print("NO IMAGE WAS RESIZED.")
print("NO IMAGE WAS DELETED.")
print("NO MODEL WAS TRAINED.")

print("=" * 75)