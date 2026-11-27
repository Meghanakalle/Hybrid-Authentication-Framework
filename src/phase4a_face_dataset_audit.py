# ============================================================
# PHASE 4A - FACE DATASET AUDIT
# Hybrid Authentication Framework Using Face + Hand Gestures
#
# Purpose:
#   Audit the available face datasets before face-model
#   development.
#
# Datasets:
#   1. VGGFace2
#   2. LFW
#   3. custom_faces
#
# IMPORTANT:
#   - No files are modified
#   - No images are deleted
#   - No model is trained
#   - No sklearn/scipy required
# ============================================================

from pathlib import Path
import json
import hashlib
from collections import Counter

from PIL import Image


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATASET_ROOT = (
    PROJECT_ROOT / "datasets" / "raw"
)

VGGFACE2_DIR = (
    RAW_DATASET_ROOT / "VGGFace2"
)

LFW_DIR = (
    RAW_DATASET_ROOT / "LFW"
)

CUSTOM_FACES_DIR = (
    RAW_DATASET_ROOT / "custom" / "faces"
)

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "phase4"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. OUTPUT FILES
# ============================================================

AUDIT_CSV = (
    REPORT_DIR / "phase4a_face_dataset_audit.csv"
)

SUMMARY_JSON = (
    REPORT_DIR / "phase4a_face_dataset_summary.json"
)


# ============================================================
# 3. CONFIGURATION
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


EXPECTED_CUSTOM_USERS = [
    "Dakshu",
    "Hasini",
    "Meghana",
    "Raziya"
]


# ============================================================
# 4. HEADER
# ============================================================

print("=" * 70)
print("PHASE 4A - FACE DATASET AUDIT")
print("=" * 70)

print(
    f"Project root : {PROJECT_ROOT}"
)

print(
    f"Dataset root : {RAW_DATASET_ROOT}"
)

print("=" * 70)


# ============================================================
# 5. IMAGE HASH
# ============================================================

def calculate_sha256(file_path):
    """
    Calculate SHA256 hash of an image file.
    Used only for audit purposes.
    """

    sha256 = hashlib.sha256()

    with open(
        file_path,
        "rb"
    ) as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# 6. IMAGE FILE DISCOVERY
# ============================================================

def get_image_files(directory):

    if not directory.exists():
        return []

    return sorted(
        [
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        ]
    )


# ============================================================
# 7. IMAGE VALIDATION
# ============================================================

def validate_image(file_path):

    result = {
        "valid": False,
        "format": None,
        "mode": None,
        "width": None,
        "height": None,
        "error": None
    }

    try:

        with Image.open(
            file_path
        ) as image:

            result["format"] = (
                image.format
            )

            result["mode"] = (
                image.mode
            )

            result["width"] = (
                image.width
            )

            result["height"] = (
                image.height
            )

            image.verify()

        result["valid"] = True

    except Exception as error:

        result["error"] = str(
            error
        )

    return result


# ============================================================
# 8. DATASET AUDIT
# ============================================================

def audit_dataset(
    dataset_name,
    dataset_dir
):

    print("\n" + "=" * 70)

    print(
        f"AUDITING: {dataset_name}"
    )

    print(
        f"Path: {dataset_dir}"
    )

    print("=" * 70)


    if not dataset_dir.exists():

        print(
            "STATUS: DIRECTORY NOT FOUND"
        )

        return {
            "dataset": dataset_name,
            "path": str(dataset_dir),
            "exists": False,
            "total_images": 0,
            "valid_images": 0,
            "invalid_images": 0,
            "duplicate_groups": 0,
            "duplicate_images": 0,
            "classes": {},
            "records": []
        }


    image_files = get_image_files(
        dataset_dir
    )


    print(
        f"Images found: {len(image_files):,}"
    )


    records = []

    hash_to_files = {}

    valid_count = 0

    invalid_count = 0

    format_counts = Counter()

    mode_counts = Counter()

    dimension_counts = Counter()

    class_counts = Counter()


    for index, image_path in enumerate(
        image_files,
        start=1
    ):

        validation = validate_image(
            image_path
        )


        relative_path = (
            image_path.relative_to(
                dataset_dir
            )
        )


        # ----------------------------------------------------
        # Determine class / identity
        # ----------------------------------------------------

        parts = relative_path.parts

        if len(parts) >= 2:

            identity = parts[0]

        else:

            identity = "UNKNOWN"


        # ----------------------------------------------------
        # Record validation
        # ----------------------------------------------------

        if validation["valid"]:

            valid_count += 1

            format_counts[
                validation["format"]
            ] += 1

            mode_counts[
                validation["mode"]
            ] += 1

            dimension_counts[
                (
                    validation["width"],
                    validation["height"]
                )
            ] += 1

            class_counts[
                identity
            ] += 1


            # ------------------------------------------------
            # Hash only valid images
            # ------------------------------------------------

            try:

                file_hash = (
                    calculate_sha256(
                        image_path
                    )
                )

                hash_to_files.setdefault(
                    file_hash,
                    []
                ).append(
                    str(relative_path)
                )

            except Exception:

                file_hash = None

        else:

            invalid_count += 1

            file_hash = None


        records.append(
            {
                "dataset":
                    dataset_name,

                "relative_path":
                    str(relative_path),

                "identity":
                    identity,

                "valid":
                    validation["valid"],

                "format":
                    validation["format"],

                "mode":
                    validation["mode"],

                "width":
                    validation["width"],

                "height":
                    validation["height"],

                "sha256":
                    file_hash,

                "error":
                    validation["error"]
            }
        )


        if (
            index % 5000 == 0
        ):

            print(
                f"Processed "
                f"{index:,}/"
                f"{len(image_files):,}"
            )


    # ========================================================
    # DUPLICATES
    # ========================================================

    duplicate_groups = {
        file_hash: files
        for file_hash, files
        in hash_to_files.items()
        if len(files) > 1
    }


    duplicate_images = sum(
        len(files)
        for files in duplicate_groups.values()
    )


    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print("\nDataset summary:")

    print(
        f"Total images       : "
        f"{len(image_files):,}"
    )

    print(
        f"Valid images       : "
        f"{valid_count:,}"
    )

    print(
        f"Invalid images     : "
        f"{invalid_count:,}"
    )

    print(
        f"Duplicate groups   : "
        f"{len(duplicate_groups):,}"
    )

    print(
        f"Images in duplicate groups: "
        f"{duplicate_images:,}"
    )


    print("\nIdentity/class counts:")

    for identity, count in sorted(
        class_counts.items()
    ):

        print(
            f"{identity:<30}: "
            f"{count:,}"
        )


    print("\nImage formats:")

    for image_format, count in sorted(
        format_counts.items()
    ):

        print(
            f"{str(image_format):<10}: "
            f"{count:,}"
        )


    print("\nImage modes:")

    for mode, count in sorted(
        mode_counts.items()
    ):

        print(
            f"{str(mode):<10}: "
            f"{count:,}"
        )


    print("\nMost common dimensions:")

    for dimensions, count in sorted(
        dimension_counts.items(),
        key=lambda item: item[1],
        reverse=True
    )[:10]:

        print(
            f"{dimensions[0]}x{dimensions[1]}"
            f"{'':<5}: {count:,}"
        )


    status = (
        "PASS"
        if (
            len(image_files) > 0
            and invalid_count == 0
        )
        else "CHECK"
    )


    print(
        f"\nDataset status: {status}"
    )


    return {
        "dataset":
            dataset_name,

        "path":
            str(dataset_dir),

        "exists":
            True,

        "total_images":
            len(image_files),

        "valid_images":
            valid_count,

        "invalid_images":
            invalid_count,

        "duplicate_groups":
            len(duplicate_groups),

        "duplicate_images":
            duplicate_images,

        "classes":
            dict(class_counts),

        "formats":
            dict(format_counts),

        "modes":
            dict(mode_counts),

        "dimensions":
            {
                f"{width}x{height}":
                    count
                for (
                    width,
                    height
                ), count
                in dimension_counts.items()
            },

        "duplicate_groups_detail":
            duplicate_groups,

        "records":
            records
    }


# ============================================================
# 9. AUDIT ALL FACE DATASETS
# ============================================================

print(
    "\n[1/5] Auditing VGGFace2..."
)

vggface2_result = audit_dataset(
    "VGGFace2",
    VGGFACE2_DIR
)


print(
    "\n[2/5] Auditing LFW..."
)

lfw_result = audit_dataset(
    "LFW",
    LFW_DIR
)


print(
    "\n[3/5] Auditing custom faces..."
)

custom_result = audit_dataset(
    "custom_faces",
    CUSTOM_FACES_DIR
)


# ============================================================
# 10. CUSTOM USER VERIFICATION
# ============================================================

print(
    "\n[4/5] Verifying registered users..."
)


custom_classes = set(
    custom_result["classes"].keys()
)


expected_users = set(
    EXPECTED_CUSTOM_USERS
)


missing_users = sorted(
    expected_users
    - custom_classes
)


unexpected_users = sorted(
    custom_classes
    - expected_users
)


print(
    "Expected users:"
)

for user in EXPECTED_CUSTOM_USERS:

    count = custom_result[
        "classes"
    ].get(
        user,
        0
    )

    print(
        f"{user:<15}: "
        f"{count} images"
    )


if missing_users:

    print(
        "\nWARNING - Missing users:"
    )

    for user in missing_users:

        print(
            f"  {user}"
        )

else:

    print(
        "\nAll four registered users "
        "are present."
    )


if unexpected_users:

    print(
        "\nWARNING - Unexpected identities:"
    )

    for user in unexpected_users:

        print(
            f"  {user}"
        )


# ============================================================
# 11. DATASET ROLE SUMMARY
# ============================================================

print(
    "\n[5/5] Generating face dataset summary..."
)


summary = {

    "phase":
        "Phase 4A",

    "title":
        "Face Dataset Audit",

    "status":
        "COMPLETED",

    "dataset_roles": {

        "VGGFace2":
            "Face development / representation dataset",

        "LFW":
            "Face evaluation / development dataset",

        "custom_faces":
            "Registered-user face data for final authentication",

    },

    "expected_registered_users":
        EXPECTED_CUSTOM_USERS,

    "missing_registered_users":
        missing_users,

    "unexpected_registered_users":
        unexpected_users,

    "datasets": {

        "VGGFace2": {
            key: value
            for key, value
            in vggface2_result.items()
            if key != "records"
        },

        "LFW": {
            key: value
            for key, value
            in lfw_result.items()
            if key != "records"
        },

        "custom_faces": {
            key: value
            for key, value
            in custom_result.items()
            if key != "records"
        },

    },

    "raw_dataset_modified":
        False,

    "training_performed":
        False,

    "deletion_performed":
        False,

}


# ============================================================
# 12. SAVE AUDIT CSV
# ============================================================

all_records = []

all_records.extend(
    vggface2_result["records"]
)

all_records.extend(
    lfw_result["records"]
)

all_records.extend(
    custom_result["records"]
)


# Avoid importing pandas so this audit remains lightweight.
# Write CSV directly.

import csv


csv_fields = [
    "dataset",
    "relative_path",
    "identity",
    "valid",
    "format",
    "mode",
    "width",
    "height",
    "sha256",
    "error"
]


with open(
    AUDIT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=csv_fields
    )

    writer.writeheader()

    for record in all_records:

        writer.writerow(
            record
        )


# ============================================================
# 13. SAVE JSON SUMMARY
# ============================================================

with open(
    SUMMARY_JSON,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 14. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)

print(
    "PHASE 4A - FACE DATASET AUDIT COMPLETED"
)

print("=" * 70)

print(
    f"VGGFace2 images : "
    f"{vggface2_result['total_images']:,}"
)

print(
    f"LFW images      : "
    f"{lfw_result['total_images']:,}"
)

print(
    f"Custom face images: "
    f"{custom_result['total_images']:,}"
)

print(
    f"Registered users : "
    f"{len(custom_classes)}"
)

print(
    f"Missing users    : "
    f"{len(missing_users)}"
)

print(
    f"Unexpected users : "
    f"{len(unexpected_users)}"
)

print(
    f"\nAudit CSV       : "
    f"{AUDIT_CSV}"
)

print(
    f"Summary JSON    : "
    f"{SUMMARY_JSON}"
)

print("=" * 70)

print(
    "\nIMPORTANT:"
)

print(
    "No training was performed."
)

print(
    "No images were deleted or modified."
)

print(
    "The next phase will be selected only "
    "after reviewing these audit results."
)

print("=" * 70)