from pathlib import Path
import json
import hashlib
from PIL import Image
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GESTURE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "custom"
    / "gestures"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase5"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# EXPECTED REGISTERED USERS
# ============================================================

EXPECTED_USERS = [
    "Dakshu",
    "Hasini",
    "Meghana",
    "Raziya",
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# UTILITY
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 5A - CUSTOM GESTURE DATASET AUDIT")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Gesture data : {GESTURE_DIR}")


if not GESTURE_DIR.exists():
    raise FileNotFoundError(
        f"Custom gesture dataset not found:\n{GESTURE_DIR}"
    )


# ============================================================
# DISCOVER FILES
# ============================================================

records = []

for identity_dir in sorted(
    GESTURE_DIR.iterdir()
):

    if not identity_dir.is_dir():
        continue

    identity = identity_dir.name

    for image_path in sorted(
        identity_dir.iterdir()
    ):

        if (
            image_path.is_file()
            and image_path.suffix.lower()
            in IMAGE_EXTENSIONS
        ):

            records.append({
                "identity": identity,
                "path": image_path,
            })


print()
print(
    f"Total gesture images found: "
    f"{len(records)}"
)


# ============================================================
# IDENTITY DISTRIBUTION
# ============================================================

counts = (
    pd.Series(
        [r["identity"] for r in records]
    )
    .value_counts()
    .to_dict()
)

print()
print("Identity distribution:")

for identity in EXPECTED_USERS:

    print(
        f"  {identity:<10}: "
        f"{counts.get(identity, 0)}"
    )


unexpected_users = sorted(
    set(counts.keys())
    - set(EXPECTED_USERS)
)

missing_users = sorted(
    set(EXPECTED_USERS)
    - set(counts.keys())
)

print()

if unexpected_users:
    print(
        "Unexpected identities:",
        unexpected_users
    )

if missing_users:
    print(
        "Missing identities:",
        missing_users
    )


# ============================================================
# IMAGE VALIDATION
# ============================================================

print()
print("=" * 70)
print("IMAGE VALIDATION")
print("=" * 70)

valid = 0
invalid = 0

records_output = []

for index, record in enumerate(
    records,
    start=1
):

    path = record["path"]
    identity = record["identity"]

    try:

        with Image.open(path) as img:

            width, height = img.size
            mode = img.mode
            fmt = img.format

            # Force complete image read.
            img.load()

        file_hash = sha256_file(path)

        valid += 1

        records_output.append({
            "identity": identity,
            "file": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "format": fmt,
            "mode": mode,
            "width": width,
            "height": height,
            "sha256": file_hash,
            "status": "VALID",
        })

        print(
            f"[{index:02d}/{len(records)}] "
            f"{identity:<10} "
            f"{path.name} | "
            f"{width}x{height} | "
            f"{mode} | {fmt}"
        )

    except Exception as exc:

        invalid += 1

        records_output.append({
            "identity": identity,
            "file": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "status": "INVALID",
            "error": str(exc),
        })

        print(
            f"[{index:02d}/{len(records)}] "
            f"{identity:<10} INVALID | "
            f"{path.name} | {exc}"
        )


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

print()
print("=" * 70)
print("EXACT DUPLICATE ANALYSIS")
print("=" * 70)

hash_to_files = {}

for record in records_output:

    if record["status"] != "VALID":
        continue

    file_hash = record["sha256"]

    hash_to_files.setdefault(
        file_hash,
        []
    ).append(record["file"])


duplicate_groups = [
    files
    for files in hash_to_files.values()
    if len(files) > 1
]

duplicate_images = sum(
    len(group)
    for group in duplicate_groups
)


print(
    f"Unique image hashes : "
    f"{len(hash_to_files)}"
)

print(
    f"Duplicate groups    : "
    f"{len(duplicate_groups)}"
)

print(
    f"Images in duplicates: "
    f"{duplicate_images}"
)


# ============================================================
# CROSS-USER DUPLICATE CHECK
# ============================================================

cross_user_duplicate_groups = []

for group in duplicate_groups:

    identities = set()

    for file_path in group:

        for record in records_output:

            if (
                record["file"]
                == file_path
            ):

                identities.add(
                    record["identity"]
                )

                break

    if len(identities) > 1:

        cross_user_duplicate_groups.append({
            "identities": sorted(
                identities
            ),
            "files": group,
        })


print()
print(
    f"Cross-user duplicate groups: "
    f"{len(cross_user_duplicate_groups)}"
)


# ============================================================
# DIMENSION / FORMAT SUMMARY
# ============================================================

valid_df = pd.DataFrame(
    [
        r
        for r in records_output
        if r["status"] == "VALID"
    ]
)

print()
print("=" * 70)
print("FORMAT SUMMARY")
print("=" * 70)

if len(valid_df) > 0:

    print()
    print("Formats:")

    print(
        valid_df["format"]
        .value_counts()
        .to_string()
    )

    print()
    print("Modes:")

    print(
        valid_df["mode"]
        .value_counts()
        .to_string()
    )

    print()
    print("Dimensions:")

    print(
        valid_df[
            ["width", "height"]
        ]
        .value_counts()
        .to_string()
    )


# ============================================================
# SAVE MANIFEST
# ============================================================

manifest_file = (
    REPORT_DIR
    / "phase5a_custom_gesture_manifest.csv"
)

pd.DataFrame(
    records_output
).to_csv(
    manifest_file,
    index=False
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "phase": "5A",
    "dataset": str(
        GESTURE_DIR.relative_to(
            PROJECT_ROOT
        )
    ),
    "expected_users": EXPECTED_USERS,
    "total_images": len(records),
    "valid_images": valid,
    "invalid_images": invalid,
    "identity_counts": {
        identity: int(
            counts.get(identity, 0)
        )
        for identity in EXPECTED_USERS
    },
    "unexpected_users": unexpected_users,
    "missing_users": missing_users,
    "duplicate_groups": len(
        duplicate_groups
    ),
    "duplicate_images": duplicate_images,
    "cross_user_duplicate_groups": len(
        cross_user_duplicate_groups
    ),
    "raw_dataset_modified": False,
}


summary_file = (
    REPORT_DIR
    / "phase5a_custom_gesture_summary.json"
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("PHASE 5A SUMMARY")
print("=" * 70)

print(
    f"Total images       : {len(records)}"
)

print(
    f"Valid images       : {valid}"
)

print(
    f"Invalid images     : {invalid}"
)

print(
    f"Duplicate groups   : "
    f"{len(duplicate_groups)}"
)

print(
    f"Cross-user dupes   : "
    f"{len(cross_user_duplicate_groups)}"
)

print()
print("Manifest:")
print(manifest_file)

print()
print("Summary:")
print(summary_file)

print()
print(
    "Raw gesture dataset was NOT modified."
)

if (
    valid == len(records)
    and invalid == 0
    and not unexpected_users
    and not missing_users
    and len(cross_user_duplicate_groups) == 0
):

    print()
    print("RESULT: PASS")

else:

    print()
    print("RESULT: REVIEW REQUIRED")

print("=" * 70)