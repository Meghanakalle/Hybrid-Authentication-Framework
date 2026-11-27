"""
PHASE 1
Hybrid Authentication Framework Using Face and Hand Gestures

Dataset Audit System

Purpose:
    - Detect available datasets
    - Count images
    - Identify classes / identities
    - Identify image formats
    - Check image dimensions
    - Detect corrupted images
    - Detect exact duplicate files using SHA-256
    - Calculate class distribution
    - Generate CSV reports
    - Generate a summary JSON report
    - Generate an environment report

IMPORTANT:
    This script DOES NOT delete or modify any dataset files.

Author:
    Hybrid Authentication Project
"""

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
import platform
import sys

import pandas as pd
import psutil

# pyrefly: ignore [missing-import]
from PIL import Image
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

# Change this if your datasets are stored somewhere else.
PROJECT_ROOT = Path(
    r"C:\Users\meghana\OneDrive\Desktop\major project\Project"
)

DATASET_ROOT = Path(
    r"C:\Users\meghana\OneDrive\Desktop\major project\Project\datasets\raw"
)

REPORT_ROOT = PROJECT_ROOT / "reports"

REPORT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# Supported image formats
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}


# ============================================================
# DATASET PURPOSE
# ============================================================

DATASET_PURPOSE = {
    "VGGFace2": (
        "Face-recognition development/training/evaluation. "
        "Not the final registered-user database."
    ),

    "LFW": (
        "Face-recognition development/evaluation dataset."
    ),

    "HaGRID": (
        "Generic hand gesture recognition development dataset."
    ),

    "HandNavigation": (
        "Generic hand gesture classification dataset."
    ),

    "custom": (
        "Final registered-user authentication data for "
        "Dakshu, Hasini, Meghana and Raziya."
    ),

    "faces": (
        "Final registered-user face authentication data."
    ),

    "gestures": (
        "Final registered-user hand gesture authentication data."
    )
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def human_size(size_bytes):
    """Convert bytes to readable format."""

    if size_bytes == 0:
        return "0 B"

    units = ["B", "KB", "MB", "GB", "TB"]

    size = float(size_bytes)

    for unit in units:
        if size < 1024:
            return f"{size:.2f} {unit}"

        size /= 1024

    return f"{size:.2f} PB"


def sha256_file(file_path, chunk_size=1024 * 1024):
    """
    Calculate SHA-256 hash of a file.

    Used only for duplicate detection.
    """

    sha256 = hashlib.sha256()

    try:
        with open(file_path, "rb") as f:

            while True:

                data = f.read(chunk_size)

                if not data:
                    break

                sha256.update(data)

        return sha256.hexdigest()

    except Exception:
        return None


def is_image_file(path):
    """Check whether a file is a supported image."""

    return (
        path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def identify_dataset(path):
    """
    Determine the dataset category from its path.
    """

    parts = [p.lower() for p in path.parts]

    # Final custom faces
    if "custom" in parts and "faces" in parts:
        return "custom_faces"

    # Final custom gestures
    if "custom" in parts and "gestures" in parts:
        return "custom_gestures"

    # VGGFace2
    if "vggface2" in parts or "vggface" in parts:
        return "VGGFace2"

    # LFW
    if "lfw" in parts:
        return "LFW"

    # HaGRID
    if "hagrid" in parts:
        return "HaGRID"

    # HandNavigation
    if "handnavigation" in parts:
        return "HandNavigation"

    return "Other"


def get_class_name(file_path, dataset_name):
    """
    Determine the class / identity associated with an image.

    General assumption:
        The immediate parent folder represents the class.

    For datasets containing train/validation/test folders,
    the class is generally the folder below the split folder.
    """

    parent = file_path.parent.name

    # If parent is a split folder, use previous folder
    split_names = {
        "train",
        "training",
        "val",
        "validation",
        "test",
        "testing"
    }

    if parent.lower() in split_names:

        if file_path.parent.parent:
            return file_path.parent.parent.name

    return parent


def get_split(file_path):
    """
    Identify train / validation / test split from path.
    """

    parts = [p.lower() for p in file_path.parts]

    if "train" in parts or "training" in parts:
        return "Train"

    if "val" in parts or "validation" in parts:
        return "Validation"

    if "test" in parts or "testing" in parts:
        return "Test"

    return "Unknown"


# ============================================================
# ENVIRONMENT AUDIT
# ============================================================

def environment_audit():

    print("\n" + "=" * 70)
    print("ENVIRONMENT AUDIT")
    print("=" * 70)

    memory = psutil.virtual_memory()

    environment = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "operating_system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": round(memory.total / (1024 ** 3), 2),
        "ram_available_gb": round(memory.available / (1024 ** 3), 2),
        "project_root": str(PROJECT_ROOT),
        "dataset_root": str(DATASET_ROOT)
    }

    for key, value in environment.items():
        print(f"{key}: {value}")

    output_file = REPORT_ROOT / "environment_report.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(environment, f, indent=4)

    print(f"\nEnvironment report saved to:")
    print(output_file)

    return environment


# ============================================================
# DATASET DISCOVERY
# ============================================================

def discover_images():

    print("\n" + "=" * 70)
    print("DATASET DISCOVERY")
    print("=" * 70)

    if not DATASET_ROOT.exists():

        print("\nERROR:")
        print(f"Dataset directory does not exist:")
        print(DATASET_ROOT)

        print("\nCreate the directory or change DATASET_ROOT")
        print("inside this script.")

        return []

    image_files = []

    print(f"\nScanning:")
    print(DATASET_ROOT)

    for path in DATASET_ROOT.rglob("*"):

        if is_image_file(path):
            image_files.append(path)

    print(f"\nTotal image files discovered: {len(image_files):,}")

    return image_files


# ============================================================
# IMAGE INSPECTION
# ============================================================

def inspect_images(image_files):

    print("\n" + "=" * 70)
    print("IMAGE INSPECTION")
    print("=" * 70)

    records = []

    corrupted = []

    format_counter = Counter()

    dimension_counter = Counter()

    dataset_counter = Counter()

    class_counter = Counter()

    split_counter = Counter()

    total_size = 0

    for image_path in tqdm(
        image_files,
        desc="Inspecting images"
    ):

        dataset_name = identify_dataset(image_path)

        class_name = get_class_name(
            image_path,
            dataset_name
        )

        split = get_split(image_path)

        extension = image_path.suffix.lower()

        file_size = 0

        try:
            file_size = image_path.stat().st_size

        except Exception:
            pass

        total_size += file_size

        record = {
            "file_path": str(image_path),
            "dataset": dataset_name,
            "class": class_name,
            "split": split,
            "extension": extension,
            "file_size_bytes": file_size,
            "file_size": human_size(file_size),
            "width": None,
            "height": None,
            "mode": None,
            "status": "OK"
        }

        try:

            with Image.open(image_path) as img:

                # Verify image integrity
                img.verify()

            # Open again to read dimensions
            with Image.open(image_path) as img:

                width, height = img.size

                mode = img.mode

            record["width"] = width
            record["height"] = height
            record["mode"] = mode

            format_counter[extension] += 1

            dimension_counter[
                f"{width}x{height}"
            ] += 1

            dataset_counter[dataset_name] += 1

            class_counter[
                f"{dataset_name}::{class_name}"
            ] += 1

            split_counter[
                f"{dataset_name}::{split}"
            ] += 1

        except Exception as e:

            record["status"] = "CORRUPTED"

            record["error"] = str(e)

            corrupted.append(record)

        records.append(record)

    dataframe = pd.DataFrame(records)

    output_file = REPORT_ROOT / "image_inventory.csv"

    dataframe.to_csv(
        output_file,
        index=False
    )

    print(f"\nImage inventory saved:")
    print(output_file)

    print(
        f"\nTotal image size: "
        f"{human_size(total_size)}"
    )

    print(
        f"Corrupted images: "
        f"{len(corrupted):,}"
    )

    if corrupted:

        corrupted_df = pd.DataFrame(corrupted)

        corrupted_file = (
            REPORT_ROOT /
            "corrupted_images.csv"
        )

        corrupted_df.to_csv(
            corrupted_file,
            index=False
        )

        print(
            f"Corrupted image report saved:"
        )

        print(corrupted_file)

    return dataframe


# ============================================================
# DATASET SUMMARY
# ============================================================

def generate_dataset_summary(df):

    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    if df.empty:

        print("No images found.")

        return

    valid_df = df[
        df["status"] == "OK"
    ].copy()

    summary = (
        valid_df
        .groupby("dataset")
        .size()
        .reset_index(name="image_count")
        .sort_values(
            "image_count",
            ascending=False
        )
    )

    print("\nDataset counts:\n")

    print(
        summary.to_string(
            index=False
        )
    )

    summary_file = (
        REPORT_ROOT /
        "dataset_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False
    )

    print(
        f"\nSaved:"
        f"\n{summary_file}"
    )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def generate_class_distribution(df):

    print("\n" + "=" * 70)
    print("CLASS / IDENTITY DISTRIBUTION")
    print("=" * 70)

    valid_df = df[
        df["status"] == "OK"
    ].copy()

    if valid_df.empty:
        return

    distribution = (
        valid_df
        .groupby(
            ["dataset", "class"]
        )
        .size()
        .reset_index(
            name="image_count"
        )
        .sort_values(
            ["dataset", "image_count"],
            ascending=[True, False]
        )
    )

    print(
        "\n"
        + distribution.to_string(
            index=False
        )
    )

    output_file = (
        REPORT_ROOT /
        "class_distribution.csv"
    )

    distribution.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved:"
        f"\n{output_file}"
    )


# ============================================================
# SPLIT DISTRIBUTION
# ============================================================

def generate_split_distribution(df):

    print("\n" + "=" * 70)
    print("TRAIN / VALIDATION / TEST DISTRIBUTION")
    print("=" * 70)

    valid_df = df[
        df["status"] == "OK"
    ].copy()

    if valid_df.empty:
        return

    distribution = (
        valid_df
        .groupby(
            ["dataset", "split"]
        )
        .size()
        .reset_index(
            name="image_count"
        )
    )

    print(
        "\n"
        + distribution.to_string(
            index=False
        )
    )

    output_file = (
        REPORT_ROOT /
        "split_distribution.csv"
    )

    distribution.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved:"
        f"\n{output_file}"
    )


# ============================================================
# FORMAT DISTRIBUTION
# ============================================================

def generate_format_distribution(df):

    print("\n" + "=" * 70)
    print("IMAGE FORMAT DISTRIBUTION")
    print("=" * 70)

    valid_df = df[
        df["status"] == "OK"
    ]

    distribution = (
        valid_df["extension"]
        .value_counts()
        .reset_index()
    )

    distribution.columns = [
        "extension",
        "image_count"
    ]

    print(
        "\n"
        + distribution.to_string(
            index=False
        )
    )

    output_file = (
        REPORT_ROOT /
        "format_distribution.csv"
    )

    distribution.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved:"
        f"\n{output_file}"
    )


# ============================================================
# DIMENSION DISTRIBUTION
# ============================================================

def generate_dimension_distribution(df):

    print("\n" + "=" * 70)
    print("IMAGE DIMENSION DISTRIBUTION")
    print("=" * 70)

    valid_df = df[
        df["status"] == "OK"
    ].copy()

    dimensions = (
        valid_df
        .groupby(
            ["width", "height"]
        )
        .size()
        .reset_index(
            name="image_count"
        )
        .sort_values(
            "image_count",
            ascending=False
        )
    )

    print(
        "\nTop image dimensions:\n"
    )

    print(
        dimensions.head(30).to_string(
            index=False
        )
    )

    output_file = (
        REPORT_ROOT /
        "dimension_distribution.csv"
    )

    dimensions.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved:"
        f"\n{output_file}"
    )


# ============================================================
# EXACT DUPLICATE DETECTION
# ============================================================

def detect_exact_duplicates(image_files):

    print("\n" + "=" * 70)
    print("EXACT DUPLICATE DETECTION")
    print("=" * 70)

    print(
        "\nCalculating SHA-256 hashes."
    )

    print(
        "This does NOT delete any files."
    )

    hash_to_files = defaultdict(list)

    for image_path in tqdm(
        image_files,
        desc="Hashing images"
    ):

        file_hash = sha256_file(
            image_path
        )

        if file_hash:

            hash_to_files[
                file_hash
            ].append(
                str(image_path)
            )

    duplicate_groups = []

    duplicate_file_count = 0

    for file_hash, files in hash_to_files.items():

        if len(files) > 1:

            duplicate_groups.append({
                "sha256": file_hash,
                "duplicate_count": len(files),
                "files": " | ".join(files)
            })

            duplicate_file_count += len(files)

    duplicate_df = pd.DataFrame(
        duplicate_groups
    )

    output_file = (
        REPORT_ROOT /
        "exact_duplicates.csv"
    )

    duplicate_df.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nDuplicate groups:"
        f" {len(duplicate_groups):,}"
    )

    print(
        f"Images belonging to duplicate groups:"
        f" {duplicate_file_count:,}"
    )

    print(
        f"\nSaved:"
        f"\n{output_file}"
    )

    return duplicate_groups


# ============================================================
# FINAL JSON SUMMARY
# ============================================================

def create_final_summary(
    environment,
    df,
    duplicate_groups
):

    print("\n" + "=" * 70)
    print("FINAL PHASE 1 SUMMARY")
    print("=" * 70)

    valid_df = df[
        df["status"] == "OK"
    ]

    corrupted_count = int(
        (df["status"] == "CORRUPTED").sum()
    )

    dataset_counts = (
        valid_df["dataset"]
        .value_counts()
        .to_dict()
    )

    final_users = [
        "Dakshu",
        "Hasini",
        "Meghana",
        "Raziya"
    ]

    summary = {

        "project": (
            "Hybrid Authentication Framework "
            "Using Face and Hand Gestures"
        ),

        "phase": "Phase 1 - Dataset Audit",

        "timestamp":
            datetime.now().isoformat(),

        "environment":
            environment,

        "total_images_discovered":
            int(len(df)),

        "valid_images":
            int(len(valid_df)),

        "corrupted_images":
            corrupted_count,

        "exact_duplicate_groups":
            len(duplicate_groups),

        "dataset_counts":
            dataset_counts,

        "final_registered_users":
            final_users,

        "dataset_purposes":
            DATASET_PURPOSE,

        "deletion_performed":
            False
    }

    output_file = (
        REPORT_ROOT /
        "phase1_summary.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    print(
        f"\nFinal summary saved:"
        f"\n{output_file}"
    )

    print("\n" + "-" * 70)

    print(
        f"Total images: "
        f"{len(df):,}"
    )

    print(
        f"Valid images: "
        f"{len(valid_df):,}"
    )

    print(
        f"Corrupted images: "
        f"{corrupted_count:,}"
    )

    print(
        f"Duplicate groups: "
        f"{len(duplicate_groups):,}"
    )

    print(
        "\nFinal registered users:"
    )

    for user in final_users:
        print(f"  - {user}")

    print("\nNo files were deleted.")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print(
        "HYBRID AUTHENTICATION FRAMEWORK"
    )
    print(
        "PHASE 1 - DATASET AUDIT"
    )
    print("=" * 70)

    print(
        "\nThis program only audits the datasets."
    )

    print(
        "NO DATASET FILES WILL BE DELETED."
    )

    print(
        f"\nProject root:"
        f"\n{PROJECT_ROOT}"
    )

    print(
        f"\nDataset root:"
        f"\n{DATASET_ROOT}"
    )

    # --------------------------------------------------------
    # 1. Environment
    # --------------------------------------------------------

    environment = environment_audit()

    # --------------------------------------------------------
    # 2. Discover images
    # --------------------------------------------------------

    image_files = discover_images()

    if not image_files:

        print(
            "\nNo image files were found."
        )

        print(
            "\nCheck your dataset directory:"
        )

        print(DATASET_ROOT)

        return

    # --------------------------------------------------------
    # 3. Inspect images
    # --------------------------------------------------------

    df = inspect_images(
        image_files
    )

    # --------------------------------------------------------
    # 4. Dataset summary
    # --------------------------------------------------------

    generate_dataset_summary(df)

    # --------------------------------------------------------
    # 5. Class distribution
    # --------------------------------------------------------

    generate_class_distribution(df)

    # --------------------------------------------------------
    # 6. Train/validation/test
    # --------------------------------------------------------

    generate_split_distribution(df)

    # --------------------------------------------------------
    # 7. Image formats
    # --------------------------------------------------------

    generate_format_distribution(df)

    # --------------------------------------------------------
    # 8. Image dimensions
    # --------------------------------------------------------

    generate_dimension_distribution(df)

    # --------------------------------------------------------
    # 9. Exact duplicates
    # --------------------------------------------------------

    duplicate_groups = (
        detect_exact_duplicates(
            image_files
        )
    )

    # --------------------------------------------------------
    # 10. Final summary
    # --------------------------------------------------------

    create_final_summary(
        environment,
        df,
        duplicate_groups
    )

    print("\n")
    print("=" * 70)
    print("PHASE 1 AUDIT COMPLETED")
    print("=" * 70)

    print(
        "\nReports are available in:"
    )

    print(REPORT_ROOT)

    print(
        "\nIMPORTANT:"
    )

    print(
        "Do NOT delete duplicates or corrupted "
        "images yet."
    )

    print(
        "Review the generated reports before "
        "starting Phase 2."
    )


if __name__ == "__main__":
    main()