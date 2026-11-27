from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
from PIL import Image

# pyrefly: ignore [missing-import]
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "clean"
    / "HandNavigation"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase3"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CSV_REPORT = (
    REPORT_DIR
    / "phase3d_dataset_manifest.csv"
)

JSON_REPORT = (
    REPORT_DIR
    / "phase3d_preprocessing_summary.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 224
BATCH_SIZE = 32

NUM_WORKERS = 0

EXPECTED_TOTAL = 21596

EXPECTED_SPLITS = {
    "Train": 17997,
    "Validation": 900,
    "Test": 2699,
}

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

# ImageNet normalization commonly used for
# pretrained vision models.
NORMALIZE_MEAN = [
    0.485,
    0.456,
    0.406,
]

NORMALIZE_STD = [
    0.229,
    0.224,
    0.225,
]


# ============================================================
# SEED
# ============================================================

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)


# ============================================================
# HEADER
# ============================================================

print("=" * 75)
print("HYBRID AUTHENTICATION FRAMEWORK")
print("PHASE 3D - GESTURE DATASET MODEL-READY PREPROCESSING")
print("=" * 75)

print("\nDataset:")
print(CLEAN_DIR)


# ============================================================
# PATH CHECK
# ============================================================

if not CLEAN_DIR.exists():

    raise SystemExit(
        f"\nERROR: Clean dataset not found:\n{CLEAN_DIR}"
    )


# ============================================================
# CHECK PYTORCH
# ============================================================

print("\nPyTorch version:")
print(torch.__version__)

print("\nTorchvision version:")

try:
    import torchvision
    print(torchvision.__version__)
except Exception as e:
    raise SystemExit(
        f"ERROR importing torchvision: {e}"
    )


# ============================================================
# COLLECT DATASET FILES
# ============================================================

image_extensions = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
}

records = []

for split in ["Train", "Validation", "Test"]:

    split_dir = CLEAN_DIR / split

    if not split_dir.exists():

        print(
            f"WARNING: Missing split directory: {split_dir}"
        )

        continue

    for class_dir in sorted(split_dir.iterdir()):

        if not class_dir.is_dir():
            continue

        gesture_class = class_dir.name

        for image_path in sorted(
            class_dir.rglob("*")
        ):

            if (
                image_path.is_file()
                and image_path.suffix.lower()
                in image_extensions
            ):

                records.append(
                    {
                        "path": str(
                            image_path.relative_to(
                                CLEAN_DIR
                            )
                        ),
                        "split": split,
                        "class": gesture_class,
                    }
                )


# ============================================================
# DATAFRAME
# ============================================================

df = pd.DataFrame(records)

print("\n" + "=" * 75)
print("1. DATASET INVENTORY")
print("=" * 75)

print(
    f"\nImages discovered: {len(df):,}"
)

if len(df) != EXPECTED_TOTAL:

    print(
        f"WARNING: Expected {EXPECTED_TOTAL:,}, "
        f"found {len(df):,}"
    )

else:

    print(
        "PASS: Total image count = 21,596"
    )


# ============================================================
# SPLIT VERIFICATION
# ============================================================

print("\n" + "=" * 75)
print("2. SPLIT VERIFICATION")
print("=" * 75)

split_counts = (
    df["split"]
    .value_counts()
    .sort_index()
)

print(split_counts)

split_results = {}

for split, expected in EXPECTED_SPLITS.items():

    actual = int(
        split_counts.get(
            split,
            0
        )
    )

    passed = actual == expected

    split_results[split] = {
        "expected": expected,
        "actual": actual,
        "passed": passed,
    }

    if passed:

        print(
            f"PASS: {split} = {actual:,}"
        )

    else:

        print(
            f"FAIL: {split} expected "
            f"{expected:,}, found {actual:,}"
        )


# ============================================================
# CLASS VERIFICATION
# ============================================================

print("\n" + "=" * 75)
print("3. CLASS VERIFICATION")
print("=" * 75)

classes_found = sorted(
    df["class"]
    .unique()
    .tolist()
)

print("\nClasses found:")

for class_name in classes_found:

    print(
        f"  {class_name}"
    )

missing_classes = sorted(
    set(EXPECTED_CLASSES)
    - set(classes_found)
)

unexpected_classes = sorted(
    set(classes_found)
    - set(EXPECTED_CLASSES)
)

if not missing_classes and not unexpected_classes:

    print(
        "\nPASS: All expected 9 classes present."
    )

else:

    if missing_classes:

        print(
            "\nMissing classes:",
            missing_classes
        )

    if unexpected_classes:

        print(
            "\nUnexpected classes:",
            unexpected_classes
        )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nClass distribution:")

class_counts = (
    df["class"]
    .value_counts()
    .sort_index()
)

print(class_counts)


# ============================================================
# IMAGE VALIDITY + DIMENSIONS
# ============================================================

print("\n" + "=" * 75)
print("4. IMAGE VALIDITY AND DIMENSIONS")
print("=" * 75)

invalid_images = []

dimension_counts = {}

mode_counts = {}

format_counts = {}

sample_limit = None

for index, row in df.iterrows():

    image_path = CLEAN_DIR / row["path"]

    try:

        with Image.open(image_path) as img:

            img.verify()

        with Image.open(image_path) as img:

            width, height = img.size
            mode = img.mode
            image_format = img.format

        dimension_key = (
            width,
            height
        )

        dimension_counts[
            dimension_key
        ] = (
            dimension_counts.get(
                dimension_key,
                0
            )
            + 1
        )

        mode_counts[mode] = (
            mode_counts.get(
                mode,
                0
            )
            + 1
        )

        format_counts[image_format] = (
            format_counts.get(
                image_format,
                0
            )
            + 1
        )

    except Exception as e:

        invalid_images.append(
            {
                "path": row["path"],
                "error": str(e),
            }
        )


print(
    f"\nInvalid images: "
    f"{len(invalid_images)}"
)

if len(invalid_images) == 0:

    print(
        "PASS: All dataset images are valid."
    )

else:

    print(
        "FAIL: Invalid images detected."
    )


print("\nDimensions:")

for dimensions, count in sorted(
    dimension_counts.items()
):

    print(
        f"  {dimensions[0]} × "
        f"{dimensions[1]} : {count:,}"
    )


print("\nImage modes:")

for mode, count in sorted(
    mode_counts.items()
):

    print(
        f"  {mode}: {count:,}"
    )


print("\nFormats:")

for image_format, count in sorted(
    format_counts.items()
):

    print(
        f"  {image_format}: {count:,}"
    )


# ============================================================
# TRANSFORMS
# ============================================================

print("\n" + "=" * 75)
print("5. PREPROCESSING PIPELINE")
print("=" * 75)

print(
    "\nResize:",
    f"{IMAGE_SIZE} × {IMAGE_SIZE}"
)

print(
    "Normalization mean:",
    NORMALIZE_MEAN
)

print(
    "Normalization std:",
    NORMALIZE_STD
)


# Training transform
train_transform = transforms.Compose(
    [
        transforms.Resize(
            (
                IMAGE_SIZE,
                IMAGE_SIZE
            )
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomRotation(
            degrees=10
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=NORMALIZE_MEAN,
            std=NORMALIZE_STD
        ),
    ]
)


# Validation/test transform
eval_transform = transforms.Compose(
    [
        transforms.Resize(
            (
                IMAGE_SIZE,
                IMAGE_SIZE
            )
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=NORMALIZE_MEAN,
            std=NORMALIZE_STD
        ),
    ]
)


print(
    "\nPASS: Transform pipeline created."
)


# ============================================================
# PYTORCH DATASETS
# ============================================================

print("\n" + "=" * 75)
print("6. PYTORCH DATASET CREATION")
print("=" * 75)


train_dataset = datasets.ImageFolder(
    CLEAN_DIR / "Train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    CLEAN_DIR / "Validation",
    transform=eval_transform
)

test_dataset = datasets.ImageFolder(
    CLEAN_DIR / "Test",
    transform=eval_transform
)


print(
    f"\nTrain samples: "
    f"{len(train_dataset):,}"
)

print(
    f"Validation samples: "
    f"{len(val_dataset):,}"
)

print(
    f"Test samples: "
    f"{len(test_dataset):,}"
)


# ============================================================
# CLASS INDEX VERIFICATION
# ============================================================

print("\n" + "=" * 75)
print("7. CLASS INDEX VERIFICATION")
print("=" * 75)

print("\nPyTorch class mapping:")

for index, class_name in enumerate(
    train_dataset.classes
):

    print(
        f"  {index}: {class_name}"
    )


if (
    train_dataset.classes
    == EXPECTED_CLASSES
):

    print(
        "\nPASS: Class mapping is correct."
    )

else:

    print(
        "\nWARNING: Class mapping differs "
        "from expected alphabetical mapping."
    )


# ============================================================
# DATALOADERS
# ============================================================

print("\n" + "=" * 75)
print("8. DATALOADER TEST")
print("=" * 75)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)


print(
    f"\nBatch size: {BATCH_SIZE}"
)

print(
    f"Train batches: "
    f"{len(train_loader):,}"
)

print(
    f"Validation batches: "
    f"{len(val_loader):,}"
)

print(
    f"Test batches: "
    f"{len(test_loader):,}"
)


# ============================================================
# FETCH SAMPLE BATCH
# ============================================================

print("\nFetching one training batch...")

images, labels = next(
    iter(train_loader)
)

print(
    "\nImage tensor shape:"
)

print(
    images.shape
)

print(
    "\nLabel tensor shape:"
)

print(
    labels.shape
)

print(
    "\nTensor dtype:"
)

print(
    images.dtype
)

print(
    "\nLabel dtype:"
)

print(
    labels.dtype
)


# ============================================================
# TENSOR VALIDATION
# ============================================================

tensor_checks = {

    "batch_dimension":
        images.ndim == 4,

    "channel_dimension":
        images.shape[1] == 3,

    "height":
        images.shape[2] == IMAGE_SIZE,

    "width":
        images.shape[3] == IMAGE_SIZE,

    "label_dimension":
        labels.ndim == 1,

    "batch_label_match":
        images.shape[0] == labels.shape[0],

    "finite_values":
        bool(
            torch.isfinite(
                images
            ).all()
        ),

}


print("\n" + "=" * 75)
print("9. TENSOR VALIDATION")
print("=" * 75)

all_tensor_checks_pass = True

for check, passed in tensor_checks.items():

    status = (
        "PASS"
        if passed
        else "FAIL"
    )

    print(
        f"{status}: {check}"
    )

    if not passed:

        all_tensor_checks_pass = False


# ============================================================
# PIXEL/TENSOR RANGE
# ============================================================

tensor_min = float(
    images.min()
)

tensor_max = float(
    images.max()
)

tensor_mean = float(
    images.mean()
)

tensor_std = float(
    images.std()
)

print("\nSample batch statistics:")

print(
    f"Min : {tensor_min:.4f}"
)

print(
    f"Max : {tensor_max:.4f}"
)

print(
    f"Mean: {tensor_mean:.4f}"
)

print(
    f"Std : {tensor_std:.4f}"
)


# ============================================================
# GPU CHECK
# ============================================================

print("\n" + "=" * 75)
print("10. COMPUTE DEVICE")
print("=" * 75)

cuda_available = torch.cuda.is_available()

print(
    "CUDA available:",
    cuda_available
)

if cuda_available:

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

else:

    print(
        "GPU not available. "
        "CPU will be used for testing."
    )


# ============================================================
# SAVE MANIFEST
# ============================================================

df.to_csv(
    CSV_REPORT,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

all_splits_pass = all(
    result["passed"]
    for result in split_results.values()
)

classes_pass = (
    not missing_classes
    and not unexpected_classes
)

dataset_count_pass = (
    len(df) == EXPECTED_TOTAL
)

validity_pass = (
    len(invalid_images) == 0
)

final_pass = (
    dataset_count_pass
    and all_splits_pass
    and classes_pass
    and validity_pass
    and all_tensor_checks_pass
)


summary = {

    "phase": "Phase 3D",

    "title": (
        "Gesture Dataset "
        "Model-Ready Preprocessing"
    ),

    "dataset": {

        "path": str(CLEAN_DIR),

        "images_discovered":
            len(df),

        "expected_images":
            EXPECTED_TOTAL,

    },

    "splits":
        split_results,

    "classes": {

        "expected":
            EXPECTED_CLASSES,

        "found":
            classes_found,

        "missing":
            missing_classes,

        "unexpected":
            unexpected_classes,

    },

    "image_validation": {

        "invalid_images":
            len(invalid_images),

        "dimensions":
            {
                f"{w}x{h}": count
                for (
                    w,
                    h
                ), count
                in dimension_counts.items()
            },

        "modes":
            mode_counts,

        "formats":
            format_counts,

    },

    "preprocessing": {

        "image_size":
            IMAGE_SIZE,

        "normalization_mean":
            NORMALIZE_MEAN,

        "normalization_std":
            NORMALIZE_STD,

        "train_augmentation": [
            "Resize 224x224",
            "RandomHorizontalFlip p=0.5",
            "RandomRotation +/-10 degrees",
            "ToTensor",
            "ImageNet normalization",
        ],

        "evaluation_pipeline": [
            "Resize 224x224",
            "ToTensor",
            "ImageNet normalization",
        ],

    },

    "dataloader": {

        "batch_size":
            BATCH_SIZE,

        "num_workers":
            NUM_WORKERS,

        "train_samples":
            len(train_dataset),

        "validation_samples":
            len(val_dataset),

        "test_samples":
            len(test_dataset),

        "train_batches":
            len(train_loader),

        "validation_batches":
            len(val_loader),

        "test_batches":
            len(test_loader),

        "sample_batch_shape":
            list(images.shape),

        "sample_label_shape":
            list(labels.shape),

    },

    "tensor_checks":
        tensor_checks,

    "sample_tensor_statistics": {

        "min":
            tensor_min,

        "max":
            tensor_max,

        "mean":
            tensor_mean,

        "std":
            tensor_std,

    },

    "cuda_available":
        cuda_available,

    "final_result":
        "SUCCESS" if final_pass else "FAILURE",

    "raw_data_modified":
        False,

    "clean_dataset_modified":
        False,

    "reports": {

        "csv":
            str(CSV_REPORT),

        "json":
            str(JSON_REPORT),

    },

}


with open(
    JSON_REPORT,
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

print("\n" + "=" * 75)
print("PHASE 3D FINAL RESULT")
print("=" * 75)

if final_pass:

    print(
        "\nSUCCESS"
    )

    print(
        "\nThe verified HandNavigation "
        "dataset is model-ready."
    )

    print(
        "\nNext stage:"
    )

    print(
        "Phase 3E - Gesture Classifier Training"
    )

else:

    print(
        "\nFAILURE"
    )

    print(
        "\nReview the failed checks before "
        "training the model."
    )


print("\nManifest:")
print(CSV_REPORT)

print("\nSummary:")
print(JSON_REPORT)

print(
    "\nRAW DATA WAS NOT MODIFIED."
)

print(
    "CLEAN DATASET WAS NOT MODIFIED."
)

print("=" * 75)