# ============================================================
# PHASE 3E - TRAIN GESTURE CLASSIFIER
# Hybrid Authentication Framework Using Face + Hand Gestures
#
# Model: EfficientNet-B0
# Dataset: Clean HandNavigation
# Classes: 9
#
# IMPORTANT:
# - Uses clean dataset only
# - Does NOT modify raw/clean images
# - No horizontal flip because gestures are directional
# - Does NOT use scikit-learn or scipy
# - Metrics are calculated using NumPy
# ============================================================

from pathlib import Path
import json
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "datasets" / "clean" / "HandNavigation"

TRAIN_DIR = DATASET_ROOT / "Train"
VAL_DIR = DATASET_ROOT / "Validation"
TEST_DIR = DATASET_ROOT / "Test"

MODEL_DIR = PROJECT_ROOT / "models" / "gesture"
RESULTS_DIR = PROJECT_ROOT / "results" / "gesture"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase3"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. OUTPUT FILES
# ============================================================

BEST_MODEL_PATH = MODEL_DIR / "efficientnet_b0_gesture_best.pth"

HISTORY_PATH = RESULTS_DIR / "training_history.csv"

METRICS_PATH = RESULTS_DIR / "gesture_test_metrics.json"

CLASS_REPORT_PATH = RESULTS_DIR / "gesture_classification_report.csv"

CONFUSION_MATRIX_PATH = RESULTS_DIR / "gesture_confusion_matrix.csv"

SUMMARY_PATH = REPORT_DIR / "phase3e_gesture_training_summary.json"


# ============================================================
# 4. EXPECTED CLASSES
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
    "wave",
]

NUM_CLASSES = len(EXPECTED_CLASSES)


# ============================================================
# 5. TRAINING PARAMETERS
# ============================================================

IMAGE_SIZE = 224

BATCH_SIZE = 32

NUM_WORKERS = 0

MAX_EPOCHS = 15

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

EARLY_STOPPING_PATIENCE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 6. PRINT ENVIRONMENT
# ============================================================

print("=" * 70)
print("PHASE 3E - GESTURE CLASSIFIER TRAINING")
print("=" * 70)

print(f"Project root       : {PROJECT_ROOT}")
print(f"Dataset root       : {DATASET_ROOT}")
print(f"Train directory    : {TRAIN_DIR}")
print(f"Validation dir     : {VAL_DIR}")
print(f"Test directory     : {TEST_DIR}")

print(f"Device             : {DEVICE}")
print(f"PyTorch version    : {torch.__version__}")
print(f"CUDA available     : {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU                : {torch.cuda.get_device_name(0)}")

print("=" * 70)


# ============================================================
# 7. DATASET VALIDATION
# ============================================================

print("\n[1/8] Validating dataset structure...")


if not DATASET_ROOT.exists():
    raise FileNotFoundError(
        f"Clean dataset not found:\n{DATASET_ROOT}"
    )


for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:

    if not split_dir.exists():
        raise FileNotFoundError(
            f"Required split directory not found:\n{split_dir}"
        )


def get_directory_classes(directory):
    return sorted(
        [
            item.name
            for item in directory.iterdir()
            if item.is_dir()
        ]
    )


for split_name, split_dir in [
    ("Train", TRAIN_DIR),
    ("Validation", VAL_DIR),
    ("Test", TEST_DIR),
]:

    found_classes = get_directory_classes(split_dir)

    if found_classes != sorted(EXPECTED_CLASSES):

        raise RuntimeError(
            f"{split_name} classes do not match expected classes.\n"
            f"Expected: {sorted(EXPECTED_CLASSES)}\n"
            f"Found   : {found_classes}"
        )

    print(
        f"{split_name:<12}: "
        f"{len(found_classes)} classes - PASS"
    )


print("Dataset structure validation: PASS")


# ============================================================
# 8. DATA TRANSFORMS
# ============================================================

print("\n[2/8] Preparing data transformations...")


# ImageNet normalization
IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406,
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225,
]


# ------------------------------------------------------------
# TRAIN TRANSFORM
# ------------------------------------------------------------
#
# IMPORTANT:
# NO RandomHorizontalFlip
#
# Reason:
# left -> right
# right -> left
#
# Horizontal flipping could therefore create
# incorrectly labelled training samples.
# ------------------------------------------------------------

train_transform = transforms.Compose(
    [

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.RandomRotation(
            degrees=10
        ),

        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.10
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),

    ]
)


# ------------------------------------------------------------
# VALIDATION / TEST TRANSFORM
# ------------------------------------------------------------

eval_transform = transforms.Compose(
    [

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),

    ]
)


print("Image size         :", IMAGE_SIZE)
print("Batch size         :", BATCH_SIZE)
print("Horizontal flip    : DISABLED")
print("Normalization      : ImageNet")


# ============================================================
# 9. LOAD DATASETS
# ============================================================

print("\n[3/8] Loading datasets...")


train_dataset = datasets.ImageFolder(
    root=str(TRAIN_DIR),
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    root=str(VAL_DIR),
    transform=eval_transform
)

test_dataset = datasets.ImageFolder(
    root=str(TEST_DIR),
    transform=eval_transform
)


# ============================================================
# 10. VERIFY CLASS MAPPING
# ============================================================

print("\nClass mapping:")

print(train_dataset.class_to_idx)


expected_mapping = {
    class_name: index
    for index, class_name in enumerate(EXPECTED_CLASSES)
}


if train_dataset.class_to_idx != expected_mapping:

    raise RuntimeError(
        "Unexpected ImageFolder class mapping.\n"
        f"Expected: {expected_mapping}\n"
        f"Found   : {train_dataset.class_to_idx}"
    )


if val_dataset.class_to_idx != expected_mapping:

    raise RuntimeError(
        "Validation class mapping does not match training."
    )


if test_dataset.class_to_idx != expected_mapping:

    raise RuntimeError(
        "Test class mapping does not match training."
    )


print("Class mapping verification: PASS")


# ============================================================
# 11. DATASET COUNTS
# ============================================================

print("\nDataset sizes:")

print(
    f"Train      : {len(train_dataset):,}"
)

print(
    f"Validation : {len(val_dataset):,}"
)

print(
    f"Test       : {len(test_dataset):,}"
)

total_images = (
    len(train_dataset)
    + len(val_dataset)
    + len(test_dataset)
)

print(
    f"Total      : {total_images:,}"
)


# ============================================================
# 12. DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


print("\nDataLoader information:")

print(
    f"Train batches      : {len(train_loader):,}"
)

print(
    f"Validation batches : {len(val_loader):,}"
)

print(
    f"Test batches       : {len(test_loader):,}"
)


# ============================================================
# 13. SAMPLE TENSOR CHECK
# ============================================================

print("\nPerforming tensor verification...")


sample_images, sample_labels = next(
    iter(train_loader)
)


print(
    f"Sample tensor shape : {tuple(sample_images.shape)}"
)

print(
    f"Sample label shape  : {tuple(sample_labels.shape)}"
)

print(
    f"Image dtype         : {sample_images.dtype}"
)

print(
    f"Label dtype         : {sample_labels.dtype}"
)


if sample_images.ndim != 4:
    raise RuntimeError(
        "Image tensor must have 4 dimensions."
    )


if sample_images.shape[1] != 3:
    raise RuntimeError(
        "Image tensor must have 3 channels."
    )


if sample_images.shape[2] != IMAGE_SIZE:
    raise RuntimeError(
        "Unexpected image height."
    )


if sample_images.shape[3] != IMAGE_SIZE:
    raise RuntimeError(
        "Unexpected image width."
    )


if sample_labels.ndim != 1:
    raise RuntimeError(
        "Label tensor must have 1 dimension."
    )


print("Tensor verification: PASS")


# ============================================================
# 14. MODEL CREATION
# ============================================================

print("\n[4/8] Creating EfficientNet-B0 model...")


weights_loaded = False


try:

    print(
        "Attempting to load ImageNet pretrained weights..."
    )

    weights = models.EfficientNet_B0_Weights.DEFAULT

    model = models.efficientnet_b0(
        weights=weights
    )

    weights_loaded = True

    print(
        "ImageNet pretrained weights: LOADED"
    )

except Exception as error:

    print(
        "\nWARNING: Could not load pretrained weights."
    )

    print(
        f"Reason: {error}"
    )

    print(
        "Falling back to randomly initialized EfficientNet-B0."
    )

    model = models.efficientnet_b0(
        weights=None
    )


# ============================================================
# 15. REPLACE CLASSIFIER
# ============================================================

in_features = (
    model.classifier[1].in_features
)


model.classifier[1] = nn.Linear(
    in_features,
    NUM_CLASSES
)


model = model.to(DEVICE)


print(
    f"Classifier output classes : {NUM_CLASSES}"
)

print(
    f"Model device             : {DEVICE}"
)


# ============================================================
# 16. LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# 17. OPTIMIZER
# ============================================================

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# 18. METRIC FUNCTIONS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    num_classes
):
    """
    Calculate classification metrics using NumPy only.

    This function intentionally avoids scikit-learn
    and scipy because the current Windows environment
    has a native SciPy DLL restriction.

    Returns:
        accuracy
        macro_precision
        macro_recall
        macro_f1
        weighted_precision
        weighted_recall
        weighted_f1
        confusion_matrix
        per_class_precision
        per_class_recall
        per_class_f1
    """

    y_true = np.asarray(
        y_true,
        dtype=np.int64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.int64
    )


    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )


    for true_label, predicted_label in zip(
        y_true,
        y_pred
    ):

        if (
            0 <= true_label < num_classes
            and 0 <= predicted_label < num_classes
        ):

            cm[
                true_label,
                predicted_label
            ] += 1


    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    total = cm.sum()

    correct = np.trace(cm)

    if total > 0:

        accuracy = float(
            correct / total
        )

    else:

        accuracy = 0.0


    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    per_class_precision = []

    per_class_recall = []

    per_class_f1 = []

    supports = []


    for class_index in range(num_classes):

        true_positive = cm[
            class_index,
            class_index
        ]

        false_positive = (
            cm[:, class_index].sum()
            - true_positive
        )

        false_negative = (
            cm[class_index, :].sum()
            - true_positive
        )

        support = cm[
            class_index, :
        ].sum()


        # Precision
        precision_denominator = (
            true_positive
            + false_positive
        )

        if precision_denominator > 0:

            precision = (
                true_positive
                / precision_denominator
            )

        else:

            precision = 0.0


        # Recall
        recall_denominator = (
            true_positive
            + false_negative
        )

        if recall_denominator > 0:

            recall = (
                true_positive
                / recall_denominator
            )

        else:

            recall = 0.0


        # F1
        f1_denominator = (
            precision
            + recall
        )

        if f1_denominator > 0:

            f1 = (
                2
                * precision
                * recall
                / f1_denominator
            )

        else:

            f1 = 0.0


        per_class_precision.append(
            float(precision)
        )

        per_class_recall.append(
            float(recall)
        )

        per_class_f1.append(
            float(f1)
        )

        supports.append(
            int(support)
        )


    # --------------------------------------------------------
    # Macro metrics
    # --------------------------------------------------------

    macro_precision = float(
        np.mean(
            per_class_precision
        )
    )

    macro_recall = float(
        np.mean(
            per_class_recall
        )
    )

    macro_f1 = float(
        np.mean(
            per_class_f1
        )
    )


    # --------------------------------------------------------
    # Weighted metrics
    # --------------------------------------------------------

    supports_array = np.asarray(
        supports,
        dtype=np.float64
    )

    total_support = supports_array.sum()


    if total_support > 0:

        weighted_precision = float(
            np.sum(
                np.asarray(
                    per_class_precision
                )
                * supports_array
            )
            / total_support
        )

        weighted_recall = float(
            np.sum(
                np.asarray(
                    per_class_recall
                )
                * supports_array
            )
            / total_support
        )

        weighted_f1 = float(
            np.sum(
                np.asarray(
                    per_class_f1
                )
                * supports_array
            )
            / total_support
        )

    else:

        weighted_precision = 0.0

        weighted_recall = 0.0

        weighted_f1 = 0.0


    return {

        "accuracy": accuracy,

        "macro_precision": macro_precision,

        "macro_recall": macro_recall,

        "macro_f1": macro_f1,

        "weighted_precision": weighted_precision,

        "weighted_recall": weighted_recall,

        "weighted_f1": weighted_f1,

        "confusion_matrix": cm,

        "per_class_precision":
            per_class_precision,

        "per_class_recall":
            per_class_recall,

        "per_class_f1":
            per_class_f1,

        "supports":
            supports,

    }


# ============================================================
# 19. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0


    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )


        optimizer.zero_grad()


        outputs = model(
            images
        )


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()


        optimizer.step()


        running_loss += (
            loss.item()
            * images.size(0)
        )


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        correct += (
            predictions == labels
        ).sum().item()


        total += labels.size(0)


    epoch_loss = (
        running_loss / total
        if total > 0
        else 0.0
    )


    epoch_accuracy = (
        correct / total
        if total > 0
        else 0.0
    )


    return (
        epoch_loss,
        epoch_accuracy
    )


# ============================================================
# 20. VALIDATION FUNCTION
# ============================================================

def evaluate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0

    correct = 0

    total = 0


    all_labels = []

    all_predictions = []


    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )


            outputs = model(
                images
            )


            loss = criterion(
                outputs,
                labels
            )


            running_loss += (
                loss.item()
                * images.size(0)
            )


            predictions = torch.argmax(
                outputs,
                dim=1
            )


            correct += (
                predictions == labels
            ).sum().item()


            total += labels.size(0)


            all_labels.extend(
                labels.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )


    epoch_loss = (
        running_loss / total
        if total > 0
        else 0.0
    )


    epoch_accuracy = (
        correct / total
        if total > 0
        else 0.0
    )


    return (
        epoch_loss,
        epoch_accuracy,
        all_labels,
        all_predictions
    )


# ============================================================
# 21. TRAINING LOOP
# ============================================================

print("\n[5/8] Starting model training...")

print("=" * 70)


history = []

best_val_accuracy = -1.0

epochs_without_improvement = 0

training_start_time = time.time()


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    epoch_start_time = time.time()


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    train_loss, train_accuracy = train_one_epoch(
        model=model,
        loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=DEVICE
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    val_loss, val_accuracy, _, _ = evaluate(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=DEVICE
    )


    epoch_time = (
        time.time()
        - epoch_start_time
    )


    history.append(
        {
            "epoch": epoch,

            "train_loss":
                train_loss,

            "train_accuracy":
                train_accuracy,

            "validation_loss":
                val_loss,

            "validation_accuracy":
                val_accuracy,

            "epoch_time_seconds":
                epoch_time,
        }
    )


    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy * 100:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy * 100:.2f}% | "
        f"Time: {epoch_time:.1f}s"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        epochs_without_improvement = 0


        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "class_names":
                    EXPECTED_CLASSES,

                "class_to_idx":
                    expected_mapping,

                "image_size":
                    IMAGE_SIZE,

                "model_name":
                    "EfficientNet-B0",

                "best_validation_accuracy":
                    best_val_accuracy,

                "epoch":
                    epoch,

                "seed":
                    SEED,
            },
            BEST_MODEL_PATH
        )


        print(
            f"  -> Best model saved "
            f"(Val Acc: {best_val_accuracy * 100:.2f}%)"
        )


    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        print(
            f"\nEarly stopping triggered after "
            f"{epoch} epochs."
        )

        break


# ============================================================
# 22. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)


total_training_time = (
    time.time()
    - training_start_time
)


print("\nTraining completed.")

print(
    f"Total training time : "
    f"{total_training_time:.2f} seconds"
)

print(
    f"Best validation accuracy : "
    f"{best_val_accuracy * 100:.2f}%"
)


# ============================================================
# 23. LOAD BEST MODEL
# ============================================================

print("\n[6/8] Loading best model...")


if not BEST_MODEL_PATH.exists():

    raise FileNotFoundError(
        "Best model checkpoint was not created."
    )


checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE
)


model.load_state_dict(
    checkpoint["model_state_dict"]
)


model = model.to(DEVICE)


print(
    "Best model loaded successfully."
)


# ============================================================
# 24. FINAL TEST EVALUATION
# ============================================================

print("\n[7/8] Evaluating on test dataset...")

print("=" * 70)


test_start_time = time.time()


(
    test_loss,
    test_accuracy_from_loader,
    y_true,
    y_pred
) = evaluate(
    model=model,
    loader=test_loader,
    criterion=criterion,
    device=DEVICE
)


test_time = (
    time.time()
    - test_start_time
)


# ============================================================
# 25. CALCULATE FINAL METRICS
# ============================================================

metric_results = calculate_metrics(
    y_true=y_true,
    y_pred=y_pred,
    num_classes=NUM_CLASSES
)


test_accuracy = metric_results[
    "accuracy"
]

precision_macro = metric_results[
    "macro_precision"
]

recall_macro = metric_results[
    "macro_recall"
]

f1_macro = metric_results[
    "macro_f1"
]

precision_weighted = metric_results[
    "weighted_precision"
]

recall_weighted = metric_results[
    "weighted_recall"
]

f1_weighted = metric_results[
    "weighted_f1"
]

cm = metric_results[
    "confusion_matrix"
]

per_class_precision = metric_results[
    "per_class_precision"
]

per_class_recall = metric_results[
    "per_class_recall"
]

per_class_f1 = metric_results[
    "per_class_f1"
]

supports = metric_results[
    "supports"
]


# ============================================================
# 26. PRINT FINAL TEST RESULTS
# ============================================================

print("\nFINAL TEST RESULTS")
print("=" * 70)

print(
    f"Test Loss          : {test_loss:.4f}"
)

print(
    f"Accuracy            : {test_accuracy * 100:.2f}%"
)

print(
    f"Macro Precision     : {precision_macro * 100:.2f}%"
)

print(
    f"Macro Recall        : {recall_macro * 100:.2f}%"
)

print(
    f"Macro F1 Score      : {f1_macro * 100:.2f}%"
)

print(
    f"Weighted Precision  : {precision_weighted * 100:.2f}%"
)

print(
    f"Weighted Recall     : {recall_weighted * 100:.2f}%"
)

print(
    f"Weighted F1 Score   : {f1_weighted * 100:.2f}%"
)

print(
    f"Test evaluation time: {test_time:.2f} seconds"
)


# ============================================================
# 27. CLASSIFICATION REPORT
# ============================================================

print("\nPer-class results:")

report_rows = []


for index, class_name in enumerate(
    EXPECTED_CLASSES
):

    row = {

        "class":
            class_name,

        "precision":
            per_class_precision[index],

        "recall":
            per_class_recall[index],

        "f1_score":
            per_class_f1[index],

        "support":
            int(supports[index]),

    }


    report_rows.append(
        row
    )


    print(
        f"{class_name:<15} | "
        f"Precision: {per_class_precision[index] * 100:6.2f}% | "
        f"Recall: {per_class_recall[index] * 100:6.2f}% | "
        f"F1: {per_class_f1[index] * 100:6.2f}% | "
        f"Support: {supports[index]}"
    )


report_df = pd.DataFrame(
    report_rows
)


report_df.to_csv(
    CLASS_REPORT_PATH,
    index=False
)


# ============================================================
# 28. CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(
    cm,
    index=EXPECTED_CLASSES,
    columns=EXPECTED_CLASSES
)


cm_df.to_csv(
    CONFUSION_MATRIX_PATH
)


print("\nConfusion matrix:")

print(cm_df)


# ============================================================
# 29. SAVE METRICS JSON
# ============================================================

metrics = {

    "model":
        "EfficientNet-B0",

    "weights":
        "ImageNet pretrained"
        if weights_loaded
        else "Random initialization",

    "dataset":
        "Clean HandNavigation",

    "num_classes":
        NUM_CLASSES,

    "class_names":
        EXPECTED_CLASSES,

    "train_images":
        len(train_dataset),

    "validation_images":
        len(val_dataset),

    "test_images":
        len(test_dataset),

    "image_size":
        IMAGE_SIZE,

    "batch_size":
        BATCH_SIZE,

    "max_epochs":
        MAX_EPOCHS,

    "learning_rate":
        LEARNING_RATE,

    "weight_decay":
        WEIGHT_DECAY,

    "best_validation_accuracy":
        float(best_val_accuracy),

    "test_loss":
        float(test_loss),

    "test_accuracy":
        float(test_accuracy),

    "macro_precision":
        float(precision_macro),

    "macro_recall":
        float(recall_macro),

    "macro_f1":
        float(f1_macro),

    "weighted_precision":
        float(precision_weighted),

    "weighted_recall":
        float(recall_weighted),

    "weighted_f1":
        float(f1_weighted),

    "test_evaluation_time_seconds":
        float(test_time),

    "device":
        str(DEVICE),

}


with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ============================================================
# 30. SAVE SUMMARY
# ============================================================

summary = {

    "phase":
        "Phase 3E",

    "title":
        "Gesture Classifier Training",

    "status":
        "SUCCESS",

    "model":
        "EfficientNet-B0",

    "dataset":
        "Clean HandNavigation",

    "raw_dataset_modified":
        False,

    "clean_dataset_modified":
        False,

    "scikit_learn_used":
        False,

    "scipy_used":
        False,

    "horizontal_flip":
        False,

    "reason_horizontal_flip_disabled":
        "Directional gestures such as left and right "
        "would become label-inconsistent after flipping.",

    "classes":
        EXPECTED_CLASSES,

    "class_mapping":
        expected_mapping,

    "dataset_sizes": {

        "train":
            len(train_dataset),

        "validation":
            len(val_dataset),

        "test":
            len(test_dataset),

        "total":
            total_images,

    },

    "training": {

        "max_epochs":
            MAX_EPOCHS,

        "best_validation_accuracy":
            float(best_val_accuracy),

        "total_training_time_seconds":
            float(total_training_time),

    },

    "test": {

        "loss":
            float(test_loss),

        "accuracy":
            float(test_accuracy),

        "macro_precision":
            float(precision_macro),

        "macro_recall":
            float(recall_macro),

        "macro_f1":
            float(f1_macro),

        "weighted_precision":
            float(precision_weighted),

        "weighted_recall":
            float(recall_weighted),

        "weighted_f1":
            float(f1_weighted),

    },

    "output_files": {

        "best_model":
            str(BEST_MODEL_PATH),

        "training_history":
            str(HISTORY_PATH),

        "metrics":
            str(METRICS_PATH),

        "classification_report":
            str(CLASS_REPORT_PATH),

        "confusion_matrix":
            str(CONFUSION_MATRIX_PATH),

    },

}


with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 31. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)

print("PHASE 3E COMPLETED SUCCESSFULLY")

print("=" * 70)

print(
    f"Best model       : {BEST_MODEL_PATH}"
)

print(
    f"Training history : {HISTORY_PATH}"
)

print(
    f"Test metrics     : {METRICS_PATH}"
)

print(
    f"Class report     : {CLASS_REPORT_PATH}"
)

print(
    f"Confusion matrix : {CONFUSION_MATRIX_PATH}"
)

print(
    f"Summary          : {SUMMARY_PATH}"
)

print("=" * 70)

print(
    f"FINAL TEST ACCURACY: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"FINAL MACRO F1: "
    f"{f1_macro * 100:.2f}%"
)

print("=" * 70)