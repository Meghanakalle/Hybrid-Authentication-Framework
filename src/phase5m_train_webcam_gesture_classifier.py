from pathlib import Path
import json
import csv
import time
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)


# ============================================================
# PHASE 5M — WEBCAM GESTURE CLASSIFIER TRAINING
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "clean"
    / "webcam_gestures_split"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "gesture"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "gesture"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase5"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

CLASS_NAMES = [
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

NUM_CLASSES = len(CLASS_NAMES)

IMAGE_SIZE = 224
BATCH_SIZE = 32

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 4

NUM_WORKERS = 0

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# PATHS
# ============================================================

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

BEST_MODEL_PATH = (
    MODEL_DIR
    / "efficientnet_b0_webcam_gesture_best.pth"
)

HISTORY_PATH = (
    RESULT_DIR
    / "phase5m_webcam_training_history.csv"
)

METRICS_PATH = (
    RESULT_DIR
    / "phase5m_webcam_test_metrics.json"
)

CLASS_REPORT_PATH = (
    RESULT_DIR
    / "phase5m_webcam_classification_report.csv"
)

CONFUSION_MATRIX_PATH = (
    RESULT_DIR
    / "phase5m_webcam_confusion_matrix.csv"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "phase5m_webcam_training_summary.json"
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 5M — WEBCAM GESTURE CLASSIFIER TRAINING")
print("=" * 70)

print(f"\nProject root : {PROJECT_ROOT}")
print(f"Dataset      : {DATASET_DIR}")
print(f"Device       : {DEVICE}")

if torch.cuda.is_available():
    print(
        f"GPU          : "
        f"{torch.cuda.get_device_name(0)}"
    )
else:
    print("GPU          : Not available — using CPU")


# ============================================================
# VERIFY DATASET
# ============================================================

print("\n--- DATASET CHECK ---")

for split_dir in [
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
]:

    if not split_dir.exists():

        print(
            f"\nERROR: Missing directory:"
            f"\n{split_dir}"
        )

        raise SystemExit(1)


for class_name in CLASS_NAMES:

    for split_name, split_dir in [
        ("train", TRAIN_DIR),
        ("validation", VAL_DIR),
        ("test", TEST_DIR),
    ]:

        class_dir = split_dir / class_name

        if not class_dir.exists():

            print(
                f"\nERROR: Missing class directory:"
                f"\n{class_dir}"
            )

            raise SystemExit(1)


# ============================================================
# TRANSFORMS
# ============================================================

# IMPORTANT:
# No horizontal flip is used because:
#
# left  != right
#
# Horizontal flipping could create incorrect labels.

train_transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomRotation(
        degrees=10
    ),

    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10,
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406,
        ],
        std=[
            0.229,
            0.224,
            0.225,
        ],
    ),
])


eval_transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406,
        ],
        std=[
            0.229,
            0.224,
            0.225,
        ],
    ),
])


# ============================================================
# DATASETS
# ============================================================

print("\n--- LOADING DATASETS ---")

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=eval_transform
)

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=eval_transform
)


# ============================================================
# VERIFY CLASS MAPPING
# ============================================================

print("\n--- CLASS MAPPING ---")

print(
    "Dataset class mapping:"
)

for index, class_name in enumerate(
    train_dataset.classes
):

    print(
        f"{index} -> {class_name}"
    )


if train_dataset.classes != CLASS_NAMES:

    print(
        "\nWARNING: Expected class ordering:"
    )

    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        print(
            f"{index} -> {class_name}"
        )


# ============================================================
# DATASET COUNTS
# ============================================================

print("\n--- DATASET COUNTS ---")

print(
    f"Train      : "
    f"{len(train_dataset)}"
)

print(
    f"Validation : "
    f"{len(val_dataset)}"
)

print(
    f"Test       : "
    f"{len(test_dataset)}"
)

print(
    f"Total      : "
    f"{len(train_dataset) + len(val_dataset) + len(test_dataset)}"
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)


print("\n--- DATALOADER COUNTS ---")

print(
    f"Train batches      : "
    f"{len(train_loader)}"
)

print(
    f"Validation batches : "
    f"{len(val_loader)}"
)

print(
    f"Test batches       : "
    f"{len(test_loader)}"
)


# ============================================================
# MODEL
# ============================================================

print("\n--- LOADING EFFICIENTNET-B0 ---")

weights = (
    models.EfficientNet_B0_Weights.DEFAULT
)

model = models.efficientnet_b0(
    weights=weights
)

# Replace ImageNet classifier
# with our 9 gesture classes.

in_features = (
    model.classifier[1].in_features
)

model.classifier[1] = nn.Linear(
    in_features,
    NUM_CLASSES
)

model = model.to(DEVICE)

print(
    f"Classifier output classes: "
    f"{NUM_CLASSES}"
)


# ============================================================
# LOSS / OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


# ============================================================
# TRAINING FUNCTIONS
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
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

        outputs = model(images)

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

        predictions = (
            outputs.argmax(dim=1)
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return epoch_loss, epoch_accuracy


def evaluate(
    model,
    loader,
    criterion,
    device,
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

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = (
                outputs.argmax(dim=1)
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return (
        epoch_loss,
        epoch_accuracy,
        np.array(all_labels),
        np.array(all_predictions),
    )


# ============================================================
# TRAINING LOOP
# ============================================================

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

history = []

best_val_accuracy = -1.0
best_epoch = 0

best_state = None

epochs_without_improvement = 0

training_start = time.time()


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    epoch_start = time.time()

    train_loss, train_accuracy = (
        train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE,
        )
    )

    (
        val_loss,
        val_accuracy,
        _,
        _,
    ) = evaluate(
        model,
        val_loader,
        criterion,
        DEVICE,
    )

    epoch_time = (
        time.time()
        - epoch_start
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy":
            train_accuracy,
        "val_loss": val_loss,
        "val_accuracy":
            val_accuracy,
        "epoch_seconds":
            epoch_time,
    })

    print(
        f"\nEpoch {epoch:02d}/{MAX_EPOCHS}"
    )

    print(
        f"Train Loss: "
        f"{train_loss:.4f}"
    )

    print(
        f"Train Acc : "
        f"{train_accuracy * 100:.2f}%"
    )

    print(
        f"Val Loss  : "
        f"{val_loss:.4f}"
    )

    print(
        f"Val Acc   : "
        f"{val_accuracy * 100:.2f}%"
    )

    print(
        f"Time      : "
        f"{epoch_time:.2f}s"
    )


    # --------------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch

        best_state = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "class_names":
                    CLASS_NAMES,

                "image_size":
                    IMAGE_SIZE,

                "architecture":
                    "EfficientNet-B0",

                "dataset":
                    "webcam_gestures_split",

                "phase":
                    "5M",

                "best_validation_accuracy":
                    best_val_accuracy,

                "best_epoch":
                    best_epoch,
            },
            BEST_MODEL_PATH,
        )

        epochs_without_improvement = 0

        print(
            ">>> New best model saved."
        )

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement "
            f"({epochs_without_improvement}/"
            f"{EARLY_STOPPING_PATIENCE})"
        )


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        print(
            "\nEarly stopping triggered."
        )

        break


training_seconds = (
    time.time()
    - training_start
)


# ============================================================
# RESTORE BEST MODEL
# ============================================================

if best_state is None:

    print(
        "\nERROR: No best model state."
    )

    raise SystemExit(1)

model.load_state_dict(
    best_state
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

(
    test_loss,
    test_accuracy,
    test_labels,
    test_predictions,
) = evaluate(
    model,
    test_loader,
    criterion,
    DEVICE,
)


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

precision, recall, f1, support = (
    precision_recall_fscore_support(
        test_labels,
        test_predictions,
        labels=list(
            range(NUM_CLASSES)
        ),
        zero_division=0,
    )
)

macro_precision = precision.mean()
macro_recall = recall.mean()
macro_f1 = f1.mean()

weighted_precision, weighted_recall, weighted_f1, _ = (
    precision_recall_fscore_support(
        test_labels,
        test_predictions,
        average="weighted",
        zero_division=0,
    )
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    test_labels,
    test_predictions,
    labels=list(
        range(NUM_CLASSES)
    ),
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(
    report
).transpose()

report_df.to_csv(
    CLASS_REPORT_PATH
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    test_labels,
    test_predictions,
    labels=list(
        range(NUM_CLASSES)
    ),
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
)

cm_df.to_csv(
    CONFUSION_MATRIX_PATH
)


# ============================================================
# PRINT RESULTS
# ============================================================

print(
    f"\nBest validation accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)

print(
    f"Best epoch: "
    f"{best_epoch}"
)

print(
    f"Test loss: "
    f"{test_loss:.4f}"
)

print(
    f"Test accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Macro precision: "
    f"{macro_precision * 100:.2f}%"
)

print(
    f"Macro recall: "
    f"{macro_recall * 100:.2f}%"
)

print(
    f"Macro F1: "
    f"{macro_f1 * 100:.2f}%"
)

print(
    f"Weighted precision: "
    f"{weighted_precision * 100:.2f}%"
)

print(
    f"Weighted recall: "
    f"{weighted_recall * 100:.2f}%"
)

print(
    f"Weighted F1: "
    f"{weighted_f1 * 100:.2f}%"
)


# ============================================================
# PER-CLASS RESULTS
# ============================================================

print("\n--- PER-CLASS RESULTS ---")

for index, class_name in enumerate(
    CLASS_NAMES
):

    print(
        f"{class_name:<15} "
        f"Precision={precision[index] * 100:6.2f}% "
        f"Recall={recall[index] * 100:6.2f}% "
        f"F1={f1[index] * 100:6.2f}% "
        f"Support={support[index]}"
    )


# ============================================================
# SAVE METRICS
# ============================================================

metrics = {

    "phase": "5M",

    "architecture":
        "EfficientNet-B0",

    "dataset":
        "webcam_gestures_split",

    "classes":
        CLASS_NAMES,

    "device":
        str(DEVICE),

    "train_images":
        len(train_dataset),

    "validation_images":
        len(val_dataset),

    "test_images":
        len(test_dataset),

    "best_epoch":
        best_epoch,

    "best_validation_accuracy":
        float(best_val_accuracy),

    "test_loss":
        float(test_loss),

    "test_accuracy":
        float(test_accuracy),

    "macro_precision":
        float(macro_precision),

    "macro_recall":
        float(macro_recall),

    "macro_f1":
        float(macro_f1),

    "weighted_precision":
        float(weighted_precision),

    "weighted_recall":
        float(weighted_recall),

    "weighted_f1":
        float(weighted_f1),

    "training_seconds":
        training_seconds,

    "best_model":
        str(BEST_MODEL_PATH),
}


with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# ============================================================
# SUMMARY
# ============================================================

summary = {

    "phase": "5M",

    "result": "PASS",

    "architecture":
        "EfficientNet-B0",

    "dataset":
        str(DATASET_DIR),

    "split_strategy":
        "Temporal block split",

    "train_images":
        len(train_dataset),

    "validation_images":
        len(val_dataset),

    "test_images":
        len(test_dataset),

    "best_epoch":
        best_epoch,

    "best_validation_accuracy":
        float(best_val_accuracy),

    "test_accuracy":
        float(test_accuracy),

    "macro_precision":
        float(macro_precision),

    "macro_recall":
        float(macro_recall),

    "macro_f1":
        float(macro_f1),

    "weighted_precision":
        float(weighted_precision),

    "weighted_recall":
        float(weighted_recall),

    "weighted_f1":
        float(weighted_f1),

    "training_seconds":
        training_seconds,

    "best_model":
        str(BEST_MODEL_PATH),

    "history":
        str(HISTORY_PATH),

    "test_metrics":
        str(METRICS_PATH),

    "classification_report":
        str(CLASS_REPORT_PATH),

    "confusion_matrix":
        str(CONFUSION_MATRIX_PATH),
}


with open(
    SUMMARY_PATH,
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

print("\n" + "=" * 70)
print("PHASE 5M COMPLETE")
print("=" * 70)

print(
    f"\nBest model:"
    f"\n{BEST_MODEL_PATH}"
)

print(
    f"\nTraining history:"
    f"\n{HISTORY_PATH}"
)

print(
    f"\nTest metrics:"
    f"\n{METRICS_PATH}"
)

print(
    f"\nClassification report:"
    f"\n{CLASS_REPORT_PATH}"
)

print(
    f"\nConfusion matrix:"
    f"\n{CONFUSION_MATRIX_PATH}"
)

print(
    f"\nSummary:"
    f"\n{SUMMARY_PATH}"
)

print("\nRaw webcam dataset was NOT modified.")

print("=" * 70)