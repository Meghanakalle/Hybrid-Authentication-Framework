import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# PHASE 5Q.6B
# BiLSTM TEMPORAL GESTURE CLASSIFIER
#
# Input:
#   30 frames x 1280 EfficientNet-B0 features
#
# Output:
#   9 gesture classes
#
# IMPORTANT:
#   This version does NOT use scikit-learn.
#   All evaluation metrics are calculated manually.
# ============================================================


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = (
    PROJECT_ROOT
    / "results"
    / "gesture"
    / "temporal_features"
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


BEST_MODEL_PATH = (
    MODEL_DIR
    / "bilstm_temporal_gesture_best.pth"
)

HISTORY_PATH = (
    RESULT_DIR
    / "phase5q6b_bilstm_training_history.csv"
)

METRICS_PATH = (
    RESULT_DIR
    / "phase5q6b_bilstm_test_metrics.json"
)

REPORT_PATH = (
    RESULT_DIR
    / "phase5q6b_bilstm_classification_report.csv"
)

CONFUSION_PATH = (
    RESULT_DIR
    / "phase5q6b_bilstm_confusion_matrix.csv"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "phase5q6b_bilstm_training_summary.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

GESTURES = [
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


CLASS_TO_INDEX = {
    gesture: index
    for index, gesture in enumerate(GESTURES)
}


INDEX_TO_CLASS = {
    index: gesture
    for gesture, index in CLASS_TO_INDEX.items()
}


NUM_CLASSES = len(GESTURES)

SEQUENCE_LENGTH = 30
FEATURE_DIM = 1280

BATCH_SIZE = 16

HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.30

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 7

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# DATASET
# ============================================================

class TemporalFeatureDataset(Dataset):

    def __init__(self, feature_root):

        self.samples = []

        feature_root = Path(feature_root)

        for gesture in GESTURES:

            gesture_dir = feature_root / gesture

            if not gesture_dir.exists():
                raise FileNotFoundError(
                    f"Missing feature directory: {gesture_dir}"
                )

            files = sorted(
                gesture_dir.glob("*.npy"),
                key=lambda p: p.name
            )

            for feature_file in files:

                self.samples.append(
                    (
                        feature_file,
                        CLASS_TO_INDEX[gesture]
                    )
                )

        if not self.samples:
            raise RuntimeError(
                f"No feature files found in {feature_root}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        feature_file, label = self.samples[index]

        features = np.load(
            feature_file
        ).astype(np.float32)

        # Expected shape:
        # (30, 1280)

        if features.shape != (
            SEQUENCE_LENGTH,
            FEATURE_DIM
        ):
            raise ValueError(
                f"Invalid feature shape "
                f"{features.shape} in {feature_file}"
            )

        if not np.isfinite(features).all():
            raise ValueError(
                f"Non-finite values found in "
                f"{feature_file}"
            )

        features = torch.from_numpy(
            features
        )

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return features, label


# ============================================================
# BiLSTM MODEL
# ============================================================

class BiLSTMGestureClassifier(nn.Module):

    def __init__(
        self,
        input_size=FEATURE_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x):

        # Input:
        # [batch, 30, 1280]

        output, (hidden, cell) = self.lstm(
            x
        )

        # hidden:
        # [num_layers * 2, batch, hidden_size]

        # Last forward hidden state
        forward_last = hidden[-2]

        # Last backward hidden state
        backward_last = hidden[-1]

        # Combine both directions
        temporal_representation = torch.cat(
            [
                forward_last,
                backward_last
            ],
            dim=1
        )

        temporal_representation = self.dropout(
            temporal_representation
        )

        logits = self.classifier(
            temporal_representation
        )

        return logits


# ============================================================
# METRICS WITHOUT SCIKIT-LEARN
# ============================================================

def calculate_accuracy(
    labels,
    predictions
):

    if len(labels) == 0:
        return 0.0

    correct = sum(
        int(actual == predicted)
        for actual, predicted
        in zip(labels, predictions)
    )

    return correct / len(labels)


def calculate_per_class_metrics(
    labels,
    predictions,
    num_classes
):

    results = {}

    for class_index in range(num_classes):

        true_positive = sum(
            1
            for actual, predicted
            in zip(labels, predictions)
            if actual == class_index
            and predicted == class_index
        )

        false_positive = sum(
            1
            for actual, predicted
            in zip(labels, predictions)
            if actual != class_index
            and predicted == class_index
        )

        false_negative = sum(
            1
            for actual, predicted
            in zip(labels, predictions)
            if actual == class_index
            and predicted != class_index
        )

        support = sum(
            1
            for actual in labels
            if actual == class_index
        )

        # Precision
        if (
            true_positive
            + false_positive
        ) > 0:

            precision = (
                true_positive
                / (
                    true_positive
                    + false_positive
                )
            )

        else:
            precision = 0.0

        # Recall
        if (
            true_positive
            + false_negative
        ) > 0:

            recall = (
                true_positive
                / (
                    true_positive
                    + false_negative
                )
            )

        else:
            recall = 0.0

        # F1
        if (
            precision
            + recall
        ) > 0:

            f1 = (
                2
                * precision
                * recall
                / (
                    precision
                    + recall
                )
            )

        else:
            f1 = 0.0

        results[class_index] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": support
        }

    return results


def calculate_macro_metrics(
    labels,
    predictions,
    num_classes
):

    per_class = calculate_per_class_metrics(
        labels,
        predictions,
        num_classes
    )

    precision = np.mean(
        [
            per_class[i]["precision"]
            for i in range(num_classes)
        ]
    )

    recall = np.mean(
        [
            per_class[i]["recall"]
            for i in range(num_classes)
        ]
    )

    f1 = np.mean(
        [
            per_class[i]["f1-score"]
            for i in range(num_classes)
        ]
    )

    return (
        precision,
        recall,
        f1,
        per_class
    )


def calculate_weighted_metrics(
    per_class,
    total_samples
):

    if total_samples == 0:
        return 0.0, 0.0, 0.0

    weighted_precision = sum(
        per_class[i]["precision"]
        * per_class[i]["support"]
        for i in range(len(per_class))
    ) / total_samples

    weighted_recall = sum(
        per_class[i]["recall"]
        * per_class[i]["support"]
        for i in range(len(per_class))
    ) / total_samples

    weighted_f1 = sum(
        per_class[i]["f1-score"]
        * per_class[i]["support"]
        for i in range(len(per_class))
    ) / total_samples

    return (
        weighted_precision,
        weighted_recall,
        weighted_f1
    )


def calculate_confusion_matrix(
    labels,
    predictions,
    num_classes
):

    matrix = np.zeros(
        (
            num_classes,
            num_classes
        ),
        dtype=int
    )

    for actual, predicted in zip(
        labels,
        predictions
    ):

        matrix[
            actual,
            predicted
        ] += 1

    return matrix


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0

    all_predictions = []
    all_labels = []

    for features, labels in loader:

        features = features.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )

        optimizer.zero_grad()

        logits = model(
            features
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += (
            loss.item()
            * features.size(0)
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
            .tolist()
        )

        all_labels.extend(
            labels.detach()
            .cpu()
            .numpy()
            .tolist()
        )

    average_loss = (
        total_loss
        / len(loader.dataset)
    )

    accuracy = calculate_accuracy(
        all_labels,
        all_predictions
    )

    return (
        average_loss,
        accuracy
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    all_predictions = []
    all_labels = []

    for features, labels in loader:

        features = features.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )

        logits = model(
            features
        )

        loss = criterion(
            logits,
            labels
        )

        total_loss += (
            loss.item()
            * features.size(0)
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        all_predictions.extend(
            predictions
            .cpu()
            .numpy()
            .tolist()
        )

        all_labels.extend(
            labels
            .cpu()
            .numpy()
            .tolist()
        )

    average_loss = (
        total_loss
        / len(loader.dataset)
    )

    accuracy = calculate_accuracy(
        all_labels,
        all_predictions
    )

    return (
        average_loss,
        accuracy,
        all_labels,
        all_predictions
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "PHASE 5Q.6B - "
        "BiLSTM TEMPORAL GESTURE TRAINING"
    )
    print("=" * 70)

    print()

    print(
        f"Feature directory : "
        f"{FEATURE_DIR}"
    )

    print(
        f"Device            : "
        f"{DEVICE}"
    )

    print(
        f"Sequence length   : "
        f"{SEQUENCE_LENGTH}"
    )

    print(
        f"Feature dimension : "
        f"{FEATURE_DIM}"
    )

    print(
        f"Hidden size       : "
        f"{HIDDEN_SIZE}"
    )

    print(
        f"LSTM layers       : "
        f"{NUM_LAYERS}"
    )

    print(
        f"Batch size        : "
        f"{BATCH_SIZE}"
    )

    print(
        f"Learning rate     : "
        f"{LEARNING_RATE}"
    )

    print(
        f"Max epochs        : "
        f"{MAX_EPOCHS}"
    )

    print()

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Create datasets
    # --------------------------------------------------------

    print(
        "Loading temporal feature datasets..."
    )

    train_dataset = TemporalFeatureDataset(
        FEATURE_DIR / "train"
    )

    val_dataset = TemporalFeatureDataset(
        FEATURE_DIR / "val"
    )

    test_dataset = TemporalFeatureDataset(
        FEATURE_DIR / "test"
    )

    print()

    print(
        f"Train sequences : "
        f"{len(train_dataset)}"
    )

    print(
        f"Val sequences   : "
        f"{len(val_dataset)}"
    )

    print(
        f"Test sequences  : "
        f"{len(test_dataset)}"
    )

    # --------------------------------------------------------
    # Expected counts
    # --------------------------------------------------------

    if len(train_dataset) != 189:
        raise RuntimeError(
            "Unexpected training sequence count. "
            f"Expected 189, got {len(train_dataset)}"
        )

    if len(val_dataset) != 36:
        raise RuntimeError(
            "Unexpected validation sequence count. "
            f"Expected 36, got {len(val_dataset)}"
        )

    if len(test_dataset) != 45:
        raise RuntimeError(
            "Unexpected test sequence count. "
            f"Expected 45, got {len(test_dataset)}"
        )

    print(
        "Dataset sequence count check: PASS"
    )

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # --------------------------------------------------------
    # Verify input batch
    # --------------------------------------------------------

    sample_features, sample_labels = next(
        iter(train_loader)
    )

    print()

    print(
        f"Sample batch features: "
        f"{tuple(sample_features.shape)}"
    )

    print(
        f"Sample batch labels  : "
        f"{tuple(sample_labels.shape)}"
    )

    expected_shape = (
        SEQUENCE_LENGTH,
        FEATURE_DIM
    )

    if sample_features.shape[1:] != expected_shape:

        raise RuntimeError(
            "Unexpected input tensor shape. "
            f"Expected (*, {SEQUENCE_LENGTH}, "
            f"{FEATURE_DIM}), "
            f"got {tuple(sample_features.shape)}"
        )

    if not torch.isfinite(
        sample_features
    ).all():

        raise RuntimeError(
            "Non-finite values found "
            "in feature tensor."
        )

    print(
        "Input tensor check: PASS"
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    print()
    print(
        "Creating BiLSTM model..."
    )

    model = BiLSTMGestureClassifier()

    model.to(
        DEVICE
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"Trainable parameters: "
        f"{parameter_count:,}"
    )

    # --------------------------------------------------------
    # Loss and optimizer
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2
        )
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    history = []

    best_val_loss = float(
        "inf"
    )

    best_val_accuracy = 0.0

    best_epoch = 0

    epochs_without_improvement = 0

    training_start = time.time()

    print()
    print("=" * 70)
    print("TRAINING")
    print("=" * 70)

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
                optimizer
            )
        )

        (
            val_loss,
            val_accuracy,
            _,
            _
        ) = evaluate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(
            val_loss
        )

        current_lr = (
            optimizer
            .param_groups[0]["lr"]
        )

        epoch_time = (
            time.time()
            - epoch_start
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "learning_rate": current_lr,
                "epoch_time_seconds": epoch_time
            }
        )

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: "
            f"{train_accuracy * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: "
            f"{val_accuracy * 100:.2f}% | "
            f"LR: {current_lr:.6f} | "
            f"Time: {epoch_time:.2f}s"
        )

        # ----------------------------------------------------
        # Check improvement
        # ----------------------------------------------------

        improved = (
            val_loss < best_val_loss
            or (
                abs(
                    val_loss
                    - best_val_loss
                ) < 1e-8
                and val_accuracy
                > best_val_accuracy
            )
        )

        if improved:

            best_val_loss = (
                val_loss
            )

            best_val_accuracy = (
                val_accuracy
            )

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "class_to_index":
                        CLASS_TO_INDEX,

                    "sequence_length":
                        SEQUENCE_LENGTH,

                    "feature_dimension":
                        FEATURE_DIM,

                    "hidden_size":
                        HIDDEN_SIZE,

                    "num_layers":
                        NUM_LAYERS,

                    "dropout":
                        DROPOUT,

                    "best_val_loss":
                        best_val_loss,

                    "best_val_accuracy":
                        best_val_accuracy,

                    "epoch":
                        epoch
                },
                BEST_MODEL_PATH
            )

            print(
                "  -> Best model saved."
            )

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print()

            print(
                "Early stopping triggered."
            )

            break

    total_training_time = (
        time.time()
        - training_start
    )

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        HISTORY_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Check best model exists
    # --------------------------------------------------------

    if not BEST_MODEL_PATH.exists():

        raise RuntimeError(
            "Best model file was not created."
        )

    # --------------------------------------------------------
    # Load best model
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("BEST MODEL EVALUATION")
    print("=" * 70)

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.to(
        DEVICE
    )

    # --------------------------------------------------------
    # Test evaluation
    # --------------------------------------------------------

    (
        test_loss,
        test_accuracy,
        test_labels,
        test_predictions
    ) = evaluate(
        model,
        test_loader,
        criterion
    )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    (
        macro_precision,
        macro_recall,
        macro_f1,
        per_class_metrics
    ) = calculate_macro_metrics(
        test_labels,
        test_predictions,
        NUM_CLASSES
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1
    ) = calculate_weighted_metrics(
        per_class_metrics,
        len(test_labels)
    )

    # --------------------------------------------------------
    # Print overall results
    # --------------------------------------------------------

    print()

    print(
        f"Best epoch       : "
        f"{best_epoch}"
    )

    print(
        f"Best val loss    : "
        f"{best_val_loss:.6f}"
    )

    print(
        f"Best val accuracy: "
        f"{best_val_accuracy * 100:.2f}%"
    )

    print(
        f"Test loss        : "
        f"{test_loss:.6f}"
    )

    print(
        f"Test accuracy    : "
        f"{test_accuracy * 100:.2f}%"
    )

    print(
        f"Macro precision  : "
        f"{macro_precision * 100:.2f}%"
    )

    print(
        f"Macro recall     : "
        f"{macro_recall * 100:.2f}%"
    )

    print(
        f"Macro F1         : "
        f"{macro_f1 * 100:.2f}%"
    )

    print(
        f"Weighted precision: "
        f"{weighted_precision * 100:.2f}%"
    )

    print(
        f"Weighted recall   : "
        f"{weighted_recall * 100:.2f}%"
    )

    print(
        f"Weighted F1       : "
        f"{weighted_f1 * 100:.2f}%"
    )

    # --------------------------------------------------------
    # Per-class report
    # --------------------------------------------------------

    report_rows = []

    for class_index, gesture in enumerate(
        GESTURES
    ):

        metrics = (
            per_class_metrics[
                class_index
            ]
        )

        report_rows.append(
            {
                "class": gesture,
                "precision":
                    metrics["precision"],
                "recall":
                    metrics["recall"],
                "f1-score":
                    metrics["f1-score"],
                "support":
                    metrics["support"]
            }
        )

    report_df = pd.DataFrame(
        report_rows
    )

    report_df.to_csv(
        REPORT_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    confusion = (
        calculate_confusion_matrix(
            test_labels,
            test_predictions,
            NUM_CLASSES
        )
    )

    confusion_df = pd.DataFrame(
        confusion,
        index=GESTURES,
        columns=GESTURES
    )

    confusion_df.index.name = (
        "Actual"
    )

    confusion_df.to_csv(
        CONFUSION_PATH
    )

    # --------------------------------------------------------
    # Test metrics JSON
    # --------------------------------------------------------

    metrics = {
        "best_epoch": int(
            best_epoch
        ),

        "best_validation_loss":
            float(
                best_val_loss
            ),

        "best_validation_accuracy":
            float(
                best_val_accuracy
            ),

        "test_loss":
            float(
                test_loss
            ),

        "test_accuracy":
            float(
                test_accuracy
            ),

        "macro_precision":
            float(
                macro_precision
            ),

        "macro_recall":
            float(
                macro_recall
            ),

        "macro_f1":
            float(
                macro_f1
            ),

        "weighted_precision":
            float(
                weighted_precision
            ),

        "weighted_recall":
            float(
                weighted_recall
            ),

        "weighted_f1":
            float(
                weighted_f1
            ),

        "test_sequences":
            int(
                len(test_labels)
            )
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # Summary JSON
    # --------------------------------------------------------

    summary = {
        "phase": "5Q.6B",

        "description": (
            "BiLSTM temporal gesture "
            "classifier trained using "
            "EfficientNet-B0 temporal "
            "sequence features."
        ),

        "feature_directory":
            str(FEATURE_DIR),

        "model_output":
            str(BEST_MODEL_PATH),

        "device":
            str(DEVICE),

        "num_classes":
            NUM_CLASSES,

        "classes":
            GESTURES,

        "sequence_length":
            SEQUENCE_LENGTH,

        "feature_dimension":
            FEATURE_DIM,

        "hidden_size":
            HIDDEN_SIZE,

        "num_lstm_layers":
            NUM_LAYERS,

        "dropout":
            DROPOUT,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "max_epochs":
            MAX_EPOCHS,

        "early_stopping_patience":
            EARLY_STOPPING_PATIENCE,

        "train_sequences":
            len(train_dataset),

        "validation_sequences":
            len(val_dataset),

        "test_sequences":
            len(test_dataset),

        "best_epoch":
            best_epoch,

        "best_validation_accuracy":
            float(
                best_val_accuracy
            ),

        "test_accuracy":
            float(
                test_accuracy
            ),

        "macro_precision":
            float(
                macro_precision
            ),

        "macro_recall":
            float(
                macro_recall
            ),

        "macro_f1":
            float(
                macro_f1
            ),

        "weighted_f1":
            float(
                weighted_f1
            ),

        "training_time_seconds":
            float(
                total_training_time
            ),

        "overall_result":
            "PASS"
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PHASE 5Q.6B OUTPUTS")
    print("=" * 70)

    print(
        f"Best model      : "
        f"{BEST_MODEL_PATH}"
    )

    print(
        f"Training history: "
        f"{HISTORY_PATH}"
    )

    print(
        f"Test metrics    : "
        f"{METRICS_PATH}"
    )

    print(
        f"Classification  : "
        f"{REPORT_PATH}"
    )

    print(
        f"Confusion matrix: "
        f"{CONFUSION_PATH}"
    )

    print(
        f"Summary         : "
        f"{SUMMARY_PATH}"
    )

    print()

    print("=" * 70)
    print("OVERALL RESULT: PASS")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()