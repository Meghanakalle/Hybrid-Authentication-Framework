"""
Phase 5Q.8 - Controlled Live BiLSTM Gesture Validation

Purpose:
    Formal live validation with explicit ground-truth labels.
    Each trial:
      1. Ground-truth gesture is shown.
      2. SPACE starts a fresh 30-frame sequence.
      3. Exactly 30 new webcam features are extracted.
      4. Exactly one BiLSTM prediction is made.
      5. Result is logged as correct/incorrect.

Important:
    - This script does NOT retrain or modify either model.
    - It does NOT use sklearn.
    - It uses the same ROI/preprocessing/model pipeline as Phase 5Q.7.
    - The resulting accuracy represents this controlled recording session,
      not independent-session/generalization accuracy.
"""

from pathlib import Path
import csv
import json
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GESTURE_MODEL_PATH = (
    PROJECT_ROOT / "models" / "gesture"
    / "efficientnet_b0_webcam_gesture_best.pth"
)

BILSTM_MODEL_PATH = (
    PROJECT_ROOT / "models" / "gesture"
    / "bilstm_temporal_gesture_best.pth"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "gesture"
REPORTS_DIR = PROJECT_ROOT / "reports" / "phase5"

CSV_PATH = RESULTS_DIR / "phase5q8_live_validation.csv"
JSON_PATH = REPORTS_DIR / "phase5q8_live_validation_summary.json"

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

GESTURE_KEYS = {
    ord("1"): "anticlockwise",
    ord("2"): "backward",
    ord("3"): "clockwise",
    ord("4"): "down",
    ord("5"): "forward",
    ord("6"): "left",
    ord("7"): "right",
    ord("8"): "up",
    ord("9"): "wave",
}

N_TRIALS_PER_GESTURE = 5

SEQUENCE_LENGTH = 30
FEATURE_DIM = 1280

ROI_X1 = 0.15
ROI_X2 = 0.85
ROI_Y1 = 0.10
ROI_Y2 = 0.90

IMG_SIZE = 224

DEVICE = torch.device("cpu")


# ============================================================
# BILSTM MODEL
# ============================================================

class BiLSTMGestureClassifier(nn.Module):
    def __init__(
        self,
        input_size=1280,
        hidden_size=128,
        num_layers=2,
        num_classes=9,
        dropout=0.30,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Match the Phase 5Q.6B checkpoint parameter names.
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        output, _ = self.lstm(x)

        # Use the final temporal feature.
        final_feature = output[:, -1, :]

        logits = self.classifier(final_feature)
        return logits


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_state_dict_flexibly(path):
    checkpoint = torch.load(path, map_location=DEVICE)

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]

        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]

        if "model" in checkpoint and isinstance(checkpoint["model"], dict):
            return checkpoint["model"]

    return checkpoint


def load_gesture_feature_extractor():
    print("\n[1/4] Loading EfficientNet-B0 feature extractor...")

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(GESTURES),
    )

    state_dict = load_state_dict_flexibly(GESTURE_MODEL_PATH)

    # Support checkpoints saved with/without "module.".
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value

    model.load_state_dict(cleaned, strict=True)
    model.to(DEVICE)
    model.eval()

    feature_extractor = nn.Sequential(
        model.features,
        model.avgpool,
        nn.Flatten(),
    ).to(DEVICE)

    feature_extractor.eval()

    print("    Gesture model loaded: PASS")
    print("    Feature dimension: 1280")

    return feature_extractor


def load_bilstm():
    print("\n[2/4] Loading BiLSTM temporal classifier...")

    model = BiLSTMGestureClassifier(
        input_size=FEATURE_DIM,
        hidden_size=128,
        num_layers=2,
        num_classes=len(GESTURES),
        dropout=0.30,
    )

    state_dict = load_state_dict_flexibly(BILSTM_MODEL_PATH)

    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value

    model.load_state_dict(cleaned, strict=True)
    model.to(DEVICE)
    model.eval()

    print("    BiLSTM model loaded: PASS")

    return model


# ============================================================
# PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def extract_feature(frame_bgr, feature_extractor):
    height, width = frame_bgr.shape[:2]

    x1 = int(width * ROI_X1)
    x2 = int(width * ROI_X2)
    y1 = int(height * ROI_Y1)
    y2 = int(height * ROI_Y2)

    roi = frame_bgr[y1:y2, x1:x2]

    if roi.size == 0:
        raise ValueError("ROI is empty.")

    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(roi_rgb)

    tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        feature = feature_extractor(tensor)

    feature = feature.squeeze(0).cpu().numpy().astype(np.float32)

    if feature.shape != (FEATURE_DIM,):
        raise ValueError(
            f"Unexpected feature shape: {feature.shape}; "
            f"expected ({FEATURE_DIM},)"
        )

    return feature, (x1, y1, x2, y2)


# ============================================================
# METRICS WITHOUT SKLEARN
# ============================================================

def safe_divide(a, b):
    return float(a / b) if b != 0 else 0.0


def calculate_metrics(ground_truths, predictions):
    n_classes = len(GESTURES)
    class_to_idx = {name: i for i, name in enumerate(GESTURES)}

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    for gt, pred in zip(ground_truths, predictions):
        cm[class_to_idx[gt], class_to_idx[pred]] += 1

    per_class = {}

    precisions = []
    recalls = []
    f1s = []

    for i, gesture in enumerate(GESTURES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)

        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        class_total = int(cm[i, :].sum())
        class_accuracy = safe_divide(tp, class_total)

        per_class[gesture] = {
            "support": class_total,
            "correct": tp,
            "accuracy": class_accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    total = int(cm.sum())
    correct = int(np.trace(cm))

    return {
        "overall_accuracy": safe_divide(correct, total),
        "correct_trials": correct,
        "total_trials": total,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 5Q.8 - CONTROLLED LIVE BiLSTM GESTURE VALIDATION")
    print("=" * 72)

    print("\nDevice:", DEVICE)
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Feature dimension:", FEATURE_DIM)
    print("Trials per gesture:", N_TRIALS_PER_GESTURE)
    print("Total planned trials:", len(GESTURES) * N_TRIALS_PER_GESTURE)

    print("\nGesture key mapping:")
    for key, gesture in GESTURE_KEYS.items():
        print(f"    {chr(key)} -> {gesture}")

    print("\nControls:")
    print("    1-9 : select the ground-truth gesture")
    print("    SPACE : start exactly one 30-frame trial")
    print("    R : reset current trial")
    print("    Q : quit")
    print("\nIMPORTANT:")
    print("    Perform ONLY the displayed ground-truth gesture.")
    print("    Do not start collection until you are ready.")

    feature_extractor = load_gesture_feature_extractor()
    bilstm = load_bilstm()

    print("\n[3/4] Opening webcam...")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check camera permissions/device index."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("    Webcam opened: PASS")

    # Trial state
    selected_ground_truth = None
    sequence_buffer = []
    collecting = False
    result_message = ""
    result_until = 0.0

    # These are the official evaluation records.
    records = []

    trial_number = 0
    next_trial_number = 1

    total_planned = len(GESTURES) * N_TRIALS_PER_GESTURE

    # Fixed order: 5 trials for each gesture.
    planned_trials = []
    for gesture in GESTURES:
        for repetition in range(1, N_TRIALS_PER_GESTURE + 1):
            planned_trials.append((gesture, repetition))

    planned_index = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("ERROR: Failed to read webcam frame.")
                break

            display = frame.copy()

            height, width = frame.shape[:2]

            x1 = int(width * ROI_X1)
            x2 = int(width * ROI_X2)
            y1 = int(height * ROI_Y1)
            y2 = int(height * ROI_Y2)

            # Draw ROI.
            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                2,
            )

            if planned_index < total_planned:
                current_gt, current_rep = planned_trials[planned_index]

                cv2.putText(
                    display,
                    f"Trial {planned_index + 1}/{total_planned}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    display,
                    f"GROUND TRUTH: {current_gt}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    display,
                    f"Repetition: {current_rep}/{N_TRIALS_PER_GESTURE}",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

            if not collecting:
                if selected_ground_truth is None:
                    status = "READY - SPACE starts the displayed trial"
                else:
                    status = (
                        f"READY - GT: {selected_ground_truth} - "
                        f"SPACE to collect"
                    )

                cv2.putText(
                    display,
                    status,
                    (20, height - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 255),
                    2,
                )

            else:
                cv2.putText(
                    display,
                    f"COLLECTING: {len(sequence_buffer)}/{SEQUENCE_LENGTH}",
                    (20, height - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

                # Extract exactly one feature from this fresh frame.
                try:
                    feature, _ = extract_feature(
                        frame,
                        feature_extractor,
                    )
                    sequence_buffer.append(feature)
                except Exception as exc:
                    print("Feature extraction error:", exc)

                # Exactly one prediction after exactly 30 features.
                if len(sequence_buffer) == SEQUENCE_LENGTH:
                    sequence = np.stack(
                        sequence_buffer,
                        axis=0,
                    ).astype(np.float32)

                    sequence_tensor = (
                        torch.from_numpy(sequence)
                        .unsqueeze(0)
                        .to(DEVICE)
                    )

                    with torch.no_grad():
                        logits = bilstm(sequence_tensor)
                        probabilities = torch.softmax(logits, dim=1)
                        confidence, predicted_index = torch.max(
                            probabilities,
                            dim=1,
                        )

                    predicted_gesture = GESTURES[
                        int(predicted_index.item())
                    ]
                    confidence_value = float(confidence.item())

                    correct = (
                        predicted_gesture == selected_ground_truth
                    )

                    trial_number += 1

                    records.append({
                        "trial_id": trial_number,
                        "ground_truth": selected_ground_truth,
                        "prediction": predicted_gesture,
                        "confidence": confidence_value,
                        "correct": int(correct),
                        "feature_count": len(sequence_buffer),
                    })

                    result_message = (
                        f"GT: {selected_ground_truth} | "
                        f"PRED: {predicted_gesture} | "
                        f"CONF: {confidence_value * 100:.2f}% | "
                        f"{'CORRECT' if correct else 'WRONG'}"
                    )

                    print(
                        f"\nTrial {trial_number}: "
                        f"GT={selected_ground_truth}, "
                        f"Pred={predicted_gesture}, "
                        f"Conf={confidence_value * 100:.2f}%, "
                        f"Correct={correct}"
                    )

                    # Stop collection immediately.
                    collecting = False
                    sequence_buffer = []
                    result_until = time.time() + 2.0

                    # Advance automatically to next planned trial.
                    planned_index += 1
                    selected_ground_truth = None

            # Show latest result.
            if result_message and time.time() < result_until:
                cv2.putText(
                    display,
                    result_message,
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 255),
                    2,
                )

            elif result_message and not collecting:
                # Keep the last result visible until next trial starts.
                cv2.putText(
                    display,
                    result_message,
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow(
                "Phase 5Q.8 - Controlled Live BiLSTM Validation",
                display,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nQ pressed. Stopping validation.")
                break

            # Select ground truth only when not collecting.
            if not collecting and key in GESTURE_KEYS:
                if planned_index < total_planned:
                    expected_gt = planned_trials[planned_index][0]
                    chosen = GESTURE_KEYS[key]

                    if chosen != expected_gt:
                        print(
                            f"\nWARNING: Planned ground truth is "
                            f"'{expected_gt}', but you selected '{chosen}'."
                        )
                        print(
                            "Selection ignored. Use the displayed gesture "
                            "or press SPACE without changing it."
                        )
                    else:
                        selected_ground_truth = chosen
                        print(
                            f"\nSelected ground truth: "
                            f"{selected_ground_truth}"
                        )

            # Start exactly one fresh trial.
            if key == ord(" "):
                if planned_index >= total_planned:
                    print("\nAll planned trials are complete.")
                    break

                expected_gt = planned_trials[planned_index][0]

                if selected_ground_truth is None:
                    # Automatically use the displayed ground truth.
                    selected_ground_truth = expected_gt

                if selected_ground_truth != expected_gt:
                    print(
                        f"\nCannot start. Expected ground truth: "
                        f"{expected_gt}"
                    )
                else:
                    sequence_buffer = []
                    collecting = True
                    result_message = ""

                    print(
                        f"\nSTARTING trial {planned_index + 1}/"
                        f"{total_planned}: "
                        f"GT={selected_ground_truth}"
                    )

            # Reset current collection.
            if key == ord("r"):
                sequence_buffer = []
                collecting = False
                selected_ground_truth = None
                result_message = ""
                print("\nCurrent trial reset.")

            # End after all trials.
            if planned_index >= total_planned and not collecting:
                print("\nAll planned trials completed.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    # ========================================================
    # SAVE RAW TRIAL RESULTS
    # ========================================================

    print("\n[4/4] Saving validation results...")

    fieldnames = [
        "trial_id",
        "ground_truth",
        "prediction",
        "confidence",
        "correct",
        "feature_count",
    ]

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # ========================================================
    # CALCULATE METRICS
    # ========================================================

    ground_truths = [
        row["ground_truth"]
        for row in records
    ]

    predictions = [
        row["prediction"]
        for row in records
    ]

    metrics = calculate_metrics(
        ground_truths,
        predictions,
    )

    confidences = [
        float(row["confidence"])
        for row in records
    ]

    summary = {
        "phase": "5Q.8",
        "description": "Controlled live BiLSTM gesture validation",
        "device": str(DEVICE),
        "sequence_length": SEQUENCE_LENGTH,
        "feature_dimension": FEATURE_DIM,
        "trials_per_gesture": N_TRIALS_PER_GESTURE,
        "planned_trials": total_planned,
        "completed_trials": len(records),
        "overall_accuracy": metrics["overall_accuracy"],
        "correct_trials": metrics["correct_trials"],
        "total_trials": metrics["total_trials"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "average_confidence": (
            float(np.mean(confidences))
            if confidences else 0.0
        ),
        "minimum_confidence": (
            float(np.min(confidences))
            if confidences else 0.0
        ),
        "maximum_confidence": (
            float(np.max(confidences))
            if confidences else 0.0
        ),
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "gesture_order": GESTURES,
        "model_paths": {
            "gesture_feature_extractor": str(
                GESTURE_MODEL_PATH
            ),
            "bilstm": str(BILSTM_MODEL_PATH),
        },
        "evaluation_note": (
            "Controlled live validation from a webcam session. "
            "This is not an independent-session or real-world "
            "generalization estimate."
        ),
    }

    with open(
        JSON_PATH,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
        )

    # ========================================================
    # PRINT FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 72)
    print("PHASE 5Q.8 VALIDATION SUMMARY")
    print("=" * 72)

    print(
        f"Completed trials : "
        f"{len(records)}/{total_planned}"
    )

    if records:
        print(
            f"Correct trials   : "
            f"{metrics['correct_trials']}/{metrics['total_trials']}"
        )

        print(
            f"Live accuracy    : "
            f"{metrics['overall_accuracy'] * 100:.2f}%"
        )

        print(
            f"Macro precision  : "
            f"{metrics['macro_precision'] * 100:.2f}%"
        )

        print(
            f"Macro recall     : "
            f"{metrics['macro_recall'] * 100:.2f}%"
        )

        print(
            f"Macro F1         : "
            f"{metrics['macro_f1'] * 100:.2f}%"
        )

        print(
            f"Avg confidence   : "
            f"{summary['average_confidence'] * 100:.2f}%"
        )

        print("\nPer-class results:")

        for gesture in GESTURES:
            item = metrics["per_class"][gesture]

            print(
                f"  {gesture:14s} | "
                f"support={item['support']:2d} | "
                f"acc={item['accuracy'] * 100:6.2f}% | "
                f"precision={item['precision'] * 100:6.2f}% | "
                f"recall={item['recall'] * 100:6.2f}% | "
                f"F1={item['f1'] * 100:6.2f}%"
            )

        print("\nConfusion matrix:")
        print("Rows = Ground Truth")
        print("Cols = Prediction")
        print("Gesture order:", GESTURES)
        print(np.array(metrics["confusion_matrix"]))

    else:
        print("No completed trials were recorded.")

    print("\nCSV saved to:")
    print(CSV_PATH)

    print("\nJSON saved to:")
    print(JSON_PATH)

    print("\nRaw datasets and trained models were not modified.")

    print("\nPhase 5Q.8 finished.")
    print("=" * 72)


if __name__ == "__main__":
    main()

