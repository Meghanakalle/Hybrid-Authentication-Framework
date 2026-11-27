"""
Phase 5Q.9 - Targeted Left/Up Live Validation

Purpose:
    Evaluate the two weakest gestures identified in Phase 5Q.8:
      - left
      - up

Protocol:
    - 10 trials per gesture (20 total).
    - Fixed order: 10 LEFT trials, then 10 UP trials.
    - Every trial uses exactly 30 fresh webcam frames.
    - Exactly one prediction is made per trial.
    - Ground truth is assigned automatically from the planned trial order.
    - No training or model updates are performed.
    - No sklearn dependency.

Controls:
    SPACE: start the currently displayed trial
    R: cancel/reset the current collection
    Q: quit and save the completed trials

Important:
    Perform the displayed gesture consistently during all 30 captured frames.
    Keep camera, lighting, distance, ROI and preprocessing unchanged from Q.8.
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

CSV_PATH = RESULTS_DIR / "phase5q9_left_up_validation.csv"
JSON_PATH = REPORTS_DIR / "phase5q9_left_up_validation_summary.json"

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

TARGET_GESTURES = ["left", "up"]
TRIALS_PER_GESTURE = 10
SEQUENCE_LENGTH = 30
FEATURE_DIM = 1280
IMG_SIZE = 224

ROI_X1 = 0.15
ROI_X2 = 0.85
ROI_Y1 = 0.10
ROI_Y2 = 0.90

DEVICE = torch.device("cpu")


# ============================================================
# MODEL DEFINITIONS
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
        # Must match Phase 5Q.6B checkpoint keys:
        # classifier.weight and classifier.bias.
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    
    def forward(self, x):
        output, (hidden, cell) = self.lstm(x)
        # Match the representation used during training.
        forward_last = hidden[-2]
        backward_last = hidden[-1]

        temporal_representation = torch.cat(
            [forward_last, backward_last],
            dim=1
        )

        return self.classifier(temporal_representation)



def load_state_dict_flexibly(path):
    checkpoint = torch.load(path, map_location=DEVICE)

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
            checkpoint = checkpoint["model"]

    cleaned = {}
    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value
    return cleaned


def load_feature_extractor():
    print("\n[1/3] Loading EfficientNet-B0 feature extractor...")
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(GESTURES),
    )
    model.load_state_dict(
        load_state_dict_flexibly(GESTURE_MODEL_PATH),
        strict=True,
    )
    model.to(DEVICE).eval()

    extractor = nn.Sequential(
        model.features,
        model.avgpool,
        nn.Flatten(),
    ).to(DEVICE).eval()

    print("    EfficientNet checkpoint loaded: PASS")
    return extractor


def load_bilstm():
    print("\n[2/3] Loading BiLSTM classifier...")
    model = BiLSTMGestureClassifier()
    model.load_state_dict(
        load_state_dict_flexibly(BILSTM_MODEL_PATH),
        strict=True,
    )
    model.to(DEVICE).eval()
    print("    BiLSTM checkpoint loaded: PASS")
    return model


TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def extract_feature(frame, extractor):
    height, width = frame.shape[:2]
    x1 = int(width * ROI_X1)
    x2 = int(width * ROI_X2)
    y1 = int(height * ROI_Y1)
    y2 = int(height * ROI_Y2)

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        raise ValueError("Empty ROI.")

    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    tensor = TRANSFORM(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        feature = extractor(tensor)

    feature = feature.squeeze(0).cpu().numpy().astype(np.float32)
    if feature.shape != (FEATURE_DIM,):
        raise ValueError(f"Expected ({FEATURE_DIM},), got {feature.shape}")

    return feature


def div(a, b):
    return float(a / b) if b else 0.0


def calculate_metrics(records):
    labels = TARGET_GESTURES
    cm = np.zeros((len(labels), len(GESTURES)), dtype=np.int64)
    target_index = {label: i for i, label in enumerate(labels)}
    all_index = {label: i for i, label in enumerate(GESTURES)}

    for row in records:
        cm[target_index[row["ground_truth"]], all_index[row["prediction"]]] += 1

    per_class = {}
    precisions, recalls, f1s = [], [], []

    for gesture in labels:
        row_idx = target_index[gesture]
        col_idx = all_index[gesture]
        tp = int(cm[row_idx, col_idx])
        support = int(cm[row_idx, :].sum())
        fp = int(sum(cm[:, col_idx]) - tp)
        fn = support - tp

        precision = div(tp, tp + fp)
        recall = div(tp, support)
        f1 = div(2 * precision * recall, precision + recall)

        per_class[gesture] = {
            "support": support,
            "correct": tp,
            "accuracy": recall,
            "precision_within_target_test": precision,
            "recall": recall,
            "f1": f1,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    total = len(records)
    correct = sum(row["correct"] for row in records)

    return {
        "total_trials": total,
        "correct_trials": int(correct),
        "overall_accuracy": div(correct, total),
        "macro_precision_over_target_classes": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": {
            "rows_ground_truth": labels,
            "columns_prediction": GESTURES,
            "values": cm.tolist(),
        },
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    planned_trials = []
    for gesture in TARGET_GESTURES:
        for repetition in range(1, TRIALS_PER_GESTURE + 1):
            planned_trials.append((gesture, repetition))

    total_planned = len(planned_trials)

    print("=" * 72)
    print("PHASE 5Q.9 - TARGETED LEFT/UP LIVE VALIDATION")
    print("=" * 72)
    print("Device:", DEVICE)
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Feature dimension:", FEATURE_DIM)
    print("Trials: 10 LEFT + 10 UP =", total_planned)
    print("\nProtocol:")
    print("  - Perform only the displayed gesture.")
    print("  - Keep performing it consistently through all 30 frames.")
    print("  - Do not switch gestures during collection.")
    print("\nControls:")
    print("  SPACE = start one fresh trial")
    print("  R     = cancel/reset current trial")
    print("  Q     = quit and save completed trials")

    extractor = load_feature_extractor()
    bilstm = load_bilstm()

    print("\n[3/3] Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("    Webcam opened: PASS")

    records = []
    planned_index = 0
    sequence_buffer = []
    collecting = False
    latest_result = ""
    result_until = 0.0

    try:
        while planned_index < total_planned:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Failed to read webcam frame.")
                break

            display = frame.copy()
            height, width = frame.shape[:2]
            x1 = int(width * ROI_X1)
            x2 = int(width * ROI_X2)
            y1 = int(height * ROI_Y1)
            y2 = int(height * ROI_Y2)
            cv2.rectangle(display, (x1, y1), (x2, y2), (255, 255, 255), 2)

            gesture, repetition = planned_trials[planned_index]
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
                f"GROUND TRUTH: {gesture.upper()}",
                (20, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                display,
                f"Repetition: {repetition}/{TRIALS_PER_GESTURE}",
                (20, 108),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            if collecting:
                cv2.putText(
                    display,
                    f"COLLECTING {len(sequence_buffer)}/{SEQUENCE_LENGTH}",
                    (20, height - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                try:
                    sequence_buffer.append(extract_feature(frame, extractor))
                except Exception as exc:
                    print("Feature extraction error:", exc)

                if len(sequence_buffer) == SEQUENCE_LENGTH:
                    sequence = np.stack(sequence_buffer).astype(np.float32)
                    tensor = torch.from_numpy(sequence).unsqueeze(0).to(DEVICE)

                    with torch.no_grad():
                        logits = bilstm(tensor)
                        probabilities = torch.softmax(logits, dim=1)
                        confidence, predicted_idx = probabilities.max(dim=1)

                    prediction = GESTURES[int(predicted_idx.item())]
                    confidence_value = float(confidence.item())
                    is_correct = prediction == gesture

                    record = {
                        "trial_id": len(records) + 1,
                        "ground_truth": gesture,
                        "prediction": prediction,
                        "confidence": confidence_value,
                        "correct": int(is_correct),
                        "feature_count": len(sequence_buffer),
                    }
                    records.append(record)

                    latest_result = (
                        f"GT={gesture} PRED={prediction} "
                        f"CONF={confidence_value * 100:.2f}% "
                        f"{'CORRECT' if is_correct else 'WRONG'}"
                    )
                    result_until = time.time() + 2.0

                    print(
                        f"\nTrial {record['trial_id']}: "
                        f"GT={gesture}, Pred={prediction}, "
                        f"Conf={confidence_value * 100:.2f}%, "
                        f"Correct={bool(is_correct)}"
                    )

                    collecting = False
                    sequence_buffer = []
                    planned_index += 1

            else:
                cv2.putText(
                    display,
                    "READY - SPACE to start this trial",
                    (20, height - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 255),
                    2,
                )

            if latest_result:
                cv2.putText(
                    display,
                    latest_result,
                    (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Phase 5Q.9 - Left/Up Validation", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nQ pressed. Saving completed trials.")
                break

            if key == ord("r"):
                sequence_buffer = []
                collecting = False
                latest_result = ""
                print("\nCurrent trial reset; ground truth remains:", gesture)

            if key == ord(" ") and not collecting:
                sequence_buffer = []
                collecting = True
                latest_result = ""
                print(
                    f"\nSTARTING trial {planned_index + 1}/{total_planned}: "
                    f"GT={gesture}"
                )

    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Save all completed trials, including partial runs.
    fields = [
        "trial_id",
        "ground_truth",
        "prediction",
        "confidence",
        "correct",
        "feature_count",
    ]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    if records:
        metrics = calculate_metrics(records)
        confidences = [float(row["confidence"]) for row in records]
    else:
        metrics = {
            "total_trials": 0,
            "correct_trials": 0,
            "overall_accuracy": 0.0,
            "macro_precision_over_target_classes": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "per_class": {},
            "confusion_matrix": {
                "rows_ground_truth": TARGET_GESTURES,
                "columns_prediction": GESTURES,
                "values": [],
            },
        }
        confidences = []

    summary = {
        "phase": "5Q.9",
        "description": "Targeted controlled live validation for left and up",
        "planned_trials": total_planned,
        "completed_trials": len(records),
        "trials_per_gesture_planned": TRIALS_PER_GESTURE,
        "target_gestures": TARGET_GESTURES,
        "sequence_length": SEQUENCE_LENGTH,
        "feature_dimension": FEATURE_DIM,
        **metrics,
        "average_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "evaluation_note": (
            "Controlled webcam session; only left and up were evaluated. "
            "Not an independent-session or real-world generalization estimate."
        ),
        "models_modified": False,
    }

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("PHASE 5Q.9 SUMMARY")
    print("=" * 72)
    print(f"Completed trials: {len(records)}/{total_planned}")
    if records:
        print(f"Correct trials: {metrics['correct_trials']}/{len(records)}")
        print(f"Accuracy: {metrics['overall_accuracy'] * 100:.2f}%")
        print(
            "Macro precision (target classes): "
            f"{metrics['macro_precision_over_target_classes'] * 100:.2f}%"
        )
        print(f"Macro recall: {metrics['macro_recall'] * 100:.2f}%")
        print(f"Macro F1: {metrics['macro_f1'] * 100:.2f}%")
        print(
            f"Average confidence: "
            f"{summary['average_confidence'] * 100:.2f}%"
        )
        print("\nPer-target results:")
        for gesture in TARGET_GESTURES:
            item = metrics["per_class"][gesture]
            print(
                f"  {gesture:5s} | correct={item['correct']}/"
                f"{item['support']} | accuracy={item['accuracy'] * 100:.2f}% "
                f"| precision={item['precision_within_target_test'] * 100:.2f}% "
                f"| recall={item['recall'] * 100:.2f}% "
                f"| F1={item['f1'] * 100:.2f}%"
            )
    else:
        print("No completed trials recorded.")

    print("\nCSV:", CSV_PATH)
    print("JSON:", JSON_PATH)
    print("Models and raw datasets were not modified.")
    print("Phase 5Q.9 finished.")


if __name__ == "__main__":
    main()
