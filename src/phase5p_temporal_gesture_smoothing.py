import cv2
import torch
import torch.nn as nn
import numpy as np
import time
from pathlib import Path
from collections import Counter, deque
from torchvision import transforms, models


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gesture"
    / "efficientnet_b0_webcam_gesture_best.pth"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "gesture"
REPORTS_DIR = PROJECT_ROOT / "reports" / "phase5"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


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

DEVICE = torch.device("cpu")

IMG_SIZE = 224

# Same ROI used during Phase 5J and Phase 5N
ROI_X1 = 0.15
ROI_X2 = 0.85
ROI_Y1 = 0.10
ROI_Y2 = 0.90

# Temporal smoothing
BUFFER_SIZE = 15

# Confidence threshold
MIN_CONFIDENCE = 0.20

# Number of seconds for the live test
TEST_DURATION = 30


# ============================================================
# MODEL
# ============================================================

def load_model():
    print("=" * 70)
    print("PHASE 5P - TEMPORAL GESTURE SMOOTHING")
    print("=" * 70)

    print(f"Model path: {MODEL_PATH}")
    print(f"Device: {DEVICE}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        NUM_CLASSES
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")
    print(f"Classes: {NUM_CLASSES}")

    return model


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ============================================================
# ROI
# ============================================================

def extract_roi(frame):

    h, w = frame.shape[:2]

    x1 = int(w * ROI_X1)
    x2 = int(w * ROI_X2)

    y1 = int(h * ROI_Y1)
    y2 = int(h * ROI_Y2)

    roi = frame[y1:y2, x1:x2]

    return roi, (x1, y1, x2, y2)


# ============================================================
# SINGLE FRAME PREDICTION
# ============================================================

def predict(model, roi):

    rgb = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2RGB
    )

    tensor = transform(rgb)

    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        output = model(tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]

        confidence, index = torch.max(
            probabilities,
            dim=0
        )

    return (
        CLASS_NAMES[index.item()],
        confidence.item()
    )


# ============================================================
# TEMPORAL SMOOTHING
# ============================================================

def smooth_prediction(prediction_buffer):

    if not prediction_buffer:
        return "none", 0.0

    valid_items = [
        item
        for item in prediction_buffer
        if item[1] >= MIN_CONFIDENCE
    ]

    if not valid_items:
        return "low_confidence", 0.0

    # --------------------------------------------------------
    # Majority voting
    # --------------------------------------------------------

    labels = [
        item[0]
        for item in valid_items
    ]

    counts = Counter(labels)

    majority_label, majority_count = counts.most_common(1)[0]

    # --------------------------------------------------------
    # Confidence-weighted voting
    # --------------------------------------------------------

    weighted_scores = {}

    for label, confidence in valid_items:

        weighted_scores[label] = (
            weighted_scores.get(label, 0.0)
            + confidence
        )

    weighted_label = max(
        weighted_scores,
        key=weighted_scores.get
    )

    weighted_score = weighted_scores[weighted_label]

    # Prefer confidence-weighted prediction.
    # Majority voting is used as a stabilizing reference.
    if weighted_label == majority_label:

        final_label = weighted_label

    else:

        # If the majority is substantially stronger,
        # use majority prediction.
        majority_weight = weighted_scores.get(
            majority_label,
            0.0
        )

        if majority_count >= len(valid_items) * 0.60:

            final_label = majority_label

        elif weighted_score >= majority_weight * 1.15:

            final_label = weighted_label

        else:

            final_label = majority_label

    selected_confidences = [
        confidence
        for label, confidence in valid_items
        if label == final_label
    ]

    final_confidence = (
        float(np.mean(selected_confidences))
        if selected_confidences
        else 0.0
    )

    return final_label, final_confidence


# ============================================================
# MAIN
# ============================================================

def main():

    model = load_model()

    print()
    print("Opening webcam...")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open webcam."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Webcam opened.")
    print()
    print("Instructions:")
    print("1. Position yourself normally.")
    print("2. Keep your hand inside the central ROI.")
    print("3. Press SPACE to start the test.")
    print("4. The system will give a 3-second countdown.")
    print("5. Perform different gestures during the test.")
    print("6. Test duration: 30 seconds.")
    print("7. Press Q to quit early.")
    print()

    # --------------------------------------------------------
    # WAIT FOR SPACE
    # --------------------------------------------------------

    while True:

        ret, frame = cap.read()

        if not ret:
            continue

        roi, coords = extract_roi(frame)

        x1, y1, x2, y2 = coords

        display = frame.copy()

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "Press SPACE to start",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Phase 5P - Temporal Gesture Smoothing",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            break

        if key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return

    # --------------------------------------------------------
    # COUNTDOWN
    # --------------------------------------------------------

    print()
    print("Starting in 3 seconds...")

    countdown_start = time.time()

    while time.time() - countdown_start < 3:

        ret, frame = cap.read()

        if not ret:
            continue

        remaining = 3 - int(
            time.time() - countdown_start
        )

        cv2.putText(
            frame,
            str(max(1, remaining)),
            (280, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            4,
            (0, 255, 255),
            5
        )

        cv2.imshow(
            "Phase 5P - Temporal Gesture Smoothing",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):

            cap.release()
            cv2.destroyAllWindows()
            return

    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    print()
    print("TEST STARTED")
    print("Perform gestures inside the ROI.")
    print()

    prediction_buffer = deque(
        maxlen=BUFFER_SIZE
    )

    frame_count = 0
    failed_frames = 0

    raw_predictions = Counter()
    smooth_predictions = Counter()

    raw_confidences = []
    smooth_confidences = []

    start_time = time.time()

    previous_smoothed = None
    prediction_changes = 0

    while True:

        ret, frame = cap.read()

        if not ret:

            failed_frames += 1
            continue

        frame_count += 1

        elapsed = time.time() - start_time

        if elapsed >= TEST_DURATION:
            break

        roi, coords = extract_roi(frame)

        x1, y1, x2, y2 = coords

        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        raw_label, raw_confidence = predict(
            model,
            roi
        )

        raw_predictions[raw_label] += 1
        raw_confidences.append(
            raw_confidence
        )

        prediction_buffer.append(
            (
                raw_label,
                raw_confidence
            )
        )

        # ----------------------------------------------------
        # SMOOTHING
        # ----------------------------------------------------

        smooth_label, smooth_confidence = (
            smooth_prediction(
                prediction_buffer
            )
        )

        if smooth_label not in [
            "none",
            "low_confidence"
        ]:

            smooth_predictions[
                smooth_label
            ] += 1

            smooth_confidences.append(
                smooth_confidence
            )

        if (
            previous_smoothed is not None
            and smooth_label != previous_smoothed
            and smooth_label not in [
                "none",
                "low_confidence"
            ]
        ):

            prediction_changes += 1

        if smooth_label not in [
            "none",
            "low_confidence"
        ]:

            previous_smoothed = smooth_label

        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        display = frame.copy()

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Raw: {raw_label} "
            f"({raw_confidence * 100:.1f}%)",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Smoothed: {smooth_label} "
            f"({smooth_confidence * 100:.1f}%)",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Buffer: {len(prediction_buffer)}/"
            f"{BUFFER_SIZE}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Time: {elapsed:.1f}/{TEST_DURATION}s",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Phase 5P - Temporal Gesture Smoothing",
            display
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # --------------------------------------------------------
    # FINAL METRICS
    # --------------------------------------------------------

    total_time = time.time() - start_time

    fps = (
        frame_count / total_time
        if total_time > 0
        else 0
    )

    avg_raw_confidence = (
        float(np.mean(raw_confidences))
        if raw_confidences
        else 0.0
    )

    avg_smooth_confidence = (
        float(np.mean(smooth_confidences))
        if smooth_confidences
        else 0.0
    )

    raw_changes = 0

    previous_raw = None

    # Re-run change count from raw prediction history
    # using the stored frame predictions is not possible
    # because only aggregate counts are retained.
    # Smoothed changes are therefore reported.

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PHASE 5P RESULTS")
    print("=" * 70)

    print(f"Frames processed       : {frame_count}")
    print(f"Failed frames          : {failed_frames}")
    print(f"Test duration          : {total_time:.2f} sec")
    print(f"FPS                    : {fps:.2f}")
    print()
    print(
        f"Average raw confidence : "
        f"{avg_raw_confidence * 100:.2f}%"
    )

    print(
        f"Average smooth confidence : "
        f"{avg_smooth_confidence * 100:.2f}%"
    )

    print(
        f"Smoothed prediction changes : "
        f"{prediction_changes}"
    )

    print()
    print("RAW PREDICTIONS")
    print("-" * 40)

    for label in CLASS_NAMES:

        print(
            f"{label:<15}: "
            f"{raw_predictions[label]}"
        )

    print()
    print("SMOOTHED PREDICTIONS")
    print("-" * 40)

    for label in CLASS_NAMES:

        print(
            f"{label:<15}: "
            f"{smooth_predictions[label]}"
        )

    print("=" * 70)

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    summary_path = (
        REPORTS_DIR
        / "phase5p_temporal_smoothing_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "PHASE 5P - TEMPORAL GESTURE SMOOTHING\n"
        )

        f.write("=" * 70 + "\n")

        f.write(
            f"Frames processed: {frame_count}\n"
        )

        f.write(
            f"Failed frames: {failed_frames}\n"
        )

        f.write(
            f"Test duration: {total_time:.2f} sec\n"
        )

        f.write(
            f"FPS: {fps:.2f}\n"
        )

        f.write(
            f"Buffer size: {BUFFER_SIZE}\n"
        )

        f.write(
            f"Minimum confidence: "
            f"{MIN_CONFIDENCE}\n"
        )

        f.write(
            f"Average raw confidence: "
            f"{avg_raw_confidence * 100:.2f}%\n"
        )

        f.write(
            f"Average smooth confidence: "
            f"{avg_smooth_confidence * 100:.2f}%\n"
        )

        f.write(
            f"Smoothed prediction changes: "
            f"{prediction_changes}\n"
        )

        f.write("\nRAW PREDICTIONS\n")

        for label in CLASS_NAMES:

            f.write(
                f"{label}: "
                f"{raw_predictions[label]}\n"
            )

        f.write("\nSMOOTHED PREDICTIONS\n")

        for label in CLASS_NAMES:

            f.write(
                f"{label}: "
                f"{smooth_predictions[label]}\n"
            )

    cap.release()
    cv2.destroyAllWindows()

    print()
    print(f"Summary saved to:")
    print(summary_path)


if __name__ == "__main__":
    main()