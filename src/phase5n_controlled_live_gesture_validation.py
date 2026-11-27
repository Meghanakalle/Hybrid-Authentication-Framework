from pathlib import Path
import cv2
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import time

from torchvision import transforms, models


# ============================================================
# PHASE 5N — CONTROLLED LIVE WEBCAM GESTURE VALIDATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gesture"
    / "efficientnet_b0_webcam_gesture_best.pth"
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

RESULT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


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

CAMERA_INDEX = 0

TEST_SECONDS = 5

COUNTDOWN_SECONDS = 3


# ============================================================
# OUTPUT FILES
# ============================================================

RESULT_CSV = (
    RESULT_DIR
    / "phase5n_live_gesture_validation.csv"
)

SUMMARY_JSON = (
    REPORT_DIR
    / "phase5n_live_gesture_validation_summary.json"
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 5N — CONTROLLED LIVE WEBCAM GESTURE VALIDATION")
print("=" * 70)

print(f"\nModel : {MODEL_PATH}")
print(f"Device: {DEVICE}")

if not MODEL_PATH.exists():

    print("\nERROR: Model file not found.")

    raise SystemExit(1)


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.ToPILImage(),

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
# MODEL
# ============================================================

print("\nLoading EfficientNet-B0...")

model = models.efficientnet_b0(
    weights=None
)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    NUM_CLASSES
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

if "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(
        checkpoint
    )

model = model.to(DEVICE)

model.eval()

print("Model loaded successfully.")


# ============================================================
# CAMERA
# ============================================================

print("\nOpening webcam...")

cap = cv2.VideoCapture(
    CAMERA_INDEX
)

if not cap.isOpened():

    print(
        "\nERROR: Could not open webcam."
    )

    raise SystemExit(1)


cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)


# ============================================================
# ROI
# ============================================================

# Same central ROI concept used during collection:
#
# x = 15% to 85%
# y = 10% to 90%

def get_roi(frame):

    height, width = frame.shape[:2]

    x1 = int(width * 0.15)
    x2 = int(width * 0.85)

    y1 = int(height * 0.10)
    y2 = int(height * 0.90)

    roi = frame[
        y1:y2,
        x1:x2
    ]

    return roi, (x1, y1, x2, y2)


# ============================================================
# PREDICTION
# ============================================================

def predict(frame):

    roi, _ = get_roi(frame)

    rgb = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2RGB
    )

    tensor = transform(
        rgb
    ).unsqueeze(0)

    tensor = tensor.to(
        DEVICE
    )

    with torch.no_grad():

        outputs = model(
            tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, prediction = (
            probabilities.max(dim=1)
        )

    predicted_class = (
        CLASS_NAMES[
            prediction.item()
        ]
    )

    confidence_value = (
        confidence.item()
    )

    return (
        predicted_class,
        confidence_value,
        roi
    )


# ============================================================
# COUNTDOWN
# ============================================================

def countdown(
    cap,
    gesture
):

    start = time.time()

    while True:

        ret, frame = cap.read()

        if not ret:
            continue

        elapsed = (
            time.time() - start
        )

        remaining = (
            COUNTDOWN_SECONDS
            - elapsed
        )

        if remaining <= 0:
            break

        roi, (
            x1,
            y1,
            x2,
            y2
        ) = get_roi(frame)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

        text = (
            f"GET READY: "
            f"{remaining:.1f}"
        )

        cv2.putText(
            frame,
            text,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Phase 5N - Live Validation",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            return False

    return True


# ============================================================
# SINGLE GESTURE TEST
# ============================================================

def test_gesture(
    cap,
    gesture
):

    print("\n" + "-" * 60)

    print(
        f"Preparing gesture: "
        f"{gesture}"
    )

    print(
        "Press SPACE when you are ready."
    )

    while True:

        ret, frame = cap.read()

        if not ret:
            continue

        roi, (
            x1,
            y1,
            x2,
            y2
        ) = get_roi(frame)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"TARGET: {gesture}",
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Press SPACE to start",
            (30, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Q = Quit",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Phase 5N - Live Validation",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            return None

        if key == 32:

            break


    # --------------------------------------------------------
    # COUNTDOWN
    # --------------------------------------------------------

    if not countdown(
        cap,
        gesture
    ):

        return None


    print(
        f"Testing {gesture} "
        f"for {TEST_SECONDS} seconds..."
    )


    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    start_time = time.time()

    total_frames = 0

    correct_frames = 0

    confidence_values = []

    predictions = []

    failed_frames = 0


    while (
        time.time() - start_time
        < TEST_SECONDS
    ):

        ret, frame = cap.read()

        if not ret:

            failed_frames += 1

            continue


        predicted, confidence, roi = (
            predict(frame)
        )

        total_frames += 1

        confidence_values.append(
            confidence
        )

        predictions.append(
            predicted
        )

        if predicted == gesture:

            correct_frames += 1


        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        _, (
            x1,
            y1,
            x2,
            y2
        ) = get_roi(frame)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

        correct_text = (
            "CORRECT"
            if predicted == gesture
            else "WRONG"
        )

        cv2.putText(
            frame,
            f"Target: {gesture}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Predicted: {predicted}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0)
            if predicted == gesture
            else (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: "
            f"{confidence * 100:.1f}%",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            correct_text,
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (0, 255, 0)
            if predicted == gesture
            else (0, 0, 255),
            2
        )

        cv2.imshow(
            "Phase 5N - Live Validation",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            return None


    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    elapsed = (
        time.time() - start_time
    )

    accuracy = (
        correct_frames / total_frames
        if total_frames > 0
        else 0
    )

    average_confidence = (
        np.mean(confidence_values)
        if confidence_values
        else 0
    )

    prediction_counts = {}

    for class_name in CLASS_NAMES:

        prediction_counts[
            class_name
        ] = predictions.count(
            class_name
        )


    result = {

        "target_gesture":
            gesture,

        "frames":
            total_frames,

        "failed_frames":
            failed_frames,

        "correct_frames":
            correct_frames,

        "accuracy":
            accuracy,

        "accuracy_percent":
            accuracy * 100,

        "average_confidence":
            average_confidence,

        "average_confidence_percent":
            average_confidence * 100,

        "elapsed_seconds":
            elapsed,

        "fps":
            total_frames / elapsed
            if elapsed > 0
            else 0,

        "prediction_distribution":
            prediction_counts,
    }


    print(
        f"\n{gesture.upper()} RESULT"
    )

    print(
        f"Frames       : "
        f"{total_frames}"
    )

    print(
        f"Correct      : "
        f"{correct_frames}"
    )

    print(
        f"Live accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Avg confidence: "
        f"{average_confidence * 100:.2f}%"
    )

    print(
        f"FPS          : "
        f"{result['fps']:.2f}"
    )

    print(
        "Predictions:"
    )

    for class_name, count in (
        prediction_counts.items()
    ):

        if count > 0:

            print(
                f"  {class_name:<15}"
                f"{count}"
            )


    return result


# ============================================================
# RUN ALL GESTURES
# ============================================================

results = []

print("\n" + "=" * 70)

print(
    "CONTROLLED LIVE TEST"
)

print("=" * 70)

print(
    "\nYou will test all 9 gestures."
)

print(
    "\nFor each gesture:"
)

print(
    "1. Press SPACE."
)

print(
    "2. Wait for the 3-second countdown."
)

print(
    "3. Perform ONLY the displayed gesture."
)

print(
    "4. Continue for 5 seconds."
)

print(
    "\nKeep your hand inside the white rectangle."
)

print(
    "\nPress Q at any time to stop."
)


for gesture in CLASS_NAMES:

    result = test_gesture(
        cap,
        gesture
    )

    if result is None:

        print(
            "\nTest stopped by user."
        )

        break

    results.append(
        result
    )


# ============================================================
# RELEASE CAMERA
# ============================================================

cap.release()

cv2.destroyAllWindows()


# ============================================================
# SAVE RESULTS
# ============================================================

if results:

    rows = []

    for result in results:

        row = {
            "target_gesture":
                result["target_gesture"],

            "frames":
                result["frames"],

            "failed_frames":
                result["failed_frames"],

            "correct_frames":
                result["correct_frames"],

            "accuracy_percent":
                result["accuracy_percent"],

            "average_confidence_percent":
                result[
                    "average_confidence_percent"
                ],

            "elapsed_seconds":
                result["elapsed_seconds"],

            "fps":
                result["fps"],
        }

        rows.append(row)


    df = pd.DataFrame(rows)

    df.to_csv(
        RESULT_CSV,
        index=False
    )


    total_frames = sum(
        result["frames"]
        for result in results
    )

    total_correct = sum(
        result["correct_frames"]
        for result in results
    )

    overall_accuracy = (
        total_correct / total_frames
        if total_frames > 0
        else 0
    )

    average_confidence = np.mean([
        result["average_confidence"]
        for result in results
    ])


    summary = {

        "phase": "5N",

        "model":
            str(MODEL_PATH),

        "device":
            str(DEVICE),

        "gestures_tested":
            len(results),

        "total_frames":
            total_frames,

        "total_correct_frames":
            total_correct,

        "overall_live_accuracy":
            overall_accuracy,

        "overall_live_accuracy_percent":
            overall_accuracy * 100,

        "average_confidence":
            float(average_confidence),

        "average_confidence_percent":
            float(
                average_confidence * 100
            ),

        "results":
            results,

        "note":
            "Controlled live webcam validation "
            "using the webcam-specific gesture model.",
    }


    with open(
        SUMMARY_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )


    print("\n" + "=" * 70)

    print(
        "PHASE 5N COMPLETE"
    )

    print("=" * 70)

    print(
        f"\nGestures tested:"
        f" {len(results)}/{len(CLASS_NAMES)}"
    )

    print(
        f"Total frames:"
        f" {total_frames}"
    )

    print(
        f"Correct frames:"
        f" {total_correct}"
    )

    print(
        f"OVERALL LIVE ACCURACY:"
        f" {overall_accuracy * 100:.2f}%"
    )

    print(
        f"Average confidence:"
        f" {average_confidence * 100:.2f}%"
    )

    print(
        f"\nResults CSV:"
        f"\n{RESULT_CSV}"
    )

    print(
        f"\nSummary:"
        f"\n{SUMMARY_JSON}"
    )

    print("=" * 70)

else:

    print(
        "\nNo completed gesture tests."
    )