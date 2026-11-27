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
# PHASE 5O — LIVE GESTURE DIAGNOSTIC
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

IMAGE_SIZE = 224
CAMERA_INDEX = 0
TEST_SECONDS = 30


CSV_PATH = (
    RESULT_DIR
    / "phase5o_live_diagnostic.csv"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "phase5o_live_diagnostic_summary.json"
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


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

print("=" * 70)
print("PHASE 5O — LIVE GESTURE DIAGNOSTIC")
print("=" * 70)

print(
    f"\nModel : {MODEL_PATH}"
)

print(
    f"Device: {DEVICE}"
)


if not MODEL_PATH.exists():

    print("\nERROR: Model not found.")

    raise SystemExit(1)


model = models.efficientnet_b0(
    weights=None
)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(CLASS_NAMES)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)

model.eval()

print("\nModel loaded successfully.")


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(
    CAMERA_INDEX
)

if not cap.isOpened():

    print("\nERROR: Webcam could not be opened.")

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
# DIAGNOSTIC
# ============================================================

print("\n" + "=" * 70)
print("LIVE DIAGNOSTIC")
print("=" * 70)

print(
    "\nInstructions:"
)

print(
    "1. Camera will open."
)

print(
    "2. Put your hand inside the white ROI."
)

print(
    "3. Perform one gesture naturally."
)

print(
    "4. Press SPACE to start the 10-second recording."
)

print(
    "5. You can change gestures during the recording."
)

print(
    "6. Press Q to stop."
)

print(
    "\nThe diagnostic records statistics only."
)

print(
    "\nPress SPACE when ready."
)


# ============================================================
# WAIT
# ============================================================

started = False

while not started:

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
        "PHASE 5O DIAGNOSTIC",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press SPACE to start",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow(
        "Phase 5O Diagnostic",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        cap.release()
        cv2.destroyAllWindows()
        raise SystemExit(0)

    if key == 32:

        started = True


# ============================================================
# RECORDING
# ============================================================

print(
    "\nDiagnostic recording started."
)

start_time = time.time()

records = []

frame_count = 0

prediction_history = []

confidence_history = []

brightness_history = []

contrast_history = []

roi_area_history = []

hand_like_area_history = []

previous_prediction = None

prediction_changes = 0


while (
    time.time() - start_time
    < TEST_SECONDS
):

    ret, frame = cap.read()

    if not ret:
        continue

    timestamp = time.time()

    roi, (
        x1,
        y1,
        x2,
        y2
    ) = get_roi(frame)

    # --------------------------------------------------------
    # IMAGE STATISTICS
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    brightness = float(
        np.mean(gray)
    )

    contrast = float(
        np.std(gray)
    )

    roi_height, roi_width = (
        roi.shape[:2]
    )

    roi_area = (
        roi_width
        * roi_height
    )

    # --------------------------------------------------------
    # SIMPLE SKIN/FOREGROUND DIAGNOSTIC
    # --------------------------------------------------------

    hsv = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2HSV
    )

    lower_skin = np.array(
        [0, 25, 50],
        dtype=np.uint8
    )

    upper_skin = np.array(
        [25, 255, 255],
        dtype=np.uint8
    )

    skin_mask = cv2.inRange(
        hsv,
        lower_skin,
        upper_skin
    )

    skin_pixels = int(
        np.count_nonzero(
            skin_mask
        )
    )

    roi_pixels = (
        roi.shape[0]
        * roi.shape[1]
    )

    skin_ratio = (
        skin_pixels / roi_pixels
        if roi_pixels > 0
        else 0
    )

    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    rgb = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2RGB
    )

    tensor = transform(
        rgb
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        output = model(
            tensor
        )

        probabilities = torch.softmax(
            output,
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

    # --------------------------------------------------------
    # STABILITY
    # --------------------------------------------------------

    if (
        previous_prediction is not None
        and predicted_class
        != previous_prediction
    ):

        prediction_changes += 1

    previous_prediction = predicted_class

    prediction_history.append(
        predicted_class
    )

    confidence_history.append(
        confidence_value
    )

    brightness_history.append(
        brightness
    )

    contrast_history.append(
        contrast
    )

    roi_area_history.append(
        roi_area
    )

    hand_like_area_history.append(
        skin_ratio
    )

    frame_count += 1

    records.append({
        "frame": frame_count,
        "timestamp": timestamp,
        "prediction":
            predicted_class,
        "confidence":
            confidence_value,
        "brightness":
            brightness,
        "contrast":
            contrast,
        "roi_width":
            roi_width,
        "roi_height":
            roi_height,
        "roi_area":
            roi_area,
        "skin_ratio":
            skin_ratio,
    })

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        2
    )

    elapsed = (
        time.time() - start_time
    )

    remaining = max(
        0,
        TEST_SECONDS - elapsed
    )

    cv2.putText(
        frame,
        f"Prediction: {predicted_class}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: "
        f"{confidence_value * 100:.1f}%",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Brightness: "
        f"{brightness:.1f}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Skin ratio: "
        f"{skin_ratio * 100:.1f}%",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Remaining: "
        f"{remaining:.1f}s",
        (20, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Phase 5O Diagnostic",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ============================================================
# RELEASE
# ============================================================

cap.release()

cv2.destroyAllWindows()


# ============================================================
# ANALYSIS
# ============================================================

elapsed = (
    time.time() - start_time
)

fps = (
    frame_count / elapsed
    if elapsed > 0
    else 0
)

average_confidence = (
    float(np.mean(confidence_history))
    if confidence_history
    else 0
)

average_brightness = (
    float(np.mean(brightness_history))
    if brightness_history
    else 0
)

average_contrast = (
    float(np.mean(contrast_history))
    if contrast_history
    else 0
)

average_skin_ratio = (
    float(np.mean(hand_like_area_history))
    if hand_like_area_history
    else 0
)

prediction_distribution = {}

for class_name in CLASS_NAMES:

    prediction_distribution[
        class_name
    ] = prediction_history.count(
        class_name
    )


unique_predictions = len(
    set(prediction_history)
)

prediction_change_rate = (
    prediction_changes / frame_count
    if frame_count > 0
    else 0
)


# ============================================================
# SAVE CSV
# ============================================================

df = pd.DataFrame(
    records
)

df.to_csv(
    CSV_PATH,
    index=False
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {

    "phase": "5O",

    "model":
        str(MODEL_PATH),

    "device":
        str(DEVICE),

    "frames":
        frame_count,

    "elapsed_seconds":
        elapsed,

    "fps":
        fps,

    "average_confidence":
        average_confidence,

    "average_confidence_percent":
        average_confidence * 100,

    "average_brightness":
        average_brightness,

    "average_contrast":
        average_contrast,

    "average_skin_ratio":
        average_skin_ratio,

    "average_skin_ratio_percent":
        average_skin_ratio * 100,

    "prediction_changes":
        prediction_changes,

    "prediction_change_rate":
        prediction_change_rate,

    "prediction_change_rate_percent":
        prediction_change_rate * 100,

    "unique_predictions":
        unique_predictions,

    "prediction_distribution":
        prediction_distribution,

    "roi": {
        "x1_ratio": 0.15,
        "x2_ratio": 0.85,
        "y1_ratio": 0.10,
        "y2_ratio": 0.90,
    },

    "result_csv":
        str(CSV_PATH),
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
# PRINT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 5O COMPLETE")
print("=" * 70)

print(
    f"\nFrames: "
    f"{frame_count}"
)

print(
    f"FPS: "
    f"{fps:.2f}"
)

print(
    f"Average confidence: "
    f"{average_confidence * 100:.2f}%"
)

print(
    f"Average brightness: "
    f"{average_brightness:.2f}"
)

print(
    f"Average contrast: "
    f"{average_contrast:.2f}"
)

print(
    f"Average skin-like ratio: "
    f"{average_skin_ratio * 100:.2f}%"
)

print(
    f"Prediction changes: "
    f"{prediction_changes}"
)

print(
    f"Prediction change rate: "
    f"{prediction_change_rate * 100:.2f}%"
)

print(
    f"Unique predictions: "
    f"{unique_predictions}"
)

print("\nPrediction distribution:")

for class_name, count in (
    prediction_distribution.items()
):

    if count > 0:

        print(
            f"  {class_name:<15}"
            f"{count}"
        )

print(
    f"\nCSV:\n{CSV_PATH}"
)

print(
    f"\nSummary:\n{SUMMARY_PATH}"
)

print("\nRaw dataset was NOT modified.")

print("=" * 70)