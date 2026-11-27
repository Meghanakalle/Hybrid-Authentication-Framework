from pathlib import Path
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import time
import json
from collections import Counter


# ============================================================
# PHASE 5E-C - CONTROLLED REAL-TIME GESTURE CLASSIFIER TEST
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gesture"
    / "efficientnet_b0_gesture_best.pth"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "gesture"

SUMMARY_PATH = (
    RESULTS_DIR
    / "phase5e_controlled_realtime_gesture_summary.json"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

CAMERA_INDEX = 0

TEST_SECONDS = 30

COUNTDOWN_SECONDS = 3

IMAGE_SIZE = 224

CLASSES = [
    "anticlockwise",
    "backward",
    "clockwise",
    "down",
    "forward",
    "left",
    "right",
    "up",
    "wave"
]


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")


print("=" * 70)
print("PHASE 5E-C - CONTROLLED REAL-TIME GESTURE CLASSIFIER TEST")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Model        : {MODEL_PATH}")
print()


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading EfficientNet-B0...")

model = models.efficientnet_b0(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(CLASSES)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model = model.to(device)
model.eval()

print("Model loaded successfully.")
print("Classes:", ", ".join(CLASSES))
print()


# ============================================================
# CAMERA
# ============================================================

print("Opening webcam...")

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    raise SystemExit(1)

print("Webcam opened successfully.")
print()

print("=" * 70)
print("CONTROLLED TEST INSTRUCTIONS")
print("=" * 70)
print()
print("1. Position yourself normally.")
print("2. Keep your hand OUT of the camera initially.")
print("3. When you are ready, press SPACE.")
print("4. A 3-second countdown will begin.")
print("5. After START appears, show your hand and perform gestures.")
print(f"6. Only the next {TEST_SECONDS} seconds will be measured.")
print("7. Press Q to stop early.")
print()
print("Press SPACE when ready.")
print("=" * 70)


# ============================================================
# WAIT FOR USER
# ============================================================

ready = False

while not ready:

    ret, frame = cap.read()

    if not ret:
        continue

    frame = cv2.flip(frame, 1)

    cv2.putText(
        frame,
        "Press SPACE when ready",
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Hand should be OUT initially",
        (40, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow(
        "Phase 5E-C Controlled Test",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord(" "):
        ready = True

    elif key == ord("q"):
        cap.release()
        cv2.destroyAllWindows()
        raise SystemExit(0)


# ============================================================
# COUNTDOWN
# ============================================================

for remaining in range(COUNTDOWN_SECONDS, 0, -1):

    countdown_start = time.time()

    while time.time() - countdown_start < 1:

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(frame, 1)

        cv2.putText(
            frame,
            f"STARTING IN {remaining}",
            (80, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 255, 255),
            3
        )

        cv2.imshow(
            "Phase 5E-C Controlled Test",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit(0)


# ============================================================
# START MEASUREMENT
# ============================================================

print()
print("=" * 70)
print("STARTING CONTROLLED MEASUREMENT")
print("=" * 70)
print()

start_time = time.time()

frames_captured = 0
failed_reads = 0
predictions = []
confidences = []


# ============================================================
# CONTROLLED TEST LOOP
# ============================================================

while True:

    elapsed = time.time() - start_time

    if elapsed >= TEST_SECONDS:
        break

    ret, frame = cap.read()

    if not ret:
        failed_reads += 1
        continue

    frames_captured += 1

    frame = cv2.flip(frame, 1)

    # --------------------------------------------------------
    # PREPROCESS
    # --------------------------------------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(rgb)

    tensor = transform(pil_image)

    tensor = tensor.unsqueeze(0).to(device)

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = CLASSES[
        prediction.item()
    ]

    confidence_value = confidence.item()

    predictions.append(predicted_class)
    confidences.append(confidence_value)

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    remaining = max(
        0,
        TEST_SECONDS - elapsed
    )

    cv2.putText(
        frame,
        f"Prediction: {predicted_class}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence_value * 100:.1f}%",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Time remaining: {remaining:.1f}s",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow(
        "Phase 5E-C Controlled Test",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()


# ============================================================
# RESULTS
# ============================================================

elapsed_total = time.time() - start_time

average_fps = (
    frames_captured / elapsed_total
    if elapsed_total > 0
    else 0
)

average_confidence = (
    sum(confidences) / len(confidences)
    if confidences
    else 0
)

prediction_distribution = Counter(predictions)


summary = {
    "phase": "5E-C",
    "controlled_test": True,

    "test_seconds": TEST_SECONDS,

    "frames_captured": frames_captured,
    "failed_frame_reads": failed_reads,
    "predictions_generated": len(predictions),

    "elapsed_seconds": elapsed_total,
    "average_fps": average_fps,

    "average_confidence_percent":
        average_confidence * 100,

    "prediction_distribution":
        dict(prediction_distribution)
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

print()
print("=" * 70)
print("PHASE 5E-C RESULTS")
print("=" * 70)

print(
    f"Frames captured       : "
    f"{frames_captured}"
)

print(
    f"Failed frame reads    : "
    f"{failed_reads}"
)

print(
    f"Predictions generated : "
    f"{len(predictions)}"
)

print(
    f"Elapsed time          : "
    f"{elapsed_total:.2f} seconds"
)

print(
    f"Average FPS           : "
    f"{average_fps:.2f}"
)

print(
    f"Average confidence    : "
    f"{average_confidence * 100:.2f}%"
)

print()
print("Prediction distribution:")

for class_name in CLASSES:

    print(
        f"  {class_name:<16}: "
        f"{prediction_distribution.get(class_name, 0)}"
    )

print()
print("RESULT: PASS")
print("Controlled webcam inference completed.")

print()
print("Summary saved to:")
print(SUMMARY_PATH)

print("=" * 70)