from pathlib import Path
import csv
import json
import time

import cv2
import mediapipe as mp


# ============================================================
# PHASE 5C - CUSTOM GESTURE MEDIAPIPE AUDIT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GESTURE_DATASET = (
    PROJECT_ROOT
    / "datasets"
    / "clean"
    / "custom_gestures"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "mediapipe"
    / "hand_landmarker.task"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "phase5"

MANIFEST_PATH = (
    REPORT_DIR
    / "phase5c_custom_gesture_mediapipe_audit.csv"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "phase5c_custom_gesture_mediapipe_summary.json"
)

EXPECTED_IDENTITIES = [
    "Dakshu",
    "Hasini",
    "Meghana",
    "Raziya",
]

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# VALIDATION
# ============================================================

print("=" * 70)
print("PHASE 5C - CUSTOM GESTURE MEDIAPIPE AUDIT")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Dataset      : {GESTURE_DATASET}")
print(f"Model        : {MODEL_PATH}")
print()


if not GESTURE_DATASET.exists():
    raise FileNotFoundError(
        f"Custom gesture dataset not found:\n{GESTURE_DATASET}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"MediaPipe hand model not found:\n{MODEL_PATH}"
    )

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FIND IMAGES
# ============================================================

images = sorted(
    [
        p
        for p in GESTURE_DATASET.rglob("*")
        if p.is_file()
        and p.suffix.lower() in VALID_EXTENSIONS
    ]
)

print(f"Total images found: {len(images)}")
print()


if len(images) != 40:
    raise RuntimeError(
        f"Expected 40 clean custom gesture images, "
        f"found {len(images)}."
    )


# ============================================================
# MEDIAPIPE TASKS API
# ============================================================

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

landmarker = vision.HandLandmarker.create_from_options(options)


# ============================================================
# PROCESS
# ============================================================

rows = []

valid_images = 0
read_failures = 0
detection_failures = 0
hands_detected = 0
multiple_hands = 0

identity_stats = {
    identity: {
        "images": 0,
        "hands_detected": 0,
        "detection_failures": 0,
        "multiple_hands": 0,
    }
    for identity in EXPECTED_IDENTITIES
}

start_time = time.time()

print("=" * 70)
print("HAND LANDMARK DETECTION")
print("=" * 70)

for index, image_path in enumerate(images, start=1):

    relative = image_path.relative_to(GESTURE_DATASET)

    identity = relative.parts[0]

    identity_stats[identity]["images"] += 1

    image = cv2.imread(str(image_path))

    if image is None:

        read_failures += 1
        detection_failures += 1

        identity_stats[identity]["detection_failures"] += 1

        print(
            f"[{index:02d}/40] {identity:<10} "
            f"{image_path.name:<30} READ FAILED"
        )

        rows.append({
            "identity": identity,
            "image": str(image_path),
            "status": "READ_FAILED",
            "hands_detected": 0,
            "landmark_count": 0,
            "handedness": "",
        })

        continue

    valid_images += 1

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    try:

        result = landmarker.detect(mp_image)

        hand_count = len(result.hand_landmarks)

        if hand_count > 0:

            hands_detected += 1
            identity_stats[identity]["hands_detected"] += 1

        else:

            detection_failures += 1
            identity_stats[identity]["detection_failures"] += 1

        if hand_count > 1:

            multiple_hands += 1
            identity_stats[identity]["multiple_hands"] += 1

        landmark_count = (
            len(result.hand_landmarks[0])
            if hand_count > 0
            else 0
        )

        handedness = ""

        if (
            result.handedness
            and len(result.handedness) > 0
            and len(result.handedness[0]) > 0
        ):
            handedness = (
                result.handedness[0][0].category_name
            )

        status = (
            "HAND_DETECTED"
            if hand_count > 0
            else "NO_HAND"
        )

        print(
            f"[{index:02d}/40] "
            f"{identity:<10} "
            f"{image_path.name:<30} "
            f"hands={hand_count} "
            f"landmarks={landmark_count} "
            f"{handedness}"
        )

        rows.append({
            "identity": identity,
            "image": str(image_path),
            "status": status,
            "hands_detected": hand_count,
            "landmark_count": landmark_count,
            "handedness": handedness,
        })

    except Exception as exc:

        detection_failures += 1
        identity_stats[identity]["detection_failures"] += 1

        print(
            f"[{index:02d}/40] "
            f"{identity:<10} "
            f"{image_path.name:<30} "
            f"ERROR: {exc}"
        )

        rows.append({
            "identity": identity,
            "image": str(image_path),
            "status": f"ERROR: {exc}",
            "hands_detected": 0,
            "landmark_count": 0,
            "handedness": "",
        })


# ============================================================
# CLOSE MEDIAPIPE
# ============================================================

landmarker.close()


# ============================================================
# DETECTION RATES
# ============================================================

detection_rate = (
    hands_detected / len(images) * 100
    if images
    else 0.0
)

failure_rate = (
    detection_failures / len(images) * 100
    if images
    else 0.0
)


print()
print("=" * 70)
print("OVERALL RESULTS")
print("=" * 70)

print(f"Total images       : {len(images)}")
print(f"Valid image reads  : {valid_images}")
print(f"Hands detected     : {hands_detected}")
print(f"Detection failures : {detection_failures}")
print(f"Multiple hands     : {multiple_hands}")
print(f"Detection rate     : {detection_rate:.2f}%")
print(f"Failure rate       : {failure_rate:.2f}%")

print()
print("=" * 70)
print("IDENTITY-WISE RESULTS")
print("=" * 70)

for identity in EXPECTED_IDENTITIES:

    stats = identity_stats[identity]

    rate = (
        stats["hands_detected"]
        / stats["images"]
        * 100
        if stats["images"] > 0
        else 0.0
    )

    print(
        f"{identity:<10} "
        f"images={stats['images']:2d} "
        f"detected={stats['hands_detected']:2d} "
        f"failed={stats['detection_failures']:2d} "
        f"multiple={stats['multiple_hands']:2d} "
        f"rate={rate:6.2f}%"
    )


# ============================================================
# SAVE MANIFEST
# ============================================================

fieldnames = [
    "identity",
    "image",
    "status",
    "hands_detected",
    "landmark_count",
    "handedness",
]

with open(
    MANIFEST_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# CONCLUSION
# ============================================================

elapsed = time.time() - start_time

if detection_rate >= 90:
    result_status = "EXCELLENT"
    conclusion = (
        "MediaPipe successfully detects hands in the custom "
        "gesture dataset. Proceed to landmark-based feature "
        "extraction and user-specific gesture templates."
    )

elif detection_rate >= 70:
    result_status = "GOOD"
    conclusion = (
        "MediaPipe detects most custom gesture images. "
        "Proceed, but inspect the failed images before "
        "building the final gesture authentication branch."
    )

elif detection_rate >= 40:
    result_status = "MODERATE"
    conclusion = (
        "MediaPipe detection is incomplete. Inspect failed "
        "images and consider preprocessing/cropping before "
        "proceeding."
    )

else:
    result_status = "POOR"
    conclusion = (
        "MediaPipe detection is too low for reliable landmark "
        "extraction. Do not build the final gesture branch "
        "on MediaPipe landmarks without further investigation."
    )


summary = {
    "phase": "5C",
    "name": "Custom Gesture MediaPipe Audit",
    "dataset": str(GESTURE_DATASET),
    "model": str(MODEL_PATH),
    "total_images": len(images),
    "valid_image_reads": valid_images,
    "hands_detected": hands_detected,
    "detection_failures": detection_failures,
    "multiple_hands": multiple_hands,
    "detection_rate_percent": round(detection_rate, 4),
    "failure_rate_percent": round(failure_rate, 4),
    "identity_statistics": identity_stats,
    "status": result_status,
    "conclusion": conclusion,
    "elapsed_seconds": round(elapsed, 3),
}


with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=4,
    )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("PHASE 5C SUMMARY")
print("=" * 70)

print(f"Status     : {result_status}")
print(f"Detection  : {detection_rate:.2f}%")
print()
print(f"Manifest:")
print(MANIFEST_PATH)
print()
print(f"Summary:")
print(SUMMARY_PATH)
print()
print(f"Conclusion:")
print(conclusion)

print("=" * 70)