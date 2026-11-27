from pathlib import Path
import json
import time

import cv2
import mediapipe as mp
import pandas as pd

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_DIR = PROJECT_ROOT / "datasets" / "clean" / "HandNavigation"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "mediapipe"
    / "hand_landmarker.task"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "phase3"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CSV_REPORT = REPORT_DIR / "phase3c_mediapipe_hand_audit.csv"
JSON_REPORT = REPORT_DIR / "phase3c_mediapipe_hand_summary.json"


# ============================================================
# CONFIGURATION
# ============================================================

MIN_DETECTION_CONFIDENCE = 0.50
MIN_PRESENCE_CONFIDENCE = 0.50
MIN_TRACKING_CONFIDENCE = 0.50

extensions = {".png", ".jpg", ".jpeg", ".bmp"}


# ============================================================
# HEADER
# ============================================================

print("=" * 75)
print("HYBRID AUTHENTICATION FRAMEWORK")
print("PHASE 3C - MEDIAPIPE HAND LANDMARK FEASIBILITY AUDIT")
print("MediaPipe Tasks API")
print("=" * 75)


# ============================================================
# PATH VALIDATION
# ============================================================

print("\nClean dataset:")
print(CLEAN_DIR)

print("\nHand Landmarker model:")
print(MODEL_PATH)


if not CLEAN_DIR.exists():
    raise SystemExit(
        f"\nERROR: Clean dataset not found:\n{CLEAN_DIR}"
    )


if not MODEL_PATH.exists():
    raise SystemExit(
        f"\nERROR: Hand Landmarker model not found:\n{MODEL_PATH}"
    )


model_size = MODEL_PATH.stat().st_size

print(f"\nModel size: {model_size:,} bytes")

if model_size <= 0:
    raise SystemExit("ERROR: Hand Landmarker model is empty.")


# ============================================================
# COLLECT CLEAN IMAGES
# ============================================================

image_paths = sorted(
    [
        p
        for p in CLEAN_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]
)

print(f"\nImages selected: {len(image_paths):,}")

if len(image_paths) != 21596:
    print(
        f"WARNING: Expected 21,596 clean images, "
        f"but found {len(image_paths):,}."
    )


# ============================================================
# CREATE MEDIAPIPE HAND LANDMARKER
# ============================================================

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_hand_presence_confidence=MIN_PRESENCE_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
)

detector = vision.HandLandmarker.create_from_options(options)


# ============================================================
# PROCESS IMAGES
# ============================================================

records = []

start_time = time.time()

detected_count = 0
failed_detection_count = 0
invalid_count = 0

total = len(image_paths)

print("\n" + "=" * 75)
print("PROCESSING CLEAN HANDNAVIGATION DATASET")
print("=" * 75)

for index, image_path in enumerate(image_paths, start=1):

    relative_path = image_path.relative_to(CLEAN_DIR)

    parts = relative_path.parts

    # Expected:
    # Train / class / filename
    # Validation / class / filename
    # Test / class / filename

    if len(parts) >= 3:
        split = parts[0]
        gesture_class = parts[1]
    else:
        split = "UNKNOWN"
        gesture_class = "UNKNOWN"

    image = cv2.imread(str(image_path))

    if image is None:

        invalid_count += 1

        records.append(
            {
                "path": str(relative_path),
                "split": split,
                "class": gesture_class,
                "valid_image": False,
                "hand_detected": False,
                "num_hands": 0,
                "num_landmarks": 0,
            }
        )

        continue

    try:

        # OpenCV BGR -> RGB
        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Convert NumPy array to MediaPipe Image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        # Run Hand Landmarker
        result = detector.detect(mp_image)

        num_hands = len(result.hand_landmarks)

        hand_detected = num_hands > 0

        if hand_detected:

            detected_count += 1

            num_landmarks = len(
                result.hand_landmarks[0]
            )

        else:

            failed_detection_count += 1
            num_landmarks = 0

        records.append(
            {
                "path": str(relative_path),
                "split": split,
                "class": gesture_class,
                "valid_image": True,
                "hand_detected": hand_detected,
                "num_hands": num_hands,
                "num_landmarks": num_landmarks,
            }
        )

    except Exception as e:

        failed_detection_count += 1

        records.append(
            {
                "path": str(relative_path),
                "split": split,
                "class": gesture_class,
                "valid_image": True,
                "hand_detected": False,
                "num_hands": 0,
                "num_landmarks": 0,
            }
        )

    # Progress
    if index % 250 == 0 or index == total:

        elapsed = time.time() - start_time

        rate = (
            index / elapsed
            if elapsed > 0
            else 0
        )

        print(
            f"[{index:>6}/{total}] "
            f"Detected: {detected_count:>6} | "
            f"Failed: {failed_detection_count:>6} | "
            f"Invalid: {invalid_count:>4} | "
            f"Rate: {rate:.2f} img/s"
        )


# ============================================================
# CLOSE DETECTOR
# ============================================================

detector.close()


# ============================================================
# DATAFRAME
# ============================================================

df = pd.DataFrame(records)

df["valid_image"] = df["valid_image"].astype(bool)
df["hand_detected"] = df["hand_detected"].astype(bool)


# ============================================================
# OVERALL RESULTS
# ============================================================

total_images = len(df)

valid_images = int(
    df["valid_image"].sum()
)

invalid_images = int(
    (~df["valid_image"]).sum()
)

detected_images = int(
    df["hand_detected"].sum()
)

failed_detection = int(
    (
        df["valid_image"]
        & ~df["hand_detected"]
    ).sum()
)

if valid_images > 0:

    detection_rate = (
        detected_images
        / valid_images
        * 100
    )

else:

    detection_rate = 0.0


# ============================================================
# SPLIT SUMMARY
# ============================================================

split_summary = []

for split, group in df.groupby("split"):

    valid = int(
        group["valid_image"].sum()
    )

    detected = int(
        group["hand_detected"].sum()
    )

    failed = valid - detected

    rate = (
        detected / valid * 100
        if valid > 0
        else 0
    )

    split_summary.append(
        {
            "split": split,
            "images": len(group),
            "valid_images": valid,
            "detected_hands": detected,
            "failed_detection": failed,
            "detection_rate_percent": round(
                rate,
                2
            ),
        }
    )


split_df = pd.DataFrame(
    split_summary
)


# ============================================================
# CLASS SUMMARY
# ============================================================

class_summary = []

for gesture_class, group in df.groupby("class"):

    valid = int(
        group["valid_image"].sum()
    )

    detected = int(
        group["hand_detected"].sum()
    )

    failed = valid - detected

    rate = (
        detected / valid * 100
        if valid > 0
        else 0
    )

    class_summary.append(
        {
            "class": gesture_class,
            "images": len(group),
            "valid_images": valid,
            "detected_hands": detected,
            "failed_detection": failed,
            "detection_rate_percent": round(
                rate,
                2
            ),
        }
    )


class_df = pd.DataFrame(
    class_summary
)


# ============================================================
# SAVE DETAILED CSV
# ============================================================

df.to_csv(
    CSV_REPORT,
    index=False
)


# ============================================================
# SAVE JSON SUMMARY
# ============================================================

summary = {

    "phase": "Phase 3C",

    "title": (
        "MediaPipe Hand Landmark "
        "Feasibility Audit"
    ),

    "dataset": {

        "name": "HandNavigation",

        "source": (
            "datasets/clean/"
            "HandNavigation"
        ),

        "expected_images": 21596,

        "images_processed": total_images,

    },

    "model": {

        "api": "MediaPipe Tasks",

        "model": (
            "hand_landmarker.task"
        ),

        "model_size_bytes": model_size,

        "num_hands": 1,

        "min_hand_detection_confidence":
            MIN_DETECTION_CONFIDENCE,

        "min_hand_presence_confidence":
            MIN_PRESENCE_CONFIDENCE,

        "min_tracking_confidence":
            MIN_TRACKING_CONFIDENCE,

    },

    "overall": {

        "valid_images": valid_images,

        "invalid_images": invalid_images,

        "hands_detected": detected_images,

        "failed_detection": failed_detection,

        "detection_rate_percent":
            round(
                detection_rate,
                2
            ),

    },

    "split_summary":
        split_summary,

    "class_summary":
        class_summary,

    "raw_data_modified": False,

    "clean_dataset_modified": False,

    "reports": {

        "csv": str(CSV_REPORT),

        "json": str(JSON_REPORT),

    },

}


with open(
    JSON_REPORT,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("PHASE 3C FINAL RESULTS")
print("=" * 75)

print(
    f"\nImages processed       : "
    f"{total_images:,}"
)

print(
    f"Valid images           : "
    f"{valid_images:,}"
)

print(
    f"Invalid images         : "
    f"{invalid_images:,}"
)

print(
    f"Hands detected         : "
    f"{detected_images:,}"
)

print(
    f"Detection failures     : "
    f"{failed_detection:,}"
)

print(
    f"Detection rate         : "
    f"{detection_rate:.2f}%"
)


print("\n" + "-" * 75)
print("SPLIT-WISE RESULTS")
print("-" * 75)

if not split_df.empty:

    print(
        split_df.to_string(
            index=False
        )
    )


print("\n" + "-" * 75)
print("CLASS-WISE RESULTS")
print("-" * 75)

if not class_df.empty:

    print(
        class_df.to_string(
            index=False
        )
    )


print("\n" + "=" * 75)

if detection_rate >= 80:

    print("RESULT: GOOD")

    print(
        "MediaPipe detects hands in "
        "most clean images."
    )

elif detection_rate >= 50:

    print("RESULT: MODERATE")

    print(
        "MediaPipe detection is partially "
        "successful. Further preprocessing "
        "may be required."
    )

else:

    print("RESULT: POOR")

    print(
        "MediaPipe detection is poor on "
        "this dataset."
    )

    print(
        "Do NOT proceed directly to "
        "MediaPipe-based gesture training."
    )


print("\nDetailed CSV:")
print(CSV_REPORT)

print("\nSummary JSON:")
print(JSON_REPORT)

print("\nRAW DATA WAS NOT MODIFIED.")
print("CLEAN DATASET WAS NOT MODIFIED.")

print("=" * 75)