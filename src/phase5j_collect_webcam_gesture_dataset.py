from pathlib import Path
import cv2
import csv
import time
import json


# ============================================================
# PHASE 5J
# CONTROLLED WEBCAM GESTURE DATASET COLLECTION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "webcam_gestures"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "gesture"
)

MANIFEST_PATH = (
    RESULTS_DIR
    / "phase5j_webcam_gesture_manifest.csv"
)

SUMMARY_PATH = (
    RESULTS_DIR
    / "phase5j_webcam_gesture_collection_summary.json"
)


DATASET_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# SETTINGS
# ============================================================

CAMERA_INDEX = 0

IMAGES_PER_CLASS = 200

COUNTDOWN_SECONDS = 3

CAPTURE_INTERVAL = 2

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CLASS_NAMES = [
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
# ROI
# ============================================================

ROI_X1_RATIO = 0.15
ROI_X2_RATIO = 0.85

ROI_Y1_RATIO = 0.10
ROI_Y2_RATIO = 0.90


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)
print("PHASE 5J - CONTROLLED WEBCAM GESTURE DATASET COLLECTION")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Dataset      : {DATASET_DIR}")
print()

print("Classes:")
for index, class_name in enumerate(CLASS_NAMES, start=1):
    print(f"  {index}. {class_name}")

print()

print(f"Images per class : {IMAGES_PER_CLASS}")
print(f"Total target     : {IMAGES_PER_CLASS * len(CLASS_NAMES)}")
print()

print("IMPORTANT:")
print("The existing HandNavigation dataset will NOT be modified.")
print("These are real webcam images for domain-specific training.")
print()


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    CAMERA_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    CAMERA_HEIGHT
)


if not cap.isOpened():

    print("ERROR: Could not open webcam.")
    raise SystemExit(1)


print("Webcam opened successfully.")
print()


# ============================================================
# MANIFEST
# ============================================================

manifest_rows = []

collection_start = time.time()


# ============================================================
# FUNCTION: COUNTDOWN
# ============================================================

def run_countdown(cap, class_name):

    countdown_start = time.time()

    while True:

        elapsed = time.time() - countdown_start

        remaining = COUNTDOWN_SECONDS - int(elapsed)

        if remaining <= 0:
            break

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(
            frame,
            1
        )

        height, width = frame.shape[:2]

        x1 = int(width * ROI_X1_RATIO)
        x2 = int(width * ROI_X2_RATIO)

        y1 = int(height * ROI_Y1_RATIO)
        y2 = int(height * ROI_Y2_RATIO)

        display = frame.copy()

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (255, 255, 0),
            3
        )

        cv2.putText(
            display,
            class_name,
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"STARTING IN {remaining}",
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 255),
            3
        )

        cv2.putText(
            display,
            "Keep hand inside ROI",
            (30, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Phase 5J - Dataset Collection",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            return False

    return True


# ============================================================
# CLASS COLLECTION
# ============================================================

for class_index, class_name in enumerate(
    CLASS_NAMES,
    start=1
):

    class_dir = (
        DATASET_DIR
        / class_name
    )

    class_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    print()
    print("=" * 70)
    print(
        f"CLASS {class_index}/{len(CLASS_NAMES)} : "
        f"{class_name.upper()}"
    )
    print("=" * 70)

    print()
    print(
        f"Target images: {IMAGES_PER_CLASS}"
    )

    print()
    print("Instructions:")
    print("1. Position your hand inside the yellow ROI.")
    print("2. Make the required gesture.")
    print("3. Press SPACE when ready.")
    print("4. A 3-second countdown will begin.")
    print("5. Keep performing the SAME gesture while images are captured.")
    print("6. Press Q to stop the entire collection.")
    print()


    # --------------------------------------------------------
    # WAIT FOR USER
    # --------------------------------------------------------

    ready = False

    while not ready:

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(
            frame,
            1
        )

        height, width = frame.shape[:2]

        x1 = int(width * ROI_X1_RATIO)
        x2 = int(width * ROI_X2_RATIO)

        y1 = int(height * ROI_Y1_RATIO)
        y2 = int(height * ROI_Y2_RATIO)

        display = frame.copy()

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (255, 255, 0),
            3
        )

        cv2.putText(
            display,
            f"GESTURE: {class_name}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            "Position hand inside ROI",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            "Press SPACE to start",
            (30, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "Press Q to quit",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Phase 5J - Dataset Collection",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            cap.release()
            cv2.destroyAllWindows()

            print()
            print("Collection stopped by user.")

            raise SystemExit(0)

        if key == 32:

            ready = True


    # --------------------------------------------------------
    # COUNTDOWN
    # --------------------------------------------------------

    print()
    print(
        f"Preparing to capture {class_name}..."
    )

    if not run_countdown(
        cap,
        class_name
    ):

        cap.release()
        cv2.destroyAllWindows()

        print("Collection stopped.")
        raise SystemExit(0)


    # --------------------------------------------------------
    # CAPTURE
    # --------------------------------------------------------

    captured = 0

    frame_counter = 0

    capture_start = time.time()

    print(
        f"CAPTURING {class_name.upper()}..."
    )


    while captured < IMAGES_PER_CLASS:

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(
            frame,
            1
        )

        frame_counter += 1

        height, width = frame.shape[:2]

        x1 = int(width * ROI_X1_RATIO)
        x2 = int(width * ROI_X2_RATIO)

        y1 = int(height * ROI_Y1_RATIO)
        y2 = int(height * ROI_Y2_RATIO)


        # ----------------------------------------------------
        # ROI
        # ----------------------------------------------------

        roi = frame[
            y1:y2,
            x1:x2
        ]


        # ----------------------------------------------------
        # CAPTURE EVERY NTH FRAME
        # ----------------------------------------------------

        if frame_counter % CAPTURE_INTERVAL == 0:

            filename = (
                f"{class_name}_"
                f"{captured + 1:04d}.jpg"
            )

            output_path = (
                class_dir
                / filename
            )


            success = cv2.imwrite(
                str(output_path),
                roi,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    95
                ]
            )


            if success:

                captured += 1

                relative_path = (
                    output_path
                    .relative_to(
                        PROJECT_ROOT
                    )
                    .as_posix()
                )


                manifest_rows.append({
                    "class": class_name,
                    "filename": filename,
                    "relative_path": relative_path,
                    "width": roi.shape[1],
                    "height": roi.shape[0],
                    "capture_index": captured
                })


        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        display = frame.copy()

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            display,
            f"GESTURE: {class_name}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Captured: {captured}/{IMAGES_PER_CLASS}",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "KEEP THE SAME GESTURE",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Phase 5J - Dataset Collection",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            cap.release()
            cv2.destroyAllWindows()

            print()
            print("Collection stopped by user.")

            raise SystemExit(0)


    capture_elapsed = (
        time.time()
        - capture_start
    )

    print()
    print(
        f"Completed {class_name}: "
        f"{captured} images"
    )

    print(
        f"Capture time: "
        f"{capture_elapsed:.2f} seconds"
    )


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()


# ============================================================
# WRITE MANIFEST
# ============================================================

fieldnames = [
    "class",
    "filename",
    "relative_path",
    "width",
    "height",
    "capture_index"
]


with open(
    MANIFEST_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(
        manifest_rows
    )


# ============================================================
# COUNTS
# ============================================================

class_counts = {}

for class_name in CLASS_NAMES:

    class_dir = (
        DATASET_DIR
        / class_name
    )

    count = len(
        list(
            class_dir.glob("*.jpg")
        )
    )

    class_counts[class_name] = count


total_images = sum(
    class_counts.values()
)


# ============================================================
# SUMMARY
# ============================================================

summary = {

    "phase": "5J",

    "method":
        "Controlled webcam ROI gesture collection",

    "camera_index":
        CAMERA_INDEX,

    "images_per_class_target":
        IMAGES_PER_CLASS,

    "total_target":
        IMAGES_PER_CLASS * len(CLASS_NAMES),

    "total_images_collected":
        total_images,

    "classes":
        CLASS_NAMES,

    "class_counts":
        class_counts,

    "roi": {
        "x1_ratio": ROI_X1_RATIO,
        "x2_ratio": ROI_X2_RATIO,
        "y1_ratio": ROI_Y1_RATIO,
        "y2_ratio": ROI_Y2_RATIO
    },

    "capture_interval_frames":
        CAPTURE_INTERVAL,

    "collection_elapsed_seconds":
        time.time() - collection_start,

    "manifest":
        str(MANIFEST_PATH),

    "dataset_directory":
        str(DATASET_DIR)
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
# FINAL OUTPUT
# ============================================================

print()
print("=" * 70)
print("PHASE 5J COLLECTION COMPLETE")
print("=" * 70)

for class_name in CLASS_NAMES:

    print(
        f"{class_name:<15}: "
        f"{class_counts[class_name]}"
    )

print()
print(
    f"Total images collected : "
    f"{total_images}"
)

print()
print("Dataset:")
print(DATASET_DIR)

print()
print("Manifest:")
print(MANIFEST_PATH)

print()
print("Summary:")
print(SUMMARY_PATH)

print("=" * 70)