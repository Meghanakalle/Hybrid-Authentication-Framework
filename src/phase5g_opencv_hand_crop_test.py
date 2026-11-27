import cv2
import time
import json
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results" / "gesture"
SAMPLES_DIR = RESULTS_DIR / "phase5g_samples"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_PATH = (
    RESULTS_DIR
    / "phase5g_opencv_hand_crop_summary.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

TEST_DURATION = 30

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Central region where the user should place the hand.
ROI_X1 = 100
ROI_Y1 = 40
ROI_X2 = 540
ROI_Y2 = 440

MIN_CONTOUR_AREA = 2500
MAX_CONTOUR_AREA_RATIO = 0.45

MIN_WIDTH = 50
MIN_HEIGHT = 50

# Reject contours that are too close to the ROI borders.
BORDER_MARGIN = 8

# Save at most this many sample crops.
MAX_SAMPLES = 10


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 5G - OPENCV HAND-CROP FEASIBILITY TEST")
print("=" * 70)

print("Project root :", PROJECT_ROOT)
print()
print("MediaPipe is NOT used.")
print("A central ROI and stricter contour filtering will be used.")
print()
print("Place your hand clearly inside the central rectangle.")
print("Move the hand and make several gestures.")
print("The test automatically stops after 10 seconds.")
print()


# ============================================================
# WEBCAM
# ============================================================

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("RESULT: FAIL")
    print("Could not open webcam.")
    raise SystemExit(1)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

print("Webcam opened successfully.")
print()


# ============================================================
# VARIABLES
# ============================================================

start = time.time()

frames = 0
failed_reads = 0
candidate_frames = 0

crop_width_sum = 0.0
crop_height_sum = 0.0
crop_area_sum = 0.0

samples_saved = 0


# ============================================================
# PROCESSING
# ============================================================

try:

    while True:

        ret, frame = camera.read()

        if not ret:
            failed_reads += 1
            continue

        frames += 1

        elapsed = time.time() - start

        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, FRAME_HEIGHT)
        )

        # ----------------------------------------------------
        # Draw ROI
        # ----------------------------------------------------

        cv2.rectangle(
            frame,
            (ROI_X1, ROI_Y1),
            (ROI_X2, ROI_Y2),
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Place hand inside this box",
            (ROI_X1, ROI_Y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        # ----------------------------------------------------
        # Extract ROI
        # ----------------------------------------------------

        roi = frame[
            ROI_Y1:ROI_Y2,
            ROI_X1:ROI_X2
        ]

        # ----------------------------------------------------
        # HSV conversion
        # ----------------------------------------------------

        hsv = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2HSV
        )

        # Broad skin candidate range.
        lower_skin = (0, 35, 50)
        upper_skin = (30, 255, 255)

        mask = cv2.inRange(
            hsv,
            lower_skin,
            upper_skin
        )

        # ----------------------------------------------------
        # Morphological cleanup
        # ----------------------------------------------------

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5)
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # ----------------------------------------------------
        # Find contours
        # ----------------------------------------------------

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        best = None
        best_area = 0

        roi_area = (
            (ROI_X2 - ROI_X1)
            * (ROI_Y2 - ROI_Y1)
        )

        max_allowed_area = (
            roi_area * MAX_CONTOUR_AREA_RATIO
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < MIN_CONTOUR_AREA:
                continue

            if area > max_allowed_area:
                continue

            x, y, w, h = cv2.boundingRect(
                contour
            )

            if w < MIN_WIDTH or h < MIN_HEIGHT:
                continue

            # Reject contours touching ROI boundaries.
            if x <= BORDER_MARGIN:
                continue

            if y <= BORDER_MARGIN:
                continue

            if (
                x + w
                >= (ROI_X2 - ROI_X1 - BORDER_MARGIN)
            ):
                continue

            if (
                y + h
                >= (ROI_Y2 - ROI_Y1 - BORDER_MARGIN)
            ):
                continue

            if area > best_area:

                best_area = area
                best = (
                    x,
                    y,
                    w,
                    h,
                    contour
                )

        # ----------------------------------------------------
        # Candidate found
        # ----------------------------------------------------

        if best is not None:

            candidate_frames += 1

            x, y, w, h, contour = best

            crop = roi[
                y:y + h,
                x:x + w
            ]

            crop_width_sum += w
            crop_height_sum += h
            crop_area_sum += w * h

            # Draw bounding box on original frame.
            cv2.rectangle(
                frame,
                (
                    ROI_X1 + x,
                    ROI_Y1 + y
                ),
                (
                    ROI_X1 + x + w,
                    ROI_Y1 + y + h
                ),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "HAND CANDIDATE",
                (
                    ROI_X1 + x,
                    max(20, ROI_Y1 + y - 10)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # ------------------------------------------------
            # Save sample crops
            # ------------------------------------------------

            if (
                samples_saved < MAX_SAMPLES
                and w >= MIN_WIDTH
                and h >= MIN_HEIGHT
            ):

                sample_path = (
                    SAMPLES_DIR
                    / f"sample_{samples_saved + 1:02d}.jpg"
                )

                cv2.imwrite(
                    str(sample_path),
                    crop
                )

                samples_saved += 1

        else:

            cv2.putText(
                frame,
                "NO HAND CANDIDATE",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # ----------------------------------------------------
        # Detection percentage
        # ----------------------------------------------------

        detection_rate = (
            candidate_frames / frames * 100
            if frames > 0
            else 0
        )

        cv2.putText(
            frame,
            f"Candidate rate: {detection_rate:.1f}%",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Time: {elapsed:.1f}s / {TEST_DURATION}s",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.imshow(
            "Phase 5G - OpenCV Hand Crop Test",
            frame
        )

        # ----------------------------------------------------
        # Automatic stop
        # ----------------------------------------------------

        if elapsed >= TEST_DURATION:
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    elapsed = time.time() - start

    camera.release()
    cv2.destroyAllWindows()


# ============================================================
# FINAL METRICS
# ============================================================

fps = (
    frames / elapsed
    if elapsed > 0
    else 0
)

detection_rate = (
    candidate_frames / frames * 100
    if frames > 0
    else 0
)

average_crop_width = (
    crop_width_sum / candidate_frames
    if candidate_frames > 0
    else 0
)

average_crop_height = (
    crop_height_sum / candidate_frames
    if candidate_frames > 0
    else 0
)

average_crop_area = (
    crop_area_sum / candidate_frames
    if candidate_frames > 0
    else 0
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("PHASE 5G RESULTS")
print("=" * 70)

print(f"Frames captured          : {frames}")
print(f"Failed frame reads       : {failed_reads}")
print(f"Candidate frames         : {candidate_frames}")
print(f"Elapsed time             : {elapsed:.2f} seconds")
print(f"Average FPS              : {fps:.2f}")
print(
    f"Candidate detection rate : "
    f"{detection_rate:.2f}%"
)
print(
    f"Average crop width       : "
    f"{average_crop_width:.2f} pixels"
)
print(
    f"Average crop height      : "
    f"{average_crop_height:.2f} pixels"
)
print(
    f"Average crop area        : "
    f"{average_crop_area:.2f} pixels"
)
print(
    f"Sample crops saved       : "
    f"{samples_saved}"
)


# ============================================================
# INTERPRETATION
# ============================================================

print()
print("INTERPRETATION:")

if candidate_frames == 0:

    result = "FAIL"

    print(
        "No valid hand-like candidate regions were "
        "detected inside the constrained ROI."
    )

elif detection_rate >= 70:

    result = "PROMISING"

    print(
        "The constrained OpenCV pipeline detected "
        "candidate regions consistently."
    )

else:

    result = "REVIEW"

    print(
        "Candidate regions were detected, but "
        "not consistently enough."
    )


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "phase": "5G",
    "test": "OpenCV constrained hand-crop feasibility",
    "frames_captured": frames,
    "failed_frame_reads": failed_reads,
    "candidate_frames": candidate_frames,
    "elapsed_seconds": round(elapsed, 2),
    "average_fps": round(fps, 2),
    "candidate_detection_rate_percent": round(
        detection_rate,
        2
    ),
    "average_crop_width": round(
        average_crop_width,
        2
    ),
    "average_crop_height": round(
        average_crop_height,
        2
    ),
    "average_crop_area": round(
        average_crop_area,
        2
    ),
    "samples_saved": samples_saved,
    "roi": {
        "x1": ROI_X1,
        "y1": ROI_Y1,
        "x2": ROI_X2,
        "y2": ROI_Y2
    },
    "result": result,
    "note": (
        "This is a heuristic feasibility test. "
        "Candidate regions are not validated hand detections."
    )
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


print()
print("Summary saved to:")
print(SUMMARY_PATH)

print()
print("=" * 70)