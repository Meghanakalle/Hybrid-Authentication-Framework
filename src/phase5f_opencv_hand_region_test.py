import cv2
import time
import json
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results" / "gesture"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_PATH = (
    RESULTS_DIR
    / "phase5f_opencv_hand_region_summary.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

TEST_DURATION = 10

# Minimum contour area considered potentially useful
MIN_CONTOUR_AREA = 2500

# Minimum bounding-box dimensions
MIN_WIDTH = 40
MIN_HEIGHT = 40


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 5F - OPENCV HAND-REGION FEASIBILITY TEST")
print("=" * 70)

print("Project root :", PROJECT_ROOT)
print()
print("MediaPipe is not used in this test.")
print("OpenCV foreground/contour processing will be evaluated.")
print()
print("Show your hand clearly in front of the camera.")
print("The test will automatically stop after 10 seconds.")
print()


# ============================================================
# WEBCAM
# ============================================================

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("RESULT: FAIL")
    print("Could not open webcam.")
    raise SystemExit(1)

print("Webcam opened successfully.")
print()


# ============================================================
# VARIABLES
# ============================================================

start = time.time()

frames = 0
failed_reads = 0
candidate_frames = 0

largest_area_sum = 0.0
candidate_area_sum = 0.0

width_sum = 0.0
height_sum = 0.0

detection_percent = 0.0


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

        # ----------------------------------------------------
        # Resize for processing
        # ----------------------------------------------------

        frame_small = cv2.resize(
            frame,
            (640, 480)
        )

        # ----------------------------------------------------
        # Convert BGR -> HSV
        # ----------------------------------------------------

        hsv = cv2.cvtColor(
            frame_small,
            cv2.COLOR_BGR2HSV
        )

        # ----------------------------------------------------
        # Skin-color candidate mask
        #
        # This is deliberately a broad heuristic.
        # It is NOT a hand detector.
        # ----------------------------------------------------

        lower_skin = (0, 30, 60)
        upper_skin = (25, 255, 255)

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

        best_contour = None
        best_area = 0

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < MIN_CONTOUR_AREA:
                continue

            x, y, w, h = cv2.boundingRect(
                contour
            )

            if w < MIN_WIDTH or h < MIN_HEIGHT:
                continue

            if area > best_area:

                best_area = area
                best_contour = contour

        # ----------------------------------------------------
        # Candidate found
        # ----------------------------------------------------

        if best_contour is not None:

            candidate_frames += 1

            x, y, w, h = cv2.boundingRect(
                best_contour
            )

            candidate_area_sum += best_area

            width_sum += w
            height_sum += h

            # Draw candidate region
            cv2.rectangle(
                frame_small,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame_small,
                "Candidate region detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        else:

            cv2.putText(
                frame_small,
                "No candidate region",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        if best_area > largest_area_sum:
            largest_area_sum = best_area

        detection_percent = (
            candidate_frames / frames * 100
            if frames > 0
            else 0
        )

        cv2.putText(
            frame_small,
            f"Detection: {detection_percent:.1f}%",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame_small,
            f"Time: {elapsed:.1f}s / {TEST_DURATION}s",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.imshow(
            "Phase 5F - OpenCV Hand Region Test",
            frame_small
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
# FINAL STATISTICS
# ============================================================

fps = (
    frames / elapsed
    if elapsed > 0
    else 0
)

detection_percent = (
    candidate_frames / frames * 100
    if frames > 0
    else 0
)

average_candidate_area = (
    candidate_area_sum / candidate_frames
    if candidate_frames > 0
    else 0
)

average_width = (
    width_sum / candidate_frames
    if candidate_frames > 0
    else 0
)

average_height = (
    height_sum / candidate_frames
    if candidate_frames > 0
    else 0
)


# ============================================================
# OUTPUT
# ============================================================

print()
print("=" * 70)
print("PHASE 5F RESULTS")
print("=" * 70)

print(f"Frames captured          : {frames}")
print(f"Failed frame reads       : {failed_reads}")
print(f"Candidate frames         : {candidate_frames}")
print(f"Elapsed time             : {elapsed:.2f} seconds")
print(f"Average FPS              : {fps:.2f}")
print(
    f"Candidate detection rate : "
    f"{detection_percent:.2f}%"
)
print(
    f"Average candidate area   : "
    f"{average_candidate_area:.2f} pixels"
)
print(
    f"Average candidate width  : "
    f"{average_width:.2f} pixels"
)
print(
    f"Average candidate height : "
    f"{average_height:.2f} pixels"
)


# ============================================================
# INTERPRETATION
# ============================================================

print()
print("INTERPRETATION:")

if candidate_frames == 0:

    print(
        "No sufficiently large foreground/skin-color "
        "candidate regions were detected."
    )

    result = "REVIEW"

elif detection_percent >= 70:

    print(
        "A candidate hand-like region was detected "
        "in most frames."
    )

    result = "PROMISING"

else:

    print(
        "Candidate regions were detected, but not "
        "consistently enough for immediate use."
    )

    result = "REVIEW"


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "phase": "5F",
    "test": "OpenCV hand-region feasibility",
    "frames_captured": frames,
    "failed_frame_reads": failed_reads,
    "candidate_frames": candidate_frames,
    "elapsed_seconds": round(elapsed, 2),
    "average_fps": round(fps, 2),
    "candidate_detection_rate_percent": round(
        detection_percent,
        2
    ),
    "average_candidate_area": round(
        average_candidate_area,
        2
    ),
    "average_candidate_width": round(
        average_width,
        2
    ),
    "average_candidate_height": round(
        average_height,
        2
    ),
    "result": result,
    "note": (
        "This is a heuristic OpenCV feasibility test, "
        "not a validated hand detector."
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