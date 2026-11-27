from pathlib import Path
import cv2
import numpy as np
import json
import time
import shutil



# ============================================================
# PHASE 5I - MOTION-BASED HAND REGION FEASIBILITY TEST
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results" / "gesture"
SAMPLES_DIR = RESULTS_DIR / "phase5i_motion_samples"
SUMMARY_PATH = RESULTS_DIR / "phase5i_motion_hand_region_summary.json"

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

# Remove old samples so this run is clean
for item in SAMPLES_DIR.iterdir():
    if item.is_file():
        item.unlink()
    elif item.is_dir():
        shutil.rmtree(item)


# ============================================================
# PARAMETERS
# ============================================================

TEST_SECONDS = 30

CAMERA_INDEX = 0

# Central ROI
ROI_X1_RATIO = 0.20
ROI_X2_RATIO = 0.80
ROI_Y1_RATIO = 0.10
ROI_Y2_RATIO = 0.95

# Motion detection
MIN_CONTOUR_AREA = 1200
MAX_CONTOUR_AREA = 90000

MIN_WIDTH = 40
MIN_HEIGHT = 40

MAX_ASPECT_RATIO = 4.0

# Morphological filtering
KERNEL_SIZE = 5

# Save at most 10 sample crops
MAX_SAMPLES = 10


print("=" * 70)
print("PHASE 5I - MOTION-BASED HAND REGION FEASIBILITY TEST")
print("=" * 70)
print(f"Project root : {PROJECT_ROOT}")
print(f"Output       : {SAMPLES_DIR}")
print()
print("MediaPipe is NOT used.")
print("Motion-based foreground detection will be evaluated.")
print()
print("Place your hand inside the central ROI.")
print("Move your hand slowly through several gestures.")
print(f"The test automatically stops after {TEST_SECONDS} seconds.")
print()


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    raise SystemExit(1)

print("Webcam opened successfully.")
print()


# ============================================================
# BACKGROUND SUBTRACTOR
# ============================================================

background_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=300,
    varThreshold=35,
    detectShadows=True
)


kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (KERNEL_SIZE, KERNEL_SIZE)
)


# ============================================================
# STATISTICS
# ============================================================

start_time = time.time()

frames_captured = 0
failed_reads = 0
candidate_frames = 0

crop_widths = []
crop_heights = []
crop_areas = []

sample_count = 0

fps_start = time.time()


# ============================================================
# MAIN LOOP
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

    height, width = frame.shape[:2]

    # --------------------------------------------------------
    # CENTRAL ROI
    # --------------------------------------------------------

    x1 = int(width * ROI_X1_RATIO)
    x2 = int(width * ROI_X2_RATIO)

    y1 = int(height * ROI_Y1_RATIO)
    y2 = int(height * ROI_Y2_RATIO)

    roi = frame[y1:y2, x1:x2]

    # --------------------------------------------------------
    # BACKGROUND SUBTRACTION
    # --------------------------------------------------------

    fg_mask = background_subtractor.apply(
        roi,
        learningRate=0.003
    )

    # Remove shadows
    _, fg_mask = cv2.threshold(
        fg_mask,
        200,
        255,
        cv2.THRESH_BINARY
    )

    # --------------------------------------------------------
    # MORPHOLOGICAL CLEANUP
    # --------------------------------------------------------

    fg_mask = cv2.morphologyEx(
        fg_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    fg_mask = cv2.morphologyEx(
        fg_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    fg_mask = cv2.dilate(
        fg_mask,
        kernel,
        iterations=1
    )

    # --------------------------------------------------------
    # FIND CONTOURS
    # --------------------------------------------------------

    contours, _ = cv2.findContours(
        fg_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_candidate = None
    best_score = -1

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_CONTOUR_AREA:
            continue

        if area > MAX_CONTOUR_AREA:
            continue

        cx, cy, cw, ch = cv2.boundingRect(contour)

        if cw < MIN_WIDTH or ch < MIN_HEIGHT:
            continue

        aspect_ratio = max(cw / float(ch), ch / float(cw))

        if aspect_ratio > MAX_ASPECT_RATIO:
            continue

        # Solidity
        contour_area = float(area)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)

        if hull_area <= 0:
            continue

        solidity = contour_area / hull_area

        if solidity < 0.25:
            continue

        # Score favors reasonably large and compact regions
        score = (
            min(area / 20000.0, 1.0)
            + solidity
        )

        if score > best_score:
            best_score = score
            best_candidate = (cx, cy, cw, ch, area)

    # --------------------------------------------------------
    # CANDIDATE FOUND
    # --------------------------------------------------------

    display_frame = frame.copy()

    # Draw ROI
    cv2.rectangle(
        display_frame,
        (x1, y1),
        (x2, y2),
        (255, 255, 0),
        2
    )

    if best_candidate is not None:

        cx, cy, cw, ch, area = best_candidate

        # Convert ROI coordinates to full-frame coordinates
        fx1 = x1 + cx
        fy1 = y1 + cy
        fx2 = fx1 + cw
        fy2 = fy1 + ch

        # Add padding
        pad_x = int(cw * 0.20)
        pad_y = int(ch * 0.20)

        fx1 = max(0, fx1 - pad_x)
        fy1 = max(0, fy1 - pad_y)
        fx2 = min(width, fx2 + pad_x)
        fy2 = min(height, fy2 + pad_y)

        crop = frame[fy1:fy2, fx1:fx2]

        if crop.size > 0:

            candidate_frames += 1

            crop_h, crop_w = crop.shape[:2]

            crop_widths.append(crop_w)
            crop_heights.append(crop_h)
            crop_areas.append(crop_w * crop_h)

            # Draw candidate
            cv2.rectangle(
                display_frame,
                (fx1, fy1),
                (fx2, fy2),
                (0, 255, 0),
                3
            )

            cv2.putText(
                display_frame,
                "MOTION CANDIDATE",
                (fx1, max(30, fy1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Save sample crops
            if sample_count < MAX_SAMPLES:

                sample_path = (
                    SAMPLES_DIR /
                    f"sample_{sample_count + 1:02d}.jpg"
                )

                cv2.imwrite(
                    str(sample_path),
                    crop
                )

                sample_count += 1

    # --------------------------------------------------------
    # DISPLAY INFORMATION
    # --------------------------------------------------------

    current_fps = frames_captured / max(
        time.time() - fps_start,
        0.001
    )

    cv2.putText(
        display_frame,
        f"Candidates: {candidate_frames}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"FPS: {current_fps:.1f}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow(
        "Phase 5I - Motion Hand Detection",
        display_frame
    )

    # Optional real-time mask window
    cv2.imshow(
        "Phase 5I - Motion Mask",
        fg_mask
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
# FINAL STATISTICS
# ============================================================

elapsed_total = time.time() - start_time

average_fps = (
    frames_captured / elapsed_total
    if elapsed_total > 0
    else 0
)

candidate_rate = (
    candidate_frames / frames_captured * 100
    if frames_captured > 0
    else 0
)

average_crop_width = (
    float(np.mean(crop_widths))
    if crop_widths
    else 0
)

average_crop_height = (
    float(np.mean(crop_heights))
    if crop_heights
    else 0
)

average_crop_area = (
    float(np.mean(crop_areas))
    if crop_areas
    else 0
)


# ============================================================
# INTERPRETATION
# ============================================================

if candidate_rate >= 70:

    interpretation = (
        "Motion-based candidate detection was consistent. "
        "Candidate crops should be visually inspected before "
        "using them for gesture classification."
    )

elif candidate_rate >= 40:

    interpretation = (
        "Motion-based candidate detection was moderately successful. "
        "Further tuning or improved hand positioning may be required."
    )

elif candidate_rate > 0:

    interpretation = (
        "Motion-based candidate regions were detected, "
        "but detection was inconsistent."
    )

else:

    interpretation = (
        "No valid motion-based candidate regions were detected."
    )


# ============================================================
# SUMMARY
# ============================================================

summary = {
    "phase": "5I",
    "method": "OpenCV MOG2 motion-based foreground detection",
    "mediapipe_used": False,

    "test_seconds": TEST_SECONDS,

    "frames_captured": frames_captured,
    "failed_frame_reads": failed_reads,

    "candidate_frames": candidate_frames,
    "candidate_detection_rate_percent": candidate_rate,

    "elapsed_seconds": elapsed_total,
    "average_fps": average_fps,

    "average_crop_width_pixels": average_crop_width,
    "average_crop_height_pixels": average_crop_height,
    "average_crop_area_pixels": average_crop_area,

    "sample_crops_saved": sample_count,

    "interpretation": interpretation,

    "roi": {
        "x1_ratio": ROI_X1_RATIO,
        "x2_ratio": ROI_X2_RATIO,
        "y1_ratio": ROI_Y1_RATIO,
        "y2_ratio": ROI_Y2_RATIO
    }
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
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("PHASE 5I RESULTS")
print("=" * 70)

print(f"Frames captured          : {frames_captured}")
print(f"Failed frame reads       : {failed_reads}")
print(f"Candidate frames         : {candidate_frames}")
print(f"Elapsed time             : {elapsed_total:.2f} seconds")
print(f"Average FPS              : {average_fps:.2f}")
print(
    f"Candidate detection rate : "
    f"{candidate_rate:.2f}%"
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

print(f"Sample crops saved       : {sample_count}")

print()
print("INTERPRETATION:")
print(interpretation)

print()
print("Samples saved to:")
print(SAMPLES_DIR)

print()
print("Summary saved to:")
print(SUMMARY_PATH)

print("=" * 70)