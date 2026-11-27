import cv2
import time
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results" / "gesture"
DIAGNOSTIC_DIR = RESULTS_DIR / "phase5h_diagnostics"

DIAGNOSTIC_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

TEST_DURATION = 30

WIDTH = 640
HEIGHT = 480

# Central ROI
ROI_X1 = 100
ROI_Y1 = 40
ROI_X2 = 540
ROI_Y2 = 440

MIN_CONTOUR_AREA = 500


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 5H - OPENCV SEGMENTATION DIAGNOSTIC")
print("=" * 70)

print("Project root :", PROJECT_ROOT)
print("Output       :", DIAGNOSTIC_DIR)
print()
print("MediaPipe is NOT used.")
print()
print("Place your hand clearly inside the yellow ROI.")
print("Move your hand slowly for several seconds.")
print("The test automatically stops after 10 seconds.")
print()


# ============================================================
# WEBCAM
# ============================================================

camera = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)

if not camera.isOpened():

    print("RESULT: FAIL")
    print("Could not open webcam.")
    raise SystemExit(1)

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    WIDTH
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    HEIGHT
)

print("Webcam opened successfully.")
print()


# ============================================================
# VARIABLES
# ============================================================

start = time.time()

frames = 0
saved_diagnostics = 0

MAX_DIAGNOSTICS = 5


# ============================================================
# PROCESS
# ============================================================

try:

    while True:

        ret, frame = camera.read()

        if not ret:
            continue

        frames += 1

        elapsed = time.time() - start

        frame = cv2.resize(
            frame,
            (WIDTH, HEIGHT)
        )

        # ----------------------------------------------------
        # ROI
        # ----------------------------------------------------

        roi = frame[
            ROI_Y1:ROI_Y2,
            ROI_X1:ROI_X2
        ]

        roi_display = roi.copy()

        # ----------------------------------------------------
        # HSV
        # ----------------------------------------------------

        hsv = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2HSV
        )

        # Broad skin candidate range
        lower_skin = (
            0,
            20,
            40
        )

        upper_skin = (
            35,
            255,
            255
        )

        mask = cv2.inRange(
            hsv,
            lower_skin,
            upper_skin
        )

        # ----------------------------------------------------
        # Morphology
        # ----------------------------------------------------

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5)
        )

        mask_clean = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        mask_clean = cv2.morphologyEx(
            mask_clean,
            cv2.MORPH_CLOSE,
            kernel
        )

        # ----------------------------------------------------
        # Contours
        # ----------------------------------------------------

        contours, _ = cv2.findContours(
            mask_clean,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contour_view = roi.copy()

        valid_contours = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < MIN_CONTOUR_AREA:
                continue

            x, y, w, h = cv2.boundingRect(
                contour
            )

            valid_contours.append(
                (
                    area,
                    x,
                    y,
                    w,
                    h
                )
            )

        # ----------------------------------------------------
        # Draw contours
        # ----------------------------------------------------

        for (
            area,
            x,
            y,
            w,
            h
        ) in valid_contours:

            cv2.rectangle(
                contour_view,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                contour_view,
                f"{int(area)}",
                (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

        # ----------------------------------------------------
        # Draw ROI on original
        # ----------------------------------------------------

        original_display = frame.copy()

        cv2.rectangle(
            original_display,
            (ROI_X1, ROI_Y1),
            (ROI_X2, ROI_Y2),
            (255, 255, 0),
            2
        )

        cv2.putText(
            original_display,
            "PLACE HAND HERE",
            (ROI_X1, ROI_Y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.imshow(
            "Original + ROI",
            original_display
        )

        cv2.imshow(
            "HSV Mask",
            mask_clean
        )

        cv2.imshow(
            "Detected Contours",
            contour_view
        )

        # ----------------------------------------------------
        # Save diagnostics
        #
        # Save one frame approximately every 2 seconds.
        # ----------------------------------------------------

        if (
            saved_diagnostics < MAX_DIAGNOSTICS
            and elapsed >= saved_diagnostics * 2
        ):

            timestamp = (
                f"{saved_diagnostics + 1:02d}"
            )

            cv2.imwrite(
                str(
                    DIAGNOSTIC_DIR
                    / f"{timestamp}_original.jpg"
                ),
                original_display
            )

            cv2.imwrite(
                str(
                    DIAGNOSTIC_DIR
                    / f"{timestamp}_roi.jpg"
                ),
                roi_display
            )

            cv2.imwrite(
                str(
                    DIAGNOSTIC_DIR
                    / f"{timestamp}_mask.jpg"
                ),
                mask_clean
            )

            cv2.imwrite(
                str(
                    DIAGNOSTIC_DIR
                    / f"{timestamp}_contours.jpg"
                ),
                contour_view
            )

            saved_diagnostics += 1

        # ----------------------------------------------------
        # Stop after duration
        # ----------------------------------------------------

        if elapsed >= TEST_DURATION:
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()


# ============================================================
# FINAL
# ============================================================

elapsed = time.time() - start

fps = (
    frames / elapsed
    if elapsed > 0
    else 0
)

print()
print("=" * 70)
print("PHASE 5H RESULTS")
print("=" * 70)

print(f"Frames captured      : {frames}")
print(f"Elapsed time         : {elapsed:.2f} seconds")
print(f"Average FPS          : {fps:.2f}")
print(f"Diagnostic sets saved: {saved_diagnostics}")
print()
print("Diagnostics saved to:")
print(DIAGNOSTIC_DIR)
print()
print("RESULT: PASS")
print("Segmentation diagnostics were captured successfully.")
print("=" * 70)