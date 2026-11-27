import cv2
import time
import json
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "webcam_gesture_sequences_test"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

GESTURE = "wave"

NUM_SEQUENCES = 5
FRAMES_PER_SEQUENCE = 30

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Same ROI used in Phase 5J / 5N / 5P
ROI_X1 = 0.15
ROI_X2 = 0.85
ROI_Y1 = 0.10
ROI_Y2 = 0.90

JPEG_QUALITY = 95

# Delay between captured frames
FRAME_INTERVAL = 0.08


# ============================================================
# ROI
# ============================================================

def extract_roi(frame):

    h, w = frame.shape[:2]

    x1 = int(w * ROI_X1)
    x2 = int(w * ROI_X2)

    y1 = int(h * ROI_Y1)
    y2 = int(h * ROI_Y2)

    roi = frame[y1:y2, x1:x2]

    return roi, (x1, y1, x2, y2)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 5Q.1 - TEMPORAL SEQUENCE COLLECTION TEST")
    print("=" * 70)

    print(f"Gesture           : {GESTURE}")
    print(f"Sequences         : {NUM_SEQUENCES}")
    print(f"Frames/sequence   : {FRAMES_PER_SEQUENCE}")
    print(f"Total frames      : "
          f"{NUM_SEQUENCES * FRAMES_PER_SEQUENCE}")

    print()
    print(f"Output directory:")
    print(OUTPUT_DIR)

    # --------------------------------------------------------
    # Webcam
    # --------------------------------------------------------

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open webcam."
        )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    print()
    print("Webcam opened successfully.")
    print()
    print("Instructions:")
    print("1. Keep your hand inside the green ROI.")
    print("2. Press SPACE to start each sequence.")
    print("3. A 3-second countdown will occur.")
    print("4. Perform the WAVE gesture continuously.")
    print("5. 30 frames will be captured.")
    print("6. Repeat for 5 sequences.")
    print("7. Press Q to quit.")
    print()

    successful_sequences = 0
    total_frames_saved = 0

    # --------------------------------------------------------
    # Sequence loop
    # --------------------------------------------------------

    for sequence_number in range(
        1,
        NUM_SEQUENCES + 1
    ):

        sequence_dir = (
            OUTPUT_DIR
            / f"{GESTURE}_seq_{sequence_number:03d}"
        )

        # ----------------------------------------------------
        # WAIT FOR SPACE
        # ----------------------------------------------------

        while True:

            ret, frame = cap.read()

            if not ret:
                continue

            roi, coords = extract_roi(frame)

            x1, y1, x2, y2 = coords

            display = frame.copy()

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                display,
                f"Sequence {sequence_number}/"
                f"{NUM_SEQUENCES}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                "Press SPACE when ready",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display,
                "Gesture: WAVE",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "Phase 5Q.1 - Sequence Collection",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                break

            if key == ord("q"):

                cap.release()
                cv2.destroyAllWindows()
                return

        # ----------------------------------------------------
        # COUNTDOWN
        # ----------------------------------------------------

        print()
        print(
            f"Sequence {sequence_number}: "
            f"starting in 3 seconds..."
        )

        countdown_start = time.time()

        while time.time() - countdown_start < 3:

            ret, frame = cap.read()

            if not ret:
                continue

            remaining = (
                3
                - int(
                    time.time() - countdown_start
                )
            )

            cv2.putText(
                frame,
                str(max(1, remaining)),
                (280, 250),
                cv2.FONT_HERSHEY_SIMPLEX,
                4,
                (0, 255, 255),
                5
            )

            cv2.imshow(
                "Phase 5Q.1 - Sequence Collection",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                cap.release()
                cv2.destroyAllWindows()
                return

        # ----------------------------------------------------
        # CREATE SEQUENCE DIRECTORY
        # ----------------------------------------------------

        sequence_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        saved_frames = 0

        print(
            f"Capturing sequence "
            f"{sequence_number}..."
        )

        last_capture = time.time()

        # ----------------------------------------------------
        # CAPTURE FRAMES
        # ----------------------------------------------------

        while saved_frames < FRAMES_PER_SEQUENCE:

            ret, frame = cap.read()

            if not ret:
                continue

            roi, coords = extract_roi(frame)

            x1, y1, x2, y2 = coords

            now = time.time()

            if now - last_capture >= FRAME_INTERVAL:

                frame_number = saved_frames + 1

                filename = (
                    sequence_dir
                    / f"frame_{frame_number:03d}.jpg"
                )

                success = cv2.imwrite(
                    str(filename),
                    roi,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        JPEG_QUALITY
                    ]
                )

                if success:

                    saved_frames += 1
                    total_frames_saved += 1

                last_capture = now

            # ------------------------------------------------
            # DISPLAY
            # ------------------------------------------------

            display = frame.copy()

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                display,
                f"Sequence {sequence_number}/"
                f"{NUM_SEQUENCES}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"Gesture: WAVE",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"Frames: "
                f"{saved_frames}/"
                f"{FRAMES_PER_SEQUENCE}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Phase 5Q.1 - Sequence Collection",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                cap.release()
                cv2.destroyAllWindows()
                return

        successful_sequences += 1

        print(
            f"Sequence {sequence_number} complete: "
            f"{saved_frames} frames"
        )

        time.sleep(0.5)

    # --------------------------------------------------------
    # CLOSE
    # --------------------------------------------------------

    cap.release()
    cv2.destroyAllWindows()

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = {
        "phase": "5Q.1",
        "gesture": GESTURE,
        "num_sequences": NUM_SEQUENCES,
        "frames_per_sequence": FRAMES_PER_SEQUENCE,
        "total_frames_target":
            NUM_SEQUENCES * FRAMES_PER_SEQUENCE,
        "successful_sequences":
            successful_sequences,
        "total_frames_saved":
            total_frames_saved,
        "roi": {
            "x1": ROI_X1,
            "x2": ROI_X2,
            "y1": ROI_Y1,
            "y2": ROI_Y2
        },
        "image_width": FRAME_WIDTH,
        "image_height": FRAME_HEIGHT,
        "jpeg_quality": JPEG_QUALITY,
        "frame_interval_seconds": FRAME_INTERVAL
    }

    summary_path = (
        PROJECT_ROOT
        / "reports"
        / "phase5"
        / "phase5q1_sequence_test_summary.json"
    )

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    print()
    print("=" * 70)
    print("PHASE 5Q.1 COMPLETE")
    print("=" * 70)

    print(
        f"Successful sequences : "
        f"{successful_sequences}/"
        f"{NUM_SEQUENCES}"
    )

    print(
        f"Frames saved         : "
        f"{total_frames_saved}/"
        f"{NUM_SEQUENCES * FRAMES_PER_SEQUENCE}"
    )

    print()
    print("Dataset:")
    print(OUTPUT_DIR)

    print()
    print("Summary:")
    print(summary_path)


if __name__ == "__main__":
    main()