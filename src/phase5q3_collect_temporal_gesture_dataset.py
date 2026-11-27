import cv2
import csv
import json
import time
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "webcam_gesture_sequences"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase5"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "gesture"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

GESTURES = [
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

SEQUENCES_PER_GESTURE = 30
FRAMES_PER_SEQUENCE = 30

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Same ROI used throughout the webcam experiments
ROI_X1 = 0.15
ROI_X2 = 0.85
ROI_Y1 = 0.10
ROI_Y2 = 0.90

JPEG_QUALITY = 95

# Approximately 30 frames over ~3 seconds
FRAME_INTERVAL = 0.10

COUNTDOWN_SECONDS = 3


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
# COUNTDOWN
# ============================================================

def countdown(cap, gesture, sequence_number):

    start = time.time()

    while time.time() - start < COUNTDOWN_SECONDS:

        ret, frame = cap.read()

        if not ret:
            continue

        elapsed = time.time() - start

        remaining = (
            COUNTDOWN_SECONDS
            - int(elapsed)
        )

        display = frame.copy()

        roi, coords = extract_roi(frame)

        x1, y1, x2, y2 = coords

        cv2.rectangle(
            display,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"{gesture.upper()}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Sequence {sequence_number}/"
            f"{SEQUENCES_PER_GESTURE}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            str(max(1, remaining)),
            (280, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            4,
            (0, 255, 255),
            5
        )

        cv2.imshow(
            "Phase 5Q.3 - Temporal Dataset Collection",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            return False

    return True


# ============================================================
# CAPTURE ONE SEQUENCE
# ============================================================

def capture_sequence(
    cap,
    gesture,
    sequence_number
):

    sequence_dir = (
        OUTPUT_DIR
        / gesture
        / f"sequence_{sequence_number:03d}"
    )

    sequence_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    saved_frames = 0

    sequence_start = time.time()

    last_capture = sequence_start

    while saved_frames < FRAMES_PER_SEQUENCE:

        ret, frame = cap.read()

        if not ret:
            continue

        roi, coords = extract_roi(frame)

        x1, y1, x2, y2 = coords

        current_time = time.time()

        if (
            current_time - last_capture
            >= FRAME_INTERVAL
        ):

            frame_number = saved_frames + 1

            image_path = (
                sequence_dir
                / f"frame_{frame_number:03d}.jpg"
            )

            success = cv2.imwrite(
                str(image_path),
                roi,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    JPEG_QUALITY
                ]
            )

            if success:

                saved_frames += 1
                last_capture = current_time

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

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
            f"Gesture: {gesture.upper()}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Sequence: "
            f"{sequence_number}/"
            f"{SEQUENCES_PER_GESTURE}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Frame: "
            f"{saved_frames}/"
            f"{FRAMES_PER_SEQUENCE}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "Perform gesture continuously",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Phase 5Q.3 - Temporal Dataset Collection",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            return None

    elapsed = time.time() - sequence_start

    return {
        "gesture": gesture,
        "sequence_number": sequence_number,
        "frames": saved_frames,
        "elapsed_seconds": elapsed,
        "sequence_path": str(sequence_dir)
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 5Q.3 - FULL TEMPORAL GESTURE DATASET COLLECTION")
    print("=" * 70)

    print()
    print("Configuration")
    print("-" * 70)

    print(
        f"Gestures              : "
        f"{len(GESTURES)}"
    )

    print(
        f"Sequences / gesture   : "
        f"{SEQUENCES_PER_GESTURE}"
    )

    print(
        f"Frames / sequence     : "
        f"{FRAMES_PER_SEQUENCE}"
    )

    print(
        f"Total sequences       : "
        f"{len(GESTURES) * SEQUENCES_PER_GESTURE}"
    )

    print(
        f"Total frames          : "
        f"{len(GESTURES) * SEQUENCES_PER_GESTURE * FRAMES_PER_SEQUENCE}"
    )

    print(
        f"Frame interval        : "
        f"{FRAME_INTERVAL} sec"
    )

    print()
    print("Output:")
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
    print("IMPORTANT:")
    print(
        "For every sequence, perform the requested "
        "gesture continuously."
    )

    print(
        "Use natural movement rather than keeping "
        "the hand completely static."
    )

    print(
        "For clockwise/anticlockwise/wave, make "
        "the movement clearly visible."
    )

    print()
    print(
        "Press SPACE to start each sequence."
    )

    print(
        "Press Q at any time to stop."
    )

    print()

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    manifest_path = (
        RESULT_DIR
        / "phase5q3_temporal_sequence_manifest.csv"
    )

    manifest_rows = []

    start_time = time.time()

    interrupted = False

    # ========================================================
    # GESTURE LOOP
    # ========================================================

    for gesture_index, gesture in enumerate(
        GESTURES,
        start=1
    ):

        print()
        print("=" * 70)
        print(
            f"GESTURE {gesture_index}/"
            f"{len(GESTURES)}: "
            f"{gesture.upper()}"
        )
        print("=" * 70)

        for sequence_number in range(
            1,
            SEQUENCES_PER_GESTURE + 1
        ):

            # ------------------------------------------------
            # Wait for SPACE
            # ------------------------------------------------

            ready = False

            while not ready:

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
                    f"Gesture: {gesture.upper()}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    display,
                    f"Sequence "
                    f"{sequence_number}/"
                    f"{SEQUENCES_PER_GESTURE}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    display,
                    "Press SPACE when ready",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display,
                    "Q = quit",
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "Phase 5Q.3 - Temporal Dataset Collection",
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord(" "):

                    ready = True

                elif key == ord("q"):

                    interrupted = True
                    break

            if interrupted:
                break

            # ------------------------------------------------
            # Countdown
            # ------------------------------------------------

            if not countdown(
                cap,
                gesture,
                sequence_number
            ):

                interrupted = True
                break

            # ------------------------------------------------
            # Capture
            # ------------------------------------------------

            result = capture_sequence(
                cap,
                gesture,
                sequence_number
            )

            if result is None:

                interrupted = True
                break

            manifest_rows.append(result)

            print(
                f"{gesture} | "
                f"sequence "
                f"{sequence_number}/"
                f"{SEQUENCES_PER_GESTURE} | "
                f"{result['frames']} frames | "
                f"{result['elapsed_seconds']:.2f}s"
            )

        if interrupted:
            break

    # --------------------------------------------------------
    # Close webcam
    # --------------------------------------------------------

    cap.release()
    cv2.destroyAllWindows()

    # ========================================================
    # SAVE MANIFEST
    # ========================================================

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        fieldnames = [
            "gesture",
            "sequence_number",
            "frames",
            "elapsed_seconds",
            "sequence_path"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            manifest_rows
        )

    # ========================================================
    # COUNTS
    # ========================================================

    sequence_counts = {
        gesture: 0
        for gesture in GESTURES
    }

    frame_counts = {
        gesture: 0
        for gesture in GESTURES
    }

    for row in manifest_rows:

        gesture = row["gesture"]

        sequence_counts[gesture] += 1

        frame_counts[gesture] += int(
            row["frames"]
        )

    total_sequences = sum(
        sequence_counts.values()
    )

    total_frames = sum(
        frame_counts.values()
    )

    elapsed_total = (
        time.time() - start_time
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {
        "phase": "5Q.3",
        "gestures": GESTURES,
        "sequences_per_gesture_target":
            SEQUENCES_PER_GESTURE,
        "frames_per_sequence":
            FRAMES_PER_SEQUENCE,
        "total_sequences_target":
            len(GESTURES)
            * SEQUENCES_PER_GESTURE,
        "total_frames_target":
            len(GESTURES)
            * SEQUENCES_PER_GESTURE
            * FRAMES_PER_SEQUENCE,
        "sequence_counts":
            sequence_counts,
        "frame_counts":
            frame_counts,
        "total_sequences_collected":
            total_sequences,
        "total_frames_collected":
            total_frames,
        "frame_interval_seconds":
            FRAME_INTERVAL,
        "roi": {
            "x1": ROI_X1,
            "x2": ROI_X2,
            "y1": ROI_Y1,
            "y2": ROI_Y2
        },
        "interrupted":
            interrupted,
        "elapsed_seconds":
            elapsed_total,
        "dataset_path":
            str(OUTPUT_DIR),
        "manifest_path":
            str(manifest_path)
    }

    summary_path = (
        REPORT_DIR
        / "phase5q3_temporal_sequence_collection_summary.json"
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

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print()
    print("=" * 70)
    print("PHASE 5Q.3 COLLECTION COMPLETE")
    print("=" * 70)

    for gesture in GESTURES:

        print(
            f"{gesture:<15} "
            f"sequences: "
            f"{sequence_counts[gesture]:>2} "
            f"| frames: "
            f"{frame_counts[gesture]:>4}"
        )

    print()
    print(
        f"Total sequences: "
        f"{total_sequences}"
    )

    print(
        f"Total frames: "
        f"{total_frames}"
    )

    print(
        f"Target sequences: "
        f"{len(GESTURES) * SEQUENCES_PER_GESTURE}"
    )

    print(
        f"Target frames: "
        f"{len(GESTURES) * SEQUENCES_PER_GESTURE * FRAMES_PER_SEQUENCE}"
    )

    print()
    print("Dataset:")
    print(OUTPUT_DIR)

    print()
    print("Manifest:")
    print(manifest_path)

    print()
    print("Summary:")
    print(summary_path)

    if interrupted:

        print()
        print(
            "WARNING: Collection was interrupted."
        )

    else:

        print()
        print(
            "STATUS: COLLECTION FINISHED."
        )


if __name__ == "__main__":
    main()