import cv2
import json
import hashlib
from pathlib import Path
from collections import Counter


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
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

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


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

EXPECTED_SEQUENCES = 30
EXPECTED_FRAMES = 30

EXPECTED_WIDTH = 448
EXPECTED_HEIGHT = 384


# ============================================================
# HASH
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 5Q.4 - TEMPORAL DATASET VALIDATION")
    print("=" * 70)

    print(f"Dataset: {DATASET_DIR}")
    print()

    if not DATASET_DIR.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_DIR}"
        )

    total_sequences = 0
    total_frames = 0
    invalid_images = 0
    wrong_dimensions = 0

    duplicate_hashes = {}
    sequence_results = []

    global_frame_counter = Counter()

    # ========================================================
    # GESTURES
    # ========================================================

    for gesture in GESTURES:

        gesture_dir = DATASET_DIR / gesture

        print()
        print("-" * 70)
        print(f"GESTURE: {gesture}")

        if not gesture_dir.exists():

            print("STATUS: MISSING")

            sequence_results.append({
                "gesture": gesture,
                "status": "MISSING",
                "sequences": 0,
                "frames": 0
            })

            continue

        sequence_dirs = sorted(
            [
                p
                for p in gesture_dir.iterdir()
                if p.is_dir()
            ]
        )

        print(
            f"Sequences found: "
            f"{len(sequence_dirs)}"
        )

        gesture_frames = 0
        gesture_invalid = 0
        gesture_wrong_dimensions = 0

        sequence_statuses = []

        # ----------------------------------------------------
        # SEQUENCES
        # ----------------------------------------------------

        for sequence_dir in sequence_dirs:

            image_files = sorted(
                [
                    p
                    for p in sequence_dir.iterdir()
                    if p.is_file()
                    and p.suffix.lower()
                    in [".jpg", ".jpeg", ".png"]
                ]
            )

            frame_count = len(image_files)

            sequence_invalid = 0
            sequence_wrong_size = 0

            previous_image = None
            temporal_differences = []

            # -----------------------------------------------
            # FRAMES
            # -----------------------------------------------

            for image_path in image_files:

                total_frames += 1
                gesture_frames += 1

                global_frame_counter[
                    image_path.name
                ] += 1

                # Image validity
                image = cv2.imread(
                    str(image_path)
                )

                if image is None:

                    invalid_images += 1
                    gesture_invalid += 1
                    sequence_invalid += 1

                    continue

                # Dimensions
                height, width = image.shape[:2]

                if (
                    width != EXPECTED_WIDTH
                    or height != EXPECTED_HEIGHT
                ):

                    wrong_dimensions += 1
                    gesture_wrong_dimensions += 1
                    sequence_wrong_size += 1

                # -------------------------------------------
                # Temporal difference
                # -------------------------------------------

                gray = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2GRAY
                )

                if previous_image is not None:

                    diff = cv2.absdiff(
                        gray,
                        previous_image
                    )

                    temporal_differences.append(
                        float(diff.mean())
                    )

                previous_image = gray

                # -------------------------------------------
                # Hash
                # -------------------------------------------

                file_hash = sha256_file(
                    image_path
                )

                duplicate_hashes.setdefault(
                    file_hash,
                    []
                ).append(
                    str(image_path)
                )

            # -----------------------------------------------
            # Sequence checks
            # -----------------------------------------------

            count_pass = (
                frame_count == EXPECTED_FRAMES
            )

            valid_pass = (
                sequence_invalid == 0
            )

            dimension_pass = (
                sequence_wrong_size == 0
            )

            if temporal_differences:

                avg_temporal_difference = (
                    sum(temporal_differences)
                    / len(temporal_differences)
                )

            else:

                avg_temporal_difference = 0.0

            sequence_pass = (
                count_pass
                and valid_pass
                and dimension_pass
            )

            sequence_statuses.append(
                sequence_pass
            )

            print(
                f"{sequence_dir.name:<18} "
                f"frames={frame_count:<3} "
                f"invalid={sequence_invalid:<2} "
                f"wrong_size={sequence_wrong_size:<2} "
                f"avg_diff="
                f"{avg_temporal_difference:.2f} "
                f"{'PASS' if sequence_pass else 'REVIEW'}"
            )

            sequence_results.append({
                "gesture": gesture,
                "sequence": sequence_dir.name,
                "frames": frame_count,
                "invalid_frames": sequence_invalid,
                "wrong_dimensions": sequence_wrong_size,
                "average_temporal_difference":
                    avg_temporal_difference,
                "status":
                    "PASS"
                    if sequence_pass
                    else "REVIEW"
            })

            total_sequences += 1

        # ----------------------------------------------------
        # Gesture summary
        # ----------------------------------------------------

        gesture_pass = (
            len(sequence_dirs)
            == EXPECTED_SEQUENCES
            and all(sequence_statuses)
        )

        print(
            f"{gesture.upper()} SUMMARY: "
            f"{'PASS' if gesture_pass else 'REVIEW'}"
        )

        print(
            f"Sequences: "
            f"{len(sequence_dirs)}/"
            f"{EXPECTED_SEQUENCES}"
        )

        print(
            f"Frames: "
            f"{gesture_frames}/"
            f"{EXPECTED_SEQUENCES * EXPECTED_FRAMES}"
        )

    # ========================================================
    # DUPLICATES
    # ========================================================

    duplicate_groups = [
        files
        for files in duplicate_hashes.values()
        if len(files) > 1
    ]

    duplicate_files = sum(
        len(group)
        for group in duplicate_groups
    )

    # ========================================================
    # CROSS-SEQUENCE DUPLICATES
    # ========================================================

    cross_sequence_duplicate_groups = 0

    for group in duplicate_groups:

        sequence_locations = set()

        for file_path in group:

            path = Path(file_path)

            # gesture / sequence / frame
            sequence_name = path.parent.name

            sequence_locations.add(
                sequence_name
            )

        if len(sequence_locations) > 1:

            cross_sequence_duplicate_groups += 1

    # ========================================================
    # FINAL CHECKS
    # ========================================================

    expected_total_sequences = (
        len(GESTURES)
        * EXPECTED_SEQUENCES
    )

    expected_total_frames = (
        expected_total_sequences
        * EXPECTED_FRAMES
    )

    sequence_count_pass = (
        total_sequences
        == expected_total_sequences
    )

    frame_count_pass = (
        total_frames
        == expected_total_frames
    )

    invalid_pass = (
        invalid_images == 0
    )

    dimension_pass = (
        wrong_dimensions == 0
    )

    overall_pass = (
        sequence_count_pass
        and frame_count_pass
        and invalid_pass
        and dimension_pass
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("PHASE 5Q.4 SUMMARY")
    print("=" * 70)

    print(
        f"Expected sequences     : "
        f"{expected_total_sequences}"
    )

    print(
        f"Actual sequences       : "
        f"{total_sequences}"
    )

    print(
        f"Expected frames        : "
        f"{expected_total_frames}"
    )

    print(
        f"Actual frames          : "
        f"{total_frames}"
    )

    print(
        f"Invalid images         : "
        f"{invalid_images}"
    )

    print(
        f"Wrong dimensions       : "
        f"{wrong_dimensions}"
    )

    print()
    print(
        f"Duplicate groups       : "
        f"{len(duplicate_groups)}"
    )

    print(
        f"Duplicate files        : "
        f"{duplicate_files}"
    )

    print(
        f"Cross-sequence groups  : "
        f"{cross_sequence_duplicate_groups}"
    )

    print()

    print(
        "Sequence count check   : "
        f"{'PASS' if sequence_count_pass else 'FAIL'}"
    )

    print(
        "Frame count check      : "
        f"{'PASS' if frame_count_pass else 'FAIL'}"
    )

    print(
        "Image validity         : "
        f"{'PASS' if invalid_pass else 'FAIL'}"
    )

    print(
        "Dimension check        : "
        f"{'PASS' if dimension_pass else 'FAIL'}"
    )

    print()

    if overall_pass:

        print(
            "OVERALL RESULT: PASS"
        )

    else:

        print(
            "OVERALL RESULT: REVIEW REQUIRED"
        )

    print("=" * 70)

    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    summary = {
        "phase": "5Q.4",
        "gestures": GESTURES,
        "expected_sequences_per_gesture":
            EXPECTED_SEQUENCES,
        "expected_frames_per_sequence":
            EXPECTED_FRAMES,
        "expected_total_sequences":
            expected_total_sequences,
        "actual_total_sequences":
            total_sequences,
        "expected_total_frames":
            expected_total_frames,
        "actual_total_frames":
            total_frames,
        "invalid_images":
            invalid_images,
        "wrong_dimensions":
            wrong_dimensions,
        "duplicate_groups":
            len(duplicate_groups),
        "duplicate_files":
            duplicate_files,
        "cross_sequence_duplicate_groups":
            cross_sequence_duplicate_groups,
        "sequence_count_pass":
            sequence_count_pass,
        "frame_count_pass":
            frame_count_pass,
        "image_validity_pass":
            invalid_pass,
        "dimension_pass":
            dimension_pass,
        "overall_result":
            "PASS"
            if overall_pass
            else "REVIEW_REQUIRED",
        "sequence_results":
            sequence_results
    }

    summary_path = (
        REPORT_DIR
        / "phase5q4_temporal_dataset_validation_summary.json"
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
    print("Summary saved:")
    print(summary_path)


if __name__ == "__main__":
    main()