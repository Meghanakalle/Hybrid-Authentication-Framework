import cv2
import json
from pathlib import Path
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "webcam_gesture_sequences_test"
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

GESTURE = "wave"

EXPECTED_SEQUENCES = 5
EXPECTED_FRAMES = 30

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 5Q.2 - TEMPORAL SEQUENCE VALIDATION")
    print("=" * 70)

    print(f"Dataset: {DATASET_DIR}")
    print(f"Expected sequences: {EXPECTED_SEQUENCES}")
    print(f"Expected frames/sequence: {EXPECTED_FRAMES}")
    print()

    if not DATASET_DIR.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_DIR}"
        )

    # --------------------------------------------------------
    # Find sequence folders
    # --------------------------------------------------------

    sequence_dirs = sorted(
        [
            p
            for p in DATASET_DIR.iterdir()
            if p.is_dir()
        ]
    )

    print(
        f"Sequence folders found: "
        f"{len(sequence_dirs)}"
    )

    # --------------------------------------------------------
    # Overall counters
    # --------------------------------------------------------

    total_frames = 0
    invalid_images = 0

    sequence_results = []

    all_frame_means = []
    all_frame_stds = []

    # --------------------------------------------------------
    # Validate each sequence
    # --------------------------------------------------------

    for sequence_dir in sequence_dirs:

        image_files = sorted(
            [
                p
                for p in sequence_dir.iterdir()
                if p.is_file()
                and p.suffix.lower()
                in IMAGE_EXTENSIONS
            ]
        )

        frame_count = len(image_files)

        valid_count = 0

        dimensions = []

        frame_means = []

        frame_stds = []

        previous_image = None

        frame_differences = []

        sequence_invalid = 0

        # ----------------------------------------------------
        # Validate frames
        # ----------------------------------------------------

        for image_path in image_files:

            image = cv2.imread(
                str(image_path)
            )

            if image is None:

                invalid_images += 1
                sequence_invalid += 1
                continue

            valid_count += 1

            h, w = image.shape[:2]

            dimensions.append(
                (w, h)
            )

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            frame_mean = float(
                np.mean(gray)
            )

            frame_std = float(
                np.std(gray)
            )

            frame_means.append(
                frame_mean
            )

            frame_stds.append(
                frame_std
            )

            all_frame_means.append(
                frame_mean
            )

            all_frame_stds.append(
                frame_std
            )

            # ----------------------------------------------
            # Frame-to-frame difference
            # ----------------------------------------------

            if previous_image is not None:

                previous_gray = cv2.cvtColor(
                    previous_image,
                    cv2.COLOR_BGR2GRAY
                )

                difference = cv2.absdiff(
                    gray,
                    previous_gray
                )

                mean_difference = float(
                    np.mean(difference)
                )

                frame_differences.append(
                    mean_difference
                )

            previous_image = image

        # ----------------------------------------------------
        # Dimension consistency
        # ----------------------------------------------------

        unique_dimensions = sorted(
            set(dimensions)
        )

        dimensions_consistent = (
            len(unique_dimensions) == 1
        )

        # ----------------------------------------------------
        # Temporal variation
        # ----------------------------------------------------

        if frame_differences:

            average_frame_difference = float(
                np.mean(frame_differences)
            )

            max_frame_difference = float(
                np.max(frame_differences)
            )

            min_frame_difference = float(
                np.min(frame_differences)
            )

            changing_pairs = sum(
                d > 1.0
                for d in frame_differences
            )

            changing_pair_ratio = (
                changing_pairs
                / len(frame_differences)
            )

        else:

            average_frame_difference = 0.0
            max_frame_difference = 0.0
            min_frame_difference = 0.0
            changing_pairs = 0
            changing_pair_ratio = 0.0

        # ----------------------------------------------------
        # Sequence status
        # ----------------------------------------------------

        count_pass = (
            frame_count == EXPECTED_FRAMES
        )

        valid_pass = (
            valid_count == EXPECTED_FRAMES
        )

        dimension_pass = (
            dimensions_consistent
        )

        temporal_pass = (
            average_frame_difference > 1.0
        )

        sequence_pass = (
            count_pass
            and valid_pass
            and dimension_pass
            and temporal_pass
            and sequence_invalid == 0
        )

        sequence_results.append(
            {
                "sequence": sequence_dir.name,
                "frame_count": frame_count,
                "valid_frames": valid_count,
                "invalid_frames": sequence_invalid,
                "unique_dimensions":
                    [
                        list(x)
                        for x in unique_dimensions
                    ],
                "dimensions_consistent":
                    dimensions_consistent,
                "average_frame_difference":
                    average_frame_difference,
                "minimum_frame_difference":
                    min_frame_difference,
                "maximum_frame_difference":
                    max_frame_difference,
                "changing_frame_pairs":
                    changing_pairs,
                "changing_frame_pair_ratio":
                    changing_pair_ratio,
                "status":
                    "PASS"
                    if sequence_pass
                    else "REVIEW"
            }
        )

        total_frames += frame_count

        # ----------------------------------------------------
        # Print sequence result
        # ----------------------------------------------------

        print(
            f"{sequence_dir.name:<25}"
            f"Frames={frame_count:<4} "
            f"Valid={valid_count:<4} "
            f"Size={unique_dimensions} "
            f"AvgDiff="
            f"{average_frame_difference:.2f} "
            f"ChangeRate="
            f"{changing_pair_ratio * 100:.1f}% "
            f"{'PASS' if sequence_pass else 'REVIEW'}"
        )

    # ========================================================
    # OVERALL VALIDATION
    # ========================================================

    sequence_count_pass = (
        len(sequence_dirs)
        == EXPECTED_SEQUENCES
    )

    total_count_pass = (
        total_frames
        == EXPECTED_SEQUENCES
        * EXPECTED_FRAMES
    )

    invalid_pass = (
        invalid_images == 0
    )

    all_sequences_pass = all(
        result["status"] == "PASS"
        for result in sequence_results
    )

    overall_pass = (
        sequence_count_pass
        and total_count_pass
        and invalid_pass
        and all_sequences_pass
    )

    # --------------------------------------------------------
    # Overall statistics
    # --------------------------------------------------------

    overall_mean = (
        float(np.mean(all_frame_means))
        if all_frame_means
        else 0.0
    )

    overall_std = (
        float(np.mean(all_frame_stds))
        if all_frame_stds
        else 0.0
    )

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PHASE 5Q.2 SUMMARY")
    print("=" * 70)

    print(
        f"Sequence count       : "
        f"{len(sequence_dirs)}"
    )

    print(
        f"Expected sequences   : "
        f"{EXPECTED_SEQUENCES}"
    )

    print(
        f"Total frames         : "
        f"{total_frames}"
    )

    print(
        f"Expected frames      : "
        f"{EXPECTED_SEQUENCES * EXPECTED_FRAMES}"
    )

    print(
        f"Invalid images       : "
        f"{invalid_images}"
    )

    print(
        f"Average image mean   : "
        f"{overall_mean:.2f}"
    )

    print(
        f"Average image std    : "
        f"{overall_std:.2f}"
    )

    print()

    print(
        "Sequence count check : "
        f"{'PASS' if sequence_count_pass else 'FAIL'}"
    )

    print(
        "Frame count check    : "
        f"{'PASS' if total_count_pass else 'FAIL'}"
    )

    print(
        "Image validity       : "
        f"{'PASS' if invalid_pass else 'FAIL'}"
    )

    print(
        "Temporal variation   : "
        f"{'PASS' if all_sequences_pass else 'REVIEW'}"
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
    # SAVE JSON REPORT
    # ========================================================

    summary = {
        "phase": "5Q.2",
        "gesture": GESTURE,
        "expected_sequences":
            EXPECTED_SEQUENCES,
        "actual_sequences":
            len(sequence_dirs),
        "expected_frames_per_sequence":
            EXPECTED_FRAMES,
        "total_frames":
            total_frames,
        "invalid_images":
            invalid_images,
        "sequence_count_pass":
            sequence_count_pass,
        "total_count_pass":
            total_count_pass,
        "invalid_images_pass":
            invalid_pass,
        "all_sequences_pass":
            all_sequences_pass,
        "overall_result":
            "PASS"
            if overall_pass
            else "REVIEW_REQUIRED",
        "sequences":
            sequence_results
    }

    summary_path = (
        REPORT_DIR
        / "phase5q2_sequence_validation_summary.json"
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
    print("Report saved:")
    print(summary_path)


if __name__ == "__main__":
    main()