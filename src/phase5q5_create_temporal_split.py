import json
import shutil
from pathlib import Path

# ============================================================
# PHASE 5Q.5 - SEQUENCE-LEVEL TEMPORAL DATASET SPLIT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = PROJECT_ROOT / "datasets" / "raw" / "webcam_gesture_sequences"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "clean" / "webcam_gesture_sequences_split"

REPORT_DIR = PROJECT_ROOT / "reports" / "phase5"
RESULT_DIR = PROJECT_ROOT / "results" / "gesture"

SUMMARY_PATH = REPORT_DIR / "phase5q5_temporal_split_summary.json"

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

EXPECTED_SEQUENCES_PER_CLASS = 30
FRAMES_PER_SEQUENCE = 30

TRAIN_SEQUENCES = 21
VAL_SEQUENCES = 4
TEST_SEQUENCES = 5


def main():

    print("=" * 70)
    print("PHASE 5Q.5 - SEQUENCE-LEVEL TEMPORAL DATASET SPLIT")
    print("=" * 70)

    print(f"Source : {SOURCE_DIR}")
    print(f"Output : {OUTPUT_DIR}")
    print()

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Source dataset not found: {SOURCE_DIR}")

    # --------------------------------------------------------
    # Verify source before copying
    # --------------------------------------------------------

    for gesture in GESTURES:

        gesture_dir = SOURCE_DIR / gesture

        if not gesture_dir.exists():
            raise FileNotFoundError(
                f"Missing gesture directory: {gesture_dir}"
            )

        sequences = sorted(
            [
                p for p in gesture_dir.iterdir()
                if p.is_dir()
            ],
            key=lambda p: p.name
        )

        if len(sequences) != EXPECTED_SEQUENCES_PER_CLASS:
            raise ValueError(
                f"{gesture}: expected "
                f"{EXPECTED_SEQUENCES_PER_CLASS} sequences, "
                f"found {len(sequences)}"
            )

        for sequence_dir in sequences:

            frames = sorted(
                [
                    p for p in sequence_dir.iterdir()
                    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
                ],
                key=lambda p: p.name
            )

            if len(frames) != FRAMES_PER_SEQUENCE:
                raise ValueError(
                    f"{gesture}/{sequence_dir.name}: expected "
                    f"{FRAMES_PER_SEQUENCE} frames, "
                    f"found {len(frames)}"
                )

    print("Source verification: PASS")
    print()

    # --------------------------------------------------------
    # Create clean output directory
    # --------------------------------------------------------

    if OUTPUT_DIR.exists():
        print("Removing previous split directory...")
        shutil.rmtree(OUTPUT_DIR)

    for split in ["train", "val", "test"]:
        for gesture in GESTURES:
            (OUTPUT_DIR / split / gesture).mkdir(
                parents=True,
                exist_ok=True
            )

    # --------------------------------------------------------
    # Split sequences
    # --------------------------------------------------------

    summary = {
        "phase": "5Q.5",
        "description": "Sequence-level temporal train/validation/test split",
        "source": str(SOURCE_DIR),
        "output": str(OUTPUT_DIR),
        "frames_per_sequence": FRAMES_PER_SEQUENCE,
        "sequences_per_gesture": EXPECTED_SEQUENCES_PER_CLASS,
        "split_policy": {
            "train_sequences_per_gesture": TRAIN_SEQUENCES,
            "validation_sequences_per_gesture": VAL_SEQUENCES,
            "test_sequences_per_gesture": TEST_SEQUENCES,
        },
        "gestures": {},
        "totals": {
            "train_sequences": 0,
            "validation_sequences": 0,
            "test_sequences": 0,
            "train_frames": 0,
            "validation_frames": 0,
            "test_frames": 0,
        }
    }

    for gesture in GESTURES:

        source_gesture_dir = SOURCE_DIR / gesture

        sequences = sorted(
            [
                p for p in source_gesture_dir.iterdir()
                if p.is_dir()
            ],
            key=lambda p: p.name
        )

        # IMPORTANT:
        # Entire sequences are assigned to one split.
        train_sequences = sequences[:TRAIN_SEQUENCES]
        val_sequences = sequences[
            TRAIN_SEQUENCES:
            TRAIN_SEQUENCES + VAL_SEQUENCES
        ]
        test_sequences = sequences[
            TRAIN_SEQUENCES + VAL_SEQUENCES:
        ]

        split_mapping = {
            "train": train_sequences,
            "val": val_sequences,
            "test": test_sequences,
        }

        gesture_summary = {}

        for split, selected_sequences in split_mapping.items():

            frame_count = 0

            for sequence_dir in selected_sequences:

                destination = (
                    OUTPUT_DIR
                    / split
                    / gesture
                    / sequence_dir.name
                )

                shutil.copytree(
                    sequence_dir,
                    destination
                )

                copied_frames = list(destination.iterdir())
                frame_count += len(copied_frames)

            gesture_summary[split] = {
                "sequences": len(selected_sequences),
                "frames": frame_count,
                "sequence_names": [
                    p.name for p in selected_sequences
                ]
            }

        summary["gestures"][gesture] = gesture_summary

        summary["totals"]["train_sequences"] += (
            gesture_summary["train"]["sequences"]
        )

        summary["totals"]["validation_sequences"] += (
            gesture_summary["val"]["sequences"]
        )

        summary["totals"]["test_sequences"] += (
            gesture_summary["test"]["sequences"]
        )

        summary["totals"]["train_frames"] += (
            gesture_summary["train"]["frames"]
        )

        summary["totals"]["validation_frames"] += (
            gesture_summary["val"]["frames"]
        )

        summary["totals"]["test_frames"] += (
            gesture_summary["test"]["frames"]
        )

        print(
            f"{gesture:15s} | "
            f"train={gesture_summary['train']['sequences']:2d} "
            f"({gesture_summary['train']['frames']:4d}) | "
            f"val={gesture_summary['val']['sequences']:2d} "
            f"({gesture_summary['val']['frames']:4d}) | "
            f"test={gesture_summary['test']['sequences']:2d} "
            f"({gesture_summary['test']['frames']:4d})"
        )

    # --------------------------------------------------------
    # Final checks
    # --------------------------------------------------------

    print()
    print("-" * 70)
    print("FINAL SPLIT SUMMARY")
    print("-" * 70)

    totals = summary["totals"]

    expected_train_sequences = 9 * 21
    expected_val_sequences = 9 * 4
    expected_test_sequences = 9 * 5

    expected_train_frames = expected_train_sequences * 30
    expected_val_frames = expected_val_sequences * 30
    expected_test_frames = expected_test_sequences * 30

    checks = {
        "train_sequences": (
            totals["train_sequences"] == expected_train_sequences
        ),
        "validation_sequences": (
            totals["validation_sequences"] == expected_val_sequences
        ),
        "test_sequences": (
            totals["test_sequences"] == expected_test_sequences
        ),
        "train_frames": (
            totals["train_frames"] == expected_train_frames
        ),
        "validation_frames": (
            totals["validation_frames"] == expected_val_frames
        ),
        "test_frames": (
            totals["test_frames"] == expected_test_frames
        ),
        "total_sequences": (
            totals["train_sequences"]
            + totals["validation_sequences"]
            + totals["test_sequences"]
            == 270
        ),
        "total_frames": (
            totals["train_frames"]
            + totals["validation_frames"]
            + totals["test_frames"]
            == 8100
        ),
    }

    print(
        f"Train sequences       : "
        f"{totals['train_sequences']} / {expected_train_sequences}"
    )

    print(
        f"Validation sequences  : "
        f"{totals['validation_sequences']} / {expected_val_sequences}"
    )

    print(
        f"Test sequences        : "
        f"{totals['test_sequences']} / {expected_test_sequences}"
    )

    print()

    print(
        f"Train frames          : "
        f"{totals['train_frames']} / {expected_train_frames}"
    )

    print(
        f"Validation frames     : "
        f"{totals['validation_frames']} / {expected_val_frames}"
    )

    print(
        f"Test frames           : "
        f"{totals['test_frames']} / {expected_test_frames}"
    )

    print()

    all_pass = all(checks.values())

    summary["checks"] = checks
    summary["overall_result"] = "PASS" if all_pass else "FAIL"

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Summary saved:")
    print(SUMMARY_PATH)
    print()

    if all_pass:
        print("=" * 70)
        print("OVERALL RESULT: PASS")
        print("=" * 70)
    else:
        print("=" * 70)
        print("OVERALL RESULT: FAIL")
        print("=" * 70)

        raise RuntimeError(
            "One or more temporal split validation checks failed."
        )


if __name__ == "__main__":
    main()