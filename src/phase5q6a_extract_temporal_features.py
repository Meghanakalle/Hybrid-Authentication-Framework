import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# ============================================================
# PHASE 5Q.6A
# CNN FEATURE EXTRACTION FOR TEMPORAL GESTURE SEQUENCES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "clean"
    / "webcam_gesture_sequences_split"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gesture"
    / "efficientnet_b0_webcam_gesture_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "gesture"
    / "temporal_features"
)

SUMMARY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "phase5"
    / "phase5q6a_temporal_feature_extraction_summary.json"
)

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

SPLITS = ["train", "val", "test"]

FRAMES_PER_SEQUENCE = 30
FEATURE_DIM = 1280

IMAGE_SIZE = 224
BATCH_SIZE = 16


# ------------------------------------------------------------
# Device
# ------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------
# Image preprocessing
# Must match the EfficientNet training preprocessing
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ------------------------------------------------------------
# Load EfficientNet-B0
# ------------------------------------------------------------

def load_model():

    print("Loading EfficientNet-B0...")

    model = models.efficientnet_b0(
        weights=None
    )

    # The trained webcam classifier has 9 outputs.
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(GESTURES)
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    # Handle either a raw state_dict or a checkpoint dictionary.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    # Remove the final classifier.
    # Output becomes the 1280-dimensional EfficientNet feature vector.
    feature_extractor = model.features

    return feature_extractor


# ------------------------------------------------------------
# Extract features from a batch
# ------------------------------------------------------------

@torch.no_grad()
def extract_batch(feature_extractor, images):

    images = images.to(DEVICE)

    features = feature_extractor(images)

    # EfficientNet-B0 feature map:
    # [batch, 1280, 7, 7]
    features = torch.nn.functional.adaptive_avg_pool2d(
        features,
        (1, 1)
    )

    # [batch, 1280]
    features = features.flatten(1)

    return features.cpu().numpy().astype(np.float32)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print("PHASE 5Q.6A - TEMPORAL CNN FEATURE EXTRACTION")
    print("=" * 70)

    print()
    print(f"Dataset : {DATASET_DIR}")
    print(f"Model   : {MODEL_PATH}")
    print(f"Output  : {OUTPUT_DIR}")
    print(f"Device  : {DEVICE}")
    print()

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_DIR}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_extractor = load_model()

    print("Model loaded successfully.")
    print(f"Expected feature dimension: {FEATURE_DIM}")
    print()

    summary = {
        "phase": "5Q.6A",
        "description": (
            "EfficientNet-B0 feature extraction "
            "for temporal gesture sequences"
        ),
        "dataset": str(DATASET_DIR),
        "model": str(MODEL_PATH),
        "device": str(DEVICE),
        "frames_per_sequence": FRAMES_PER_SEQUENCE,
        "feature_dimension": FEATURE_DIM,
        "batch_size": BATCH_SIZE,
        "splits": {},
        "total_sequences": 0,
        "total_frames": 0,
        "failed_sequences": [],
        "overall_result": "FAIL"
    }

    total_start = time.time()

    # --------------------------------------------------------
    # Process each split
    # --------------------------------------------------------

    for split in SPLITS:

        print("=" * 70)
        print(f"SPLIT: {split.upper()}")
        print("=" * 70)

        split_dir = DATASET_DIR / split
        split_output = OUTPUT_DIR / split

        split_output.mkdir(
            parents=True,
            exist_ok=True
        )

        split_sequences = 0
        split_frames = 0

        for gesture_index, gesture in enumerate(GESTURES):

            gesture_dir = split_dir / gesture

            if not gesture_dir.exists():
                raise FileNotFoundError(
                    f"Missing gesture directory: {gesture_dir}"
                )

            sequence_dirs = sorted(
                [
                    p for p in gesture_dir.iterdir()
                    if p.is_dir()
                ],
                key=lambda p: p.name
            )

            print()
            print(
                f"[{gesture_index + 1}/9] "
                f"{gesture}: "
                f"{len(sequence_dirs)} sequences"
            )

            gesture_output = split_output / gesture
            gesture_output.mkdir(
                parents=True,
                exist_ok=True
            )

            for sequence_number, sequence_dir in enumerate(
                sequence_dirs,
                start=1
            ):

                frame_paths = sorted(
                    [
                        p for p in sequence_dir.iterdir()
                        if p.suffix.lower()
                        in [".jpg", ".jpeg", ".png"]
                    ],
                    key=lambda p: p.name
                )

                if len(frame_paths) != FRAMES_PER_SEQUENCE:

                    summary["failed_sequences"].append({
                        "split": split,
                        "gesture": gesture,
                        "sequence": sequence_dir.name,
                        "reason": (
                            f"Expected {FRAMES_PER_SEQUENCE} frames, "
                            f"found {len(frame_paths)}"
                        )
                    })

                    print(
                        f"  {sequence_dir.name}: FAILED "
                        f"({len(frame_paths)} frames)"
                    )

                    continue

                # ------------------------------------------------
                # Load sequence frames
                # ------------------------------------------------

                tensors = []

                try:

                    for frame_path in frame_paths:

                        image = Image.open(
                            frame_path
                        ).convert("RGB")

                        tensor = transform(image)

                        tensors.append(tensor)

                    batch = torch.stack(tensors)

                    # ------------------------------------------------
                    # Extract 1280-D feature for every frame
                    # ------------------------------------------------

                    sequence_features = []

                    for start in range(
                        0,
                        len(batch),
                        BATCH_SIZE
                    ):

                        batch_chunk = batch[
                            start:
                            start + BATCH_SIZE
                        ]

                        features = extract_batch(
                            feature_extractor,
                            batch_chunk
                        )

                        sequence_features.append(
                            features
                        )

                    sequence_features = np.concatenate(
                        sequence_features,
                        axis=0
                    )

                    # ------------------------------------------------
                    # Verify shape
                    # ------------------------------------------------

                    expected_shape = (
                        FRAMES_PER_SEQUENCE,
                        FEATURE_DIM
                    )

                    if sequence_features.shape != expected_shape:

                        raise ValueError(
                            "Unexpected feature shape: "
                            f"{sequence_features.shape}; "
                            f"expected {expected_shape}"
                        )

                    # ------------------------------------------------
                    # Save sequence feature matrix
                    # ------------------------------------------------

                    output_path = (
                        gesture_output
                        / f"{sequence_dir.name}.npy"
                    )

                    np.save(
                        output_path,
                        sequence_features
                    )

                    split_sequences += 1
                    split_frames += FRAMES_PER_SEQUENCE

                    if (
                        sequence_number == 1
                        or sequence_number % 5 == 0
                        or sequence_number == len(sequence_dirs)
                    ):
                        print(
                            f"  {sequence_number:2d}/"
                            f"{len(sequence_dirs):2d} "
                            f"{sequence_dir.name} "
                            f"-> {sequence_features.shape}"
                        )

                except Exception as exc:

                    summary["failed_sequences"].append({
                        "split": split,
                        "gesture": gesture,
                        "sequence": sequence_dir.name,
                        "reason": str(exc)
                    })

                    print(
                        f"  {sequence_dir.name}: FAILED - {exc}"
                    )

        summary["splits"][split] = {
            "sequences": split_sequences,
            "frames": split_frames
        }

        summary["total_sequences"] += split_sequences
        summary["total_frames"] += split_frames

        print()
        print(
            f"{split.upper()} COMPLETE: "
            f"{split_sequences} sequences | "
            f"{split_frames} frames"
        )
        print()

    # ------------------------------------------------------------
    # Final verification
    # ------------------------------------------------------------

    elapsed = time.time() - total_start

    expected_sequences = {
        "train": 189,
        "val": 36,
        "test": 45
    }

    expected_frames = {
        "train": 5670,
        "val": 1080,
        "test": 1350
    }

    print("=" * 70)
    print("PHASE 5Q.6A SUMMARY")
    print("=" * 70)

    all_pass = True

    for split in SPLITS:

        actual_sequences = summary["splits"][split]["sequences"]
        actual_frames = summary["splits"][split]["frames"]

        seq_pass = (
            actual_sequences
            == expected_sequences[split]
        )

        frame_pass = (
            actual_frames
            == expected_frames[split]
        )

        print(
            f"{split.upper():5s} | "
            f"sequences={actual_sequences}/"
            f"{expected_sequences[split]} | "
            f"frames={actual_frames}/"
            f"{expected_frames[split]} | "
            f"{'PASS' if seq_pass and frame_pass else 'FAIL'}"
        )

        if not (seq_pass and frame_pass):
            all_pass = False

    print()
    print(f"Total sequences : {summary['total_sequences']}/270")
    print(f"Total frames    : {summary['total_frames']}/8100")
    print(
        f"Failed sequences: "
        f"{len(summary['failed_sequences'])}"
    )
    print(
        f"Processing time : "
        f"{elapsed:.2f} seconds"
    )

    # ------------------------------------------------------------
    # Verify one generated feature file
    # ------------------------------------------------------------

    sample_files = list(
        OUTPUT_DIR.rglob("*.npy")
    )

    if not sample_files:

        all_pass = False
        print()
        print("Feature file check: FAIL")

    else:

        sample = np.load(
            sample_files[0]
        )

        feature_check = (
            sample.shape
            == (FRAMES_PER_SEQUENCE, FEATURE_DIM)
            and sample.dtype == np.float32
            and np.isfinite(sample).all()
        )

        print()
        print(
            f"Sample feature file : "
            f"{sample_files[0]}"
        )
        print(
            f"Sample shape        : "
            f"{sample.shape}"
        )
        print(
            f"Sample dtype        : "
            f"{sample.dtype}"
        )
        print(
            f"Finite values       : "
            f"{np.isfinite(sample).all()}"
        )
        print(
            f"Feature check       : "
            f"{'PASS' if feature_check else 'FAIL'}"
        )

        if not feature_check:
            all_pass = False

    summary["processing_time_seconds"] = elapsed
    summary["overall_result"] = (
        "PASS" if all_pass else "FAIL"
    )

    REPORT_DIR = SUMMARY_PATH.parent
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            indent=2
        )

    print()
    print("Summary saved:")
    print(SUMMARY_PATH)
    print()

    print("=" * 70)

    if all_pass:
        print("OVERALL RESULT: PASS")
    else:
        print("OVERALL RESULT: FAIL")

    print("=" * 70)

    if not all_pass:
        raise RuntimeError(
            "Temporal feature extraction validation failed."
        )


if __name__ == "__main__":
    main()