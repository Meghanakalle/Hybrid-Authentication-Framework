# ============================================================
# PHASE 3F - VALIDATE TRAINED GESTURE MODEL
# Hybrid Authentication Framework Using Face + Hand Gestures
#
# Purpose:
#   Validate the saved EfficientNet-B0 gesture classifier
#   using representative images from the TEST dataset.
#
# IMPORTANT:
#   - No model retraining
#   - No dataset modification
#   - No sklearn
#   - No scipy
#   - Uses saved Phase 3E checkpoint
# ============================================================

from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "clean"
    / "HandNavigation"
    / "Test"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gesture"
    / "efficientnet_b0_gesture_best.pth"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "gesture"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase3"
)


RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. OUTPUT FILES
# ============================================================

VALIDATION_CSV = (
    RESULTS_DIR
    / "phase3f_gesture_validation.csv"
)

VALIDATION_JSON = (
    RESULTS_DIR
    / "phase3f_gesture_validation_summary.json"
)

PHASE_REPORT = (
    REPORT_DIR
    / "phase3f_summary.json"
)


# ============================================================
# 4. EXPECTED CLASSES
# ============================================================

EXPECTED_CLASSES = [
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

NUM_CLASSES = len(EXPECTED_CLASSES)


# ============================================================
# 5. CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406,
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225,
]

# Number of test images selected per class
IMAGES_PER_CLASS = 10

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# 6. PRINT HEADER
# ============================================================

print("=" * 70)
print("PHASE 3F - GESTURE MODEL VALIDATION")
print("=" * 70)

print(
    f"Project root : {PROJECT_ROOT}"
)

print(
    f"Test dataset : {TEST_DIR}"
)

print(
    f"Model        : {MODEL_PATH}"
)

print(
    f"Device       : {DEVICE}"
)

print(
    f"PyTorch      : {torch.__version__}"
)

print("=" * 70)


# ============================================================
# 7. VERIFY PATHS
# ============================================================

print("\n[1/7] Verifying required files...")


if not TEST_DIR.exists():

    raise FileNotFoundError(
        f"Test directory not found:\n{TEST_DIR}"
    )


if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Gesture model checkpoint not found:\n{MODEL_PATH}"
    )


print("Test dataset : FOUND")
print("Model        : FOUND")


# ============================================================
# 8. VERIFY TEST CLASSES
# ============================================================

print("\n[2/7] Verifying test dataset classes...")


found_classes = sorted(
    [
        item.name
        for item in TEST_DIR.iterdir()
        if item.is_dir()
    ]
)


if found_classes != sorted(
    EXPECTED_CLASSES
):

    raise RuntimeError(
        "Test classes do not match expected classes.\n"
        f"Expected: {sorted(EXPECTED_CLASSES)}\n"
        f"Found   : {found_classes}"
    )


print(
    f"Classes found: {len(found_classes)}"
)

for class_name in EXPECTED_CLASSES:

    class_dir = TEST_DIR / class_name

    images = [
        path
        for path in class_dir.iterdir()
        if path.is_file()
        and path.suffix.lower()
        in [".jpg", ".jpeg", ".png"]
    ]

    print(
        f"{class_name:<15}: "
        f"{len(images)} images"
    )


print("Test class verification: PASS")


# ============================================================
# 9. CREATE MODEL
# ============================================================

print("\n[3/7] Creating EfficientNet-B0...")


model = models.efficientnet_b0(
    weights=None
)


in_features = (
    model.classifier[1].in_features
)


model.classifier[1] = nn.Linear(
    in_features,
    NUM_CLASSES
)


# ============================================================
# 10. LOAD CHECKPOINT
# ============================================================

print("Loading saved checkpoint...")


checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)


if "model_state_dict" not in checkpoint:

    raise RuntimeError(
        "Checkpoint does not contain "
        "'model_state_dict'."
    )


model.load_state_dict(
    checkpoint["model_state_dict"]
)


model = model.to(DEVICE)

model.eval()


# ============================================================
# 11. VERIFY CHECKPOINT METADATA
# ============================================================

print("\nCheckpoint metadata:")


if "class_names" in checkpoint:

    checkpoint_classes = checkpoint[
        "class_names"
    ]

    print(
        f"Classes stored in checkpoint: "
        f"{checkpoint_classes}"
    )

    if checkpoint_classes != EXPECTED_CLASSES:

        raise RuntimeError(
            "Checkpoint class order does not "
            "match expected class order."
        )

else:

    print(
        "WARNING: class_names not found "
        "in checkpoint."
    )


if "image_size" in checkpoint:

    print(
        f"Image size stored in checkpoint: "
        f"{checkpoint['image_size']}"
    )

    if checkpoint["image_size"] != IMAGE_SIZE:

        raise RuntimeError(
            "Checkpoint image size does not "
            "match validation image size."
        )


if "best_validation_accuracy" in checkpoint:

    print(
        f"Best validation accuracy stored: "
        f"{checkpoint['best_validation_accuracy'] * 100:.2f}%"
    )


print("Checkpoint verification: PASS")


# ============================================================
# 12. TRANSFORM
# ============================================================

transform = transforms.Compose(
    [

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),

    ]
)


# ============================================================
# 13. SELECT REPRESENTATIVE TEST IMAGES
# ============================================================

print(
    "\n[4/7] Selecting representative "
    "test images..."
)


selected_images = []


for class_index, class_name in enumerate(
    EXPECTED_CLASSES
):

    class_dir = TEST_DIR / class_name


    image_paths = sorted(
        [
            path
            for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower()
            in [".jpg", ".jpeg", ".png"]
        ]
    )


    if len(image_paths) < IMAGES_PER_CLASS:

        raise RuntimeError(
            f"Class '{class_name}' has only "
            f"{len(image_paths)} images."
        )


    # Deterministic selection
    rng = random.Random(
        SEED + class_index
    )


    selected = rng.sample(
        image_paths,
        IMAGES_PER_CLASS
    )


    for image_path in selected:

        selected_images.append(
            {
                "path": image_path,
                "true_label": class_name,
                "true_index": class_index,
            }
        )


print(
    f"Images selected: "
    f"{len(selected_images)}"
)

print(
    f"Images per class: "
    f"{IMAGES_PER_CLASS}"
)


# ============================================================
# 14. RUN INFERENCE
# ============================================================

print("\n[5/7] Running model inference...")

results = []


with torch.no_grad():

    for counter, item in enumerate(
        selected_images,
        start=1
    ):

        image_path = item["path"]

        true_label = item[
            "true_label"
        ]

        true_index = item[
            "true_index"
        ]


        try:

            image = Image.open(
                image_path
            ).convert("RGB")


            tensor = transform(
                image
            )


            tensor = tensor.unsqueeze(
                0
            )


            tensor = tensor.to(
                DEVICE
            )


            outputs = model(
                tensor
            )


            probabilities = torch.softmax(
                outputs,
                dim=1
            )


            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )


            predicted_index = (
                int(prediction.item())
            )


            predicted_label = (
                EXPECTED_CLASSES[
                    predicted_index
                ]
            )


            confidence_value = (
                float(confidence.item())
            )


            correct = (
                predicted_index
                == true_index
            )


            results.append(
                {

                    "image":
                        str(
                            image_path.relative_to(
                                PROJECT_ROOT
                            )
                        ),

                    "true_label":
                        true_label,

                    "predicted_label":
                        predicted_label,

                    "confidence":
                        confidence_value,

                    "correct":
                        correct,

                }
            )


            status = (
                "PASS"
                if correct
                else "FAIL"
            )


            print(
                f"[{counter:03d}/"
                f"{len(selected_images):03d}] "
                f"{true_label:<15} -> "
                f"{predicted_label:<15} "
                f"Confidence: "
                f"{confidence_value * 100:6.2f}% "
                f"[{status}]"
            )


        except Exception as error:

            print(
                f"ERROR processing "
                f"{image_path}: {error}"
            )

            results.append(
                {

                    "image":
                        str(
                            image_path.relative_to(
                                PROJECT_ROOT
                            )
                        ),

                    "true_label":
                        true_label,

                    "predicted_label":
                        "ERROR",

                    "confidence":
                        0.0,

                    "correct":
                        False,

                }
            )


# ============================================================
# 15. CREATE RESULTS DATAFRAME
# ============================================================

print("\n[6/7] Calculating validation results...")


results_df = pd.DataFrame(
    results
)


if len(results_df) == 0:

    raise RuntimeError(
        "No inference results were generated."
    )


validation_accuracy = float(
    results_df["correct"].mean()
)


average_confidence = float(
    results_df["confidence"].mean()
)


correct_count = int(
    results_df["correct"].sum()
)


total_count = len(
    results_df
)


incorrect_count = (
    total_count
    - correct_count
)


# ============================================================
# 16. PER-CLASS VALIDATION
# ============================================================

per_class_results = []


for class_name in EXPECTED_CLASSES:

    class_results = results_df[
        results_df["true_label"]
        == class_name
    ]


    class_total = len(
        class_results
    )


    class_correct = int(
        class_results["correct"].sum()
    )


    class_accuracy = (
        class_correct / class_total
        if class_total > 0
        else 0.0
    )


    class_confidence = float(
        class_results["confidence"].mean()
    ) if class_total > 0 else 0.0


    per_class_results.append(
        {

            "class":
                class_name,

            "images_tested":
                class_total,

            "correct":
                class_correct,

            "incorrect":
                class_total
                - class_correct,

            "accuracy":
                class_accuracy,

            "average_confidence":
                class_confidence,

        }
    )


per_class_df = pd.DataFrame(
    per_class_results
)


# ============================================================
# 17. SAVE CSV
# ============================================================

results_df.to_csv(
    VALIDATION_CSV,
    index=False
)


# ============================================================
# 18. CREATE SUMMARY
# ============================================================

summary = {

    "phase":
        "Phase 3F",

    "status":
        "SUCCESS",

    "purpose":
        "Validation of saved gesture classifier",

    "model":
        "EfficientNet-B0",

    "model_checkpoint":
        str(MODEL_PATH),

    "dataset":
        "Clean HandNavigation Test",

    "device":
        str(DEVICE),

    "classes":
        EXPECTED_CLASSES,

    "images_per_class":
        IMAGES_PER_CLASS,

    "total_images_tested":
        total_count,

    "correct_predictions":
        correct_count,

    "incorrect_predictions":
        incorrect_count,

    "validation_accuracy":
        validation_accuracy,

    "validation_accuracy_percent":
        validation_accuracy * 100,

    "average_confidence":
        average_confidence,

    "average_confidence_percent":
        average_confidence * 100,

    "per_class":
        per_class_results,

    "dataset_modified":
        False,

    "model_retrained":
        False,

    "results_csv":
        str(VALIDATION_CSV),

}


with open(
    VALIDATION_JSON,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 19. SAVE PHASE REPORT
# ============================================================

phase_report = {

    "phase":
        "Phase 3F",

    "title":
        "Gesture Model Validation",

    "status":
        "SUCCESS",

    "model":
        "EfficientNet-B0",

    "checkpoint":
        str(MODEL_PATH),

    "test_images_evaluated":
        total_count,

    "accuracy":
        validation_accuracy,

    "accuracy_percent":
        validation_accuracy * 100,

    "average_confidence":
        average_confidence,

    "average_confidence_percent":
        average_confidence * 100,

    "correct_predictions":
        correct_count,

    "incorrect_predictions":
        incorrect_count,

    "raw_dataset_modified":
        False,

    "clean_dataset_modified":
        False,

    "retraining_performed":
        False,

    "validation_csv":
        str(VALIDATION_CSV),

    "validation_json":
        str(VALIDATION_JSON),

}


with open(
    PHASE_REPORT,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        phase_report,
        file,
        indent=4
    )


# ============================================================
# 20. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 3F COMPLETED")
print("=" * 70)

print(
    f"Images tested       : {total_count}"
)

print(
    f"Correct predictions : {correct_count}"
)

print(
    f"Incorrect predictions: {incorrect_count}"
)

print(
    f"Validation accuracy : "
    f"{validation_accuracy * 100:.2f}%"
)

print(
    f"Average confidence  : "
    f"{average_confidence * 100:.2f}%"
)

print("\nPer-class validation:")

for row in per_class_results:

    print(
        f"{row['class']:<15} | "
        f"Accuracy: "
        f"{row['accuracy'] * 100:6.2f}% | "
        f"Confidence: "
        f"{row['average_confidence'] * 100:6.2f}% | "
        f"Correct: "
        f"{row['correct']}/"
        f"{row['images_tested']}"
    )


print("\nOutput files:")

print(
    f"Validation CSV : {VALIDATION_CSV}"
)

print(
    f"Validation JSON: {VALIDATION_JSON}"
)

print(
    f"Phase report   : {PHASE_REPORT}"
)

print("=" * 70)