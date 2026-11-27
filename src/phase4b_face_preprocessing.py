# ============================================================
# PHASE 4B - FACE PREPROCESSING AND QUALITY AUDIT
# Hybrid Authentication Framework Using Face + Hand Gestures
#
# Purpose:
#   Prepare the 40 registered-user face images for the
#   subsequent face-embedding stage.
#
# IMPORTANT:
#   - Original raw images are NEVER modified.
#   - No face model is trained.
#   - No sklearn/scipy required.
#   - RGBA images are converted to RGB.
#   - Images are resized while preserving aspect ratio.
#   - A square 224x224 image is generated for later use.
# ============================================================

from pathlib import Path
import json
import csv
import hashlib

import numpy as np
from PIL import Image, ImageOps, ImageEnhance


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_FACE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "custom"
    / "faces"
)

CLEAN_FACE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "clean"
    / "custom_faces"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase4"
)


CLEAN_FACE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. OUTPUT FILES
# ============================================================

MANIFEST_PATH = (
    REPORT_DIR
    / "phase4b_face_preprocessing_manifest.csv"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "phase4b_face_preprocessing_summary.json"
)


# ============================================================
# 3. CONFIGURATION
# ============================================================

EXPECTED_USERS = [
    "Dakshu",
    "Hasini",
    "Meghana",
    "Raziya"
]

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

OUTPUT_SIZE = 224

# Minimum dimensions accepted before preprocessing.
MIN_WIDTH = 80
MIN_HEIGHT = 80


# ============================================================
# 4. HEADER
# ============================================================

print("=" * 70)
print("PHASE 4B - FACE PREPROCESSING AND QUALITY AUDIT")
print("=" * 70)

print(
    f"Raw face directory   : {RAW_FACE_DIR}"
)

print(
    f"Clean face directory : {CLEAN_FACE_DIR}"
)

print(
    f"Output size          : {OUTPUT_SIZE}x{OUTPUT_SIZE}"
)

print("=" * 70)


# ============================================================
# 5. HELPER - SHA256
# ============================================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(
        file_path,
        "rb"
    ) as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# 6. HELPER - IMAGE FILE DISCOVERY
# ============================================================

def get_image_files(directory):

    return sorted(
        [
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix.lower()
            in SUPPORTED_EXTENSIONS
        ]
    )


# ============================================================
# 7. HELPER - CENTER CROP + RESIZE
# ============================================================

def preprocess_image(image):

    # --------------------------------------------------------
    # Always convert to RGB.
    #
    # This handles the one RGBA image discovered in Phase 4A.
    # --------------------------------------------------------

    image = image.convert("RGB")


    # --------------------------------------------------------
    # Preserve aspect ratio and create a square image.
    # --------------------------------------------------------

    image = ImageOps.fit(
        image,
        (
            OUTPUT_SIZE,
            OUTPUT_SIZE
        ),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5)
    )


    # --------------------------------------------------------
    # Ensure final RGB mode.
    # --------------------------------------------------------

    image = image.convert("RGB")


    return image


# ============================================================
# 8. HELPER - IMAGE QUALITY
# ============================================================

def calculate_image_statistics(image):

    array = np.asarray(
        image,
        dtype=np.float32
    )


    # Overall brightness
    brightness = float(
        array.mean()
    )


    # Standard deviation
    contrast = float(
        array.std()
    )


    # Very dark pixels
    dark_ratio = float(
        np.mean(
            array < 20
        )
    )


    # Very bright pixels
    bright_ratio = float(
        np.mean(
            array > 235
        )
    )


    return {
        "mean_brightness":
            brightness,

        "pixel_std":
            contrast,

        "dark_pixel_ratio":
            dark_ratio,

        "bright_pixel_ratio":
            bright_ratio
    }


# ============================================================
# 9. HELPER - QUALITY STATUS
# ============================================================

def determine_quality(
    width,
    height,
    statistics
):

    issues = []


    if width < MIN_WIDTH:

        issues.append(
            "width_below_minimum"
        )


    if height < MIN_HEIGHT:

        issues.append(
            "height_below_minimum"
        )


    # Extremely dark image
    if statistics[
        "mean_brightness"
    ] < 15:

        issues.append(
            "very_dark"
        )


    # Extremely bright image
    if statistics[
        "mean_brightness"
    ] > 245:

        issues.append(
            "very_bright"
        )


    if issues:

        return (
            "CHECK",
            ";".join(issues)
        )


    return (
        "PASS",
        ""
    )


# ============================================================
# 10. VERIFY RAW DIRECTORY
# ============================================================

print("\n[1/7] Verifying raw face dataset...")


if not RAW_FACE_DIR.exists():

    raise FileNotFoundError(
        f"Raw face directory not found:\n"
        f"{RAW_FACE_DIR}"
    )


raw_images = get_image_files(
    RAW_FACE_DIR
)


print(
    f"Images found: {len(raw_images)}"
)


if len(raw_images) == 0:

    raise RuntimeError(
        "No face images were found."
    )


# ============================================================
# 11. VERIFY REGISTERED USERS
# ============================================================

print("\n[2/7] Verifying registered users...")


found_users = sorted(
    [
        item.name
        for item in RAW_FACE_DIR.iterdir()
        if item.is_dir()
    ]
)


print(
    f"Users found: {found_users}"
)


missing_users = sorted(
    set(EXPECTED_USERS)
    - set(found_users)
)


unexpected_users = sorted(
    set(found_users)
    - set(EXPECTED_USERS)
)


if missing_users:

    raise RuntimeError(
        "Missing registered users:\n"
        + "\n".join(
            missing_users
        )
    )


if unexpected_users:

    raise RuntimeError(
        "Unexpected user folders:\n"
        + "\n".join(
            unexpected_users
        )
    )


for user in EXPECTED_USERS:

    user_dir = (
        RAW_FACE_DIR / user
    )

    user_images = get_image_files(
        user_dir
    )

    print(
        f"{user:<15}: "
        f"{len(user_images)} images"
    )


print(
    "Registered-user verification: PASS"
)


# ============================================================
# 12. PROCESS IMAGES
# ============================================================

print("\n[3/7] Preprocessing face images...")


records = []

processed_count = 0
failed_count = 0
quality_check_count = 0


for user in EXPECTED_USERS:

    user_dir = (
        RAW_FACE_DIR / user
    )

    output_user_dir = (
        CLEAN_FACE_DIR / user
    )

    output_user_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    user_images = get_image_files(
        user_dir
    )


    for image_index, image_path in enumerate(
        user_images,
        start=1
    ):

        relative_path = (
            image_path.relative_to(
                RAW_FACE_DIR
            )
        )


        output_filename = (
            image_path.stem
            + ".jpg"
        )


        output_path = (
            output_user_dir
            / output_filename
        )


        record = {

            "user":
                user,

            "source_path":
                str(relative_path),

            "output_path":
                str(
                    output_path.relative_to(
                        PROJECT_ROOT
                    )
                ),

            "source_sha256":
                calculate_sha256(
                    image_path
                ),

            "source_width":
                None,

            "source_height":
                None,

            "source_mode":
                None,

            "source_format":
                None,

            "output_width":
                None,

            "output_height":
                None,

            "output_mode":
                None,

            "mean_brightness":
                None,

            "pixel_std":
                None,

            "dark_pixel_ratio":
                None,

            "bright_pixel_ratio":
                None,

            "quality_status":
                None,

            "quality_notes":
                None,

            "processed":
                False,

            "error":
                None

        }


        try:

            with Image.open(
                image_path
            ) as source_image:

                record[
                    "source_width"
                ] = source_image.width

                record[
                    "source_height"
                ] = source_image.height

                record[
                    "source_mode"
                ] = source_image.mode

                record[
                    "source_format"
                ] = source_image.format


                # ------------------------------------------------
                # Verify image before processing.
                # ------------------------------------------------

                source_image.verify()


            # ----------------------------------------------------
            # Re-open after verify().
            # ----------------------------------------------------

            with Image.open(
                image_path
            ) as source_image:

                source_image = (
                    source_image.convert(
                        "RGB"
                    )
                )


                statistics = (
                    calculate_image_statistics(
                        source_image
                    )
                )


                quality_status, quality_notes = (
                    determine_quality(
                        source_image.width,
                        source_image.height,
                        statistics
                    )
                )


                record[
                    "mean_brightness"
                ] = statistics[
                    "mean_brightness"
                ]

                record[
                    "pixel_std"
                ] = statistics[
                    "pixel_std"
                ]

                record[
                    "dark_pixel_ratio"
                ] = statistics[
                    "dark_pixel_ratio"
                ]

                record[
                    "bright_pixel_ratio"
                ] = statistics[
                    "bright_pixel_ratio"
                ]

                record[
                    "quality_status"
                ] = quality_status

                record[
                    "quality_notes"
                ] = quality_notes


                if quality_status == "CHECK":

                    quality_check_count += 1


                # ------------------------------------------------
                # Preprocess.
                # ------------------------------------------------

                processed_image = (
                    preprocess_image(
                        source_image
                    )
                )


                record[
                    "output_width"
                ] = processed_image.width

                record[
                    "output_height"
                ] = processed_image.height

                record[
                    "output_mode"
                ] = processed_image.mode


                # ------------------------------------------------
                # Save JPEG copy.
                #
                # Original file is untouched.
                # ------------------------------------------------

                processed_image.save(
                    output_path,
                    format="JPEG",
                    quality=95,
                    optimize=True
                )


                record[
                    "processed"
                ] = True


                processed_count += 1


        except Exception as error:

            failed_count += 1

            record[
                "error"
            ] = str(error)


        records.append(
            record
        )


        print(
            f"{user:<15} "
            f"{image_index:02d}/"
            f"{len(user_images):02d} "
            f"-> "
            f"{'PASS' if record['processed'] else 'FAIL'} "
            f"{image_path.name}"
        )


# ============================================================
# 13. VERIFY OUTPUT DATASET
# ============================================================

print(
    "\n[4/7] Verifying generated clean dataset..."
)


clean_images = get_image_files(
    CLEAN_FACE_DIR
)


print(
    f"Clean images generated: "
    f"{len(clean_images)}"
)


if len(clean_images) != processed_count:

    raise RuntimeError(
        "Generated image count does not "
        "match processed image count."
    )


for user in EXPECTED_USERS:

    output_user_dir = (
        CLEAN_FACE_DIR / user
    )

    count = len(
        get_image_files(
            output_user_dir
        )
    )


    expected_count = len(
        get_image_files(
            RAW_FACE_DIR / user
        )
    )


    print(
        f"{user:<15}: "
        f"{count} generated / "
        f"{expected_count} expected"
    )


    if count != expected_count:

        raise RuntimeError(
            f"Count mismatch for {user}."
        )


print(
    "Clean dataset verification: PASS"
)


# ============================================================
# 14. VERIFY OUTPUT IMAGE PROPERTIES
# ============================================================

print(
    "\n[5/7] Verifying output image properties..."
)


invalid_outputs = []


for output_image in clean_images:

    try:

        with Image.open(
            output_image
        ) as image:

            if (
                image.width
                != OUTPUT_SIZE
            ):

                invalid_outputs.append(
                    (
                        str(output_image),
                        "invalid_width"
                    )
                )


            if (
                image.height
                != OUTPUT_SIZE
            ):

                invalid_outputs.append(
                    (
                        str(output_image),
                        "invalid_height"
                    )
                )


            if image.mode != "RGB":

                invalid_outputs.append(
                    (
                        str(output_image),
                        "invalid_mode"
                    )
                )


            if image.format != "JPEG":

                invalid_outputs.append(
                    (
                        str(output_image),
                        "invalid_format"
                    )
                )


    except Exception as error:

        invalid_outputs.append(
            (
                str(output_image),
                str(error)
            )
        )


print(
    f"Invalid generated images: "
    f"{len(invalid_outputs)}"
)


if invalid_outputs:

    for path, reason in invalid_outputs:

        print(
            f"  {path} -> {reason}"
        )

    raise RuntimeError(
        "Output image verification failed."
    )


print(
    "Output image verification: PASS"
)


# ============================================================
# 15. VERIFY ORIGINAL DATASET WAS NOT MODIFIED
# ============================================================

print(
    "\n[6/7] Verifying raw images remain unchanged..."
)


raw_hash_check_failures = 0


for record in records:

    source_path = (
        RAW_FACE_DIR
        / record["source_path"]
    )


    current_hash = (
        calculate_sha256(
            source_path
        )
    )


    if current_hash != record[
        "source_sha256"
    ]:

        raw_hash_check_failures += 1

        print(
            "RAW FILE CHANGED:"
        )

        print(
            source_path
        )


print(
    f"Raw hash mismatches: "
    f"{raw_hash_check_failures}"
)


if raw_hash_check_failures > 0:

    raise RuntimeError(
        "Raw dataset integrity check failed."
    )


print(
    "Raw dataset integrity: PASS"
)


# ============================================================
# 16. SAVE MANIFEST
# ============================================================

print(
    "\n[7/7] Saving Phase 4B reports..."
)


manifest_fields = [
    "user",
    "source_path",
    "output_path",
    "source_sha256",
    "source_width",
    "source_height",
    "source_mode",
    "source_format",
    "output_width",
    "output_height",
    "output_mode",
    "mean_brightness",
    "pixel_std",
    "dark_pixel_ratio",
    "bright_pixel_ratio",
    "quality_status",
    "quality_notes",
    "processed",
    "error"
]


with open(
    MANIFEST_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=manifest_fields
    )

    writer.writeheader()

    for record in records:

        writer.writerow(
            record
        )


# ============================================================
# 17. USER COUNTS
# ============================================================

raw_user_counts = {}

clean_user_counts = {}


for user in EXPECTED_USERS:

    raw_user_counts[user] = len(
        get_image_files(
            RAW_FACE_DIR / user
        )
    )

    clean_user_counts[user] = len(
        get_image_files(
            CLEAN_FACE_DIR / user
        )
    )


# ============================================================
# 18. SUMMARY
# ============================================================

summary = {

    "phase":
        "Phase 4B",

    "title":
        "Face Preprocessing and Quality Audit",

    "status":
        "SUCCESS",

    "raw_dataset":
        str(RAW_FACE_DIR),

    "clean_dataset":
        str(CLEAN_FACE_DIR),

    "expected_users":
        EXPECTED_USERS,

    "raw_total_images":
        len(raw_images),

    "processed_images":
        processed_count,

    "failed_images":
        failed_count,

    "quality_check_images":
        quality_check_count,

    "clean_total_images":
        len(clean_images),

    "raw_user_counts":
        raw_user_counts,

    "clean_user_counts":
        clean_user_counts,

    "output_size":
        [
            OUTPUT_SIZE,
            OUTPUT_SIZE
        ],

    "output_format":
        "JPEG",

    "output_mode":
        "RGB",

    "raw_dataset_modified":
        False,

    "raw_integrity_check":
        "PASS",

    "invalid_generated_images":
        len(invalid_outputs),

    "manifest":
        str(MANIFEST_PATH),

}


with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 19. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 4B COMPLETED")
print("=" * 70)

print(
    f"Raw images              : "
    f"{len(raw_images)}"
)

print(
    f"Processed images        : "
    f"{processed_count}"
)

print(
    f"Failed images           : "
    f"{failed_count}"
)

print(
    f"Quality-check images    : "
    f"{quality_check_count}"
)

print(
    f"Clean images            : "
    f"{len(clean_images)}"
)

print(
    f"Output size             : "
    f"{OUTPUT_SIZE}x{OUTPUT_SIZE}"
)

print(
    f"Output format           : JPEG"
)

print(
    f"Output mode             : RGB"
)

print(
    f"Raw dataset integrity   : PASS"
)

print(
    f"\nClean dataset:"
)

print(
    CLEAN_FACE_DIR
)

print(
    f"\nManifest:"
)

print(
    MANIFEST_PATH
)

print(
    f"\nSummary:"
)

print(
    SUMMARY_PATH
)

print("=" * 70)

print(
    "No raw images were modified."
)

print(
    "No face model was trained."
)

print("=" * 70)