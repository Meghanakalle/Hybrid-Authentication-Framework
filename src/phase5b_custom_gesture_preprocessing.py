from pathlib import Path
from PIL import Image, ImageOps
import csv
import json
import hashlib
import time


# ============================================================
# PHASE 5B - CUSTOM GESTURE DATASET PREPROCESSING
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_GESTURES_DIR = (
    PROJECT_ROOT / "datasets" / "raw" / "custom" / "gestures"
)

CLEAN_GESTURES_DIR = (
    PROJECT_ROOT / "datasets" / "clean" / "custom_gestures"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "phase5"

MANIFEST_PATH = REPORT_DIR / "phase5b_custom_gesture_preprocessing_manifest.csv"
SUMMARY_PATH = REPORT_DIR / "phase5b_custom_gesture_preprocessing_summary.json"

EXPECTED_IDENTITIES = [
    "Dakshu",
    "Hasini",
    "Meghana",
    "Raziya",
]

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

OUTPUT_SIZE = (224, 224)


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def get_images(folder):
    return sorted(
        [
            p
            for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in VALID_EXTENSIONS
        ]
    )


# ============================================================
# START
# ============================================================

start_time = time.time()

print("=" * 70)
print("PHASE 5B - CUSTOM GESTURE DATASET PREPROCESSING")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Raw gestures : {RAW_GESTURES_DIR}")
print(f"Clean output : {CLEAN_GESTURES_DIR}")
print()


# ============================================================
# PATH VALIDATION
# ============================================================

if not RAW_GESTURES_DIR.exists():
    raise FileNotFoundError(
        f"Raw custom gesture dataset not found:\n{RAW_GESTURES_DIR}"
    )


REPORT_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_GESTURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FIND INPUT IMAGES
# ============================================================

input_images = get_images(RAW_GESTURES_DIR)

print(f"Total raw gesture images: {len(input_images)}")
print()


if len(input_images) != 40:
    raise RuntimeError(
        f"Expected 40 custom gesture images, found {len(input_images)}."
    )


# ============================================================
# IDENTITY VALIDATION
# ============================================================

identity_counts = {
    identity: 0
    for identity in EXPECTED_IDENTITIES
}

for image_path in input_images:

    relative = image_path.relative_to(RAW_GESTURES_DIR)

    if len(relative.parts) < 2:
        raise RuntimeError(
            f"Image is not inside an identity folder:\n{image_path}"
        )

    identity = relative.parts[0]

    if identity not in EXPECTED_IDENTITIES:
        raise RuntimeError(
            f"Unexpected identity folder '{identity}' found:\n{image_path}"
        )

    identity_counts[identity] += 1


print("Raw identity distribution:")

for identity in EXPECTED_IDENTITIES:
    print(f"  {identity:<10}: {identity_counts[identity]}")

print()


# ============================================================
# PROCESS IMAGES
# ============================================================

manifest_rows = []

processed = 0
failed = 0

raw_hashes_before = {}

print("=" * 70)
print("PROCESSING")
print("=" * 70)

for index, image_path in enumerate(input_images, start=1):

    relative = image_path.relative_to(RAW_GESTURES_DIR)

    identity = relative.parts[0]

    output_folder = CLEAN_GESTURES_DIR / identity
    output_folder.mkdir(parents=True, exist_ok=True)

    output_name = image_path.stem + ".jpg"
    output_path = output_folder / output_name

    raw_hash = sha256_file(image_path)
    raw_hashes_before[str(image_path)] = raw_hash

    try:

        with Image.open(image_path) as img:

            original_size = img.size
            original_mode = img.mode

            # Convert to RGB
            img = img.convert("RGB")

            # Center crop + resize to fixed model input size
            processed_img = ImageOps.fit(
                img,
                OUTPUT_SIZE,
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )

            # Save as JPEG
            processed_img.save(
                output_path,
                format="JPEG",
                quality=95,
                optimize=True,
            )

        # Verify output
        with Image.open(output_path) as check:

            check.load()

            output_size = check.size
            output_mode = check.mode
            output_format = check.format

        if output_size != OUTPUT_SIZE:
            raise RuntimeError(
                f"Incorrect output size: {output_size}"
            )

        if output_mode != "RGB":
            raise RuntimeError(
                f"Incorrect output mode: {output_mode}"
            )

        if output_format != "JPEG":
            raise RuntimeError(
                f"Incorrect output format: {output_format}"
            )

        processed += 1

        print(
            f"[{index:02d}/40] "
            f"{identity:<10} "
            f"{image_path.name:<30} -> "
            f"{OUTPUT_SIZE[0]}x{OUTPUT_SIZE[1]} RGB JPEG"
        )

        manifest_rows.append({
            "identity": identity,
            "raw_path": str(image_path),
            "clean_path": str(output_path),
            "original_width": original_size[0],
            "original_height": original_size[1],
            "original_mode": original_mode,
            "output_width": output_size[0],
            "output_height": output_size[1],
            "output_mode": output_mode,
            "output_format": output_format,
            "raw_sha256": raw_hash,
            "status": "SUCCESS",
        })

    except Exception as exc:

        failed += 1

        print(
            f"[{index:02d}/40] FAILED "
            f"{identity:<10} {image_path.name}"
        )
        print(f"          Reason: {exc}")

        manifest_rows.append({
            "identity": identity,
            "raw_path": str(image_path),
            "clean_path": str(output_path),
            "original_width": "",
            "original_height": "",
            "original_mode": "",
            "output_width": "",
            "output_height": "",
            "output_mode": "",
            "output_format": "",
            "raw_sha256": raw_hash,
            "status": f"FAILED: {exc}",
        })


# ============================================================
# OUTPUT VERIFICATION
# ============================================================

clean_images = get_images(CLEAN_GESTURES_DIR)

clean_identity_counts = {
    identity: 0
    for identity in EXPECTED_IDENTITIES
}

invalid_outputs = []

for image_path in clean_images:

    relative = image_path.relative_to(CLEAN_GESTURES_DIR)

    if len(relative.parts) < 2:
        invalid_outputs.append(
            f"Missing identity folder: {image_path}"
        )
        continue

    identity = relative.parts[0]

    if identity not in EXPECTED_IDENTITIES:
        invalid_outputs.append(
            f"Unexpected identity: {image_path}"
        )
        continue

    clean_identity_counts[identity] += 1

    try:

        with Image.open(image_path) as img:

            img.load()

            if img.size != OUTPUT_SIZE:
                invalid_outputs.append(
                    f"Wrong size {img.size}: {image_path}"
                )

            if img.mode != "RGB":
                invalid_outputs.append(
                    f"Wrong mode {img.mode}: {image_path}"
                )

            if img.format != "JPEG":
                invalid_outputs.append(
                    f"Wrong format {img.format}: {image_path}"
                )

    except Exception as exc:

        invalid_outputs.append(
            f"Cannot read {image_path}: {exc}"
        )


# ============================================================
# RAW INTEGRITY CHECK
# ============================================================

print()
print("=" * 70)
print("RAW DATASET INTEGRITY CHECK")
print("=" * 70)

raw_hash_mismatches = []

for raw_path_string, original_hash in raw_hashes_before.items():

    raw_path = Path(raw_path_string)

    if not raw_path.exists():

        raw_hash_mismatches.append(
            f"Missing raw file: {raw_path}"
        )
        continue

    current_hash = sha256_file(raw_path)

    if current_hash != original_hash:

        raw_hash_mismatches.append(
            f"Hash changed: {raw_path}"
        )


# ============================================================
# SAVE MANIFEST
# ============================================================

fieldnames = [
    "identity",
    "raw_path",
    "clean_path",
    "original_width",
    "original_height",
    "original_mode",
    "output_width",
    "output_height",
    "output_mode",
    "output_format",
    "raw_sha256",
    "status",
]

with open(
    MANIFEST_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(manifest_rows)


# ============================================================
# SUMMARY
# ============================================================

elapsed = time.time() - start_time

overall_pass = (
    len(input_images) == 40
    and processed == 40
    and failed == 0
    and len(clean_images) == 40
    and len(invalid_outputs) == 0
    and len(raw_hash_mismatches) == 0
    and all(
        clean_identity_counts[identity]
        == identity_counts[identity]
        for identity in EXPECTED_IDENTITIES
    )
)


summary = {
    "phase": "5B",
    "name": "Custom Gesture Dataset Preprocessing",
    "raw_dataset": str(RAW_GESTURES_DIR),
    "clean_dataset": str(CLEAN_GESTURES_DIR),
    "total_raw_images": len(input_images),
    "processed_images": processed,
    "failed_images": failed,
    "total_clean_images": len(clean_images),
    "invalid_outputs": len(invalid_outputs),
    "raw_hash_mismatches": len(raw_hash_mismatches),
    "expected_identities": EXPECTED_IDENTITIES,
    "raw_identity_counts": identity_counts,
    "clean_identity_counts": clean_identity_counts,
    "output_size": list(OUTPUT_SIZE),
    "output_format": "JPEG",
    "output_mode": "RGB",
    "raw_dataset_modified": len(raw_hash_mismatches) > 0,
    "status": "PASS" if overall_pass else "FAIL",
    "elapsed_seconds": round(elapsed, 3),
}


with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=4,
    )


# ============================================================
# FINAL REPORT
# ============================================================

print()
print("=" * 70)
print("PHASE 5B SUMMARY")
print("=" * 70)

print(f"Raw images             : {len(input_images)}")
print(f"Processed images       : {processed}")
print(f"Failed images          : {failed}")
print(f"Clean images           : {len(clean_images)}")
print(f"Invalid outputs        : {len(invalid_outputs)}")
print(f"Raw hash mismatches    : {len(raw_hash_mismatches)}")

print()
print("Clean identity distribution:")

for identity in EXPECTED_IDENTITIES:
    print(
        f"  {identity:<10}: "
        f"{clean_identity_counts[identity]}"
    )

print()
print(f"Output size            : {OUTPUT_SIZE[0]}x{OUTPUT_SIZE[1]}")
print("Output format          : JPEG")
print("Output mode            : RGB")

print()
print(f"Manifest:")
print(MANIFEST_PATH)

print()
print(f"Summary:")
print(SUMMARY_PATH)

print()

if len(raw_hash_mismatches) == 0:
    print("Raw gesture dataset integrity: PASS")
else:
    print("Raw gesture dataset integrity: FAIL")

print()

if overall_pass:
    print("RESULT: PASS")
else:
    print("RESULT: FAIL")

print("=" * 70)