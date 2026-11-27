from pathlib import Path
import pandas as pd
import shutil
import json


# ============================================================
# HYBRID AUTHENTICATION FRAMEWORK
# PHASE 2C - SAFE DATASET CLEANING
# ============================================================

print("=" * 75)
print("HYBRID AUTHENTICATION FRAMEWORK")
print("PHASE 2C - SAFE DATASET CLEANING")
print("=" * 75)

print()
print("RAW DATA WILL NOT BE MODIFIED.")
print()


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path.cwd()

RAW_ROOT = PROJECT_ROOT / "datasets" / "raw"

REPORT_ROOT = PROJECT_ROOT / "reports" / "phase2"

PHASE2_REPORT = REPORT_ROOT / "expanded_duplicate_groups.csv"

CLEAN_ROOT = PROJECT_ROOT / "datasets" / "clean"

QUARANTINE_ROOT = PROJECT_ROOT / "datasets" / "quarantine"


# ============================================================
# CHECK REQUIRED FILE
# ============================================================

if not PHASE2_REPORT.exists():
    print("ERROR:")
    print("Phase 2 report not found:")
    print(PHASE2_REPORT)
    raise SystemExit(1)


print("=" * 75)
print("LOADING PHASE 2 DUPLICATE REPORT")
print("=" * 75)

df = pd.read_csv(PHASE2_REPORT)

print()
print("Expanded duplicate records:", len(df))
print()


# ============================================================
# IDENTIFY HIGH-PRIORITY GROUP 84
# ============================================================

GROUP_ID = 84

group84 = df[df["duplicate_group"] == GROUP_ID].copy()

if group84.empty:
    print("ERROR: Duplicate Group 84 was not found.")
    raise SystemExit(1)


print("=" * 75)
print("GROUP 84 - FILES TO QUARANTINE")
print("=" * 75)

for _, row in group84.iterrows():

    print()
    print("Dataset :", row["dataset"])
    print("Class   :", row["class"])
    print("Split   :", row["split"])
    print("Path    :", row["file_path"])


# ============================================================
# CREATE QUARANTINE MANIFEST
# ============================================================

QUARANTINE_ROOT.mkdir(parents=True, exist_ok=True)

quarantine_manifest = QUARANTINE_ROOT / "group84_quarantine_manifest.csv"

group84.to_csv(quarantine_manifest, index=False)

print()
print("Quarantine manifest saved:")
print(quarantine_manifest)


# ============================================================
# CREATE CLEAN DATASET
# ============================================================

print()
print("=" * 75)
print("CREATING CLEAN DATASET")
print("=" * 75)

clean_handnavigation = CLEAN_ROOT / "HandNavigation"

clean_handnavigation.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Find all HandNavigation images
# ------------------------------------------------------------

handnavigation_root = RAW_ROOT / "HandNavigation"

if not handnavigation_root.exists():
    print("ERROR:")
    print("HandNavigation dataset not found:")
    print(handnavigation_root)
    raise SystemExit(1)


all_images = []

for split_dir in handnavigation_root.iterdir():

    if not split_dir.is_dir():
        continue

    split = split_dir.name

    for class_dir in split_dir.iterdir():

        if not class_dir.is_dir():
            continue

        gesture_class = class_dir.name

        for image_path in class_dir.iterdir():

            if image_path.is_file():
                all_images.append(
                    {
                        "path": image_path,
                        "split": split,
                        "class": gesture_class
                    }
                )


print()
print("Total HandNavigation images found:", len(all_images))


# ============================================================
# QUARANTINE PATH SET
# ============================================================

quarantine_paths = set(
    Path(str(p)).resolve()
    for p in group84["file_path"]
)


# ============================================================
# COPY CLEAN DATASET
# ============================================================

copied = 0
quarantined = 0

clean_records = []

for item in all_images:

    source = item["path"].resolve()

    if source in quarantine_paths:

        quarantined += 1

        clean_records.append(
            {
                "source_path": str(source),
                "split": item["split"],
                "class": item["class"],
                "status": "QUARANTINED",
                "reason": "Group 84 exact duplicate / cross-class / train-test leakage"
            }
        )

        continue


    destination = (
        clean_handnavigation
        / item["split"]
        / item["class"]
        / item["path"].name
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(source, destination)

    copied += 1

    clean_records.append(
        {
            "source_path": str(source),
            "clean_path": str(destination),
            "split": item["split"],
            "class": item["class"],
            "status": "INCLUDED",
            "reason": ""
        }
    )


# ============================================================
# SAVE CLEAN MANIFEST
# ============================================================

clean_manifest = REPORT_ROOT / "phase2c_clean_dataset_manifest.csv"

manifest_df = pd.DataFrame(clean_records)

manifest_df.to_csv(
    clean_manifest,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = {
    "raw_handnavigation_images": len(all_images),
    "images_copied_to_clean_dataset": copied,
    "images_quarantined": quarantined,
    "clean_dataset_root": str(clean_handnavigation),
    "quarantine_manifest": str(quarantine_manifest),
    "clean_manifest": str(clean_manifest),
    "raw_data_modified": False,
    "reason": (
        "Group 84 contains exact duplicate images assigned to "
        "multiple gesture classes and crosses Train/Test."
    )
}


summary_path = REPORT_ROOT / "phase2c_summary.json"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 75)
print("PHASE 2C SUMMARY")
print("=" * 75)

print()
print("Raw HandNavigation images :", len(all_images))
print("Images copied             :", copied)
print("Images quarantined        :", quarantined)

print()
print("Clean dataset:")
print(clean_handnavigation)

print()
print("Quarantine manifest:")
print(quarantine_manifest)

print()
print("Clean manifest:")
print(clean_manifest)

print()
print("Summary:")
print(summary_path)

print()
print("=" * 75)
print("IMPORTANT")
print("=" * 75)

print()
print("RAW DATA WAS NOT MODIFIED.")
print("Group 84 was excluded from the clean dataset.")
print("VGGFace2 within-split duplicates were NOT removed.")
print()

print("=" * 75)
print("PHASE 2C COMPLETED")
print("=" * 75)