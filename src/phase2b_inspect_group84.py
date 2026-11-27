from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# GROUP 84 VISUAL INSPECTION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    PROJECT_ROOT
    / "reports"
    / "phase1"
    / "exact_duplicates.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase1"
    / "phase2"
    / "group84_inspection"
)

OUTPUT_FILE = OUTPUT_DIR / "group84_contact_sheet.png"

TARGET_GROUP_INDEX = 83
# Group 84 in the Phase 2 report corresponds to
# row/index 83 in exact_duplicates.csv.

# ============================================================
# HEADER
# ============================================================

print("=" * 75)
print("GROUP 84 — VISUAL INSPECTION")
print("=" * 75)

# ============================================================
# CHECK INPUT
# ============================================================

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"\nDuplicate report not found:\n{INPUT_CSV}"
    )

print("\nReading:")
print(INPUT_CSV)

# ============================================================
# READ CSV
# ============================================================

df = pd.read_csv(INPUT_CSV)

print(f"\nTotal duplicate groups: {len(df)}")

if TARGET_GROUP_INDEX >= len(df):
    raise ValueError(
        f"Group 84 does not exist. CSV contains {len(df)} groups."
    )

# ============================================================
# GET GROUP 84
# ============================================================

row = df.iloc[TARGET_GROUP_INDEX]

sha256 = row["sha256"]
duplicate_count = int(row["duplicate_count"])

file_list = str(row["files"]).split(" | ")

print("\n" + "=" * 75)
print("GROUP 84 INFORMATION")
print("=" * 75)

print(f"\nSHA-256:")
print(sha256)

print(f"\nDuplicate count:")
print(duplicate_count)

print(f"\nNumber of paths found:")
print(len(file_list))

# ============================================================
# LOAD IMAGES
# ============================================================

images = []

print("\nFiles:\n")

for i, file_path in enumerate(file_list, start=1):

    path = Path(file_path.strip())

    print(f"[{i}]")
    print(f"Path: {path}")

    if not path.exists():
        print("STATUS: FILE NOT FOUND")
        print("-" * 75)
        continue

    try:
        img = Image.open(path).convert("RGB")

        print(f"Size: {img.width} x {img.height}")

        # Determine dataset/class/split from path
        parts = path.parts

        dataset = "Unknown"
        split = "Unknown"
        class_name = "Unknown"

        try:
            raw_index = parts.index("raw")
            dataset = parts[raw_index + 1]

            possible_split = parts[raw_index + 2]

            if possible_split.lower() in [
                "train",
                "validation",
                "val",
                "test"
            ]:
                split = possible_split
                class_name = parts[raw_index + 3]
            else:
                class_name = possible_split

        except Exception:
            pass

        print(f"Dataset: {dataset}")
        print(f"Split: {split}")
        print(f"Class: {class_name}")

        images.append({
            "image": img,
            "path": path,
            "dataset": dataset,
            "split": split,
            "class": class_name
        })

    except Exception as e:
        print(f"ERROR opening image: {e}")

    print("-" * 75)

# ============================================================
# VERIFY
# ============================================================

if len(images) == 0:
    raise RuntimeError(
        "\nNo images could be opened."
    )

if len(images) != len(file_list):
    print(
        f"\nWARNING: Expected {len(file_list)} images "
        f"but successfully opened {len(images)}."
    )

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("\nOutput directory:")
print(OUTPUT_DIR)

# ============================================================
# CONTACT SHEET SETTINGS
# ============================================================

THUMB_WIDTH = 640
THUMB_HEIGHT = 480

LABEL_HEIGHT = 110

CELL_WIDTH = THUMB_WIDTH
CELL_HEIGHT = THUMB_HEIGHT + LABEL_HEIGHT

COLUMNS = 2
ROWS = (len(images) + COLUMNS - 1) // COLUMNS

SHEET_WIDTH = COLUMNS * CELL_WIDTH
SHEET_HEIGHT = ROWS * CELL_HEIGHT

sheet = Image.new(
    "RGB",
    (SHEET_WIDTH, SHEET_HEIGHT),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype(
        "arial.ttf",
        20
    )
except:
    font = ImageFont.load_default()

# ============================================================
# ADD IMAGES
# ============================================================

for i, item in enumerate(images):

    img = item["image"].copy()

    img.thumbnail(
        (THUMB_WIDTH - 20, THUMB_HEIGHT - 20)
    )

    x = (i % COLUMNS) * CELL_WIDTH
    y = (i // COLUMNS) * CELL_HEIGHT

    image_x = x + (CELL_WIDTH - img.width) // 2
    image_y = y + 5

    sheet.paste(
        img,
        (image_x, image_y)
    )

    # --------------------------------------------------------
    # LABEL
    # --------------------------------------------------------

    label_y = y + THUMB_HEIGHT + 5

    label1 = (
        f"Image {i + 1} | "
        f"Class: {item['class']} | "
        f"Split: {item['split']}"
    )

    label2 = str(item["path"].name)

    draw.text(
        (x + 10, label_y),
        label1,
        fill="black",
        font=font
    )

    draw.text(
        (x + 10, label_y + 30),
        label2,
        fill="black",
        font=font
    )

# ============================================================
# SAVE
# ============================================================

print("\nSaving contact sheet...")

sheet.save(
    OUTPUT_FILE,
    format="PNG"
)

# ============================================================
# VERIFY OUTPUT
# ============================================================

print("\nChecking output file...")

if not OUTPUT_FILE.exists():
    raise RuntimeError(
        "\nERROR: Contact sheet was NOT created."
    )

file_size = OUTPUT_FILE.stat().st_size

if file_size <= 0:
    raise RuntimeError(
        "\nERROR: Contact sheet exists but is empty."
    )

print("\n" + "=" * 75)
print("CONTACT SHEET CREATED SUCCESSFULLY")
print("=" * 75)

print("\nOutput file:")
print(OUTPUT_FILE)

print("\nExists:")
print(OUTPUT_FILE.exists())

print("\nFile size:")
print(f"{file_size:,} bytes")

print("\nImages included:")
print(len(images))

print("\n" + "=" * 75)
print("NO DATASET FILES WERE DELETED OR MODIFIED.")
print("=" * 75)