from pathlib import Path
import json
import hashlib
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
# pyrefly: ignore [missing-import]
from facenet_pytorch import MTCNN, InceptionResnetV1


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FACE_DATASET = PROJECT_ROOT / "datasets" / "clean" / "custom_faces"

REPORT_DIR = PROJECT_ROOT / "reports" / "phase4"
RESULT_DIR = PROJECT_ROOT / "results" / "face"
MODEL_DIR = PROJECT_ROOT / "models" / "face"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_USERS = [
    "Dakshu",
    "Hasini",
    "Meghana",
    "Raziya",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

DEVICE = torch.device("cpu")

# MTCNN settings
IMAGE_SIZE = 160

# FaceNet embedding dimension
EMBEDDING_DIM = 512


# ============================================================
# UTILITY
# ============================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


# ============================================================
# CHECK DATASET
# ============================================================

print("=" * 70)
print("PHASE 4C - FACENET FACE EMBEDDING GENERATION")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Dataset      : {FACE_DATASET}")
print(f"Device       : {DEVICE}")

if not FACE_DATASET.exists():
    raise FileNotFoundError(
        f"Face dataset not found:\n{FACE_DATASET}"
    )


# ============================================================
# LOAD FILES
# ============================================================

records = []

for identity_dir in sorted(FACE_DATASET.iterdir()):

    if not identity_dir.is_dir():
        continue

    identity = identity_dir.name

    for image_path in sorted(identity_dir.iterdir()):

        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:

            records.append({
                "identity": identity,
                "path": image_path,
                "sha256": sha256_file(image_path),
            })


print()
print(f"Total face images found: {len(records)}")

identity_counts = {}

for record in records:
    identity = record["identity"]
    identity_counts[identity] = identity_counts.get(identity, 0) + 1

print("\nIdentity distribution:")

for identity in EXPECTED_USERS:
    print(f"  {identity:<10}: {identity_counts.get(identity, 0)}")

unexpected_users = sorted(
    set(identity_counts.keys()) - set(EXPECTED_USERS)
)

missing_users = sorted(
    set(EXPECTED_USERS) - set(identity_counts.keys())
)

if unexpected_users:
    raise RuntimeError(
        f"Unexpected identities found: {unexpected_users}"
    )

if missing_users:
    raise RuntimeError(
        f"Missing registered identities: {missing_users}"
    )


# ============================================================
# LOAD MTCNN
# ============================================================

print()
print("Loading MTCNN...")

mtcnn = MTCNN(
    image_size=IMAGE_SIZE,
    margin=0,
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True,
    select_largest=True,
    device=DEVICE,
)

print("MTCNN loaded successfully.")


# ============================================================
# LOAD FACENET
# ============================================================

print()
print("Loading FaceNet InceptionResnetV1...")
print("Pretrained weights: VGGFace2")

facenet = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(DEVICE)

print("FaceNet loaded successfully.")


# ============================================================
# EMBEDDING GENERATION
# ============================================================

embeddings = []
metadata = []

successful = 0
failed = 0
start_time = time.time()

print()
print("=" * 70)
print("GENERATING EMBEDDINGS")
print("=" * 70)

for index, record in enumerate(records, start=1):

    identity = record["identity"]
    image_path = record["path"]

    try:

        image = Image.open(image_path).convert("RGB")

        # MTCNN performs face detection + alignment.
        face_tensor = mtcnn(image)

        if face_tensor is None:
            failed += 1

            metadata.append({
                "identity": identity,
                "file": str(image_path.relative_to(PROJECT_ROOT)),
                "status": "FACE_NOT_DETECTED",
                "embedding_index": None,
            })

            print(
                f"[{index:02d}/{len(records)}] "
                f"{identity:<10} "
                f"FACE NOT DETECTED - {image_path.name}"
            )

            continue

        # Add batch dimension.
        face_tensor = face_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            embedding = facenet(face_tensor)

        # Normalize embedding to unit length.
        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

        embedding_np = embedding.cpu().numpy()[0]

        if embedding_np.shape[0] != EMBEDDING_DIM:
            raise RuntimeError(
                f"Unexpected embedding dimension: "
                f"{embedding_np.shape}"
            )

        embeddings.append(embedding_np)

        metadata.append({
            "identity": identity,
            "file": str(image_path.relative_to(PROJECT_ROOT)),
            "status": "SUCCESS",
            "embedding_index": len(embeddings) - 1,
            "embedding_dimension": int(embedding_np.shape[0]),
            "embedding_norm": float(np.linalg.norm(embedding_np)),
            "sha256": record["sha256"],
        })

        successful += 1

        print(
            f"[{index:02d}/{len(records)}] "
            f"{identity:<10} "
            f"SUCCESS | "
            f"embedding={embedding_np.shape[0]}D | "
            f"norm={np.linalg.norm(embedding_np):.6f}"
        )

    except Exception as exc:

        failed += 1

        metadata.append({
            "identity": identity,
            "file": str(image_path.relative_to(PROJECT_ROOT)),
            "status": "ERROR",
            "embedding_index": None,
            "error": str(exc),
        })

        print(
            f"[{index:02d}/{len(records)}] "
            f"{identity:<10} ERROR: {exc}"
        )


elapsed = time.time() - start_time


# ============================================================
# SAVE EMBEDDINGS
# ============================================================

if embeddings:

    embedding_matrix = np.vstack(embeddings).astype(np.float32)

else:

    embedding_matrix = np.empty(
        (0, EMBEDDING_DIM),
        dtype=np.float32
    )


embedding_file = RESULT_DIR / "face_embeddings.npy"
metadata_file = RESULT_DIR / "face_embedding_metadata.csv"

np.save(
    embedding_file,
    embedding_matrix
)

metadata_df = pd.DataFrame(metadata)

metadata_df.to_csv(
    metadata_file,
    index=False
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "phase": "4C",
    "description": "Face embedding generation using MTCNN + FaceNet InceptionResnetV1",
    "dataset": str(FACE_DATASET.relative_to(PROJECT_ROOT)),
    "registered_users": EXPECTED_USERS,
    "total_images": len(records),
    "successful_embeddings": successful,
    "failed_embeddings": failed,
    "embedding_dimension": EMBEDDING_DIM,
    "embedding_model": "InceptionResnetV1",
    "pretrained_dataset": "VGGFace2",
    "face_detector": "MTCNN",
    "device": str(DEVICE),
    "embedding_file": str(
        embedding_file.relative_to(PROJECT_ROOT)
    ),
    "metadata_file": str(
        metadata_file.relative_to(PROJECT_ROOT)
    ),
    "elapsed_seconds": elapsed,
    "raw_dataset_modified": False,
}


summary_file = REPORT_DIR / "phase4c_face_embedding_summary.json"

with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(
        summary,
        f,
        indent=2
    )


# ============================================================
# FINAL VERIFICATION
# ============================================================

print()
print("=" * 70)
print("PHASE 4C SUMMARY")
print("=" * 70)

print(f"Total images           : {len(records)}")
print(f"Successful embeddings  : {successful}")
print(f"Failed embeddings      : {failed}")
print(f"Embedding dimension    : {embedding_matrix.shape}")
print(f"Expected dimension     : 512")
print(f"Device                 : {DEVICE}")
print(f"Time                   : {elapsed:.2f} seconds")

print()
print("Output files:")

print(f"  {embedding_file}")
print(f"  {metadata_file}")
print(f"  {summary_file}")

print()

if successful == len(records) and embedding_matrix.shape == (
    len(records),
    EMBEDDING_DIM
):

    print("RESULT: SUCCESS")
    print("All face images produced valid 512-D FaceNet embeddings.")

else:

    print("RESULT: REVIEW REQUIRED")
    print("Some images did not produce embeddings.")

print()
print("Raw face dataset was NOT modified.")
print("=" * 70)