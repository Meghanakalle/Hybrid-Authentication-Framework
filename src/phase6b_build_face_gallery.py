from pathlib import Path
from datetime import datetime
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
# pyrefly: ignore [missing-import]
from facenet_pytorch import MTCNN, InceptionResnetV1

# Phase 6B: build a separate four-user FaceNet gallery.
# Does not overwrite Phase 4C embeddings, reports, datasets, or trained models.

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_FACE_ROOT = PROJECT_ROOT / "datasets" / "clean" / "custom_faces"
LIVE_MEGHANA_ROOT = PROJECT_ROOT / "datasets" / "raw" / "phase6_live_faces" / "Meghana"
RESULT_DIR = PROJECT_ROOT / "results" / "face"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase6"

OUTPUT_EMBEDDINGS = RESULT_DIR / "phase6_face_gallery_embeddings.npy"
OUTPUT_METADATA = RESULT_DIR / "phase6_face_gallery_metadata.csv"
OUTPUT_SUMMARY = REPORT_DIR / "phase6b_face_gallery_summary.json"

EXPECTED_USERS = ["Dakshu", "Hasini", "Meghana", "Raziya"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EMBEDDING_DIM = 512
IMAGE_SIZE = 160
DEVICE = torch.device("cpu")

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def collect_images():
    records = []
    if not CLEAN_FACE_ROOT.exists():
        raise FileNotFoundError(f"Clean face dataset not found: {CLEAN_FACE_ROOT}")

    for identity in EXPECTED_USERS:
        identity_dir = CLEAN_FACE_ROOT / identity
        if not identity_dir.is_dir():
            raise FileNotFoundError(f"Expected identity folder missing: {identity_dir}")
        for path in sorted(identity_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({
                    "identity": identity,
                    "path": path,
                    "source": "existing_clean_dataset",
                })

    if not LIVE_MEGHANA_ROOT.exists():
        raise FileNotFoundError(
            f"New Meghana capture folder not found: {LIVE_MEGHANA_ROOT}"
        )
    for path in sorted(LIVE_MEGHANA_ROOT.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            records.append({
                "identity": "Meghana",
                "path": path,
                "source": "phase6_live_capture",
            })

    if not records:
        raise RuntimeError("No images found.")
    return records

def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 6B - BUILD SEPARATE FOUR-USER FACENET GALLERY")
    print("=" * 70)
    print(f"Clean face dataset: {CLEAN_FACE_ROOT}")
    print(f"New Meghana images: {LIVE_MEGHANA_ROOT}")
    print(f"Device: {DEVICE}")
    print("Original Phase 4C outputs will NOT be overwritten.")

    records = collect_images()
    counts = {}
    for item in records:
        counts[item["identity"]] = counts.get(item["identity"], 0) + 1

    print("\nCandidate image counts:")
    for identity in EXPECTED_USERS:
        print(f"  {identity:<10}: {counts.get(identity, 0)}")
    print(f"  {'TOTAL':<10}: {len(records)}")

    print("\nLoading MTCNN...")
    detector = MTCNN(
        image_size=IMAGE_SIZE,
        margin=0,
        min_face_size=20,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=True,
        select_largest=True,
        device=DEVICE,
    )

    print("Loading pretrained FaceNet (VGGFace2)...")
    facenet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)

    embeddings = []
    metadata = []
    successful = 0
    failed = 0
    start = time.time()

    print("\nProcessing images...")
    for index, record in enumerate(records, start=1):
        identity = record["identity"]
        path = record["path"]
        try:
            with Image.open(path) as opened:
                image = opened.convert("RGB")
            face_tensor = detector(image)

            if face_tensor is None:
                failed += 1
                metadata.append({
                    "identity": identity,
                    "source": record["source"],
                    "file": str(path.relative_to(PROJECT_ROOT)),
                    "sha256": sha256_file(path),
                    "status": "FACE_NOT_DETECTED",
                    "embedding_index": "",
                    "embedding_dimension": "",
                    "embedding_norm": "",
                    "error": "",
                })
                print(f"[{index:02d}/{len(records)}] {identity:<10} FACE NOT DETECTED")
                continue

            with torch.no_grad():
                vector = facenet(face_tensor.unsqueeze(0).to(DEVICE))
                vector = F.normalize(vector, p=2, dim=1)
            vector_np = vector.cpu().numpy()[0].astype(np.float32)

            if vector_np.shape != (EMBEDDING_DIM,):
                raise RuntimeError(f"Expected 512-D embedding, got {vector_np.shape}")

            embeddings.append(vector_np)
            metadata.append({
                "identity": identity,
                "source": record["source"],
                "file": str(path.relative_to(PROJECT_ROOT)),
                "sha256": sha256_file(path),
                "status": "SUCCESS",
                "embedding_index": len(embeddings) - 1,
                "embedding_dimension": int(vector_np.shape[0]),
                "embedding_norm": float(np.linalg.norm(vector_np)),
                "error": "",
            })
            successful += 1
            print(f"[{index:02d}/{len(records)}] {identity:<10} SUCCESS | 512-D")
        except Exception as exc:
            failed += 1
            metadata.append({
                "identity": identity,
                "source": record["source"],
                "file": str(path.relative_to(PROJECT_ROOT)),
                "sha256": sha256_file(path),
                "status": "ERROR",
                "embedding_index": "",
                "embedding_dimension": "",
                "embedding_norm": "",
                "error": repr(exc),
            })
            print(f"[{index:02d}/{len(records)}] {identity:<10} ERROR: {exc}")

    matrix = (
        np.vstack(embeddings).astype(np.float32)
        if embeddings else np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    )
    metadata_df = pd.DataFrame(metadata)

    # New, Phase-6-specific filenames only.
    np.save(OUTPUT_EMBEDDINGS, matrix)
    metadata_df.to_csv(OUTPUT_METADATA, index=False)

    successful_counts = {}
    for row in metadata:
        if row["status"] == "SUCCESS":
            successful_counts[row["identity"]] = successful_counts.get(row["identity"], 0) + 1

    summary = {
        "phase": "6B",
        "description": "Separate four-user FaceNet gallery from existing clean images plus new Meghana live captures",
        "candidate_images": len(records),
        "successful_embeddings": successful,
        "failed_images": failed,
        "embedding_dimension": EMBEDDING_DIM,
        "model": "InceptionResnetV1 pretrained on VGGFace2",
        "detector": "MTCNN",
        "device": str(DEVICE),
        "candidate_counts_by_identity": counts,
        "successful_embeddings_by_identity": successful_counts,
        "embedding_file": str(OUTPUT_EMBEDDINGS.relative_to(PROJECT_ROOT)),
        "metadata_file": str(OUTPUT_METADATA.relative_to(PROJECT_ROOT)),
        "elapsed_seconds": round(time.time() - start, 3),
        "original_phase4c_outputs_modified": False,
        "raw_images_modified": False,
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
    }
    with OUTPUT_SUMMARY.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\n" + "=" * 70)
    print("PHASE 6B SUMMARY")
    print("=" * 70)
    print(f"Candidate images      : {len(records)}")
    print(f"Successful embeddings  : {successful}")
    print(f"Failed images          : {failed}")
    print(f"Embedding matrix shape : {matrix.shape}")
    print("\nSuccessful embeddings by identity:")
    for identity in EXPECTED_USERS:
        print(f"  {identity:<10}: {successful_counts.get(identity, 0)}")
    print("\nNew output files:")
    print(f"  {OUTPUT_EMBEDDINGS}")
    print(f"  {OUTPUT_METADATA}")
    print(f"  {OUTPUT_SUMMARY}")
    print("\nOriginal Phase 4C embeddings/reports, raw images, and model checkpoints were not modified.")
    if failed:
        print("RESULT: REVIEW REQUIRED - inspect metadata CSV for failed images.")
    elif len(successful_counts) == len(EXPECTED_USERS):
        print("RESULT: SUCCESS - all four identities have gallery embeddings.")
    else:
        print("RESULT: REVIEW REQUIRED - one or more identities have no successful embeddings.")
    print("=" * 70)

if __name__ == "__main__":
    main()
