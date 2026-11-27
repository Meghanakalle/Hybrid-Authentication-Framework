from pathlib import Path
import json
import time

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_FILE = (
    PROJECT_ROOT
    / "results"
    / "face"
    / "face_embeddings.npy"
)

METADATA_FILE = (
    PROJECT_ROOT
    / "results"
    / "face"
    / "face_embedding_metadata.csv"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "face"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase4"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_USERS = [
    "Dakshu",
    "Hasini",
    "Meghana",
    "Raziya",
]

EXPECTED_DIMENSION = 512


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def cosine_similarity(a, b):
    """
    Compute cosine similarity between two vectors.
    """

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 4D - FACE EMBEDDING EVALUATION")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Embeddings   : {EMBEDDING_FILE}")
print(f"Metadata     : {METADATA_FILE}")


# ============================================================
# LOAD EMBEDDINGS
# ============================================================

if not EMBEDDING_FILE.exists():
    raise FileNotFoundError(
        f"Embedding file not found:\n{EMBEDDING_FILE}"
    )

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        f"Metadata file not found:\n{METADATA_FILE}"
    )


embeddings = np.load(
    EMBEDDING_FILE
)

metadata = pd.read_csv(
    METADATA_FILE
)


print()
print("Loaded embedding matrix:")
print(f"Shape: {embeddings.shape}")

print()
print("Loaded metadata:")
print(f"Rows: {len(metadata)}")


# ============================================================
# BASIC VALIDATION
# ============================================================

if embeddings.ndim != 2:
    raise ValueError(
        f"Expected 2-D embedding matrix, got {embeddings.ndim}-D"
    )

if embeddings.shape[1] != EXPECTED_DIMENSION:
    raise ValueError(
        f"Expected {EXPECTED_DIMENSION}-D embeddings, "
        f"got {embeddings.shape[1]}-D"
    )

if embeddings.shape[0] != len(metadata):
    raise ValueError(
        "Number of embeddings does not match metadata rows."
    )


if "identity" not in metadata.columns:
    raise ValueError(
        "Metadata does not contain 'identity' column."
    )


# ============================================================
# CHECK IDENTITIES
# ============================================================

identity_counts = (
    metadata["identity"]
    .value_counts()
    .to_dict()
)

print()
print("Identity distribution:")

for identity in EXPECTED_USERS:
    print(
        f"  {identity:<10}: "
        f"{identity_counts.get(identity, 0)}"
    )


unexpected = sorted(
    set(identity_counts.keys())
    - set(EXPECTED_USERS)
)

missing = sorted(
    set(EXPECTED_USERS)
    - set(identity_counts.keys())
)

if unexpected:
    raise ValueError(
        f"Unexpected identities: {unexpected}"
    )

if missing:
    raise ValueError(
        f"Missing identities: {missing}"
    )


# ============================================================
# NORMALIZE EMBEDDINGS
# ============================================================

norms = np.linalg.norm(
    embeddings,
    axis=1
)

print()
print("Embedding norm statistics:")
print(f"  Minimum : {norms.min():.6f}")
print(f"  Maximum : {norms.max():.6f}")
print(f"  Mean    : {norms.mean():.6f}")


normalized_embeddings = (
    embeddings
    / np.maximum(
        norms[:, None],
        1e-12
    )
)


# ============================================================
# PAIRWISE SIMILARITY
# ============================================================

print()
print("=" * 70)
print("PAIRWISE COSINE SIMILARITY")
print("=" * 70)


pair_records = []

n = len(metadata)

for i in range(n):

    for j in range(i + 1, n):

        identity_i = metadata.iloc[i]["identity"]
        identity_j = metadata.iloc[j]["identity"]

        similarity = float(
            np.dot(
                normalized_embeddings[i],
                normalized_embeddings[j]
            )
        )

        same_identity = (
            identity_i == identity_j
        )

        pair_records.append({
            "index_1": i,
            "index_2": j,
            "identity_1": identity_i,
            "identity_2": identity_j,
            "same_identity": same_identity,
            "cosine_similarity": similarity,
        })


pairs_df = pd.DataFrame(pair_records)


# ============================================================
# SAME VS DIFFERENT IDENTITY
# ============================================================

same_pairs = pairs_df[
    pairs_df["same_identity"] == True
]["cosine_similarity"]

different_pairs = pairs_df[
    pairs_df["same_identity"] == False
]["cosine_similarity"]


print()
print("Pair statistics:")

print(f"  Same-identity pairs      : {len(same_pairs)}")
print(f"  Different-identity pairs : {len(different_pairs)}")


print()
print("Same-identity similarity:")

print(f"  Minimum : {same_pairs.min():.6f}")
print(f"  Maximum : {same_pairs.max():.6f}")
print(f"  Mean    : {same_pairs.mean():.6f}")
print(f"  Median  : {same_pairs.median():.6f}")


print()
print("Different-identity similarity:")

print(f"  Minimum : {different_pairs.min():.6f}")
print(f"  Maximum : {different_pairs.max():.6f}")
print(f"  Mean    : {different_pairs.mean():.6f}")
print(f"  Median  : {different_pairs.median():.6f}")


# ============================================================
# OVERLAP ANALYSIS
# ============================================================

same_min = float(same_pairs.min())
different_max = float(different_pairs.max())

print()
print("Similarity separation:")

print(
    f"  Lowest same-identity similarity  : "
    f"{same_min:.6f}"
)

print(
    f"  Highest different-identity similarity : "
    f"{different_max:.6f}"
)


if same_min > different_max:

    threshold = (
        same_min + different_max
    ) / 2.0

    threshold_status = "CLEAR_SEPARATION"

    print()
    print(
        f"  Derived threshold : {threshold:.6f}"
    )

    print(
        "  Status            : CLEAR SEPARATION"
    )

else:

    threshold = None

    threshold_status = "OVERLAP_PRESENT"

    print()
    print(
        "  Status : OVERLAP PRESENT"
    )

    print(
        "  No single threshold perfectly "
        "separates all stored samples."
    )


# ============================================================
# LEAVE-ONE-OUT IDENTITY MATCHING
# ============================================================

print()
print("=" * 70)
print("LEAVE-ONE-OUT IDENTITY MATCHING")
print("=" * 70)

prediction_records = []

correct = 0
total = 0


for query_index in range(n):

    query_identity = metadata.iloc[
        query_index
    ]["identity"]

    query_embedding = (
        normalized_embeddings[query_index]
    )

    best_identity = None
    best_similarity = -1.0

    for candidate_index in range(n):

        # Never compare an image with itself.
        if candidate_index == query_index:
            continue

        candidate_embedding = (
            normalized_embeddings[candidate_index]
        )

        similarity = float(
            np.dot(
                query_embedding,
                candidate_embedding
            )
        )

        if similarity > best_similarity:

            best_similarity = similarity

            best_identity = metadata.iloc[
                candidate_index
            ]["identity"]

    is_correct = (
        best_identity == query_identity
    )

    if is_correct:
        correct += 1

    total += 1

    prediction_records.append({
        "query_index": query_index,
        "true_identity": query_identity,
        "predicted_identity": best_identity,
        "best_similarity": best_similarity,
        "correct": is_correct,
    })


predictions_df = pd.DataFrame(
    prediction_records
)

accuracy = (
    correct / total
    if total > 0
    else 0.0
)


print()
print(f"Total queries : {total}")
print(f"Correct       : {correct}")
print(f"Incorrect     : {total - correct}")
print(f"Accuracy      : {accuracy * 100:.2f}%")


# ============================================================
# PER-IDENTITY RESULTS
# ============================================================

print()
print("Per-identity leave-one-out accuracy:")

identity_results = []

for identity in EXPECTED_USERS:

    subset = predictions_df[
        predictions_df["true_identity"] == identity
    ]

    identity_total = len(subset)

    identity_correct = int(
        subset["correct"].sum()
    )

    identity_accuracy = (
        identity_correct / identity_total
        if identity_total > 0
        else 0.0
    )

    identity_results.append({
        "identity": identity,
        "samples": identity_total,
        "correct": identity_correct,
        "incorrect": identity_total - identity_correct,
        "accuracy": identity_accuracy,
    })

    print(
        f"  {identity:<10}: "
        f"{identity_correct}/{identity_total} "
        f"({identity_accuracy * 100:.2f}%)"
    )


identity_results_df = pd.DataFrame(
    identity_results
)


# ============================================================
# SAVE OUTPUTS
# ============================================================

pairs_file = (
    RESULT_DIR
    / "phase4d_pairwise_similarity.csv"
)

predictions_file = (
    RESULT_DIR
    / "phase4d_leave_one_out_predictions.csv"
)

identity_file = (
    RESULT_DIR
    / "phase4d_identity_accuracy.csv"
)

summary_file = (
    REPORT_DIR
    / "phase4d_face_embedding_evaluation_summary.json"
)


pairs_df.to_csv(
    pairs_file,
    index=False
)

predictions_df.to_csv(
    predictions_file,
    index=False
)

identity_results_df.to_csv(
    identity_file,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = {
    "phase": "4D",
    "description": (
        "Face embedding pairwise similarity and "
        "leave-one-out identity evaluation"
    ),
    "embedding_shape": list(
        embeddings.shape
    ),
    "embedding_dimension": EXPECTED_DIMENSION,
    "total_samples": int(n),
    "registered_users": EXPECTED_USERS,
    "same_identity_pairs": int(
        len(same_pairs)
    ),
    "different_identity_pairs": int(
        len(different_pairs)
    ),
    "same_identity_min_similarity": same_min,
    "same_identity_max_similarity": float(
        same_pairs.max()
    ),
    "same_identity_mean_similarity": float(
        same_pairs.mean()
    ),
    "different_identity_min_similarity": float(
        different_pairs.min()
    ),
    "different_identity_max_similarity": different_max,
    "different_identity_mean_similarity": float(
        different_pairs.mean()
    ),
    "threshold_status": threshold_status,
    "derived_threshold": (
        float(threshold)
        if threshold is not None
        else None
    ),
    "leave_one_out_correct": int(correct),
    "leave_one_out_total": int(total),
    "leave_one_out_accuracy": float(
        accuracy
    ),
    "raw_dataset_modified": False,
}


with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )


# ============================================================
# FINAL RESULT
# ============================================================

print()
print("=" * 70)
print("PHASE 4D SUMMARY")
print("=" * 70)

print(
    f"Embedding matrix : {embeddings.shape}"
)

print(
    f"Same-pair mean   : "
    f"{same_pairs.mean():.6f}"
)

print(
    f"Different-pair mean : "
    f"{different_pairs.mean():.6f}"
)

print(
    f"Same-pair minimum : "
    f"{same_min:.6f}"
)

print(
    f"Different-pair maximum : "
    f"{different_max:.6f}"
)

if threshold is not None:

    print(
        f"Derived threshold : "
        f"{threshold:.6f}"
    )

else:

    print(
        "Derived threshold : "
        "NONE - overlap present"
    )

print(
    f"Leave-one-out accuracy : "
    f"{accuracy * 100:.2f}%"
)

print()
print("Output files:")

print(f"  {pairs_file}")
print(f"  {predictions_file}")
print(f"  {identity_file}")
print(f"  {summary_file}")

print()
print("Raw dataset was NOT modified.")

if (
    threshold is not None
    and accuracy == 1.0
):

    print("RESULT: SUCCESS")

else:

    print("RESULT: REVIEW REQUIRED")

print("=" * 70)