from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PAIRWISE_FILE = (
    PROJECT_ROOT
    / "results"
    / "face"
    / "phase4d_pairwise_similarity.csv"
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

# Thresholds cover the complete observed similarity range.
THRESHOLDS = np.round(
    np.arange(0.20, 0.96, 0.01),
    2
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PHASE 4E - FACE THRESHOLD / FAR / FRR ANALYSIS")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Pairwise file: {PAIRWISE_FILE}")


# ============================================================
# LOAD PAIRWISE DATA
# ============================================================

if not PAIRWISE_FILE.exists():
    raise FileNotFoundError(
        f"Pairwise similarity file not found:\n{PAIRWISE_FILE}"
    )

pairs = pd.read_csv(PAIRWISE_FILE)

required_columns = {
    "same_identity",
    "cosine_similarity",
}

missing_columns = (
    required_columns
    - set(pairs.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing columns: {sorted(missing_columns)}"
    )


same_scores = pairs.loc[
    pairs["same_identity"] == True,
    "cosine_similarity"
].to_numpy(dtype=np.float64)

different_scores = pairs.loc[
    pairs["same_identity"] == False,
    "cosine_similarity"
].to_numpy(dtype=np.float64)


print()
print(f"Same-identity comparisons      : {len(same_scores)}")
print(f"Different-identity comparisons : {len(different_scores)}")


# ============================================================
# THRESHOLD EVALUATION
# ============================================================

results = []

for threshold in THRESHOLDS:

    # Genuine pair accepted if similarity >= threshold.
    true_accepts = int(
        np.sum(same_scores >= threshold)
    )

    false_rejects = int(
        np.sum(same_scores < threshold)
    )

    # Impostor pair incorrectly accepted.
    false_accepts = int(
        np.sum(different_scores >= threshold)
    )

    true_rejects = int(
        np.sum(different_scores < threshold)
    )

    genuine_total = len(same_scores)
    impostor_total = len(different_scores)

    tar = (
        true_accepts / genuine_total
        if genuine_total
        else 0.0
    )

    frr = (
        false_rejects / genuine_total
        if genuine_total
        else 0.0
    )

    far = (
        false_accepts / impostor_total
        if impostor_total
        else 0.0
    )

    total = (
        genuine_total
        + impostor_total
    )

    accuracy = (
        (true_accepts + true_rejects) / total
        if total
        else 0.0
    )

    balanced_accuracy = (
        (tar + (1.0 - far)) / 2.0
    )

    results.append({
        "threshold": float(threshold),
        "true_accepts": true_accepts,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "true_rejects": true_rejects,
        "TAR": tar,
        "FAR": far,
        "FRR": frr,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "far_frr_difference": abs(far - frr),
    })


results_df = pd.DataFrame(results)


# ============================================================
# EER APPROXIMATION
# ============================================================

eer_index = results_df[
    "far_frr_difference"
].idxmin()

eer_row = results_df.loc[eer_index]

eer_threshold = float(
    eer_row["threshold"]
)

eer_far = float(
    eer_row["FAR"]
)

eer_frr = float(
    eer_row["FRR"]
)

eer = (
    eer_far + eer_frr
) / 2.0


# ============================================================
# BEST BALANCED THRESHOLD
# ============================================================

best_balanced_index = results_df[
    "balanced_accuracy"
].idxmax()

best_balanced_row = results_df.loc[
    best_balanced_index
]

best_balanced_threshold = float(
    best_balanced_row["threshold"]
)

best_balanced_accuracy = float(
    best_balanced_row["balanced_accuracy"]
)


# ============================================================
# LOW-FAR CANDIDATES
# ============================================================

low_far = results_df[
    results_df["FAR"] <= 0.01
].copy()

if len(low_far) > 0:

    low_far_best = low_far.sort_values(
        [
            "FAR",
            "FRR"
        ],
        ascending=[
            True,
            True
        ]
    ).iloc[0]

else:

    low_far_best = None


# ============================================================
# PRINT EER
# ============================================================

print()
print("=" * 70)
print("EER ANALYSIS")
print("=" * 70)

print(
    f"EER threshold : {eer_threshold:.2f}"
)

print(
    f"EER FAR       : {eer_far * 100:.2f}%"
)

print(
    f"EER FRR       : {eer_frr * 100:.2f}%"
)

print(
    f"EER           : {eer * 100:.2f}%"
)


# ============================================================
# PRINT BEST BALANCED THRESHOLD
# ============================================================

print()
print("=" * 70)
print("BEST BALANCED THRESHOLD")
print("=" * 70)

print(
    f"Threshold          : "
    f"{best_balanced_threshold:.2f}"
)

print(
    f"Balanced accuracy  : "
    f"{best_balanced_accuracy * 100:.2f}%"
)

print(
    f"FAR                : "
    f"{best_balanced_row['FAR'] * 100:.2f}%"
)

print(
    f"FRR                : "
    f"{best_balanced_row['FRR'] * 100:.2f}%"
)

print(
    f"TAR                : "
    f"{best_balanced_row['TAR'] * 100:.2f}%"
)

print(
    f"Accuracy           : "
    f"{best_balanced_row['accuracy'] * 100:.2f}%"
)


# ============================================================
# LOW-FAR RESULT
# ============================================================

print()
print("=" * 70)
print("LOW-FAR ANALYSIS")
print("=" * 70)

if low_far_best is not None:

    print(
        f"Threshold : "
        f"{low_far_best['threshold']:.2f}"
    )

    print(
        f"FAR       : "
        f"{low_far_best['FAR'] * 100:.2f}%"
    )

    print(
        f"FRR       : "
        f"{low_far_best['FRR'] * 100:.2f}%"
    )

    print(
        f"TAR       : "
        f"{low_far_best['TAR'] * 100:.2f}%"
    )

else:

    print(
        "No tested threshold achieved FAR <= 1%."
    )


# ============================================================
# DISPLAY SELECTED THRESHOLDS
# ============================================================

print()
print("=" * 70)
print("SELECTED THRESHOLD RESULTS")
print("=" * 70)

selected_thresholds = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.71,
    0.72,
    0.73,
    0.74,
    0.75,
    0.80,
    0.85,
]

selected = results_df[
    results_df["threshold"].isin(
        selected_thresholds
    )
].copy()

print(
    selected[
        [
            "threshold",
            "TAR",
            "FAR",
            "FRR",
            "accuracy",
        ]
    ].to_string(
        index=False,
        formatters={
            "threshold": "{:.2f}".format,
            "TAR": "{:.4f}".format,
            "FAR": "{:.4f}".format,
            "FRR": "{:.4f}".format,
            "accuracy": "{:.4f}".format,
        }
    )
)


# ============================================================
# SAVE TABLE
# ============================================================

threshold_file = (
    RESULT_DIR
    / "phase4e_threshold_analysis.csv"
)

results_df.to_csv(
    threshold_file,
    index=False
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "phase": "4E",
    "description": (
        "Face cosine-similarity threshold analysis "
        "with FAR, FRR, TAR, accuracy and EER"
    ),
    "same_identity_comparisons": int(
        len(same_scores)
    ),
    "different_identity_comparisons": int(
        len(different_scores)
    ),
    "observed_same_identity_min": float(
        same_scores.min()
    ),
    "observed_same_identity_max": float(
        same_scores.max()
    ),
    "observed_different_identity_min": float(
        different_scores.min()
    ),
    "observed_different_identity_max": float(
        different_scores.max()
    ),
    "eer_threshold": eer_threshold,
    "eer_far": eer_far,
    "eer_frr": eer_frr,
    "eer": eer,
    "best_balanced_threshold": best_balanced_threshold,
    "best_balanced_accuracy": best_balanced_accuracy,
    "best_balanced_far": float(
        best_balanced_row["FAR"]
    ),
    "best_balanced_frr": float(
        best_balanced_row["FRR"]
    ),
    "best_balanced_tar": float(
        best_balanced_row["TAR"]
    ),
    "best_balanced_raw_accuracy": float(
        best_balanced_row["accuracy"]
    ),
    "raw_dataset_modified": False,
}


if low_far_best is not None:

    summary["low_far_threshold"] = float(
        low_far_best["threshold"]
    )

    summary["low_far_far"] = float(
        low_far_best["FAR"]
    )

    summary["low_far_frr"] = float(
        low_far_best["FRR"]
    )

    summary["low_far_tar"] = float(
        low_far_best["TAR"]
    )

else:

    summary["low_far_threshold"] = None
    summary["low_far_far"] = None
    summary["low_far_frr"] = None
    summary["low_far_tar"] = None


summary_file = (
    REPORT_DIR
    / "phase4e_face_threshold_summary.json"
)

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
# FINAL
# ============================================================

print()
print("=" * 70)
print("PHASE 4E OUTPUTS")
print("=" * 70)

print(
    f"Threshold table : {threshold_file}"
)

print(
    f"Summary         : {summary_file}"
)

print()
print(
    "Raw face dataset was NOT modified."
)

print("=" * 70)
print("PHASE 4E COMPLETE")
print("=" * 70)