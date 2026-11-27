"""
PHASE 2
Hybrid Authentication Framework Using Face and Hand Gestures

Duplicate and Data-Leakage Analysis

Purpose:
    1. Read Phase 1 image inventory
    2. Read exact duplicate groups
    3. Expand duplicate groups into individual files
    4. Determine dataset/class/split for every duplicate
    5. Detect train-validation-test leakage
    6. Detect cross-class duplicates
    7. Detect cross-dataset duplicates
    8. Produce a safe cleaning recommendation

IMPORTANT:
    - NO files are deleted.
    - NO files are moved.
    - Raw datasets remain untouched.
"""

from pathlib import Path
from collections import defaultdict
import pandas as pd
import json
from datetime import datetime


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_ROOT = PROJECT_ROOT / "reports" / "phase1"

IMAGE_INVENTORY = REPORT_ROOT / "image_inventory.csv"

DUPLICATE_REPORT = REPORT_ROOT / "exact_duplicates.csv"

OUTPUT_DIR = REPORT_ROOT / "phase2"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# HELPER
# ============================================================

def print_section(title):

    print("\n")
    print("=" * 75)
    print(title)
    print("=" * 75)


def classify_leakage(splits):

    splits = set(splits)

    if "Train" in splits and "Test" in splits:
        return "TRAIN_TEST_LEAKAGE"

    if "Train" in splits and "Validation" in splits:
        return "TRAIN_VALIDATION_LEAKAGE"

    if "Validation" in splits and "Test" in splits:
        return "VALIDATION_TEST_LEAKAGE"

    if len(splits) > 1:
        return "CROSS_SPLIT_DUPLICATE"

    return "WITHIN_SPLIT_DUPLICATE"


# ============================================================
# LOAD PHASE 1 REPORTS
# ============================================================

def load_reports():

    print_section("LOADING PHASE 1 REPORTS")

    if not IMAGE_INVENTORY.exists():

        raise FileNotFoundError(
            f"Missing file:\n{IMAGE_INVENTORY}"
        )

    if not DUPLICATE_REPORT.exists():

        raise FileNotFoundError(
            f"Missing file:\n{DUPLICATE_REPORT}"
        )

    inventory = pd.read_csv(
        IMAGE_INVENTORY
    )

    duplicates = pd.read_csv(
        DUPLICATE_REPORT
    )

    print(
        f"Image inventory records: "
        f"{len(inventory):,}"
    )

    print(
        f"Duplicate groups: "
        f"{len(duplicates):,}"
    )

    return inventory, duplicates


# ============================================================
# EXPAND DUPLICATE GROUPS
# ============================================================

def expand_duplicate_groups(
    inventory,
    duplicates
):

    print_section(
        "EXPANDING DUPLICATE GROUPS"
    )

    # Map absolute/normalized paths to metadata
    metadata = {}

    for _, row in inventory.iterrows():

        path = str(
            Path(
                row["file_path"]
            ).resolve()
        )

        metadata[path] = {
            "dataset": row["dataset"],
            "class": row["class"],
            "split": row["split"],
            "status": row["status"],
            "width": row["width"],
            "height": row["height"]
        }

    records = []

    for group_number, row in duplicates.iterrows():

        sha256 = row["sha256"]

        files = str(
            row["files"]
        ).split(" | ")

        for file_path in files:

            normalized = str(
                Path(
                    file_path
                ).resolve()
            )

            info = metadata.get(
                normalized,
                {}
            )

            records.append({

                "duplicate_group":
                    group_number + 1,

                "sha256":
                    sha256,

                "file_path":
                    file_path,

                "dataset":
                    info.get(
                        "dataset",
                        "UNKNOWN"
                    ),

                "class":
                    info.get(
                        "class",
                        "UNKNOWN"
                    ),

                "split":
                    info.get(
                        "split",
                        "UNKNOWN"
                    ),

                "status":
                    info.get(
                        "status",
                        "UNKNOWN"
                    ),

                "width":
                    info.get(
                        "width"
                    ),

                "height":
                    info.get(
                        "height"
                    )
            })

    expanded = pd.DataFrame(
        records
    )

    output_file = (
        OUTPUT_DIR /
        "expanded_duplicate_groups.csv"
    )

    expanded.to_csv(
        output_file,
        index=False
    )

    print(
        f"Expanded duplicate records: "
        f"{len(expanded):,}"
    )

    print(
        f"Saved:\n{output_file}"
    )

    return expanded


# ============================================================
# ANALYZE EACH DUPLICATE GROUP
# ============================================================

def analyze_groups(expanded):

    print_section(
        "DUPLICATE GROUP ANALYSIS"
    )

    group_records = []

    for group_id, group in expanded.groupby(
        "duplicate_group"
    ):

        datasets = sorted(
            group["dataset"]
            .dropna()
            .unique()
            .tolist()
        )

        classes = sorted(
            group["class"]
            .dropna()
            .unique()
            .tolist()
        )

        splits = sorted(
            group["split"]
            .dropna()
            .unique()
            .tolist()
        )

        leakage_type = classify_leakage(
            splits
        )

        same_dataset = (
            len(datasets) == 1
        )

        same_class = (
            len(classes) == 1
        )

        group_records.append({

            "duplicate_group":
                group_id,

            "number_of_files":
                len(group),

            "datasets":
                " | ".join(datasets),

            "classes":
                " | ".join(classes),

            "splits":
                " | ".join(splits),

            "same_dataset":
                same_dataset,

            "same_class":
                same_class,

            "leakage_type":
                leakage_type
        })

    analysis = pd.DataFrame(
        group_records
    )

    output_file = (
        OUTPUT_DIR /
        "duplicate_group_analysis.csv"
    )

    analysis.to_csv(
        output_file,
        index=False
    )

    print(
        "\nLeakage classification:"
    )

    print(
        analysis[
            "leakage_type"
        ]
        .value_counts()
        .to_string()
    )

    print(
        f"\nSaved:\n{output_file}"
    )

    return analysis


# ============================================================
# CROSS-SPLIT LEAKAGE
# ============================================================

def detect_cross_split_leakage(
    analysis
):

    print_section(
        "CROSS-SPLIT DATA LEAKAGE"
    )

    leakage = analysis[
        analysis["leakage_type"]
        != "WITHIN_SPLIT_DUPLICATE"
    ].copy()

    if leakage.empty:

        print(
            "No cross-split duplicate groups detected."
        )

    else:

        print(
            f"Cross-split duplicate groups: "
            f"{len(leakage)}"
        )

        print(
            "\n"
            + leakage.to_string(
                index=False
            )
        )

    output_file = (
        OUTPUT_DIR /
        "cross_split_leakage.csv"
    )

    leakage.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved:\n{output_file}"
    )

    return leakage


# ============================================================
# CROSS-CLASS DUPLICATES
# ============================================================

def detect_cross_class_duplicates(
    analysis
):

    print_section(
        "CROSS-CLASS DUPLICATE ANALYSIS"
    )

    cross_class = analysis[
        analysis["same_class"] == False
    ].copy()

    if cross_class.empty:

        print(
            "No cross-class exact duplicate groups detected."
        )

    else:

        print(
            f"Cross-class duplicate groups: "
            f"{len(cross_class)}"
        )

        print(
            "\n"
            + cross_class.to_string(
                index=False
            )
        )

    output_file = (
        OUTPUT_DIR /
        "cross_class_duplicates.csv"
    )

    cross_class.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved:\n{output_file}"
    )

    return cross_class


# ============================================================
# CROSS-DATASET DUPLICATES
# ============================================================

def detect_cross_dataset_duplicates(
    analysis
):

    print_section(
        "CROSS-DATASET DUPLICATE ANALYSIS"
    )

    cross_dataset = analysis[
        analysis["same_dataset"] == False
    ].copy()

    if cross_dataset.empty:

        print(
            "No cross-dataset exact duplicate groups detected."
        )

    else:

        print(
            f"Cross-dataset duplicate groups: "
            f"{len(cross_dataset)}"
        )

        print(
            "\n"
            + cross_dataset.to_string(
                index=False
            )
        )

    output_file = (
        OUTPUT_DIR /
        "cross_dataset_duplicates.csv"
    )

    cross_dataset.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved:\n{output_file}"
    )

    return cross_dataset


# ============================================================
# HIGH PRIORITY LEAKAGE
# ============================================================

def identify_high_priority_leakage(
    analysis
):

    print_section(
        "HIGH-PRIORITY DATA LEAKAGE"
    )

    priority = analysis[
        analysis["leakage_type"]
        .isin([
            "TRAIN_TEST_LEAKAGE",
            "TRAIN_VALIDATION_LEAKAGE",
            "VALIDATION_TEST_LEAKAGE"
        ])
    ].copy()

    if priority.empty:

        print(
            "No high-priority cross-split leakage found."
        )

    else:

        print(
            f"High-priority groups: "
            f"{len(priority)}"
        )

        print(
            "\n"
            + priority.to_string(
                index=False
            )
        )

    output_file = (
        OUTPUT_DIR /
        "HIGH_PRIORITY_LEAKAGE.csv"
    )

    priority.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved:\n{output_file}"
    )

    return priority


# ============================================================
# SAFE CLEANING RECOMMENDATIONS
# ============================================================

def generate_recommendations(
    analysis,
    expanded,
    high_priority
):

    print_section(
        "SAFE CLEANING RECOMMENDATIONS"
    )

    recommendations = []

    for group_id in analysis[
        "duplicate_group"
    ]:

        group_info = analysis[
            analysis["duplicate_group"]
            == group_id
        ].iloc[0]

        group_files = expanded[
            expanded["duplicate_group"]
            == group_id
        ].copy()

        leakage_type = (
            group_info["leakage_type"]
        )

        if leakage_type == "TRAIN_TEST_LEAKAGE":

            recommendation = (
                "REVIEW IMMEDIATELY: "
                "exact duplicate exists across "
                "Train and Test. Keep the raw files "
                "unchanged and remove/reassign the "
                "duplicate from one split only in "
                "the cleaned dataset."
            )

        elif leakage_type == "TRAIN_VALIDATION_LEAKAGE":

            recommendation = (
                "REVIEW: exact duplicate exists "
                "across Train and Validation. "
                "Prevent the same image from "
                "appearing in both splits."
            )

        elif leakage_type == "VALIDATION_TEST_LEAKAGE":

            recommendation = (
                "REVIEW: exact duplicate exists "
                "across Validation and Test."
            )

        elif (
            group_info["same_dataset"]
            and group_info["same_class"]
        ):

            recommendation = (
                "LOW PRIORITY: duplicate is within "
                "the same dataset/class/split. "
                "Do not automatically delete from "
                "raw data."
            )

        elif not group_info["same_class"]:

            recommendation = (
                "HIGH PRIORITY: exact duplicate "
                "appears under different classes. "
                "Investigate labeling before training."
            )

        elif not group_info["same_dataset"]:

            recommendation = (
                "REVIEW: same image exists in "
                "different datasets. Consider "
                "dataset contamination during "
                "evaluation."
            )

        else:

            recommendation = (
                "REVIEW MANUALLY."
            )

        recommendations.append({

            "duplicate_group":
                group_id,

            "datasets":
                group_info["datasets"],

            "classes":
                group_info["classes"],

            "splits":
                group_info["splits"],

            "leakage_type":
                leakage_type,

            "recommendation":
                recommendation
        })

    recommendations_df = pd.DataFrame(
        recommendations
    )

    output_file = (
        OUTPUT_DIR /
        "cleaning_recommendations.csv"
    )

    recommendations_df.to_csv(
        output_file,
        index=False
    )

    print(
        f"Saved:\n{output_file}"
    )

    return recommendations_df


# ============================================================
# DATASET-SPECIFIC SUMMARY
# ============================================================

def dataset_leakage_summary(
    expanded
):

    print_section(
        "DATASET-SPECIFIC DUPLICATE SUMMARY"
    )

    summary = (
        expanded
        .groupby(
            "dataset"
        )
        .agg(
            duplicate_records=(
                "file_path",
                "count"
            ),
            duplicate_groups=(
                "duplicate_group",
                "nunique"
            )
        )
        .reset_index()
    )

    print(
        "\n"
        + summary.to_string(
            index=False
        )
    )

    output_file = (
        OUTPUT_DIR /
        "dataset_duplicate_summary.csv"
    )

    summary.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved:\n{output_file}"
    )


# ============================================================
# FINAL JSON
# ============================================================

def create_final_report(
    analysis,
    high_priority,
    cross_class,
    cross_dataset
):

    print_section(
        "PHASE 2 FINAL SUMMARY"
    )

    leakage_counts = (
        analysis[
            "leakage_type"
        ]
        .value_counts()
        .to_dict()
    )

    summary = {

        "phase":
            "Phase 2 - Duplicate and Leakage Analysis",

        "timestamp":
            datetime.now().isoformat(),

        "total_duplicate_groups":
            int(len(analysis)),

        "total_duplicate_records":
            int(
                analysis[
                    "number_of_files"
                ].sum()
            ),

        "leakage_classification":
            {
                str(k): int(v)
                for k, v
                in leakage_counts.items()
            },

        "high_priority_cross_split_groups":
            int(len(high_priority)),

        "cross_class_groups":
            int(len(cross_class)),

        "cross_dataset_groups":
            int(len(cross_dataset)),

        "files_deleted":
            False,

        "raw_dataset_modified":
            False
    }

    output_file = (
        OUTPUT_DIR /
        "phase2_summary.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    print(
        f"Summary saved:\n{output_file}"
    )

    print("\n")
    print(
        "IMPORTANT: No dataset files were "
        "deleted or modified."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 75)
    print(
        "HYBRID AUTHENTICATION FRAMEWORK"
    )
    print(
        "PHASE 2 - DUPLICATE & DATA-LEAKAGE ANALYSIS"
    )
    print("=" * 75)

    print(
        "\nRAW DATA WILL NOT BE MODIFIED."
    )

    # --------------------------------------------------------
    # Load Phase 1 reports
    # --------------------------------------------------------

    inventory, duplicates = load_reports()

    # --------------------------------------------------------
    # Expand duplicate groups
    # --------------------------------------------------------

    expanded = expand_duplicate_groups(
        inventory,
        duplicates
    )

    # --------------------------------------------------------
    # Analyze groups
    # --------------------------------------------------------

    analysis = analyze_groups(
        expanded
    )

    # --------------------------------------------------------
    # Cross split
    # --------------------------------------------------------

    leakage = detect_cross_split_leakage(
        analysis
    )

    # --------------------------------------------------------
    # Cross class
    # --------------------------------------------------------

    cross_class = detect_cross_class_duplicates(
        analysis
    )

    # --------------------------------------------------------
    # Cross dataset
    # --------------------------------------------------------

    cross_dataset = detect_cross_dataset_duplicates(
        analysis
    )

    # --------------------------------------------------------
    # High priority
    # --------------------------------------------------------

    high_priority = identify_high_priority_leakage(
        analysis
    )

    # --------------------------------------------------------
    # Recommendations
    # --------------------------------------------------------

    generate_recommendations(
        analysis,
        expanded,
        high_priority
    )

    # --------------------------------------------------------
    # Dataset summary
    # --------------------------------------------------------

    dataset_leakage_summary(
        expanded
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    create_final_report(
        analysis,
        high_priority,
        cross_class,
        cross_dataset
    )

    print("\n")
    print("=" * 75)
    print(
        "PHASE 2 ANALYSIS COMPLETED"
    )
    print("=" * 75)

    print(
        f"\nReports saved in:\n{OUTPUT_DIR}"
    )

    print(
        "\nNO FILES WERE DELETED."
    )


if __name__ == "__main__":
    main()