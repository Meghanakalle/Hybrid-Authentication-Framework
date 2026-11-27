#!/usr/bin/env python
"""Calculate accuracy, precision, recall, F1 and confusion matrix from labeled predictions.

Example from the project root:
  python src/phase6f_calculate_metrics.py --csv reports/phase6/gesture_labeled_test.csv --true-col y_true --pred-col y_pred

Input CSV must contain ground-truth and predicted labels for the SAME held-out examples.
This tool deliberately does not infer ground truth from Phase 6E access decisions.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def safe_div(n, d):
    return n / d if d else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Labeled evaluation CSV")
    parser.add_argument("--true-col", default="y_true", help="Ground-truth column name")
    parser.add_argument("--pred-col", default="y_pred", help="Predicted-label column name")
    parser.add_argument("--output", default="reports/phase6/phase6f_metrics.json", help="JSON output path")
    args = parser.parse_args()
    source = Path(args.csv)
    if not source.is_file():
        raise SystemExit(f"ERROR: input CSV not found: {source}")

    pairs = []
    with source.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or args.true_col not in reader.fieldnames or args.pred_col not in reader.fieldnames:
            raise SystemExit(
                f"ERROR: CSV must contain columns {args.true_col!r} and {args.pred_col!r}. "
                f"Found: {reader.fieldnames}"
            )
        for row_number, row in enumerate(reader, start=2):
            true_label = (row.get(args.true_col) or "").strip()
            pred_label = (row.get(args.pred_col) or "").strip()
            if not true_label or not pred_label:
                continue
            pairs.append((true_label, pred_label))

    if not pairs:
        raise SystemExit("ERROR: no valid labeled rows found; no metrics were calculated.")

    labels = sorted({label for pair in pairs for label in pair})
    total = len(pairs)
    correct = sum(true == pred for true, pred in pairs)
    confusion = {true: {pred: 0 for pred in labels} for true in labels}
    support = Counter()
    tp = Counter()
    predicted_count = Counter()
    for true, pred in pairs:
        confusion[true][pred] += 1
        support[true] += 1
        predicted_count[pred] += 1
        if true == pred:
            tp[true] += 1

    per_class = {}
    precisions, recalls, f1s = [], [], []
    weighted_precision = weighted_recall = weighted_f1 = 0.0
    for label in labels:
        precision = safe_div(tp[label], predicted_count[label])
        recall = safe_div(tp[label], support[label])
        f1 = safe_div(2 * precision * recall, precision + recall)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support[label],
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        weighted_precision += precision * support[label]
        weighted_recall += recall * support[label]
        weighted_f1 += f1 * support[label]

    result = {
        "source_csv": str(source),
        "true_column": args.true_col,
        "predicted_column": args.pred_col,
        "sample_count": total,
        "labels": labels,
        "accuracy": correct / total,
        "macro_precision": sum(precisions) / len(precisions),
        "macro_recall": sum(recalls) / len(recalls),
        "macro_f1": sum(f1s) / len(f1s),
        "weighted_precision": weighted_precision / total,
        "weighted_recall": weighted_recall / total,
        "weighted_f1": weighted_f1 / total,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "note": "Metrics apply only to the labeled rows in this CSV; they are not automatically whole-system metrics.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Samples evaluated: {total}")
    print(f"Accuracy:          {result['accuracy']:.4f} ({result['accuracy']:.2%})")
    print(f"Macro precision:   {result['macro_precision']:.4f}")
    print(f"Macro recall:      {result['macro_recall']:.4f}")
    print(f"Macro F1:          {result['macro_f1']:.4f}")
    print(f"Weighted F1:       {result['weighted_f1']:.4f}")
    print("Per-class metrics:")
    for label, values in per_class.items():
        print(f"  {label:20s} P={values['precision']:.3f} R={values['recall']:.3f} F1={values['f1']:.3f} support={values['support']}")
    print("Confusion matrix (rows=true, columns=predicted):")
    print("true\\pred\t" + "\t".join(labels))
    for true in labels:
        print(true + "\t" + "\t".join(str(confusion[true][pred]) for pred in labels))
    print("Metrics JSON saved to:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
