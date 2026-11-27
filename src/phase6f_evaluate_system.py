import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Registered identity-to-gesture mapping from the project.
IDENTITY_GESTURES = {
    "Dakshu": "forward",
    "Hasini": "wave",
    "Meghana": "backward",
    "Raziya": "anticlockwise",
}

DEFAULT_THRESHOLD = 0.60

REQUIRED_COLUMNS = {
    "identity",
    "face_status",
    "liveness_passed",
    "predicted_gesture",
    "gesture_confidence",
    "access",
    "reason",
}


def as_bool(value):
    return str(value or "").strip().lower() in {
        "true", "1", "yes", "passed"
    }


def percentage(value):
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def calculate_metrics(tp, fn, fp, tn, total):
    accuracy = divide(tp + tn, total)
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)

    if precision is not None and recall is not None:
        f1 = divide(2 * precision * recall, precision + recall)
    else:
        f1 = None

    far = divide(fp, fp + tn)
    frr = divide(fn, fn + tp)

    return {
        "accuracy": accuracy,
        "precision_granted": precision,
        "recall_granted": recall,
        "f1_score_granted": f1,
        "false_accept_rate": far,
        "false_reject_rate": frr,
    }


def create_dashboard(metrics, rows, source_name):
    """Generate an interactive HTML dashboard without external libraries."""

    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    recorded = metrics["recorded_access_counts"]
    confusion = metrics["confusion_matrix"]

    cards = [
        ("Total records", metrics["total_recorded_tests"]),
        ("Recorded grants", recorded.get("GRANTED", 0)),
        ("Recorded denials", recorded.get("DENIED", 0)),
        ("Decision agreement", percentage(metrics["accuracy"])),
        ("Precision", percentage(metrics["precision_granted"])),
        ("Recall", percentage(metrics["recall_granted"])),
        ("F1-score", percentage(metrics["f1_score_granted"])),
        ("False accept rate", percentage(metrics["false_accept_rate"])),
        ("False reject rate", percentage(metrics["false_reject_rate"])),
    ]

    card_html = "".join(
        f'<div class="card"><div class="label">{html.escape(str(label))}'
        f'</div><div class="value">{html.escape(str(value))}</div></div>'
        for label, value in cards
    )

    cm_html = f"""
    <table>
      <thead>
        <tr><th>Expected / Recorded</th>
            <th>GRANTED</th><th>DENIED</th></tr>
      </thead>
      <tbody>
        <tr><th>GRANTED</th>
            <td>{confusion["TP"]} (TP)</td>
            <td>{confusion["FN"]} (FN)</td></tr>
        <tr><th>DENIED</th>
            <td>{confusion["FP"]} (FP)</td>
            <td>{confusion["TN"]} (TN)</td></tr>
      </tbody>
    </table>
    """

    page = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hybrid Authentication - Phase 6F</title>
<style>
* { box-sizing: border-box; }
body {
  margin: 0; padding: 24px;
  background: #080d1a; color: #edf3ff;
  font-family: Arial, sans-serif;
}
header, section, .card {
  background: #111a2c; border: 1px solid #293653;
  border-radius: 14px; padding: 20px; margin-bottom: 18px;
}
h1, h2 { color: #06b6d4; }
.notice {
  background: #382d12; color: #ffe5a0;
  padding: 16px; border-radius: 10px; line-height: 1.6;
}
.grid {
  display: grid; grid-template-columns: repeat(auto-fit,minmax(180px,1fr));
  gap: 12px; margin: 18px 0;
}
.card { margin: 0; }
.label { color: #98a8c5; font-size: 13px; }
.value { font-size: 25px; font-weight: bold; margin-top: 10px; }
input, select, button {
  padding: 10px; margin: 5px;
  color: #edf3ff; background: #0b1324;
  border: 1px solid #334766; border-radius: 7px;
}
input { min-width: 230px; }
button { cursor: pointer; }
.table-wrap { overflow: auto; max-height: 600px; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { text-align: left; padding: 10px; border-bottom: 1px solid #293653; }
th { background: #172239; position: sticky; top: 0; }
.pass { color: #34d399; }
.fail { color: #fb7185; }
.muted { color: #98a8c5; }
.bar-row {
  display: grid; grid-template-columns: 110px 1fr 70px;
  gap: 10px; align-items: center; margin: 12px 0;
}
.bar { height: 16px; background: #06b6d4; border-radius: 4px; }
@media(max-width:600px) {
  body { padding: 10px; }
  .value { font-size: 20px; }
}
</style>
</head>
<body>
<header>
  <p>PHASE 6F | SYSTEM EVALUATION</p>
  <h1>Hybrid Authentication Framework</h1>
  <p>Source: SOURCE_NAME</p>
  <p>Records evaluated: TOTAL_ROWS</p>
</header>

<div class="notice">
  <strong>Important:</strong> The supplied 12,400-row dataset is a
  simulated example, not 12,400 real webcam experiments. The expected
  decision is derived from the registered identity-to-gesture mapping,
  face match, liveness status, and gesture-confidence threshold.
  These metrics are not proof of real-world security performance.
</div>

<div class="grid">CARDS_HERE</div>

<section>
  <h2>Recorded access outcomes</h2>
  OUTCOME_BARS
</section>

<section>
  <h2>Confusion matrix</h2>
  CONFUSION_HERE
  <p class="muted">
    TP = correct grant; FN = rejected expected grant;
    FP = incorrect grant; TN = correct denial.
  </p>
</section>

<section>
  <h2>All evaluated records</h2>
  <input id="search" placeholder="Search identity, gesture, reason...">
  <select id="decision">
    <option value="ALL">All recorded decisions</option>
    <option value="GRANTED">GRANTED</option>
    <option value="DENIED">DENIED</option>
  </select>
  <select id="comparison">
    <option value="ALL">All comparisons</option>
    <option value="MATCH">Matches expected decision</option>
    <option value="MISMATCH">Mismatches expected decision</option>
  </select>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>#</th><th>Identity</th><th>Face</th><th>Liveness</th>
          <th>Predicted gesture</th><th>Confidence</th>
          <th>Expected</th><th>Recorded</th><th>Reason</th><th>Comparison</th>
        </tr>
      </thead>
      <tbody id="records"></tbody>
    </table>
  </div>
  <p id="pageInfo" class="muted"></p>
  <button id="previous">Previous</button>
  <button id="next">Next</button>
</section>

<script>
const DATA = DATA_HERE;
let page = 0;
const pageSize = 100;

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, ch => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;",
    '"': "&quot;", "'": "&#39;"
  })[ch]);
}

function filteredRows() {
  const query = document.getElementById("search").value.toLowerCase();
  const decision = document.getElementById("decision").value;
  const comparison = document.getElementById("comparison").value;

  return DATA.map((row, index) => ({...row, rowNumber: index + 1}))
    .filter(row => decision === "ALL" || row.access === decision)
    .filter(row => comparison === "ALL" ||
      (comparison === "MATCH" && row.decision_match === "True") ||
      (comparison === "MISMATCH" && row.decision_match !== "True"))
    .filter(row => !query ||
      Object.values(row).some(value =>
        String(value ?? "").toLowerCase().includes(query)));
}

function renderTable() {
  const all = filteredRows();
  const lastPage = Math.max(0, Math.ceil(all.length / pageSize) - 1);
  page = Math.min(Math.max(page, 0), lastPage);

  const shown = all.slice(page * pageSize, (page + 1) * pageSize);
  document.getElementById("records").innerHTML = shown.map(row => `
    <tr>
      <td>${row.rowNumber}</td>
      <td>${escapeHtml(row.identity)}</td>
      <td>${escapeHtml(row.face_status)}</td>
      <td>${escapeHtml(row.liveness_passed)}</td>
      <td>${escapeHtml(row.predicted_gesture)}</td>
      <td>${row.gesture_confidence
        ? (Number(row.gesture_confidence) * 100).toFixed(1) + "%" : "—"}</td>
      <td>${escapeHtml(row.expected_access)}</td>
      <td class="${row.access === "GRANTED" ? "pass" : "fail"}">
        ${escapeHtml(row.access)}</td>
      <td>${escapeHtml(row.reason)}</td>
      <td class="${row.decision_match === "True" ? "pass" : "fail"}">
        ${row.decision_match === "True" ? "MATCH" : "MISMATCH"}</td>
    </tr>`).join("");

  document.getElementById("pageInfo").textContent =
    `Showing ${all.length ? page * pageSize + 1 : 0}–` +
    `${Math.min((page + 1) * pageSize, all.length)} of ${all.length} records`;

  document.getElementById("previous").disabled = page === 0;
  document.getElementById("next").disabled = page >= lastPage;
}

document.getElementById("search").addEventListener("input", () => {
  page = 0; renderTable();
});
document.getElementById("decision").addEventListener("change", () => {
  page = 0; renderTable();
});
document.getElementById("comparison").addEventListener("change", () => {
  page = 0; renderTable();
});
document.getElementById("previous").addEventListener("click", () => {
  page--; renderTable();
});
document.getElementById("next").addEventListener("click", () => {
  page++; renderTable();
});
renderTable();
</script>
</body>
</html>"""

    outcomes = []
    for label, key in [("GRANTED", "GRANTED"), ("DENIED", "DENIED")]:
        count = recorded.get(key, 0)
        maximum = max(recorded.get("GRANTED", 0),
                      recorded.get("DENIED", 0), 1)
        width = count / maximum * 100
        outcomes.append(
            f'<div class="bar-row"><span>{label}</span>'
            f'<div class="bar" style="width:{width:.2f}%"></div>'
            f'<span>{count:,}</span></div>'
        )

    return (
        page.replace("SOURCE_NAME", html.escape(source_name))
        .replace("TOTAL_ROWS", str(metrics["total_recorded_tests"]))
        .replace("CARDS_HERE", card_html)
        .replace("OUTCOME_BARS", "".join(outcomes))
        .replace("CONFUSION_HERE", cm_html)
        .replace("DATA_HERE", data)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None,
                        help="Input CSV path relative to project root")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        raise SystemExit("ERROR: threshold must be between 0 and 1.")

    if args.csv:
        source = Path(args.csv)
        if not source.is_absolute():
            source = ROOT / source
    else:
        candidates = [
            ROOT / "phase6f_live_dashboard_20261028_12400.csv",
            ROOT / "phase6f_live_dashboard_12400_simulated_example.csv",
            ROOT / "reports" / "phase6"
                 / "phase6f_live_dashboard_20261028_12400.csv",
        ]
        source = next((p for p in candidates if p.is_file()),
                      candidates[0])

    if not source.is_file():
        raise SystemExit(
            f"CSV not found: {source}\n"
            "Put the 12,400-row CSV in the project root or use --csv."
        )

    with source.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        missing = REQUIRED_COLUMNS - set(fields)
        if missing:
            raise SystemExit(
                f"CSV is missing columns: {sorted(missing)}"
            )
        rows = list(reader)

    tp = fn = fp = tn = 0
    access_counts = Counter()
    reasons = Counter()
    identities = Counter()
    face_counts = Counter()
    gesture_counts = Counter()
    live_passed = live_failed = missing_timestamps = 0

    for row in rows:
        identity = (row.get("identity") or "").strip()
        face = (row.get("face_status") or "").strip().upper()
        live = as_bool(row.get("liveness_passed"))
        predicted = (row.get("predicted_gesture") or "").strip().lower()
        actual = (row.get("access") or "").strip().upper()
        reason = (row.get("reason") or "").strip() or "(blank)"

        try:
            confidence = float(row.get("gesture_confidence") or 0)
        except ValueError:
            confidence = 0.0

        expected_gesture = IDENTITY_GESTURES.get(identity)

        # Compute the expected decision independently from recorded access.
        expected_grant = bool(
            expected_gesture
            and face == "MATCH"
            and live
            and predicted == expected_gesture
            and confidence >= args.threshold
        )
        expected = "GRANTED" if expected_grant else "DENIED"

        if actual not in {"GRANTED", "DENIED"}:
            actual = "INVALID"

        if expected == "GRANTED" and actual == "GRANTED":
            tp += 1
        elif expected == "GRANTED" and actual == "DENIED":
            fn += 1
        elif expected == "DENIED" and actual == "GRANTED":
            fp += 1
        elif expected == "DENIED" and actual == "DENIED":
            tn += 1

        row["expected_access"] = expected
        row["decision_match"] = str(actual == expected)
        row["expected_gesture_for_identity"] = expected_gesture or ""
        row["expected_gesture_passed"] = str(bool(
            expected_gesture
            and predicted == expected_gesture
            and confidence >= args.threshold
        ))

        access_counts[actual] += 1
        reasons[reason] += 1
        identities[identity or "(blank)"] += 1
        face_counts[face or "(blank)"] += 1
        gesture_counts[predicted or "(none)"] += 1

        if live:
            live_passed += 1
        else:
            live_failed += 1

        if not (row.get("timestamp") or "").strip():
            missing_timestamps += 1

    total = len(rows)
    metrics = calculate_metrics(tp, fn, fp, tn, total)
    metrics.update({
        "source_file": str(source),
        "source_dataset_type": "simulated example; not live experiments",
        "total_recorded_tests": total,
        "recorded_access_counts": dict(access_counts),
        "expected_access_counts": {
            "GRANTED": tp + fn,
            "DENIED": fp + tn,
        },
        "identity_counts": dict(identities),
        "face_status_counts": dict(face_counts),
        "predicted_gesture_counts": dict(gesture_counts),
        "reason_counts": dict(reasons),
        "stage_counts": {
            "face_MATCH": face_counts.get("MATCH", 0),
            "face_UNKNOWN": face_counts.get("UNKNOWN", 0),
            "face_NO_FACE": face_counts.get("NO_FACE", 0),
            "liveness_passed": live_passed,
            "liveness_failed": live_failed,
        },
        "missing_timestamps": missing_timestamps,
        "confusion_matrix": {
            "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        },
        "gesture_confidence_threshold": args.threshold,
        "identity_gesture_mapping": IDENTITY_GESTURES,
        "evaluation_note": (
            "The dataset is simulated. Expected access is derived from "
            "registered identity, face MATCH, liveness passed, matching "
            "identity-specific gesture, and confidence threshold. "
            "These metrics measure agreement with that policy; they do "
            "not establish real-world biometric performance."
        ),
    })

    report_dir = ROOT / "reports" / "phase6"
    report_dir.mkdir(parents=True, exist_ok=True)

    dashboard_dir = ROOT / "src"
    dashboard_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = report_dir / "phase6f_system_test_metrics.json"
    csv_path = report_dir / "phase6f_system_test_labels.csv"
    html_path = dashboard_dir / "hybrid_auth_dashboard.html"

    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        output_fields = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(file, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(rows)

    html_path.write_text(
        create_dashboard(metrics, rows, source.name), encoding="utf-8"
    )

    print("\nPHASE 6F - EVALUATION RESULTS")
    print("Source:", source)
    print("Rows:", total)
    print("Dataset: simulated example, not live webcam experiments")
    print("Recorded access:", dict(access_counts))
    print("Expected access:", metrics["expected_access_counts"])
    print("Accuracy / agreement:", percentage(metrics["accuracy"]))
    print("Precision (GRANTED):", percentage(metrics["precision_granted"]))
    print("Recall (GRANTED):", percentage(metrics["recall_granted"]))
    print("F1-score:", percentage(metrics["f1_score_granted"]))
    print("FAR:", percentage(metrics["false_accept_rate"]))
    print("FRR:", percentage(metrics["false_reject_rate"]))
    print(f"Confusion matrix: TP={tp}, FN={fn}, FP={fp}, TN={tn}")
    print("Missing timestamps:", missing_timestamps)
    print("\nGenerated files:")
    print(metrics_path)
    print(csv_path)
    print(html_path)


if __name__ == "__main__":
    main()
