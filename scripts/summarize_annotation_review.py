"""Summarize independent review decisions without altering dataset labels or splits."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

VALID = {"SUPPORTED", "UNSUPPORTED", "UNCERTAIN", ""}


def summarize(review_csv: Path, key_json: Path, output_dir: Path):
    with key_json.open(encoding="utf-8") as f:
        key = json.load(f)
    with review_csv.open(encoding="utf-8-sig", newline="") as f:
        reviews = list(csv.DictReader(f))
    mapping = {r["review_id"]: r for r in key["review_items"]}
    seen = set()
    disagreements, uncertain, completed = [], [], []
    for r in reviews:
        rid = r.get("review_id", "")
        if rid not in mapping or rid in seen:
            raise ValueError(f"Missing/duplicate/unexpected review ID: {rid}")
        seen.add(rid)
        label = str(r.get("review_label", "")).strip().upper()
        if label not in VALID:
            raise ValueError(f"Invalid review_label for {rid}: {label!r}")
        if not label:
            continue
        record = {"review_id": rid, "stage": mapping[rid]["stage"],
                  "response_id": mapping[rid]["id"], "source_id": mapping[rid]["source_id"],
                  "generator": mapping[rid]["model"], "quality": mapping[rid]["quality"],
                  "original_label": mapping[rid]["original_label"], "review_label": label,
                  "notes": r.get("review_notes", ""), "confidence": r.get("confidence", ""),
                  "tags": mapping[rid]["tags"]}
        completed.append(record)
        if label == "UNCERTAIN":
            uncertain.append(record)
        elif label != record["original_label"]:
            disagreements.append(record)
    if len(seen) != len(mapping):
        raise ValueError("Review CSV is missing original sample rows; no omissions allowed")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "sample_size": len(mapping), "reviewed": len(completed), "unreviewed": len(mapping) - len(completed),
        "pilot_reviewed": sum(r["stage"] == "pilot" for r in completed),
        "pilot_total": sum(r["stage"] == "pilot" for r in mapping.values()),
        "disagreement_count": len(disagreements), "uncertain_count": len(uncertain),
        "review_label_counts": dict(Counter(r["review_label"] for r in completed)),
        "warning": "Targeted stratified sample; disagreement rate must NOT be interpreted as overall dataset error rate. "
                   "Independent review disagreements require adjudication; original labels remain unchanged.",
    }
    (output_dir / "annotation_review_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "annotation_review_followups.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["review_id", "stage", "response_id", "source_id", "generator", "quality",
                  "original_label", "review_label", "confidence", "notes", "tags"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in disagreements + uncertain:
            writer.writerow({**row, "tags": ";".join(row["tags"])})
    print(f"Reviewed {summary['reviewed']}/{summary['sample_size']}; pilot {summary['pilot_reviewed']}/{summary['pilot_total']}")
    print(f"Disagreements: {len(disagreements)}; uncertain: {len(uncertain)}")
    print("Original annotations and splits remain unchanged.")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviews", type=Path,
                   default=Path("results/milestone_a/annotation_review/annotation_review_blind.csv"))
    p.add_argument("--key", type=Path,
                   default=Path("results/milestone_a/annotation_review/annotation_review_gold_key.json"))
    p.add_argument("--output-dir", type=Path, default=Path("results/milestone_a/annotation_review"))
    args = p.parse_args()
    summarize(args.reviews, args.key, args.output_dir)


if __name__ == "__main__":
    main()
