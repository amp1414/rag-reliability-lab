"""Offline validation-only error analysis; no test rows, no models and no tuning.

Exports explanatory counts and a source-diverse manual-review queue. Heuristic
refusal flags are descriptive, not authoritative hallucination categories.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from baseline_core import classification_metrics, read_jsonl_map
from compare_qlora import assert_paired, read_prediction_file
from freeze_qa_protocol import PREDS, verify_lock

REFUSAL_MARKERS = ("i cannot", "i can't", "i'm sorry", "i do not have", "i don't have",
                   "i cannot provide", "i'm unable", "as an ai")


def outcome(r: dict) -> str:
    gold, pred = r["gold_label"], r["predicted_label"]
    if gold == "UNSUPPORTED":
        return "TP_unsupported" if pred == "UNSUPPORTED" else "FN_missed_unsupported"
    return "TN_supported" if pred == "SUPPORTED" else "FP_false_alarm"


def length_bin(n: int) -> str:
    return "under_512" if n < 512 else ("512_to_767" if n < 768 else "768_plus")


def source_diverse_sample(rows: list[dict], cap: int) -> list[dict]:
    candidates = sorted(rows, key=lambda r: hashlib.sha256(r["response_id"].encode()).hexdigest())
    # One example per generator per round, avoiding repeated source groups first.
    by_gen = defaultdict(list)
    for r in candidates:
        by_gen[r["generator"]].append(r)
    picked, used_ids, used_sources = [], set(), set()
    for avoid_repeat_source in (True, False):
        while len(picked) < cap:
            progress = False
            for gen in sorted(by_gen):
                idx = next((i for i, r in enumerate(by_gen[gen]) if
                            r["response_id"] not in used_ids and
                            (not avoid_repeat_source or r["source_id"] not in used_sources)), None)
                if idx is None:
                    continue
                row = by_gen[gen].pop(idx)
                picked.append(row)
                used_sources.add(row["source_id"])
                used_ids.add(row["response_id"])
                progress = True
                if len(picked) >= cap:
                    break
            if not progress:
                break
    return picked


def audit(predictions: list[dict], responses: dict, sources: dict) -> tuple[dict, list[dict]]:
    if len(predictions) != 729 or len({p["response_id"] for p in predictions}) != 729:
        raise ValueError("Require complete 729-example fixed validation data")
    for r in predictions:
        if r["response_id"] not in responses or r["source_id"] not in sources:
            raise ValueError("Missing evidence for validation example")
        if str(responses[r["response_id"]]["source_id"]) != r["source_id"]:
            raise ValueError("Prediction/source mismatch")
        if responses[r["response_id"]]["split"] != "train":
            raise ValueError("Validation is from original RAGTruth train partition, not official test")
    categories = {key: [r for r in predictions if outcome(r) == key] for key in
                  ("TP_unsupported", "FN_missed_unsupported", "TN_supported", "FP_false_alarm")}
    counts = {key: len(rows) for key, rows in categories.items()}
    by_generator = {}
    for gen in sorted({r["generator"] for r in predictions}):
        subset = [r for r in predictions if r["generator"] == gen]
        by_generator[gen] = {
            "n": len(subset), "unsupported_prevalence": sum(r["gold_label"] == "UNSUPPORTED" for r in subset) / len(subset),
            "metrics": classification_metrics(subset),
            "outcome_counts": dict(Counter(outcome(r) for r in subset)),
        }
    by_length = {}
    for bin_name in ("under_512", "512_to_767", "768_plus"):
        subset = [r for r in predictions if length_bin(int(r["input_tokens"])) == bin_name]
        by_length[bin_name] = {"n": len(subset), "outcome_counts": dict(Counter(outcome(r) for r in subset))}
        if subset:
            by_length[bin_name]["metrics"] = classification_metrics(subset)
    refusal = {}
    for category, rows in categories.items():
        flagged = sum(any(m in responses[r["response_id"]]["response"].lower() for m in REFUSAL_MARKERS)
                      for r in rows)
        refusal[category] = {"flagged": flagged, "n": len(rows), "heuristic_only": True}
    review = []
    for category in ("FN_missed_unsupported", "FP_false_alarm"):
        for r in source_diverse_sample(categories[category], 30):
            source = sources[r["source_id"]]["source_info"]
            original = responses[r["response_id"]]
            # Output includes full supplied evidence for manual comparison. Never auto-label hallucination type.
            review.append({
                "response_id": r["response_id"], "source_id": r["source_id"],
                "generator": r["generator"], "error_type": category,
                "gold_label": r["gold_label"], "predicted_label": r["predicted_label"],
                "input_tokens": r["input_tokens"], "question": source["question"],
                "evidence": source["passages"], "answer": original["response"],
                "raw_verifier_output": r.get("raw_generation", ""),
                "manual_error_category": "", "manual_notes": "",
            })
    report = {
        "status": "VALIDATION_ERROR_ANALYSIS_ONLY", "n": 729,
        "model": "natural_1epoch_nf4_qlora", "outcomes": counts,
        "overall_metrics": classification_metrics(predictions),
        "by_generator": by_generator, "by_input_length": by_length,
        "heuristic_refusal_counts": refusal,
        "manual_review_examples": len(review),
        "interpretation": "Unsupported means at least one RAGTruth hallucination span. "
                          "False negatives and false positives are based on original benchmark labels. "
                          "Do not infer semantic hallucination type from a regex; manual annotations are blank.",
    }
    return report, review


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("results/milestone_d/validation_error_audit"))
    args = p.parse_args()
    lock = verify_lock()
    experiments = {mode: read_prediction_file(path, mode)[0] for mode, path in PREDS.items()}
    assert_paired(experiments)
    responses = read_jsonl_map(Path("data/raw/ragtruth/response.jsonl"), "id")
    sources = read_jsonl_map(Path("data/raw/ragtruth/source_info.jsonl"), "source_id")
    report, queue = audit(experiments["adapter"], responses, sources)
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Refusing to overwrite an existing validation audit")
    out.mkdir(parents=True, exist_ok=True)
    (out / "error_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (out / "review_queue.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(queue[0]))
        writer.writeheader()
        writer.writerows(queue)
    counts = report["outcomes"]
    lines = ["# Validation error audit — NF4+QLoRA", "",
             "Fixed 729 quality-good validation predictions; official held-out test not evaluated.", "",
             "| Outcome | Count |", "|---|---:|"]
    for key, n in counts.items():
        lines.append(f"| {key} | {n} |")
    lines.extend(["", "## Original answer-generator breakdown", "",
                  "| Generator | N | Unsupported prevalence | Unsupported recall | Unsupported precision | Misses | False alarms |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for gen, d in report["by_generator"].items():
        u = d["metrics"]["by_label"]["UNSUPPORTED"]
        counts_gen = d["outcome_counts"]
        lines.append(f"| {gen} | {d['n']} | {d['unsupported_prevalence']:.1%} | {u['recall']:.1%} | "
                     f"{u['precision']:.1%} | {counts_gen.get('FN_missed_unsupported',0)} | {counts_gen.get('FP_false_alarm',0)} |")
    lines += ["", "## By prompt length", "", "| Tokens | N | Macro-F1 | Unsupported recall |",
              "|---|---:|---:|---:|"]
    for category, d in report["by_input_length"].items():
        m = d.get("metrics")
        lines.append(f"| {category} | {d['n']} | " +
                     (f"{m['macro_f1']:.3f} | {m['by_label']['UNSUPPORTED']['recall']:.1%}" if m else "N/A | N/A") + " |")
    lines += ["", "## Manual review", "",
              f"`review_queue.csv` contains {len(queue)} source-diverse errors (up to 30 false negatives and 30 false alarms).",
              "No automatic hallucination taxonomy is assigned. Refusal flags in JSON are coarse string heuristics.",
              "Do not tune model or parser using the official test set."]
    (out / "error_audit.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("Validation error audit saved:", out / "error_audit.md")
    print("Confusion:", report["outcomes"])
    print("Manual review queue:", out / "review_queue.csv")


if __name__ == "__main__":
    main()
