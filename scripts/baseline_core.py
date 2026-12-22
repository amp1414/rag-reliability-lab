"""Milestone B zero-shot baseline: dataset gates, metrics, and reproducibility helpers.

Contains no ML library imports. Never trains, relabels, or reads a test prediction.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
from typing import Any

LABELS = ("SUPPORTED", "UNSUPPORTED")
EXPECTED_FILTERED_COUNTS = {"train": 4242, "val": 750, "test": 900}
EXPECTED_RAW_HASHES = {
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl_map(path: Path, key: str) -> dict[str, dict]:
    result: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            record_id = str(row[key])
            if record_id in result:
                raise ValueError(f"Duplicate {key}={record_id} in {path}:{line_num}")
            result[record_id] = row
    return result


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "source_id", "split", "official_split", "model", "quality", "label"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Manifest missing columns: {required - set(reader.fieldnames or [])}")
        rows = list(reader)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Manifest empty or duplicate response IDs")
    if any(r["split"] not in EXPECTED_FILTERED_COUNTS for r in rows):
        raise ValueError("Unknown split in manifest")
    if any(r["label"] not in LABELS for r in rows):
        raise ValueError("Unexpected label in manifest")
    return rows


def verify_manifest(manifest: list[dict], responses: dict[str, dict], sources: dict[str, dict],
                    filter_summary: dict, audit_report: dict, raw_hashes: dict) -> dict:
    """Reject a changed, inconsistent, or test-mutated experiment input."""
    if audit_report.get("automated_checks_passed") is not True:
        raise ValueError("Original Milestone A audit did not pass")
    if audit_report.get("provenance", {}).get("raw_sha256") != raw_hashes:
        raise ValueError("Raw RAGTruth files changed after the completed audit")
    if raw_hashes != EXPECTED_RAW_HASHES:
        raise ValueError("Raw files do not match the audited RAGTruth revision")
    if filter_summary.get("test_unchanged") is not True:
        raise ValueError("Overlap filtering did not preserve original official test")
    if filter_summary.get("status") != "REVIEWED_CANDIDATES_ONLY":
        raise ValueError("Unexpected overlap-filtering protocol")
    counts = dict(Counter(r["split"] for r in manifest))
    if counts != EXPECTED_FILTERED_COUNTS:
        raise ValueError(f"Unexpected filtered split sizes: {counts}")
    if counts != filter_summary.get("response_counts_after"):
        raise ValueError("Filtered manifest disagrees with overlap_filter_summary.json")
    split_by_source: dict[str, str] = {}
    for row in manifest:
        rid, sid = row["id"], row["source_id"]
        if rid not in responses or sid not in sources:
            raise ValueError(f"Missing original response/source: {rid} / {sid}")
        r, s = responses[rid], sources[sid]
        if str(r["source_id"]) != sid or s["task_type"] != "QA":
            raise ValueError(f"Original source/task mismatch for response {rid}")
        if r["split"] != row["official_split"]:
            raise ValueError(f"Official split mismatch for response {rid}")
        if (row["split"] == "test") != (r["split"] == "test"):
            raise ValueError(f"Test contamination: {rid}")
        if row["split"] != "test" and r["split"] != "train":
            raise ValueError(f"Training/validation source is not original train: {rid}")
        if row["label"] != ("UNSUPPORTED" if r["labels"] else "SUPPORTED"):
            raise ValueError(f"Label was changed for response {rid}")
        if row["model"] != r["model"] or row["quality"] != r["quality"]:
            raise ValueError(f"Generator or quality changed for response {rid}")
        if sid in split_by_source and split_by_source[sid] != row["split"]:
            raise ValueError(f"Source group crosses splits: {sid}")
        split_by_source[sid] = row["split"]
    original_test_ids = {rid for rid, response in responses.items()
                         if response["split"] == "test" and sources[str(response["source_id"])]["task_type"] == "QA"}
    filtered_test_ids = {r["id"] for r in manifest if r["split"] == "test"}
    if filtered_test_ids != original_test_ids:
        raise ValueError("Official QA test IDs modified")
    return {"counts_by_split": counts, "source_groups": len(split_by_source)}



def verify_filter_transition(original: list[dict], filtered: list[dict], summary: dict) -> dict:
    """Ensure overlap filtering only dropped *whole* non-test source groups.

    In particular, never silently move a response between train/val partitions.
    """
    before = {r["id"]: r for r in original}
    after = {r["id"]: r for r in filtered}
    if len(before) != len(original) or len(after) != len(filtered):
        raise ValueError("Duplicate response IDs in manifest transition")
    if not set(after) <= set(before):
        raise ValueError("Filtered manifest introduced a previously unknown response")
    for rid, row in after.items():
        if row != before[rid]:
            raise ValueError(f"Filtered manifest changed retained response {rid}, rather than excluding it")
    dropped = [row for rid, row in before.items() if rid not in after]
    if len(dropped) != summary.get("responses_excluded"):
        raise ValueError("Filtered responses excluded does not match reviewed summary")
    if any(row["split"] == "test" for row in dropped):
        raise ValueError("Official test response was removed")
    removed_sources = {r["source_id"] for r in dropped}
    retained_sources = {r["source_id"] for r in filtered}
    if removed_sources & retained_sources:
        raise ValueError("Partial source group was removed")
    if len(removed_sources) != summary.get("excluded_sources"):
        raise ValueError("Number of excluded source groups does not match summary")
    original_group_counts = Counter(r["source_id"] for r in original)
    if any(sum(r["source_id"] == sid for r in dropped) != original_group_counts[sid]
           for sid in removed_sources):
        raise ValueError("Not all responses of excluded sources were dropped")
    dropped_split_by_source = {row["source_id"]: row["split"] for row in dropped}
    source_split_counts = dict(Counter(dropped_split_by_source.values()))
    if source_split_counts != summary.get("source_groups_excluded", {}):
        raise ValueError("Excluded source partition counts disagree with summary")
    return {"responses_removed": len(dropped), "sources_removed": len(removed_sources)}


def build_validation_rows(manifest: list[dict], responses: dict[str, dict], sources: dict[str, dict],
                          quality: str = "good") -> list[dict]:
    if quality not in {"good", "all"}:
        raise ValueError("quality must be good or all")
    result = []
    for row in manifest:
        if row["split"] != "val" or (quality == "good" and row["quality"] != "good"):
            continue
        r, s = responses[row["id"]], sources[row["source_id"]]
        info = s["source_info"]
        question, evidence, answer = info["question"], info["passages"], r["response"]
        if any(not isinstance(text, str) or not text.strip() for text in (question, evidence, answer)):
            raise ValueError(f"Missing question/evidence/answer for {row['id']}")
        result.append({"id": row["id"], "source_id": row["source_id"],
                       "model": row["model"], "quality": row["quality"],
                       "label": row["label"], "question": question,
                       "context": evidence, "answer": answer})
    if not result:
        raise ValueError("No validation examples selected")
    return sorted(result, key=lambda r: (r["source_id"], r["model"], r["id"]))


def balanced_smoke(rows: list[dict], limit: int) -> list[dict]:
    """For a smoke test only: round-robin generator × true label, stable selection.

    Never use this sample for reporting final validation performance.
    """
    if limit <= 0 or limit >= len(rows):
        return rows
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        buckets[(row["model"], row["label"])].append(row)
    keys = sorted(buckets)
    for key in keys:
        buckets[key] = sorted(buckets[key], key=lambda r: (hashlib.sha256(r["id"].encode()).hexdigest(), r["id"]))
    picked: list[dict] = []
    while len(picked) < limit and any(buckets.values()):
        for key in keys:
            if buckets[key] and len(picked) < limit:
                picked.append(buckets[key].pop(0))
    if len(picked) != limit:
        raise ValueError("Failed to choose smoke-test sample")
    return picked


def parse_prediction(output: str) -> str:
    """Read an exact label from the *first nonempty line*, case-insensitively.

    Ignore trailing explanation text, but never search later lines for a label.
    Neither substring matches nor label inference from prose are allowed.
    """
    if not isinstance(output, str):
        return "INVALID"
    lines = output.strip().splitlines()
    if not lines:
        return "INVALID"
    first_line = lines[0].strip().upper()
    return first_line if first_line in LABELS else "INVALID"


def classification_metrics(predictions: list[dict]) -> dict:
    """Invalid outputs count as errors; never silently remove them from denominator."""
    for row in predictions:
        if row["gold_label"] not in LABELS or row["predicted_label"] not in (*LABELS, "INVALID"):
            raise ValueError("Invalid gold/predicted label")
    n = len(predictions)
    cm = {gold: {pred: 0 for pred in (*LABELS, "INVALID")} for gold in LABELS}
    for row in predictions:
        cm[row["gold_label"]][row["predicted_label"]] += 1
    scores = {}
    for label in LABELS:
        tp = cm[label][label]
        fp = sum(cm[other][label] for other in LABELS if other != label)
        fn = sum(cm[label][pred] for pred in (*LABELS, "INVALID") if pred != label)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        scores[label] = {"precision": p, "recall": r, "f1": f1,
                         "support": sum(cm[label].values()), "tp": tp, "fp": fp, "fn": fn}
    invalid = sum(cm[gold]["INVALID"] for gold in LABELS)
    correct = sum(cm[label][label] for label in LABELS)
    return {
        "n": n, "accuracy": correct / n if n else None,
        "macro_f1": sum(scores[label]["f1"] for label in LABELS) / 2 if n else None,
        "invalid_count": invalid,
        "invalid_rate": invalid / n if n else None,
        "valid_output_rate": (n-invalid) / n if n else None,
        "confusion_matrix": cm,
        "by_label": scores,
    }


def majority_reference(training_manifest: list[dict], validation_rows: list[dict], quality: str) -> dict:
    """Choose majority class using *training data*, not validation labels."""
    train_labels = [r["label"] for r in training_manifest
                    if r["split"] == "train" and (quality == "all" or r["quality"] == "good")]
    if not train_labels:
        raise ValueError("No training labels to determine majority reference")
    counts = Counter(train_labels)
    majority = sorted(LABELS, key=lambda lab: (-counts[lab], lab))[0]
    eval_rows = [{"gold_label": r["label"], "predicted_label": majority} for r in validation_rows]
    return {"predicted_constant": majority, "train_label_counts": dict(counts),
            "validation_metrics": classification_metrics(eval_rows)}


def grouped_bootstrap(predictions: list[dict], *, seed: int = 42, reps: int = 500) -> dict:
    if len(predictions) < 2 or reps < 1:
        return {}
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in predictions:
        groups[row["source_id"]].append(row)
    if len(groups) < 2:
        return {}
    ids = sorted(groups)
    rng = random.Random(seed)
    samples = {"macro_f1": [], "unsupported_recall": []}
    for _ in range(reps):
        resampled = [item for group in (groups[rng.choice(ids)] for _ in ids) for item in group]
        m = classification_metrics(resampled)
        samples["macro_f1"].append(m["macro_f1"])
        samples["unsupported_recall"].append(m["by_label"]["UNSUPPORTED"]["recall"])
    def interval(values):
        sorted_values = sorted(values)
        return {"p2_5": sorted_values[int(.025 * (len(values) - 1))],
                "p97_5": sorted_values[int(.975 * (len(values) - 1))]}
    return {"method": "source-cluster bootstrap; percentile interval", "seed": seed,
            "repetitions": reps, "source_groups": len(groups),
            **{key: interval(values) for key, values in samples.items()}}


def aggregate_report(predictions: list[dict], majority: dict, *, sample_run: bool, bootstrap_reps: int) -> dict:
    main = classification_metrics(predictions)
    generators = sorted(set(r["generator"] for r in predictions))
    by_generator = {name: classification_metrics([r for r in predictions if r["generator"] == name])
                    for name in generators}
    times = [r["latency_seconds"] for r in predictions]
    timings = ({"total_seconds": sum(times), "median_seconds_per_example": statistics.median(times),
                "mean_seconds_per_example": statistics.mean(times)} if times else {})
    format_stats = {}
    if predictions and all(isinstance(r.get("raw_generation"), str) for r in predictions):
        strict_count = sum(r["raw_generation"].strip() in LABELS for r in predictions)
        format_stats = {
            "whole_response_exact_label_count": strict_count,
            "whole_response_exact_label_rate": strict_count / len(predictions),
            "first_line_label_count": sum(r["predicted_label"] in LABELS for r in predictions),
            "first_line_label_rate": sum(r["predicted_label"] in LABELS for r in predictions) / len(predictions),
        }
    return {"status": "SMOKE_ONLY" if sample_run else "FULL_VALIDATION",
            "metrics": main, "generator_metrics": by_generator,
            "output_format": format_stats,
            "majority_training_baseline": majority, "latency": timings,
            "cluster_bootstrap": grouped_bootstrap(predictions, reps=bootstrap_reps),
            "interpretation": "Labels parsed only from the first nonempty output line, "
                              "case-insensitively; any trailing rationale is ignored. "
                              "INVALID predictions remain errors. "
                              "All metrics computed on filtered validation only, not held-out test. "
                              "Unchanged instruction-tuned checkpoint; no LoRA weights loaded."}


def markdown_report(report: dict) -> str:
    m = report["metrics"]
    lines = ["# SmolLM3-3B zero-shot groundedness baseline", "",
             f"**Run type:** {report['status']}",
             "**Evaluation:** overlap-filtered validation only (not the official test set)",
             "**Invalid model outputs:** counted as errors", "",
             f"- Examples: {m['n']}", f"- Accuracy: {m['accuracy']:.4f}",
             f"- Macro-F1: {m['macro_f1']:.4f}",
             f"- Unsupported recall: {m['by_label']['UNSUPPORTED']['recall']:.4f}",
             f"- Invalid responses: {m['invalid_count']} ({m['invalid_rate']:.2%})", "",
             "## Output-format compliance", "",
             f"- Whole-response exactly-one-label rate: {report.get('output_format', {}).get('whole_response_exact_label_rate', 0):.2%} (when raw outputs are present)",
             f"- Valid first-line label rate: {report.get('output_format', {}).get('first_line_label_rate', 0):.2%} (when raw outputs are present)", "",
             "## Per-generator results", "",
             "| Generator | N | Macro-F1 | Unsupported recall | Invalid |", "|---|---:|---:|---:|---:|"]
    for gen, metrics in report["generator_metrics"].items():
        lines.append(f"| {gen} | {metrics['n']} | {metrics['macro_f1']:.4f} | "
                     f"{metrics['by_label']['UNSUPPORTED']['recall']:.4f} | {metrics['invalid_count']} |")
    baseline = report["majority_training_baseline"]
    lines += ["", "## Training-majority reference (predict the same label every time)", "",
              f"- Constant: {baseline['predicted_constant']}",
              f"- Macro-F1: {baseline['validation_metrics']['macro_f1']:.4f}", "",
              "## Methodology", "", report["interpretation"], "",
              "See `run_config.json`, `predictions.jsonl`, and `baseline_report.json` for reproducibility."]
    return "\n".join(lines) + "\n"
