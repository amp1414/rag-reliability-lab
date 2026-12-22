"""Rescore a *completed* zero-shot run from raw generations without GPU/model reload.

Reads a saved run; creates a separate, explicitly marked posthoc analysis folder.
Never modifies original predictions or the original run configuration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from baseline_core import (
    LABELS, aggregate_report, markdown_report, parse_prediction, sha256_file,
)

PARSER_POLICY = "first_nonempty_line_case_insensitive_exact_label_v1"


def rescore_run(input_dir: Path, output_dir: Path, bootstrap_reps: int = 500) -> dict:
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("The rescore directory must differ from the source directory")
    if output_dir.exists():
        raise FileExistsError(f"Rescore output already exists: {output_dir}; use a NEW output directory")
    config_path = input_dir / "run_config.json"
    preds_path = input_dir / "predictions.jsonl"
    report_path = input_dir / "baseline_report.json"
    for path in (config_path, preds_path, report_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required original run file missing: {path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    original_report = json.loads(report_path.read_text(encoding="utf-8"))
    if config.get("split") != "val":
        raise ValueError("Only validation runs are allowed")
    selected_ids = config.get("selected_response_ids")
    if not isinstance(selected_ids, list) or len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Invalid selected_response_ids in original run config")
    rows = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or [row.get("response_id") for row in rows] != selected_ids:
        raise ValueError("Predictions do not match all selected response IDs; refuse partial/corrupted run")
    if any(row.get("gold_label") not in LABELS for row in rows):
        raise ValueError("Invalid original gold label")
    if any(not isinstance(row.get("raw_generation"), str) for row in rows):
        raise ValueError("Original predictions missing raw_generation")
    if any(row.get("predicted_label") not in (*LABELS, "INVALID") for row in rows):
        raise ValueError("Invalid original prediction label")
    majority = original_report.get("majority_training_baseline")
    if not isinstance(majority, dict) or "validation_metrics" not in majority:
        raise ValueError("Original report missing majority-training reference")

    converted = []
    strict_compliant = 0
    for row in rows:
        new = dict(row)
        new["original_predicted_label"] = row["predicted_label"]
        new["predicted_label"] = parse_prediction(row["raw_generation"])
        strict_compliant += row["raw_generation"].strip() in LABELS
        converted.append(new)

    report = aggregate_report(converted, majority, sample_run=bool(config.get("sample_run")),
                              bootstrap_reps=bootstrap_reps)
    report["interpretation"] = (
        "POSTHOC reparse of the SAME SAVED RAW GENERATIONS; no model inference or training. "
        "Accept an exact label on the first nonempty line, case-insensitively. "
        "Ignore any later explanation; never infer a label from arbitrary prose. "
        "INVALID predictions count as errors. Filtered validation only; official test untouched."
    )
    report["rescoring"] = {
        "parser_policy": PARSER_POLICY,
        "source_run_config_sha256": sha256_file(config_path),
        "source_predictions_sha256": sha256_file(preds_path),
        "strict_whole_response_compliant_count": strict_compliant,
        "first_line_valid_count": len(converted) - report["metrics"]["invalid_count"],
        "generation_token_cap_reached_count": sum(
            row.get("output_tokens") == config.get("max_new_tokens") for row in rows
        ),
    }
    report["configuration_file"] = "original_run_config.json"
    report["predictions_file"] = "predictions.jsonl"
    report["status"] = "SMOKE_RESCORED" if config.get("sample_run") else "FULL_VALIDATION_RESCORED"
    output_dir.mkdir(parents=True)
    (output_dir / "original_run_config.json").write_bytes(config_path.read_bytes())
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in converted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "baseline_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "baseline_report.md").write_text(markdown_report(report), encoding="utf-8")
    (output_dir / "rescore_provenance.json").write_text(
        json.dumps({"parser_policy": PARSER_POLICY,
                    "source_directory": str(input_dir),
                    "source_run_config_sha256": sha256_file(config_path),
                    "source_predictions_sha256": sha256_file(preds_path),
                    "source_report_sha256": sha256_file(report_path),
                    "no_model_run": True, "original_files_unchanged": True}, indent=2) + "\n",
        encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results/milestone_b/smoke_12"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/milestone_b/smoke_12_rescored"))
    parser.add_argument("--bootstrap-reps", type=int, default=500)
    args = parser.parse_args()
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be >=1")
    report = rescore_run(args.input_dir, args.output_dir, args.bootstrap_reps)
    metrics = report["metrics"]
    print(f"Posthoc reparse complete: {args.output_dir / 'baseline_report.md'}")
    print(f"Accuracy={metrics['accuracy']:.3f}; Macro-F1={metrics['macro_f1']:.3f}; "
          f"Unsupported recall={metrics['by_label']['UNSUPPORTED']['recall']:.3f}; "
          f"Invalid={metrics['invalid_count']}/{metrics['n']}")
    print("Saved original model outputs and gold labels unchanged; no GPU inference occurred.")


if __name__ == "__main__":
    main()
