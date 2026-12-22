"""Freeze the completed validation-selected verifier before any held-out inference.

Usage: python scripts/freeze_qa_protocol.py freeze|verify
No test rows are read by this script. Reuses the exact Milestone-C comparator.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

from baseline_core import sha256_file
from compare_qlora import assert_paired, read_prediction_file

LOCK_PATH = Path("results/milestone_d/experiment_lock.json")
ADAPTER_DIR = Path("results/milestone_c/natural_1epoch/adapter_final")
TRAIN_DIR = ADAPTER_DIR.parent
COMPARISON_PATH = Path("results/milestone_c/natural_1epoch_comparison/comparison.json")
PREDS = {
    "bf16": Path("results/milestone_b/zero_shot_val_good/predictions.jsonl"),
    "base4bit": Path("results/milestone_c/zero_shot_nf4_val_good/predictions.jsonl"),
    "adapter": Path("results/milestone_c/adapter_natural_1epoch_val_good/predictions.jsonl"),
}
DATA_PATHS = (
    Path("results/milestone_a/qa_split_manifest_overlap_filtered.csv"),
    Path("results/milestone_a/qa_split_manifest.csv"),
    Path("results/milestone_a/overlap_filter_summary.json"),
    Path("results/milestone_a/audit_report.json"),
    Path("data/raw/ragtruth/response.jsonl"),
    Path("data/raw/ragtruth/source_info.jsonl"),
)
CODE_PATHS = tuple(Path("scripts") / name for name in (
    "audit_ragtruth.py", "baseline_core.py", "run_zero_shot_baseline.py",
    "evaluate_qlora.py", "compare_qlora.py",
    "freeze_qa_protocol.py", "validation_error_audit.py", "evaluate_heldout.py"))


def immutable_paths() -> list[Path]:
    model_weights = sorted(ADAPTER_DIR.glob("adapter_model.*"))
    if len(model_weights) != 1 or model_weights[0].suffix not in (".safetensors", ".bin"):
        raise ValueError("Expected exactly one adapter model weights file")
    model_files = [TRAIN_DIR / "run_config.json", TRAIN_DIR / "train_report.json",
                   ADAPTER_DIR / "adapter_config.json", *model_weights]
    experiment_files = [q for p in PREDS.values() for q in
                        (p, p.parent / "run_config.json", p.parent / "baseline_report.json")]
    return [*DATA_PATHS, *CODE_PATHS, *model_files, *experiment_files, COMPARISON_PATH]


def fingerprint(paths: list[Path]) -> dict[str, str]:
    if len(set(str(p) for p in paths)) != len(paths):
        raise ValueError("Duplicate protocol file path")
    result = {}
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Protocol input missing: {p}")
        result[p.as_posix()] = sha256_file(p)
    return result


def check_completed_experiments() -> dict:
    experiments = {mode: read_prediction_file(path, mode)[0] for mode, path in PREDS.items()}
    assert_paired(experiments)
    train_config_file = TRAIN_DIR / "run_config.json"
    train_report = json.loads((TRAIN_DIR / "train_report.json").read_text(encoding="utf-8"))
    train_config = json.loads(train_config_file.read_text(encoding="utf-8"))
    if (train_report.get("status") != "FULL_TRAINED" or
            train_report.get("optimizer_steps") != 516 or
            train_report.get("run_config_sha256") != sha256_file(train_config_file)):
        raise ValueError("Training report incomplete or altered")
    if (train_config.get("smoke_only") is not False or
            train_config.get("training_distribution") != "natural; no weights/resampling" or
            train_config.get("official_test_used") is not False or
            train_config.get("validation_used_for_training") is not False or
            len(train_config.get("selected_ids", [])) != 4122):
        raise ValueError("Unexpected training population, data usage or balancing protocol")
    if train_config.get("files_sha256", {}).get("manifest") != sha256_file(DATA_PATHS[0]):
        raise ValueError("Training manifest changed")
    if (train_config.get("files_sha256", {}).get("response.jsonl") != sha256_file(DATA_PATHS[-2]) or
            train_config.get("files_sha256", {}).get("source_info.jsonl") != sha256_file(DATA_PATHS[-1])):
        raise ValueError("Training raw data changed")
    comparison = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    if (comparison.get("status") != "FULL_VALIDATION_PAIRED_COMPARISON" or
            comparison.get("n") != 729 or comparison.get("official_test_used") is not False):
        raise ValueError("Only the full fixed validation comparison can choose a model")
    for mode, pred_path in PREDS.items():
        if comparison["provenance"][mode]["sha256"] != sha256_file(pred_path):
            raise ValueError(f"Comparison does not match {mode} saved predictions")
    vals = comparison["metrics"]
    if not (vals["adapter"]["macro_f1"] > vals["bf16"]["macro_f1"] and
            vals["adapter"]["macro_f1"] > vals["base4bit"]["macro_f1"] and
            vals["adapter"]["by_label"]["UNSUPPORTED"]["precision"] >
                vals["base4bit"]["by_label"]["UNSUPPORTED"]["precision"] and
            vals["adapter"]["by_label"]["UNSUPPORTED"]["recall"] >
                vals["base4bit"]["by_label"]["UNSUPPORTED"]["recall"]):
        raise ValueError("Predeclared adapter-selection criterion not satisfied")
    return {"n_validation": 729, "source_groups": 125,
            "macro_f1": {k: vals[k]["macro_f1"] for k in PREDS},
            "adapter_unsupported_recall": vals["adapter"]["by_label"]["UNSUPPORTED"]["recall"],
            "adapter_unsupported_precision": vals["adapter"]["by_label"]["UNSUPPORTED"]["precision"]}


def make_lock() -> dict:
    stats = check_completed_experiments()
    paths = immutable_paths()
    versions = {}
    for name in ("torch", "transformers", "accelerate", "bitsandbytes", "peft"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not available in freeze environment"
    return {
        "status": "FROZEN_BEFORE_OFFICIAL_TEST", "lock_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "Select natural-distribution 1-epoch NF4+QLoRA adapter using validation macro-F1; "
                    "no test-based changes or class-weighted rerun.",
        "validation": stats,
        "heldout_protocol": {
            "split": "test", "quality": "all (original 900 QA responses; no filtering)",
            "population": 900, "expected_source_clusters": 150,
            "modes": ["base4bit", "adapter"],
            "adapter": ADAPTER_DIR.as_posix(),
            "model_id": "HuggingFaceTB/SmolLM3-3B",
            "model_revision": "b49c77130b3407155d9b83b404d9b28b5d1845ae",
            "quantization": "nf4, double_quant=True, compute_dtype=bfloat16",
            "attention": "sdpa", "thinking": False,
            "prompt": "same format_qa_messages system/user input as validation; gold assistant label excluded",
            "max_input_tokens": 1152, "truncation": False,
            "max_new_tokens": 12, "do_sample": False, "use_cache": True,
            "parser": "first_nonempty_line_case_insensitive_exact_label_v1",
            "invalid_as_errors": True,
            "primary_metric": "macro_f1", "secondary_metrics": [
                "unsupported_recall", "unsupported_precision", "accuracy", "invalid_rate"],
            "bootstrap": {"unit": "source_id", "repetitions": 2000, "seed": 42},
            "policy": "No model/prompt/threshold selection using test; interrupted runs may resume identically."
        },
        "package_versions_at_freeze": versions,
        "sha256": fingerprint(paths),
    }


def verify_lock(path: Path = LOCK_PATH) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing pre-test experiment lock: {path}. Run freeze first.")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if (lock.get("status") != "FROZEN_BEFORE_OFFICIAL_TEST" or
            lock.get("lock_version") != 1 or
            lock.get("heldout_protocol", {}).get("modes") != ["base4bit", "adapter"] or
            lock.get("heldout_protocol", {}).get("population") != 900):
        raise ValueError("Unexpected experiment lock or test policy")
    expected_paths = {p.as_posix() for p in immutable_paths()}
    if set(lock.get("sha256", {})) != expected_paths:
        raise ValueError("Experiment lock file set differs from required files")
    current = fingerprint(immutable_paths())
    changes = [name for name in current if lock["sha256"].get(name) != current[name]]
    if changes:
        raise ValueError("Frozen protocol files changed: " + ", ".join(changes[:8]))
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "verify"))
    args = p.parse_args()
    if args.command == "freeze":
        if LOCK_PATH.exists():
            raise FileExistsError(f"Lock already exists: {LOCK_PATH}; will not overwrite")
        lock = make_lock()
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        # exclusive creation prevents accidental replacement
        with LOCK_PATH.open("x", encoding="utf-8") as f:
            json.dump(lock, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"Experiment locked: {LOCK_PATH} ({len(lock['sha256'])} file hashes)")
        print("Selected NF4+QLoRA adapter; official test not evaluated.")
    else:
        lock = verify_lock()
        print(f"Experiment lock VERIFIED ({len(lock['sha256'])} unchanged files)")


if __name__ == "__main__":
    main()
