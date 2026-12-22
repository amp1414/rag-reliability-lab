"""Compare original BF16, 4-bit control, and LoRA on identical 729 validation IDs.

Paired source-cluster bootstrap; reports effect of quantization separately from
fine-tuning. No model inference, no test evaluation or relabeling.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from baseline_core import classification_metrics, sha256_file

EXPECTED_IDS = 729


def read_prediction_file(path: Path, mode: str) -> tuple[list[dict], dict]:
    if path.name != "predictions.jsonl":
        raise ValueError("Require predictions.jsonl from a completed experiment")
    directory = path.parent
    report_path, config_path = directory / "baseline_report.json", directory / "run_config.json"
    if not report_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("Both baseline_report.json and run_config.json are required")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    # Milestone B recorded the filter as `quality_policy`; Milestone C uses `quality`.
    # Validate each producer's exact schema rather than silently accepting a missing key.
    quality_key = "quality_policy" if mode == "bf16" else "quality"
    if (config.get("split") != "val" or config.get(quality_key) != "good"
            or config.get("sample_run") is not False):
        raise ValueError(
            f"{mode}: only a complete good-quality validation experiment is accepted "
            f"(split={config.get('split')!r}, {quality_key}={config.get(quality_key)!r}, "
            f"sample_run={config.get('sample_run')!r})"
        )
    if mode != "bf16" and config.get("mode") != mode:
        raise ValueError("Wrong quantization/adapter evaluation mode")
    if config.get("model_revision") != "b49c77130b3407155d9b83b404d9b28b5d1845ae":
        raise ValueError("Unexpected base model revision")
    if mode != "bf16":
        if config.get("parsing") != "first_nonempty_line_case_insensitive_exact_label_v1":
            raise ValueError("Quantized evaluation changed the parser protocol")
        if config.get("quantization", {}).get("type") != "nf4":
            raise ValueError("Quantized evaluation does not use NF4")
    if mode == "bf16" and (config.get("model_dtype") != "bfloat16" or config.get("model_revision") !=
                           "b49c77130b3407155d9b83b404d9b28b5d1845ae"):
        raise ValueError("Original BF16 checkpoint is unexpected")
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(records) != EXPECTED_IDS or len({r["response_id"] for r in records}) != EXPECTED_IDS:
        raise ValueError(f"Expected exactly {EXPECTED_IDS} unique validation predictions")
    if [r["response_id"] for r in records] != config.get("selected_response_ids"):
        raise ValueError("Run configuration selected IDs do not match prediction order")
    m = classification_metrics(records)
    if m["n"] != report.get("metrics", {}).get("n") or abs(m["macro_f1"]-report["metrics"]["macro_f1"]) > 1e-10:
        raise ValueError("Saved report does not match predictions")
    return records, {"predictions": str(path), "sha256": sha256_file(path),
                     "run_config_sha256": sha256_file(config_path), "mode": mode}


def assert_paired(experiments: dict[str, list[dict]]) -> None:
    values = list(experiments.values())
    reference = [(r["response_id"],r["source_id"],r["gold_label"],r["generator"])
                 for r in values[0]]
    for records in values[1:]:
        if reference != [(r["response_id"],r["source_id"],r["gold_label"],r["generator"])
                         for r in records]:
            raise ValueError("Experiment examples/source/gold/generator mismatch; cannot use paired comparison")
    if len({r["source_id"] for r in values[0]}) != 125:
        raise ValueError("Unexpected number of validation source clusters")


def paired_delta(a: list[dict], b: list[dict], *, metric: str) -> float:
    a_metrics = classification_metrics(a)
    b_metrics = classification_metrics(b)
    if metric == "macro_f1":
        return b_metrics["macro_f1"] - a_metrics["macro_f1"]
    if metric == "unsupported_recall":
        return (b_metrics["by_label"]["UNSUPPORTED"]["recall"] -
                a_metrics["by_label"]["UNSUPPORTED"]["recall"])
    if metric == "accuracy":
        return b_metrics["accuracy"] - a_metrics["accuracy"]
    raise ValueError("Unknown metric")


def paired_source_bootstrap(a: list[dict], b: list[dict], reps: int = 2000, seed: int = 42):
    if len(a) != len(b) or any((x["response_id"],x["source_id"],x["gold_label"]) !=
                               (y["response_id"],y["source_id"],y["gold_label"]) for x,y in zip(a,b)):
        raise ValueError("Predictions must be paired")
    groups: dict[str, list[int]] = defaultdict(list)
    for i,row in enumerate(a):
        groups[row["source_id"]].append(i)
    keys = sorted(groups)
    if reps < 20:
        raise ValueError("At least 20 resamples are required")
    rng = random.Random(seed)
    result = {}
    for name in ("macro_f1", "unsupported_recall", "accuracy"):
        result[name] = {"delta": paired_delta(a,b,metric=name), "resamples": []}
    for _ in range(reps):
        sampled_sources = rng.choices(keys, k=len(keys))
        indices = [i for sid in sampled_sources for i in groups[sid]]
        ar = [a[i] for i in indices]
        br = [b[i] for i in indices]
        for name in result:
            result[name]["resamples"].append(paired_delta(ar,br,metric=name))
    for name in result:
        sorted_values = sorted(result[name].pop("resamples"))
        result[name]["ci_95_percentile"] = [sorted_values[int(.025*(reps-1))],
                                             sorted_values[int(.975*(reps-1))]]
    return {"source_groups": len(keys), "repetitions": reps, "seed": seed,
            "interval_method": "paired source-cluster bootstrap percentile, exploratory", "results": result}


def compare(paths: dict[str, Path], output_dir: Path, reps: int):
    experiments = {}
    provenance = {}
    for mode,path in paths.items():
        experiments[mode], provenance[mode] = read_prediction_file(path, mode)
    assert_paired(experiments)
    contrasts = {
        "quantization_effect_nf4_minus_bf16": paired_source_bootstrap(
            experiments["bf16"], experiments["base4bit"], reps=reps),
        "training_effect_adapter_minus_nf4": paired_source_bootstrap(
            experiments["base4bit"], experiments["adapter"], reps=reps),
        "end_to_end_adapter_minus_bf16": paired_source_bootstrap(
            experiments["bf16"], experiments["adapter"], reps=reps),
    }
    metrics = {k: classification_metrics(v) for k,v in experiments.items()}
    report = {"status": "FULL_VALIDATION_PAIRED_COMPARISON", "official_test_used": False,
              "n": 729, "provenance": provenance, "metrics": metrics, "contrasts": contrasts,
              "decision_rule": "Primary: macro-F1, secondary: UNSUPPORTED recall, precision, invalid rate. "
                               "Quantized control separates model quantization from training effect. "
                               "Do not select a model based on the test set."}
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Comparison output already exists; choose fresh --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n",encoding="utf-8")
    lines = ["# Milestone C — Paired validation comparisons", "",
             "All three systems evaluated on the **same 729 good-quality QA validation responses**; official test untouched.",
             "", "| Metric | BF16 zero-shot | NF4 zero-shot control | NF4 + QLoRA |",
             "|---|---:|---:|---:|"]
    for name,extract in (
        ("Macro-F1", lambda m: m["macro_f1"]),
        ("Accuracy", lambda m: m["accuracy"]),
        ("UNSUPPORTED recall", lambda m: m["by_label"]["UNSUPPORTED"]["recall"]),
        ("UNSUPPORTED precision", lambda m: m["by_label"]["UNSUPPORTED"]["precision"]),
        ("Invalid-output rate", lambda m: m["invalid_rate"])):
        lines.append("| " + name + " | " + " | ".join(f"{extract(metrics[system]):.4f}" for system in
                         ("bf16", "base4bit", "adapter")) + " |")
    for key,label in (("quantization_effect_nf4_minus_bf16","NF4 quantization minus BF16"),
                      ("training_effect_adapter_minus_nf4","QLoRA training minus NF4 base"),
                      ("end_to_end_adapter_minus_bf16","QLoRA end-to-end minus BF16")):
        lines += ["", "## " + label, "", "| Metric | Delta | 95% paired bootstrap interval |",
                  "|---|---:|---:|"]
        for name,value in contrasts[key]["results"].items():
            lo,hi=value["ci_95_percentile"]
            lines.append(f"| {name} | {value['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += ["", "Bootstrap re-samples 125 independent evidence-source clusters with replacement. Intervals are exploratory, not proof of generalization."]
    (output_dir / "comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bf16", type=Path, default=Path("results/milestone_b/zero_shot_val_good/predictions.jsonl"))
    p.add_argument("--base4bit", type=Path, default=Path("results/milestone_c/zero_shot_nf4_val_good/predictions.jsonl"))
    p.add_argument("--adapter", type=Path, default=Path("results/milestone_c/adapter_natural_1epoch_val_good/predictions.jsonl"))
    p.add_argument("--output-dir", type=Path, default=Path("results/milestone_c/natural_1epoch_comparison"))
    p.add_argument("--bootstrap-reps", type=int, default=2000)
    args=p.parse_args()
    if args.bootstrap_reps < 20:
        p.error("--bootstrap-reps must be >=20")
    report=compare({"bf16": args.bf16,"base4bit": args.base4bit,"adapter": args.adapter},
                   args.output_dir,args.bootstrap_reps)
    c=report["contrasts"]["training_effect_adapter_minus_nf4"]["results"]["macro_f1"]
    print(f"Paired validation comparison saved to {args.output_dir / 'comparison.md'}")
    print(f"Training effect on macro-F1: {c['delta']:+.4f}, 95% interval {c['ci_95_percentile']}")


if __name__ == "__main__":
    main()
