"""ONE-TIME fixed official RAGTruth QA test for frozen NF4 base and NF4+QLoRA.

Only execute after Milestone D model lock, validation error audit, and preflight.
No test-driven prompt/model selection or deletion of failed examples is allowed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import time

from audit_ragtruth import MODEL_ID, SYSTEM_PROMPT, TOKENIZER_REVISION, format_qa_messages
from baseline_core import (
    classification_metrics, grouped_bootstrap, parse_prediction,
    read_jsonl_map, read_manifest, sha256_file, verify_filter_transition, verify_manifest,
)
from compare_qlora import paired_source_bootstrap
from evaluate_qlora import validate_adapter
from freeze_qa_protocol import LOCK_PATH, ADAPTER_DIR, verify_lock
from run_zero_shot_baseline import build_prompts, load_previous, write_json

N_TEST = 900
N_SOURCES = 150
MAX_INPUT = 1152
MAX_NEW = 12
PRE_FILE = Path("results/milestone_d/heldout_preflight.json")
OUT_ROOT = Path("results/milestone_d/heldout_test")

DATA = {
    "manifest": Path("results/milestone_a/qa_split_manifest_overlap_filtered.csv"),
    "unfiltered_manifest": Path("results/milestone_a/qa_split_manifest.csv"),
    "filter_summary": Path("results/milestone_a/overlap_filter_summary.json"),
    "audit_report": Path("results/milestone_a/audit_report.json"),
    "responses": Path("data/raw/ragtruth/response.jsonl"),
    "sources": Path("data/raw/ragtruth/source_info.jsonl"),
}


def load_test_rows() -> tuple[list[dict], dict, dict]:
    manifest = read_manifest(DATA["manifest"])
    responses = read_jsonl_map(DATA["responses"], "id")
    sources = read_jsonl_map(DATA["sources"], "source_id")
    summary = json.loads(DATA["filter_summary"].read_text(encoding="utf-8"))
    audit = json.loads(DATA["audit_report"].read_text(encoding="utf-8"))
    hashes = {"response.jsonl": sha256_file(DATA["responses"]),
              "source_info.jsonl": sha256_file(DATA["sources"])}
    verify_manifest(manifest, responses, sources, summary, audit, hashes)
    if summary.get("input_manifest_sha256") != sha256_file(DATA["unfiltered_manifest"]):
        raise ValueError("Unfiltered manifest changed")
    verify_filter_transition(read_manifest(DATA["unfiltered_manifest"]), manifest, summary)
    test_manifest = [m for m in manifest if m["split"] == "test"]
    if (len(test_manifest) != N_TEST or
            len({m["id"] for m in test_manifest}) != N_TEST or
            len({m["source_id"] for m in test_manifest}) != N_SOURCES or
            any(m["official_split"] != "test" for m in test_manifest)):
        raise ValueError("Original unmodified official QA test population required")
    rows = []
    for m in test_manifest:
        r, s = responses[m["id"]], sources[m["source_id"]]
        info = s["source_info"]
        if (r["split"] != "test" or s["task_type"] != "QA" or
                any(not isinstance(t, str) or not t.strip()
                    for t in (info["question"], info["passages"], r["response"]))):
            raise ValueError(f"Invalid test data at {m['id']}; never silently drop examples")
        rows.append({"id": m["id"], "source_id": m["source_id"],
                     "model": m["model"], "quality": m["quality"],
                     "label": m["label"], "question": info["question"],
                     "context": info["passages"], "answer": r["response"]})
    rows.sort(key=lambda r: (r["source_id"], r["model"], r["id"]))
    return rows, hashes, {name: sha256_file(path) for name,path in DATA.items()}


def verify_preflight(lock_hash: str, lengths: list[int], ids: list[str]) -> dict:
    if not PRE_FILE.is_file():
        raise FileNotFoundError("Run --preflight-only BEFORE official test inference")
    pre = json.loads(PRE_FILE.read_text(encoding="utf-8"))
    if (pre.get("status") != "PASS_NO_INFERENCE" or
            pre.get("experiment_lock_sha256") != lock_hash or
            pre.get("n") != N_TEST or pre.get("source_groups") != N_SOURCES or
            pre.get("max_tokens") != max(lengths) or pre.get("min_tokens") != min(lengths) or
            pre.get("ordered_ids_sha256") != _ids_hash(ids)):
        raise ValueError("Heldout preflight provenance mismatch")
    return pre


def _ids_hash(ids: list[str]) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def make_config(mode: str, rows: list[dict], lock_hash: str, input_hashes: dict, adapter: dict | None):
    return {
        "protocol": "milestone-d-locked-original-qa-test-v1",
        "mode": mode, "official_test": True, "split": "test", "quality": "all",
        "n": N_TEST, "source_groups": N_SOURCES, "sample_run": False,
        "model_id": MODEL_ID, "model_revision": TOKENIZER_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION, "quantized_4bit": True,
        "quantization": {"bits": 4, "type": "nf4", "double_quant": True, "compute_dtype": "bfloat16"},
        "adapter": adapter, "system_prompt": SYSTEM_PROMPT, "enable_thinking": False,
        "generation": {"do_sample": False, "use_cache": True, "max_new_tokens": MAX_NEW},
        "parsing": "first_nonempty_line_case_insensitive_exact_label_v1",
        "max_input_tokens": MAX_INPUT, "truncate": False, "invalid_counts_as_error": True,
        "experiment_lock_sha256": lock_hash,
        "selected_response_ids": [r["id"] for r in rows],
        "files_sha256": input_hashes,
        "heldout_runner_sha256": sha256_file(Path(__file__)),
        "package_versions": {name: version(name) for name in
                             ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
    }


def make_report(predictions: list[dict], mode: str) -> dict:
    metrics = classification_metrics(predictions)
    by_gen = {gen: classification_metrics([p for p in predictions if p["generator"] == gen])
              for gen in sorted({p["generator"] for p in predictions})}
    by_quality = {q: classification_metrics([p for p in predictions if p["quality"] == q])
                  for q in sorted({p["quality"] for p in predictions})}
    strict = sum(r["raw_generation"].strip() in ("SUPPORTED", "UNSUPPORTED") for r in predictions)
    return {"status": "FULL_OFFICIAL_TEST", "mode": mode, "n": len(predictions),
            "source_groups": len({p["source_id"] for p in predictions}),
            "metrics": metrics, "generator_metrics": by_gen, "quality_metrics": by_quality,
            "whole_response_exact_label_rate": strict / len(predictions),
            "source_cluster_bootstrap": grouped_bootstrap(predictions, seed=42, reps=2000),
            "latency": {"mean_seconds": statistics.mean(p["latency_seconds"] for p in predictions),
                        "median_seconds": statistics.median(p["latency_seconds"] for p in predictions)},
            "interpretation": "Frozen original 900 official QA test answers, all quality categories. "
                "No examples truncated or dropped. Invalid label outputs counted as errors. "
                "No test-based model selection or threshold tuning permitted."}


def write_report_md(path: Path, report: dict) -> None:
    m = report["metrics"]
    u = m["by_label"]["UNSUPPORTED"]
    lines = [f"# Official held-out QA test — {report['mode']}", "",
             f"Original RAGTruth QA test, all {report['n']} responses; {report['source_groups']} evidence sources.", "",
             "| Metric | Result |", "|---|---:|",
             f"| Macro-F1 | {m['macro_f1']:.4f} |",
             f"| Accuracy | {m['accuracy']:.4f} |",
             f"| UNSUPPORTED recall | {u['recall']:.4f} |",
             f"| UNSUPPORTED precision | {u['precision']:.4f} |",
             f"| Invalid predictions | {m['invalid_count']} |", "",
             "## By answer-generating model", "",
             "| Generator | N | Macro-F1 | UNSUPPORTED recall |", "|---|---:|---:|---:|"]
    for gen, gm in report["generator_metrics"].items():
        lines.append(f"| {gen} | {gm['n']} | {gm['macro_f1']:.4f} | "
                     f"{gm['by_label']['UNSUPPORTED']['recall']:.4f} |")
    lines += ["", "## By original annotation quality", "", "| Quality | N | Macro-F1 |", "|---|---:|---:|"]
    for quality, qm in report["quality_metrics"].items():
        lines.append(f"| {quality} | {qm['n']} | {qm['macro_f1']:.4f} |")
    lines += ["", "All 900 labels are from original RAGTruth annotations. The model input excludes gold labels.",
              "This is a held-out evaluation, not an estimate of performance on other datasets."]
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


def inference(mode: str, rows: list[dict], prompts: list[list], config: dict, resume: bool) -> None:
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 required")
    out = OUT_ROOT / mode
    out.mkdir(parents=True, exist_ok=True)
    previous = load_previous(out, config, resume)
    if not (out / "run_config.json").exists():
        write_json(out / "run_config.json", config)
    if len(previous) < len(rows):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=TOKENIZER_REVISION, dtype=torch.bfloat16,
            device_map={"": 0}, quantization_config=quant, attn_implementation="sdpa")
        if mode == "adapter":
            model = PeftModel.from_pretrained(model, ADAPTER_DIR, is_trainable=False)
        model.eval()
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=TOKENIZER_REVISION)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        torch.cuda.reset_peak_memory_stats()
        with (out / "predictions.jsonl").open("a", encoding="utf-8") as f:
            for i, (r, prompt) in enumerate(zip(rows, prompts), 1):
                if i <= len(previous):
                    continue
                encoded = tokenizer.apply_chat_template(prompt, tokenize=True, return_dict=True,
                      return_tensors="pt", add_generation_prompt=True, enable_thinking=False)
                inputs = {key: value.to("cuda") for key, value in encoded.items()
                          if key in ("input_ids", "attention_mask")}
                n = int(inputs["input_ids"].shape[-1])
                if n < 16 or n > MAX_INPUT:
                    raise RuntimeError("Refuse changed input length/truncation")
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False,
                                            use_cache=True, pad_token_id=pad)
                torch.cuda.synchronize()
                tokens = output[0, n:]
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                record = {"response_id": r["id"], "source_id": r["source_id"],
                          "generator": r["model"], "quality": r["quality"],
                          "gold_label": r["label"], "raw_generation": text,
                          "predicted_label": parse_prediction(text), "input_tokens": n,
                          "output_tokens": int(tokens.shape[-1]),
                          "latency_seconds": round(time.perf_counter() - start, 6)}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                if i % 25 == 0 or i == len(rows):
                    print(f"{mode}: {i}/{len(rows)}", flush=True)
        print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
        del model
        torch.cuda.empty_cache()
    records = [json.loads(x) for x in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(records) != N_TEST:
        raise ValueError("Missing original official test predictions")
    if [(r["response_id"], r["source_id"],r["gold_label"],r["generator"],r["quality"]) for r in records] != [
        (r["id"],r["source_id"],r["label"],r["model"],r["quality"]) for r in rows]:
        raise ValueError("Saved predictions mismatched test population")
    report = make_report(records, mode)
    write_json(out / "test_report.json", report)
    write_report_md(out / "test_report.md", report)
    print(f"Completed locked heldout {mode}: macro-F1={report['metrics']['macro_f1']:.4f}; "
          f"UNSUPPORTED recall={report['metrics']['by_label']['UNSUPPORTED']['recall']:.4f}")


def read_complete(mode: str, lock_hash: str) -> list[dict]:
    out = OUT_ROOT / mode
    conf_path, report_path, pred_path = out / "run_config.json", out / "test_report.json", out / "predictions.jsonl"
    for f in (conf_path, report_path, pred_path):
        if not f.is_file():
            raise FileNotFoundError(f"Heldout {mode} incomplete: {f}")
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    if (conf.get("protocol") != "milestone-d-locked-original-qa-test-v1" or
            conf.get("mode") != mode or conf.get("experiment_lock_sha256") != lock_hash or
            conf.get("n") != N_TEST or conf.get("split") != "test" or conf.get("quality") != "all" or
            conf.get("sample_run") is not False):
        raise ValueError("Heldout run has unexpected configuration")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = [json.loads(x) for x in pred_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if (len(records) != N_TEST or len({x["response_id"] for x in records}) != N_TEST or
            [r["response_id"] for r in records] != conf.get("selected_response_ids") or
            len({x["source_id"] for x in records}) != N_SOURCES):
        raise ValueError("Incomplete or mismatched test predictions")
    cm = classification_metrics(records)
    if (cm["macro_f1"] != report["metrics"]["macro_f1"] or
            report["status"] != "FULL_OFFICIAL_TEST"):
        raise ValueError("Stored test report does not match original predictions")
    return records


def finish_test(lock_hash: str) -> None:
    a, b = read_complete("base4bit", lock_hash), read_complete("adapter", lock_hash)
    ref = [(r["response_id"],r["source_id"],r["gold_label"],r["generator"],r["quality"]) for r in a]
    if ref != [(r["response_id"],r["source_id"],r["gold_label"],r["generator"],r["quality"]) for r in b]:
        raise ValueError("Test predictions from models are not on the same 900 original answers")
    if len({r["source_id"] for r in a}) != N_SOURCES:
        raise ValueError("Expected 150 independent test sources")
    target = OUT_ROOT / "final_comparison"
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Final held-out comparison already exists; never overwrite test result")
    original, _, _ = load_test_rows()
    expected = [(r["id"],r["source_id"],r["label"],r["model"],r["quality"]) for r in original]
    if ref != expected:
        raise ValueError("Final test results do not match the original audited 900 QA rows")
    train_effect = paired_source_bootstrap(a, b, reps=2000, seed=42)
    metrics = {"base4bit": classification_metrics(a), "adapter": classification_metrics(b)}
    majority = [{"gold_label": r["gold_label"], "predicted_label": "SUPPORTED"} for r in a]
    report = {
        "status": "FINAL_HELDOUT_EVALUATION_FROZEN_MODELS", "population": N_TEST,
        "source_groups": N_SOURCES, "experiment_lock_sha256": lock_hash,
        "metrics": metrics, "training_majority_reference": classification_metrics(majority),
        "paired_training_effect": train_effect,
        "limitation": "One RAGTruth QA split; original labels including quality flags; "
                      "model selection was frozen on validation. No general-world guarantee.",
    }
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "final_test_comparison.json", report)
    lines = ["# Final official held-out RAGTruth QA evaluation", "",
             "Frozen models. **Original 900 examples**, 150 source groups, all annotation quality statuses.", "",
             "| Metric | 4-bit zero-shot | NF4 + QLoRA | Training delta |", "|---|---:|---:|---:|"]
    for key, fn in (
        ("Macro-F1", lambda m: m["macro_f1"]),
        ("Accuracy", lambda m: m["accuracy"]),
        ("UNSUPPORTED recall", lambda m: m["by_label"]["UNSUPPORTED"]["recall"]),
        ("UNSUPPORTED precision", lambda m: m["by_label"]["UNSUPPORTED"]["precision"]),
        ("Invalid rate", lambda m: m["invalid_rate"]),
    ):
        x,y = fn(metrics["base4bit"]),fn(metrics["adapter"])
        lines.append(f"| {key} | {x:.4f} | {y:.4f} | {y-x:+.4f} |")
    lines += ["", "## Paired source-cluster bootstrap (2,000 samples, seed 42)", "",
              "| Metric | Delta | 95% percentile interval |", "|---|---:|---:|"]
    for name, d in train_effect["results"].items():
        low, high = d["ci_95_percentile"]
        lines.append(f"| {name} | {d['delta']:+.4f} | [{low:+.4f}, {high:+.4f}] |")
    lines += ["", "## Always-SUPPORTED reference", "",
              f"Macro-F1: {report['training_majority_reference']['macro_f1']:.4f}", "",
              "Exploratory intervals reflect sampling over 150 evidence sources, not cross-domain guarantees.",
              "No refitting, threshold changes, or test-based model selection are permitted after this evaluation."]
    (target / "final_test_comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("Final held-out comparison:", target / "final_test_comparison.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("base4bit", "adapter", "compare"))
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    lock = verify_lock()
    lock_hash = sha256_file(LOCK_PATH)
    protocol = lock["heldout_protocol"]
    if (protocol["max_input_tokens"] != MAX_INPUT or protocol["max_new_tokens"] != MAX_NEW or
            protocol["model_revision"] != TOKENIZER_REVISION or
            protocol["modes"] != ["base4bit", "adapter"]):
        raise ValueError("Frozen heldout protocol does not match evaluator code")
    for name, expected in lock["package_versions_at_freeze"].items():
        if expected != "not available in freeze environment" and version(name) != expected:
            raise ValueError(f"Library version changed after experiment lock: {name} "
                             f"{expected} -> {version(name)}")
    if args.mode == "compare":
        if args.preflight_only or args.resume:
            p.error("--mode compare cannot be combined with --preflight-only or --resume")
        finish_test(lock_hash)
        return
    if not args.preflight_only and args.mode is None:
        p.error("Choose --mode base4bit or --mode adapter")
    if args.preflight_only and (args.mode is not None or args.resume):
        p.error("--preflight-only does not accept --mode/--resume")
    rows, raw_hashes, hashes = load_test_rows()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=TOKENIZER_REVISION)
    prompts, lengths = build_prompts(rows, tokenizer, MAX_INPUT)
    if args.preflight_only:
        pre = {"status": "PASS_NO_INFERENCE", "experiment_lock_sha256": lock_hash,
               "n": len(rows), "source_groups": len({r["source_id"] for r in rows}),
               "min_tokens": min(lengths), "max_tokens": max(lengths),
               "ordered_ids_sha256": _ids_hash([r["id"] for r in rows]),
               "official_test_predictions_produced": False,
               "note": "Input integrity/length only; no gold-label metrics or model inference."}
        if PRE_FILE.exists():
            if json.loads(PRE_FILE.read_text(encoding="utf-8")) != pre:
                raise FileExistsError("Existing heldout preflight differs; do not overwrite")
        else:
            write_json(PRE_FILE, pre)
        print(f"Heldout preflight PASS: 900/900, 150 sources; {min(lengths)}-{max(lengths)} tokens; no inference")
        return
    verify_preflight(lock_hash, lengths, [r["id"] for r in rows])
    if args.mode == "adapter":
        adapter = validate_adapter(argparse.Namespace(mode="adapter", adapter_dir=ADAPTER_DIR,
            manifest=DATA["manifest"]), raw_hashes)
    else:
        adapter = None
    conf = make_config(args.mode, rows, lock_hash, hashes, adapter)
    inference(args.mode, rows, prompts, conf, args.resume)


if __name__ == "__main__":
    main()
