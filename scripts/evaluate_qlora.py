"""Milestone C fixed validation inference for both 4-bit base and trained adapter.

Two controls on the same 729 GOOD-ONLY validation examples, exactly the
Milestone B prompt / greedy decoding / first-line parser. No test evaluation.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

from audit_ragtruth import MODEL_ID, SYSTEM_PROMPT, TOKENIZER_REVISION
from baseline_core import aggregate_report, markdown_report, parse_prediction, sha256_file
from run_zero_shot_baseline import build_prompts, load_inputs, load_previous, write_json

PARSER_POLICY = "first_nonempty_line_case_insensitive_exact_label_v1"


def sha256_adapter_files(adapter_dir: Path) -> dict[str, str]:
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No PEFT adapter config: {adapter_dir}")
    weights = [p for p in adapter_dir.iterdir() if p.name.startswith("adapter_model") and p.is_file()]
    if len(weights) != 1:
        raise ValueError("Expected exactly one PEFT adapter weights file")
    return {f.name: sha256_file(f) for f in [adapter_dir / "adapter_config.json", *weights]}


def validate_adapter(args, raw_hashes):
    if args.mode == "base4bit":
        if args.adapter_dir is not None:
            raise ValueError("Unadapted control cannot use an adapter")
        return None
    if args.adapter_dir is None:
        raise ValueError("--mode adapter requires --adapter-dir")
    adapter_dir = args.adapter_dir.resolve()
    parent = adapter_dir.parent
    report_path, conf_path = parent / "train_report.json", parent / "run_config.json"
    if not report_path.is_file() or not conf_path.is_file():
        raise FileNotFoundError("Require completed training report and run_config.json beside adapter_final")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    if report.get("status") != "FULL_TRAINED" or conf.get("smoke_only") is not False:
        raise ValueError("Only complete full-train adapters can be evaluated as research results")
    if conf.get("model_id") != MODEL_ID or conf.get("model_revision") != TOKENIZER_REVISION:
        raise ValueError("Adapter backbone checkpoint/revision mismatch")
    if conf.get("files_sha256", {}).get("manifest") != sha256_file(args.manifest):
        raise ValueError("Adapter was trained against a different manifest")
    if conf.get("files_sha256", {}).get("response.jsonl") != raw_hashes["response.jsonl"]:
        raise ValueError("Adapter was trained against different original responses")
    if conf.get("files_sha256", {}).get("source_info.jsonl") != raw_hashes["source_info.jsonl"]:
        raise ValueError("Adapter was trained against different original sources")
    if conf.get("thinking_enabled") is not False or conf.get("system_prompt") != SYSTEM_PROMPT:
        raise ValueError("Adapter prompt/training protocol differs from baseline")
    if report.get("run_config_sha256") != sha256_file(conf_path):
        raise ValueError("Training provenance JSON changed")
    adapter_files = sha256_adapter_files(adapter_dir)
    return {"adapter_dir": str(adapter_dir), "files_sha256": adapter_files,
            "training_config_sha256": sha256_file(conf_path),
            "training_report_sha256": sha256_file(report_path)}


def make_eval_config(args, selected, n_full, check, raw_hashes, adapter):
    return {
        "protocol": "milestone-c-fixed-validation-v1",
        "mode": args.mode, "backbone_quantized_4bit": True, "adapter": adapter,
        "model_id": MODEL_ID, "model_revision": TOKENIZER_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "quantization": {"bits": 4, "type": "nf4", "double_quant": True, "compute_dtype": "bfloat16"},
        "split": "val", "quality": "good", "test_used": False,
        "system_prompt": SYSTEM_PROMPT, "enable_thinking": False,
        "generation": {"do_sample": False, "max_new_tokens": 12},
        "parsing": PARSER_POLICY,
        "max_input_tokens": 1152,
        "full_population": n_full, "sample_run": bool(args.limit and len(selected) < n_full),
        "selected_response_ids": [r["id"] for r in selected],
        "data_check": check,
        "files_sha256": {"manifest": sha256_file(args.manifest),
                         "unfiltered_manifest": sha256_file(args.unfiltered_manifest),
                         "filter_summary": sha256_file(args.filter_summary),
                         "audit_report": sha256_file(args.audit_report), **raw_hashes},
        "code_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in (
            "evaluate_qlora.py", "run_zero_shot_baseline.py", "baseline_core.py", "audit_ragtruth.py")},
        "package_versions": {name: version(name) for name in
                             ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
    }


def evaluate(args, tokenizer, prompts, selected, config, majority):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("NVIDIA CUDA + BF16 required")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    existing = load_previous(out, config, args.resume)
    if not existing:
        write_json(out / "run_config.json", config)
    if len(existing) < len(selected):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        print(f"Loading {args.mode}: 4-bit NF4 {MODEL_ID}@{TOKENIZER_REVISION[:12]}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=TOKENIZER_REVISION, dtype=torch.bfloat16,
            device_map={"": 0}, quantization_config=quant,
            attn_implementation="sdpa")
        if args.mode == "adapter":
            model = PeftModel.from_pretrained(model, args.adapter_dir, is_trainable=False)
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if pad_id is None:
            raise ValueError("Tokenizer has no pad/EOS ID")
        with (out / "predictions.jsonl").open("a", encoding="utf-8") as f:
            for i, (row, prompt) in enumerate(zip(selected, prompts), 1):
                if i <= len(existing):
                    continue
                encoded = tokenizer.apply_chat_template(
                    prompt, tokenize=True, return_dict=True, return_tensors="pt",
                    add_generation_prompt=True, enable_thinking=False)
                inputs = {k: v.to("cuda") for k,v in encoded.items() if k in ("input_ids", "attention_mask")}
                length = inputs["input_ids"].shape[-1]
                if length > 1152 or length < 16:
                    raise ValueError("Invalid sequence length; never truncate")
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=12, do_sample=False,
                                            use_cache=True, pad_token_id=pad_id)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                new = output[0, length:]
                raw = tokenizer.decode(new, skip_special_tokens=True)
                result = {"response_id": row["id"], "source_id": row["source_id"],
                          "generator": row["model"], "quality": row["quality"],
                          "gold_label": row["label"], "raw_generation": raw,
                          "predicted_label": parse_prediction(raw),
                          "input_tokens": int(length), "output_tokens": int(new.shape[-1]),
                          "latency_seconds": round(elapsed, 6)}
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                if i % 25 == 0 or i == len(selected):
                    print(f"Completed {i}/{len(selected)}", flush=True)
        print(f"Peak GPU allocated: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
        del model
        torch.cuda.empty_cache()
    predictions = [json.loads(line) for line in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(predictions) != len(selected):
        raise ValueError("Missing evaluated examples")
    for row, p in zip(selected, predictions):
        if (p["response_id"], p["source_id"], p["gold_label"], p["generator"]) != (
            row["id"], row["source_id"], row["label"], row["model"]):
            raise ValueError("Cached predictions do not correspond to validation rows")
    report = aggregate_report(predictions, majority, sample_run=config["sample_run"], bootstrap_reps=500)
    report["status"] = ("SMOKE_" if config["sample_run"] else "FULL_VALIDATION_") + args.mode.upper()
    report["interpretation"] = (f"{args.mode}: 4-bit NF4 checkpoint. Same original Milestone B validation examples, "
                                "prompt/greedy decoding, and first-line parser; invalid counts as error. "
                                "Official test untouched. Adapter mode changes LoRA weights only; "
                                "base4bit mode is a quantization control.")
    report["configuration_file"] = "run_config.json"
    report["predictions_file"] = "predictions.jsonl"
    report["torch_version"] = torch.__version__
    report["transformers_version"] = version("transformers")
    report["device_name"] = torch.cuda.get_device_name(0)
    write_json(out / "baseline_report.json", report)
    markdown = markdown_report(report).replace("# SmolLM3-3B zero-shot groundedness baseline",
                                              f"# SmolLM3-3B Milestone C — {args.mode} validation")
    (out / "baseline_report.md").write_text(markdown, encoding="utf-8")
    m = report["metrics"]
    print(f"Done {args.mode}: macro-F1={m['macro_f1']:.3f}, unsupported recall={m['by_label']['UNSUPPORTED']['recall']:.3f}, invalid={m['invalid_count']}/{m['n']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("base4bit", "adapter"), required=True)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("results/milestone_a/qa_split_manifest_overlap_filtered.csv"))
    parser.add_argument("--unfiltered-manifest", type=Path, default=Path("results/milestone_a/qa_split_manifest.csv"))
    parser.add_argument("--filter-summary", type=Path, default=Path("results/milestone_a/overlap_filter_summary.json"))
    parser.add_argument("--audit-report", type=Path, default=Path("results/milestone_a/audit_report.json"))
    parser.add_argument("--responses", type=Path, default=Path("data/raw/ragtruth/response.jsonl"))
    parser.add_argument("--sources", type=Path, default=Path("data/raw/ragtruth/source_info.jsonl"))
    parser.add_argument("--quality", choices=("good",), default="good")
    parser.add_argument("--limit", type=int, default=0, help="Only for smoke; default 0=all 729")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.limit < 0 or (args.limit != 0 and args.limit != 12):
        parser.error("Only --limit 12 smoke or full validation (0) supported")
    if args.output_dir is None:
        name = "zero_shot_nf4" if args.mode == "base4bit" else "adapter_natural_1epoch"
        args.output_dir = Path(f"results/milestone_c/{name}{'_smoke12' if args.limit else '_val_good'}")
    check, manifest, selected, n_full, majority, raw_hashes, _ = load_inputs(args)
    if n_full != 729:
        raise ValueError("Unexpected validation population")
    adapter = validate_adapter(args, raw_hashes)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=TOKENIZER_REVISION)
    prompts, lengths = build_prompts(selected, tokenizer, 1152)
    config = make_eval_config(args, selected, n_full, check, raw_hashes, adapter)
    print(f"Validated {len(selected)}/{n_full} validation inputs, lengths {min(lengths)}-{max(lengths)}", flush=True)
    if args.preflight_only:
        write_json(args.output_dir / "eval_preflight.json", {"status": "PASS_NO_MODEL_RUN", "run_config": config})
        return
    evaluate(args, tokenizer, prompts, selected, config, majority)


if __name__ == "__main__":
    main()
