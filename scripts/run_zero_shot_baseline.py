"""Run the pinned SmolLM3-3B instruct model as a zero-shot RAGTruth verifier.

Milestone B only: filtered VALIDATION, no fine-tuning, no test evaluation.
From project root: python scripts/run_zero_shot_baseline.py --preflight-only
"""
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import time

from baseline_core import (
    EXPECTED_FILTERED_COUNTS, aggregate_report, balanced_smoke, build_validation_rows,
    majority_reference, markdown_report, parse_prediction, read_jsonl_map,
    read_manifest, sha256_file, verify_manifest, verify_filter_transition,
)
from audit_ragtruth import MODEL_ID, TOKENIZER_REVISION, SYSTEM_PROMPT, format_qa_messages

MODEL_REVISION = TOKENIZER_REVISION
SCRIPT_VERSION = "milestone-b.2"


def load_inputs(args):
    manifest = read_manifest(args.manifest)
    responses = read_jsonl_map(args.responses, "id")
    sources = read_jsonl_map(args.sources, "source_id")
    with args.filter_summary.open(encoding="utf-8") as stream:
        filter_summary = json.load(stream)
    with args.audit_report.open(encoding="utf-8") as stream:
        audit_report = json.load(stream)
    hashes = {"response.jsonl": sha256_file(args.responses),
              "source_info.jsonl": sha256_file(args.sources)}
    check = verify_manifest(manifest, responses, sources, filter_summary, audit_report, hashes)
    if filter_summary.get("input_manifest_sha256") != sha256_file(args.unfiltered_manifest):
        raise ValueError("Original unfiltered manifest changed since overlap filtering")
    transition = verify_filter_transition(read_manifest(args.unfiltered_manifest), manifest, filter_summary)
    check["filter_transition"] = transition
    rows = build_validation_rows(manifest, responses, sources, quality=args.quality)
    n_full = len(rows)
    selected = balanced_smoke(rows, args.limit)
    reference = majority_reference(manifest, selected, args.quality)
    return check, manifest, selected, n_full, reference, hashes, audit_report


def build_prompts(rows, tokenizer, max_input_tokens):
    encoded_lengths = []
    prompts = []
    for row in rows:
        messages = format_qa_messages(row)
        # Same exact template/roles/prompt as Milestone A. NEVER expose gold label to model.
        prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True,
                                               return_dict=True, add_generation_prompt=True,
                                               enable_thinking=False)
        ids = prompt.get("input_ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
            raise ValueError(f"Invalid token IDs for {row['id']} (Transformers API change?)")
        length = len(ids)
        if length < 16 or length > max_input_tokens:
            raise ValueError(f"Input {row['id']} is {length} tokens, outside allowed [16, {max_input_tokens}]; "
                             "no automatic truncation permitted")
        encoded_lengths.append(length)
        prompts.append(messages[:-1])
    return prompts, encoded_lengths


def build_config(args, selected, n_full, raw_hashes, check):
    return {
        "script_version": SCRIPT_VERSION,
        "method": "greedy_generation_first_nonempty_line_case_insensitive_parser",
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "model_dtype": "bfloat16", "device": "cuda",
        "thinking_enabled": False, "do_sample": False,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "task": "response-level binary groundedness from RAGTruth spans",
        "prompt_system": SYSTEM_PROMPT,
        "quality_policy": args.quality, "split": "val",
        "full_validation_population": n_full,
        "sample_run": args.limit > 0 and len(selected) < n_full,
        "limit": args.limit, "selected_response_ids": [r["id"] for r in selected],
        "selected_model_and_gold_label_hidden_from_prompt": True,
        "input_checks": check,
        "files_sha256": {"manifest": sha256_file(args.manifest),
                         "unfiltered_manifest": sha256_file(args.unfiltered_manifest),
                         "filter_summary": sha256_file(args.filter_summary),
                         "audit_report": sha256_file(args.audit_report), **raw_hashes},
        "source_code_sha256": {"runner": sha256_file(Path(__file__)),
                               "baseline_core": sha256_file(Path(__file__).with_name("baseline_core.py")),
                               "audit_prompt_source": sha256_file(Path(__file__).with_name("audit_ragtruth.py"))},
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_previous(output_dir, config, resume):
    preds_path = output_dir / "predictions.jsonl"
    conf_path = output_dir / "run_config.json"
    if not preds_path.exists():
        if resume and conf_path.exists():
            with conf_path.open(encoding="utf-8") as f:
                saved = json.load(f)
            if saved != config:
                raise ValueError("Config/dataset/code changed since configuration was saved; refuse resume")
            return []  # interrupted after configuration was written but before first prediction
        if resume:
            raise ValueError("--resume specified but no predictions.jsonl or run_config.json exists")
        if conf_path.exists():
            raise ValueError("Output directory already has a run configuration; use a fresh directory")
        return []
    if not resume:
        raise ValueError("Predictions already exist; use --resume or a different --output-dir")
    with conf_path.open(encoding="utf-8") as f:
        previous_config = json.load(f)
    if previous_config != config:
        raise ValueError("Config/dataset/code changed since predictions were saved; refuse resume")
    result = []
    with preds_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                raise ValueError("Blank prediction record; cannot safely resume")
            result.append(json.loads(line))
    expected = config["selected_response_ids"]
    if [row["response_id"] for row in result] != expected[:len(result)]:
        raise ValueError("Saved predictions are not an ordered prefix of selected examples")
    if any(r["gold_label"] not in {"SUPPORTED", "UNSUPPORTED"} for r in result):
        raise ValueError("Corrupted saved gold labels")
    return result


def run_gpu(args, tokenizer, selected, prompts, config, majority):
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch required; do not attempt a 3B baseline on CPU. "
                           "Install CUDA-enabled torch in THIS project's .venv")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU/PyTorch combination lacks BF16 support; inspect CUDA installation")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = load_previous(output_dir, config, args.resume)
    if not existing:
        write_json(output_dir / "run_config.json", config)
    if len(existing) == len(selected):
        print("All predictions already present; rebuilding reports only")
    else:
        print(f"Loading {MODEL_ID}@{MODEL_REVISION[:12]} as BF16 on CUDA ...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        invalid_new = 0
        with (output_dir / "predictions.jsonl").open("a", encoding="utf-8") as f:
            for i, (row, messages) in enumerate(zip(selected, prompts), 1):
                if i <= len(existing):
                    continue
                encoded = tokenizer.apply_chat_template(
                    messages, tokenize=True, return_dict=True, return_tensors="pt",
                    add_generation_prompt=True, enable_thinking=False,
                )
                inputs = {k: v.to("cuda") for k, v in encoded.items() if k in {"input_ids", "attention_mask"}}
                input_len = inputs["input_ids"].shape[-1]
                if input_len > args.max_input_tokens or input_len < 16:
                    raise ValueError(f"Prompt token count changed for {row['id']}: {input_len}")
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                            do_sample=False, use_cache=True,
                                            pad_token_id=pad_token_id)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                new_ids = output[0, input_len:]
                answer = tokenizer.decode(new_ids, skip_special_tokens=True)
                prediction = {
                    "response_id": row["id"], "source_id": row["source_id"],
                    "generator": row["model"], "quality": row["quality"],
                    "gold_label": row["label"], "raw_generation": answer,
                    "predicted_label": parse_prediction(answer),
                    "input_tokens": int(input_len),
                    "output_tokens": int(new_ids.shape[-1]),
                    "latency_seconds": round(elapsed, 6),
                }
                f.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                f.flush()
                invalid_new += prediction["predicted_label"] == "INVALID"
                if i % (3 if config["sample_run"] else 25) == 0 or i == len(selected):
                    print(f"Completed {i}/{len(selected)}, invalid labels so far: "
                          f"{sum(r['predicted_label'] == 'INVALID' for r in existing) + invalid_new}", flush=True)
        print("Peak CUDA allocated:", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GiB")
        del model
        torch.cuda.empty_cache()
    with (output_dir / "predictions.jsonl").open(encoding="utf-8") as f:
        predictions = [json.loads(line) for line in f if line.strip()]
    if len(predictions) != len(selected):
        raise ValueError("Prediction count does not match selected rows")
    for row, pred in zip(selected, predictions):
        if (pred["response_id"], pred["source_id"], pred["gold_label"], pred["generator"]) != (
            row["id"], row["source_id"], row["label"], row["model"]
        ):
            raise ValueError(f"Saved prediction metadata mismatch for {row['id']}")
    report = aggregate_report(predictions, majority, sample_run=config["sample_run"],
                              bootstrap_reps=args.bootstrap_reps)
    report["configuration_file"] = "run_config.json"
    report["predictions_file"] = "predictions.jsonl"
    report["device_name"] = torch.cuda.get_device_name(0)
    report["torch_version"] = torch.__version__
    report["transformers_version"] = version("transformers")
    write_json(output_dir / "baseline_report.json", report)
    (output_dir / "baseline_report.md").write_text(markdown_report(report), encoding="utf-8")
    print(f"Finished: {output_dir / 'baseline_report.md'}")
    print(f"Accuracy={report['metrics']['accuracy']:.3f}; "
          f"Macro-F1={report['metrics']['macro_f1']:.3f}; "
          f"Unsupported recall={report['metrics']['by_label']['UNSUPPORTED']['recall']:.3f}; "
          f"Invalid={report['metrics']['invalid_count']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("results/milestone_a/qa_split_manifest_overlap_filtered.csv"))
    p.add_argument("--unfiltered-manifest", type=Path, default=Path("results/milestone_a/qa_split_manifest.csv"))
    p.add_argument("--filter-summary", type=Path, default=Path("results/milestone_a/overlap_filter_summary.json"))
    p.add_argument("--audit-report", type=Path, default=Path("results/milestone_a/audit_report.json"))
    p.add_argument("--responses", type=Path, default=Path("data/raw/ragtruth/response.jsonl"))
    p.add_argument("--sources", type=Path, default=Path("data/raw/ragtruth/source_info.jsonl"))
    p.add_argument("--quality", choices=("good", "all"), default="good")
    p.add_argument("--limit", type=int, default=0, help="Smoke-test examples; 0 means full validation")
    p.add_argument("--output-dir", type=Path, default=Path("results/milestone_b/zero_shot_val_good"))
    p.add_argument("--max-input-tokens", type=int, default=1152)
    p.add_argument("--max-new-tokens", type=int, default=12)
    p.add_argument("--bootstrap-reps", type=int, default=500)
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.limit < 0 or args.max_input_tokens < 32 or args.max_new_tokens < 1:
        p.error("--limit must be >=0, --max-input-tokens >=32, --max-new-tokens >=1")
    check, manifest, selected, full_n, majority, raw_hashes, audit_report = load_inputs(args)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=TOKENIZER_REVISION)
    prompts, lengths = build_prompts(selected, tokenizer, args.max_input_tokens)
    config = build_config(args, selected, full_n, raw_hashes, check)
    print(f"Validated filtered data: {check['counts_by_split']}")
    print(f"Selected {len(selected)} / {full_n} validation examples (quality={args.quality}); "
          f"max prompt tokens={max(lengths)}, min={min(lengths)}")
    if args.preflight_only:
        write_json(args.output_dir / "baseline_preflight.json", {
            "status": "PREFLIGHT_ONLY_NO_MODEL_LOADED", "configuration": config,
            "lengths": {"min": min(lengths), "max": max(lengths),
                        "mean": sum(lengths) / len(lengths)},
            "val_label_counts": dict(Counter(r["label"] for r in selected)),
            "val_generator_counts": dict(Counter(r["model"] for r in selected)),
            "majority_reference": majority,
        })
        print(f"Preflight PASS: {args.output_dir / 'baseline_preflight.json'}")
        return
    run_gpu(args, tokenizer, selected, prompts, config, majority)


if __name__ == "__main__":
    main()
