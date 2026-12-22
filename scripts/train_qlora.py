"""Milestone C natural-prior QLoRA SFT on filtered, GOOD-ONLY RAGTruth QA train.

Run --preflight-only first. --smoke trains 2 optimizer steps on 24 train examples.
A full run trains one epoch on all 4,122 good train responses. Official test
and validation labels are NEVER used for training, adapters, or early stopping.
"""
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import platform
import random

from audit_ragtruth import MODEL_ID, SYSTEM_PROMPT, TOKENIZER_REVISION
from baseline_core import read_jsonl_map, read_manifest, sha256_file
from finetune_core import (
    collate_label_only, encode_label_example, small_training_sample,
    training_rows, validate_encoded,
)
from run_zero_shot_baseline import load_inputs

REVISION = TOKENIZER_REVISION
PROTOCOL = "milestone-c-natural-prior-qlora-v1"
MAX_LENGTH = 1152
SEED = 42
SMOKE_N = 24
LR = 2e-4
RANK = 8
ALPHA = 16
DROPOUT = 0.05
GRAD_ACC = 8
EPOCHS = 1.0


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def select_data(args):
    # Exactly the same provenance gates as the completed zero-shot run.
    args.limit = 0
    args.quality = "good"
    check, manifest, validation_rows, full_val, _, raw_hashes, _ = load_inputs(args)
    if full_val != 729:
        raise ValueError(f"Expected 729 validation examples after good-only filtering; got {full_val}")
    responses = read_jsonl_map(args.responses, "id")
    sources = read_jsonl_map(args.sources, "source_id")
    full_train = training_rows(manifest, responses, sources)
    assert len(full_train) == 4122
    selected = small_training_sample(full_train, SMOKE_N) if args.smoke else full_train
    # Defensive separation: source is a shared question/evidence group.
    val_sources = {row["source_id"] for row in validation_rows}
    if {r["source_id"] for r in selected} & val_sources:
        raise ValueError("Training/validation source overlap")
    return selected, check, raw_hashes, full_val


def build_run_config(args, selected, token_summary, data_check, raw_hashes):
    file_hashes = {"manifest": sha256_file(args.manifest),
                   "unfiltered_manifest": sha256_file(args.unfiltered_manifest),
                   "filter_summary": sha256_file(args.filter_summary),
                   "audit_report": sha256_file(args.audit_report), **raw_hashes}
    code_hashes = {name: sha256_file(Path(__file__).with_name(name)) for name in (
        "train_qlora.py", "finetune_core.py", "audit_ragtruth.py", "baseline_core.py",
        "run_zero_shot_baseline.py")}
    packages = {name: version(name) for name in
                ("torch", "transformers", "peft", "bitsandbytes", "accelerate")}
    return {
        "protocol": PROTOCOL,
        "model_id": MODEL_ID,
        "model_revision": REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "split": "train", "quality": "good", "label_policy": "any_span_unsupported",
        "primary_evaluation": "same 729 validation examples as Milestone B (separate evaluator)",
        "official_test_used": False, "validation_used_for_training": False,
        "training_distribution": "natural; no weights/resampling",
        "system_prompt": SYSTEM_PROMPT,
        "thinking_enabled": False,
        "tokenizer_chat_template": "same format_qa_messages as milestones A/B",
        "completion_only_loss": True, "truncate": False, "packing": False,
        "max_sequence_length": MAX_LENGTH,
        "quantization": {"bits": 4, "type": "nf4", "double_quant": True, "compute_dtype": "bfloat16"},
        "lora": {"r": RANK, "alpha": ALPHA, "dropout": DROPOUT, "target_modules": "all-linear", "bias": "none"},
        "training": {"epochs": EPOCHS, "max_steps": (2 if args.smoke else -1),
                     "physical_batch": 1, "gradient_accumulation": GRAD_ACC,
                     "optimizer": "adamw_torch", "learning_rate": LR, "scheduler": "cosine",
                     "warmup_steps": 0.03, "gradient_checkpointing": True,
                     "bf16": True, "seed": SEED},
        "smoke_only": args.smoke, "selected_ids": [r["id"] for r in selected],
        "token_summary": token_summary, "data_check": data_check,
        "files_sha256": file_hashes, "code_sha256": code_hashes,
        "package_versions": packages, "python": platform.python_version(),
    }


def training_arguments_kwargs(out: Path, smoke: bool) -> dict:
    """Transformers v5-compatible Trainer configuration, with no implicit fallbacks.

    In Transformers v5, warmup_steps=0.03 means 3% of total steps; this
    preserves the originally planned warmup_ratio=0.03 semantics.
    """
    return dict(
        output_dir=str(out),
        per_device_train_batch_size=1, gradient_accumulation_steps=GRAD_ACC,
        num_train_epochs=EPOCHS, max_steps=2 if smoke else -1,
        learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=0.03,
        optim="adamw_torch", bf16=True, fp16=False, max_grad_norm=0.3,
        logging_steps=1 if smoke else 20, logging_strategy="steps",
        save_strategy="steps", save_steps=2 if smoke else 100,
        save_total_limit=2, dataloader_num_workers=0,
        remove_unused_columns=False, report_to="none", seed=SEED, data_seed=SEED,
        gradient_checkpointing=False,  # prepare_model_for_kbit_training enables it.
        disable_tqdm=False,
    )


def make_training_arguments(out: Path, smoke: bool, training_args_cls):
    """Fail fast on incompatible HF APIs, before allocating 3B model weights."""
    kwargs = training_arguments_kwargs(out, smoke)
    signature = inspect.signature(training_args_cls)
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        unsupported = sorted(set(kwargs) - set(signature.parameters))
        if unsupported:
            raise RuntimeError(
                "Installed transformers TrainingArguments API rejected fields "
                f"{unsupported}. Stop; update the explicit config, not silent filtering."
            )
    return training_args_cls(**kwargs)


def train(args, encoded, tokenizer, config):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("NVIDIA CUDA + BF16 required; no silent CPU fallback")
    if torch.cuda.get_device_properties(0).total_memory < 7 * 2**30:
        raise RuntimeError("This profile targets an >=8 GiB CUDA GPU")
    out = args.output_dir
    conf = out / "run_config.json"
    checkpoint = None
    if args.resume:
        if not conf.exists():
            raise FileNotFoundError("Cannot resume without run_config.json")
        old = json.loads(conf.read_text(encoding="utf-8"))
        if old != config:
            raise ValueError("Source, configuration or package changed: refuse resume")
        checkpoint = get_last_checkpoint(str(out))
        if checkpoint is None:
            raise ValueError("Cannot resume: no Trainer checkpoint saved")
        if (out / "train_report.json").exists():
            raise ValueError("Run is already complete; do not resume it")
    else:
        if conf.exists() or (out.exists() and any(p.name != "preflight.json" for p in out.iterdir())):
            raise FileExistsError(f"Existing run directory {out}. Use a fresh output path or --resume")

    # Construct and validate training arguments BEFORE downloading/loading weights
    # or creating a new run_config.json. This prevents stale run directories on
    # TrainingArguments API failures, such as the removed v5 fields.
    training_args = make_training_arguments(out, args.smoke, TrainingArguments)
    if not args.resume:
        out.mkdir(parents=True, exist_ok=True)
        write_json(conf, config)

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.empty_cache()
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    print(f"Loading 4-bit NF4 {MODEL_ID}@{REVISION[:12]} ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=quant_config, attn_implementation="sdpa")
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_config = LoraConfig(
        r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT,
        target_modules="all-linear", bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, peft_config)
    trainable, total = model.get_nb_trainable_parameters()
    if trainable <= 0 or trainable >= total / 5:
        raise RuntimeError(f"Unexpected parameter-efficient training share {trainable}/{total}")
    print(f"Trainable parameters: {trainable:,}/{total:,} ({100*trainable/total:.3f}%)", flush=True)

    class TokenDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(encoded)
        def __getitem__(self, idx):
            return {k: encoded[idx][k] for k in ("input_ids", "attention_mask", "labels")}

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer has neither pad nor EOS ID")
    trainer = Trainer(model=model, args=training_args, train_dataset=TokenDataset(),
                      data_collator=lambda examples: collate_label_only(examples, pad_id),
                      processing_class=tokenizer)
    torch.cuda.reset_peak_memory_stats()
    print("Beginning training. This is SFT: only LoRA adapter weights change.", flush=True)
    outcome = trainer.train(resume_from_checkpoint=checkpoint)
    if not args.smoke and trainer.state.global_step <= 0:
        raise RuntimeError("No optimizer update occurred")
    final = out / "adapter_final"
    if final.exists():
        raise FileExistsError(f"Final adapter directory already exists: {final}")
    trainer.save_model(str(final))
    stats = {
        "status": "SMOKE_TRAINED" if args.smoke else "FULL_TRAINED",
        "adapter_dir": str(final), "optimizer_steps": trainer.state.global_step,
        "train_loss": outcome.training_loss,
        "metrics": outcome.metrics,
        "trainable_parameters": trainable, "total_parameters": total,
        "peak_cuda_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "run_config_sha256": sha256_file(conf),
        "validation_or_test_predictions_produced": False,
    }
    write_json(out / "train_report.json", stats)
    print(f"Adapter saved: {final}", flush=True)
    print(f"Train status: {stats['status']}; steps={stats['optimizer_steps']}; peak CUDA={stats['peak_cuda_allocated_gib']} GiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/milestone_a/qa_split_manifest_overlap_filtered.csv"))
    parser.add_argument("--unfiltered-manifest", type=Path, default=Path("results/milestone_a/qa_split_manifest.csv"))
    parser.add_argument("--filter-summary", type=Path, default=Path("results/milestone_a/overlap_filter_summary.json"))
    parser.add_argument("--audit-report", type=Path, default=Path("results/milestone_a/audit_report.json"))
    parser.add_argument("--responses", type=Path, default=Path("data/raw/ragtruth/response.jsonl"))
    parser.add_argument("--sources", type=Path, default=Path("data/raw/ragtruth/source_info.jsonl"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="24 training examples, exactly 2 optimizer steps")
    parser.add_argument("--resume", action="store_true", help="Resume only a matching Trainer checkpoint")
    args = parser.parse_args()
    if args.preflight_only and args.resume:
        parser.error("--preflight-only and --resume are mutually exclusive")
    if args.output_dir is None:
        args.output_dir = Path("results/milestone_c/smoke_qlora" if args.smoke else
                               "results/milestone_c/natural_1epoch")
    rows, check, raw_hashes, n_val = select_data(args)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=TOKENIZER_REVISION)
    encoded = [encode_label_example(r, tokenizer, max_length=MAX_LENGTH) for r in rows]
    stats = validate_encoded(rows, encoded)
    stats["validation_good_count_for_separation_check"] = n_val
    print(f"Data checked: {stats['n']} train examples / {stats['source_groups']} sources; labels={stats['label_counts']}; tokens={stats['min_seq_tokens']}-{stats['max_seq_tokens']}", flush=True)
    if args.preflight_only:
        # Validate the installed TrainingArguments constructor as part of preflight;
        # no SmolLM3 weights are loaded and no adapter is modified.
        from transformers import TrainingArguments
        make_training_arguments(args.output_dir, args.smoke, TrainingArguments)
        write_json(args.output_dir / "preflight.json", {"status": "PASS_NO_TRAINING", "token_summary": stats,
                                                          "data_integrity": check, "files_sha256": {
            "manifest": sha256_file(args.manifest), "response": sha256_file(args.responses),
            "source": sha256_file(args.sources)}, "official_test_training_count": 0})
        print(f"Preflight passed: {args.output_dir / 'preflight.json'}")
        return
    config = build_run_config(args, rows, stats, check, raw_hashes)
    train(args, encoded, tokenizer, config)


if __name__ == "__main__":
    main()
