"""Milestone C pure data/masking/reproducibility helpers. No training imports.

A *training example* is exactly the Milestone B two-message instruction plus
an assistant label. Loss is computed on assistant completion tokens ONLY.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from typing import Any

from audit_ragtruth import format_qa_messages

LABELS = frozenset(("SUPPORTED", "UNSUPPORTED"))
EXPECTED_GOOD_TRAIN_COUNTS = {"SUPPORTED": 2837, "UNSUPPORTED": 1285}
EXPECTED_GOOD_VALIDATION_COUNTS = {"SUPPORTED": 481, "UNSUPPORTED": 248}
EXPECTED_TRAIN_N = sum(EXPECTED_GOOD_TRAIN_COUNTS.values())


def training_rows(manifest: list[dict], responses: dict[str, dict],
                  sources: dict[str, dict], quality: str = "good") -> list[dict]:
    """Select only original filtered train, never validation/test, no relabeling."""
    if quality != "good":
        raise ValueError("Primary experiment requires quality=good")
    rows = []
    used = set()
    for m in manifest:
        if m["split"] != "train" or m["quality"] != "good":
            continue
        if m["id"] in used:
            raise ValueError("Duplicate training ID")
        used.add(m["id"])
        r = responses[m["id"]]
        s = sources[m["source_id"]]
        if r["split"] != "train" or s["task_type"] != "QA":
            raise ValueError("Forbidden non-training/QA example")
        if str(r["source_id"]) != m["source_id"]:
            raise ValueError("Source mismatch")
        if r["quality"] != "good" or m["label"] != ("UNSUPPORTED" if r["labels"] else "SUPPORTED"):
            raise ValueError("Training quality/label changed")
        info = s["source_info"]
        if any(not isinstance(x, str) or not x.strip() for x in
               (info["question"], info["passages"], r["response"])):
            raise ValueError("Empty evidence/question/answer")
        rows.append({"id": m["id"], "source_id": m["source_id"],
                     "model": m["model"], "label": m["label"],
                     "question": info["question"], "context": info["passages"],
                     "answer": r["response"]})
    rows.sort(key=lambda r: (r["source_id"], r["model"], r["id"]))
    counts = dict(Counter(x["label"] for x in rows))
    if counts != EXPECTED_GOOD_TRAIN_COUNTS or len(rows) != EXPECTED_TRAIN_N:
        raise ValueError(f"Unexpected good-train population: {counts}; expected {EXPECTED_GOOD_TRAIN_COUNTS}")
    return rows


def small_training_sample(rows: list[dict], n: int = 24) -> list[dict]:
    """Deterministic multi-generator and label smoke sample, distinct sources."""
    if not (1 <= n <= len(rows)):
        raise ValueError("Invalid smoke sample size")
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r["model"], r["label"])].append(r)
    for key in buckets:
        buckets[key].sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    keys = sorted(buckets)
    chosen = []
    used_sources = set()
    while len(chosen) < n:
        progressed = False
        for key in keys:
            while buckets[key] and buckets[key][0]["source_id"] in used_sources:
                buckets[key].pop(0)
            if buckets[key] and len(chosen) < n:
                row = buckets[key].pop(0)
                chosen.append(row)
                used_sources.add(row["source_id"])
                progressed = True
        if not progressed:
            raise ValueError("Insufficient distinct source groups for smoke sample")
    return chosen


def unwrap_token_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, dict):
        encoded = encoded.get("input_ids")
    elif hasattr(encoded, "get"):
        encoded = encoded.get("input_ids")
    if not isinstance(encoded, list) or not encoded or not all(isinstance(x, int) for x in encoded):
        raise ValueError("Unexpected tokenizer output; expected flat input_ids list")
    return encoded


def encode_label_example(row: dict, tokenizer: Any, max_length: int = 1152) -> dict:
    """Template both sides; require prompt to be exact prefix of SFT transcript.

    Critical: no loss on evidence/prompt; do not truncate evidence or target.
    """
    if row["label"] not in LABELS:
        raise ValueError("Invalid gold label")
    messages = format_qa_messages(row)
    if messages[-1]["role"] != "assistant" or messages[-1]["content"] != row["label"]:
        raise ValueError("Assistant target differs from gold label")
    prompt_ids = unwrap_token_ids(tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, return_dict=True,
        add_generation_prompt=True, enable_thinking=False))
    full_ids = unwrap_token_ids(tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=True,
        add_generation_prompt=False, enable_thinking=False))
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template mismatch: training prefix differs from inference prompt")
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("Assistant label was not tokenized")
    if len(prompt_ids) < 16 or len(full_ids) > max_length:
        raise ValueError(f"ID {row['id']}: prompt={len(prompt_ids)}, full={len(full_ids)}, max={max_length}; "
                         "will not truncate evidence or label")
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    if not any(x != -100 for x in labels) or sum(x != -100 for x in labels) > 32:
        raise ValueError("Suspicious assistant target length")
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids),
            "labels": labels, "example_id": row["id"], "source_id": row["source_id"],
            "prompt_tokens": len(prompt_ids), "completion_tokens": len(full_ids) - len(prompt_ids)}


def collate_label_only(features: list[dict], pad_id: int):
    """CPU PyTorch dynamic right padding. Does not train on padding or user text."""
    import torch
    if not features:
        raise ValueError("Empty batch")
    length = max(len(x["input_ids"]) for x in features)
    if any(len(x["input_ids"]) != len(x["labels"]) or
           len(x["input_ids"]) != len(x["attention_mask"]) for x in features):
        raise ValueError("Token/label length mismatch")
    return {
        "input_ids": torch.tensor([x["input_ids"] + [pad_id] * (length-len(x["input_ids"]))
                                   for x in features], dtype=torch.long),
        "attention_mask": torch.tensor([x["attention_mask"] + [0] * (length-len(x["input_ids"]))
                                         for x in features], dtype=torch.long),
        "labels": torch.tensor([x["labels"] + [-100] * (length-len(x["labels"]))
                                for x in features], dtype=torch.long),
    }


def validate_encoded(rows: list[dict], encoded: list[dict]) -> dict:
    if len(rows) != len(encoded) or any(a["id"] != b["example_id"] for a,b in zip(rows,encoded)):
        raise ValueError("Encoded rows do not align to selected training examples")
    if not encoded:
        raise ValueError("No tokenized examples")
    if any(b["prompt_tokens"] <= 0 or b["completion_tokens"] <= 0 or
           b["labels"].count(-100) != b["prompt_tokens"] for b in encoded):
        raise ValueError("Target-only masking violated")
    lengths = [len(b["input_ids"]) for b in encoded]
    return {"n": len(rows), "source_groups": len({r["source_id"] for r in rows}),
            "label_counts": dict(Counter(r["label"] for r in rows)),
            "generator_counts": dict(Counter(r["model"] for r in rows)),
            "max_seq_tokens": max(lengths), "min_seq_tokens": min(lengths),
            "max_target_tokens": max(b["completion_tokens"] for b in encoded),
            "min_target_tokens": min(b["completion_tokens"] for b in encoded),
            "prompt_loss_masked": True, "no_truncation": True}
