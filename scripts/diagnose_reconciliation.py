"""Read-only RAGTruth QA reconciliation diagnostic.

Run from project root:
    python scripts/diagnose_reconciliation.py

Writes a compact report to results/milestone_a/reconciliation_diagnostic.json.
Does not change the data, split manifest, training labels, or main audit script.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_ragtruth import (
    PROCESSED_REVISION,
    build_rows,
    decode_spans,
    normalize,
    read_jsonl,
    type_bucket,
)


def key_original(row):
    return (row["official_split"], row["task"], row["model"], row["quality"],
            row["answer"], row["label"])


def key_processed(split, row, label):
    return (split, row["task_type"], row["model"], row["quality"],
            row["output"], label)


def flags(spans):
    result = {"evident_conflict": 0, "baseless_info": 0}
    for span in spans:
        bucket = type_bucket(str(span.get("label_type", "")))
        if bucket:
            result[bucket] = 1
    return result


def first_difference(a: str, b: str) -> dict:
    pos = 0
    for x, y in zip(a, b):
        if x != y:
            break
        pos += 1
    return {"first_difference_at_character": pos,
            "original_length": len(a), "processed_length": len(b),
            "original_around_difference": repr(a[max(0, pos-50):pos+160]),
            "processed_around_difference": repr(b[max(0, pos-50):pos+160]),
            "original_start": repr(a[:140]), "processed_start": repr(b[:140])}


def compare_pair(original: dict, processed: dict, orig_spans: list[dict], proc_spans: list[dict]) -> dict:
    stored = processed["hallucination_labels_processed"]
    if isinstance(stored, str):
        stored = json.loads(stored)
    original_flags = flags(orig_spans)
    processed_flags = flags(proc_spans)
    question_a = original["question"]
    question_b = processed["query"]
    context_a = original["context"]
    context_b = processed["context"]
    return {
        "original_id": original["id"], "source_id": original["source_id"],
        "question_equal": question_a == question_b,
        "question_equal_after_whitespace_normalization": normalize(question_a) == normalize(question_b),
        "context_equal": context_a == context_b,
        "context_equal_after_whitespace_normalization": normalize(context_a) == normalize(context_b),
        "context_containment": ("original_contains_processed" if context_b in context_a else
                                "processed_contains_original" if context_a in context_b else "neither"),
        "processed_counts_equal_original_presence_flags": stored == original_flags,
        "processed_counts_equal_processed_raw_presence_flags": stored == processed_flags,
        "processed_counts_equal_original_span_counts": stored == {
            "evident_conflict": sum(type_bucket(str(s.get("label_type", ""))) == "evident_conflict" for s in orig_spans),
            "baseless_info": sum(type_bucket(str(s.get("label_type", ""))) == "baseless_info" for s in orig_spans),
        },
        "raw_annotation_lists_equal": orig_spans == proc_spans,
        "original_span_count": len(orig_spans),
        "processed_span_count": len(proc_spans),
        "original_presence_flags": original_flags,
        "processed_stored_fields": stored,
        "question_diff": first_difference(question_a, question_b) if question_a != question_b else None,
        "context_diff": first_difference(context_a, context_b) if context_a != context_b else None,
    }


def main() -> None:
    from datasets import load_dataset
    raw = Path("data/raw/ragtruth")
    if not all((raw / name).exists() for name in ("response.jsonl", "source_info.jsonl")):
        raise SystemExit("Original files missing in data/raw/ragtruth. Run the audit first.")
    responses = read_jsonl(raw / "response.jsonl")
    source_info = read_jsonl(raw / "source_info.jsonl")
    orig_rows, _ = build_rows(responses, source_info)
    orig_spans = {str(r["id"]): r.get("labels", []) for r in responses}

    originals = defaultdict(list)
    for row in orig_rows:
        if row["task"] == "QA":
            originals[key_original(row)].append(row)

    processed = defaultdict(list)
    dataset = load_dataset("wandb/RAGTruth-processed", revision=PROCESSED_REVISION)
    for split in ("train", "test"):
        for row in dataset[split]:
            if row["task_type"] != "QA":
                continue
            spans = decode_spans(row["hallucination_labels"])
            label = "UNSUPPORTED" if spans else "SUPPORTED"
            processed[key_processed(split, row, label)].append((row, spans))

    totals = Counter()
    examples = []
    unmatched = []
    keys = sorted(set(originals) | set(processed))
    for key in keys:
        a, b = originals.get(key, []), processed.get(key, [])
        if len(a) != len(b):
            totals["general_keys_with_different_multiplicity"] += 1
            if len(unmatched) < 5:
                unmatched.append({"split": key[0], "model": key[2],
                                  "original_instances": len(a), "processed_instances": len(b),
                                  "answer_preview": key[4][:120]})
            continue
        if len(a) != 1:
            totals["ambiguous_general_keys_skipped"] += 1
            totals["ambiguous_rows_skipped"] += len(a)
            continue
        row, (proc, proc_spans) = a[0], b[0]
        c = compare_pair(row, proc, orig_spans[row["id"]], proc_spans)
        totals["uniquely_matched_qa_rows"] += 1
        for fld in ("question_equal", "question_equal_after_whitespace_normalization",
                    "context_equal", "context_equal_after_whitespace_normalization",
                    "processed_counts_equal_original_presence_flags",
                    "processed_counts_equal_processed_raw_presence_flags",
                    "processed_counts_equal_original_span_counts",
                    "raw_annotation_lists_equal"):
            totals[fld + "_true" if c[fld] else fld + "_false"] += 1
        totals["context_containment_" + c["context_containment"]] += 1
        if len(examples) < 5 and (not c["question_equal"] or not c["context_equal"] or
                                 not c["processed_counts_equal_original_presence_flags"]):
            examples.append(c)

    report = {"revisions": {"processed": PROCESSED_REVISION},
              "statistics": dict(sorted(totals.items())),
              "sample_discrepancies": examples,
              "sample_unmatched_general_keys": unmatched,
              "warning": "Read-only investigation. Do not accept semantic equivalence from text normalization alone."}
    out = Path("results/milestone_a/reconciliation_diagnostic.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n== Reconciliation diagnostic ==")
    for k, v in report["statistics"].items():
        print(f"{k}: {v}")
    for i, item in enumerate(examples[:2], start=1):
        print(f"\nExample {i} (source_id {item['source_id']})")
        print("question_equal:", item["question_equal"])
        print("context_equal:", item["context_equal"])
        print("presence flags match:", item["processed_counts_equal_original_presence_flags"])
        print("stored flags:", item["processed_stored_fields"], "original flags:", item["original_presence_flags"])
        if item["question_diff"]:
            print("question difference:", item["question_diff"])
        if item["context_diff"]:
            print("context difference:", item["context_diff"])
    print(f"\nSaved: {out}")
    print("This diagnostic does not change the failed audit or its manifest.")

if __name__ == "__main__":
    main()
