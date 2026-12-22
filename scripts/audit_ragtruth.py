"""Milestone A: audit original RAGTruth annotations, leakage and SmolLM3 prompt lengths.

No model training. A report is always saved when data could be loaded; nonzero exit status
means one or more *automated* data-integrity checks failed. Near-duplicates require review.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import random
import re
import sys
from urllib.request import Request, urlopen

# Immutable upstream revisions. The Hugging Face model revision includes its tokenizer files.
RAGTRUTH_COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
PROCESSED_REVISION = "eb4f4b9d1b68eb7092d3e1a61c0cd82d9808737b"
MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
TOKENIZER_REVISION = "b49c77130b3407155d9b83b404d9b28b5d1845ae"
RAW_FILES = ("response.jsonl", "source_info.jsonl")
EXPECTED_OFFICIAL_SPLITS = {"train": 15090, "test": 2700}
EXPECTED_QA_RESPONSES = 5934  # Published population; diagnostic rather than auto-exclusion.
SUPPORTED, UNSUPPORTED = "SUPPORTED", "UNSUPPORTED"
SCHEMA_VERSION = "3"

SYSTEM_PROMPT = (
    "You are an evidence-groundedness verifier. Decide whether the answer is "
    "fully supported by the supplied evidence, not by outside knowledge. "
    "Return exactly one label: SUPPORTED or UNSUPPORTED."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(destination: Path) -> dict[str, str]:
    destination.mkdir(parents=True, exist_ok=True)
    result = {}
    for filename in RAW_FILES:
        target = destination / filename
        if not target.exists():
            url = ("https://raw.githubusercontent.com/ParticleMedia/RAGTruth/"
                   f"{RAGTRUTH_COMMIT}/dataset/{filename}")
            print(f"Downloading {filename} from pinned original revision...", flush=True)
            req = Request(url, headers={"User-Agent": "rag-reliability-lab-audit/2.0"})
            temp = target.with_name(target.name + ".partial")
            try:
                with urlopen(req, timeout=120) as remote, temp.open("wb") as local:
                    for chunk in iter(lambda: remote.read(1 << 20), b""):
                        local.write(chunk)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        result[filename] = sha256_file(target)
    return result


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            records.append(obj)
    return records


def normalize(text: str) -> str:
    return " ".join(text.split())


def hash_text(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def type_bucket(label_type: str) -> str | None:
    """Conserve the original types; only use broad buckets for processed-data parity."""
    lower = label_type.lower()
    if "conflict" in lower:
        return "evident_conflict"  # Coarse HF field; parity is independently checked against processed counts.
    if "baseless" in lower:
        return "baseless_info"
    return None


def build_rows(responses: list[dict], sources: list[dict]) -> tuple[list[dict], dict]:
    source_ids = [str(s["source_id"]) for s in sources]
    response_ids = [str(r["id"]) for r in responses]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Duplicate source_id in source_info.jsonl")
    if len(set(response_ids)) != len(response_ids):
        raise ValueError("Duplicate response id in response.jsonl")
    source_by_id = {str(s["source_id"]): s for s in sources}
    problems = Counter()
    types = Counter()
    implicit_true = due_to_null = overlapping_spans = 0
    rows = []
    for response in responses:
        rid, sid = str(response["id"]), str(response["source_id"])
        if sid not in source_by_id:
            raise ValueError(f"Response {rid} references missing source_id={sid}")
        source = source_by_id[sid]
        split, task = response["split"], source["task_type"]
        if split not in EXPECTED_OFFICIAL_SPLITS:
            raise ValueError(f"Unrecognized official split for {rid}: {split}")
        answer = response["response"]
        if not isinstance(answer, str):
            raise ValueError(f"Response {rid} has non-string answer")
        spans = response.get("labels", [])
        if not isinstance(spans, list):
            raise ValueError(f"Response {rid} has non-list labels")
        buckets = Counter()
        ranges = []
        for span in spans:
            if not isinstance(span, dict):
                problems["non_dict_span"] += 1
                continue
            label_type = str(span.get("label_type", "<MISSING>"))
            types[label_type] += 1
            bucket = type_bucket(label_type)
            if bucket is None:
                problems["unrecognized_label_type"] += 1
            else:
                buckets[bucket] += 1
            implicit_true += int(span.get("implicit_true") is True)
            due_to_null += int(span.get("due_to_null") is True)
            try:
                a, b = int(span["start"]), int(span["end"])
                if not 0 <= a < b <= len(answer):
                    problems["invalid_span_offsets"] += 1
                else:
                    ranges.append((a, b))
                    if span.get("text") is not None and answer[a:b] != span["text"]:
                        problems["span_text_disagreement"] += 1
            except (KeyError, TypeError, ValueError):
                problems["invalid_span_offsets"] += 1
        ranges.sort()
        overlapping_spans += sum(a < prev_b for (_, prev_b), (a, _) in zip(ranges, ranges[1:]))
        info = source.get("source_info")
        question = info.get("question") if isinstance(info, dict) else None
        context = info.get("passages") if isinstance(info, dict) else None
        if task == "QA" and (not isinstance(question, str) or not question.strip()
                              or not isinstance(context, str) or not context.strip()):
            problems["invalid_qa_source"] += 1
        rows.append({
            "id": rid, "source_id": sid, "official_split": split,
            "task": task, "source_corpus": source.get("source", "<MISSING>"),
            "quality": response.get("quality", "<MISSING>"),
            "model": response.get("model", "<MISSING>"),
            "temperature": response.get("temperature"),
            "label": UNSUPPORTED if spans else SUPPORTED,
            "span_count": len(spans), "label_counts": dict(buckets),
            "raw_annotations": spans,
            "has_implicit_true": any(isinstance(s, dict) and s.get("implicit_true") is True for s in spans),
            "has_due_to_null": any(isinstance(s, dict) and s.get("due_to_null") is True for s in spans),
            "answer": answer, "question": question, "context": context,
        })
    return rows, {
        "annotation_types": dict(sorted(types.items())),
        "implicit_true_spans": implicit_true,
        "due_to_null_spans": due_to_null,
        "overlapping_spans_diagnostic": overlapping_spans,
        "integrity_problems": dict(sorted(problems.items())),
        "binary_label_policy": "Any original annotated span = UNSUPPORTED; none = SUPPORTED/no annotated hallucination",
    }


class UnionFind:
    def __init__(self, values):
        self.parent = {v: v for v in values}

    def find(self, value):
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def assign_qa_splits(rows: list[dict], seed: int, val_fraction: float) -> tuple[list[dict], dict]:
    if not 0 < val_fraction < 0.5:
        raise ValueError("validation fraction must be between 0 and 0.5")
    qa = [r.copy() for r in rows if r["task"] == "QA"]
    if not qa:
        raise ValueError("No QA responses found")
    if any(not isinstance(r["context"], str) or not r["context"].strip()
           or not isinstance(r["question"], str) or not r["question"].strip() for r in qa):
        raise ValueError("Invalid QA question/evidence. Review original schema first.")
    uf = UnionFind({r["source_id"] for r in qa})
    by_evidence = {}
    for r in qa:
        key = hash_text(r["context"])
        if key in by_evidence:
            uf.union(r["source_id"], by_evidence[key])
        else:
            by_evidence[key] = r["source_id"]
    components = defaultdict(list)
    for r in qa:
        r["evidence_hash"] = hash_text(r["context"])
        r["question_hash"] = hash_text(r["question"])
        r["question_evidence_hash"] = hash_text(r["question"] + "\n" + r["context"])
        r["group_id"] = uf.find(r["source_id"])
        components[r["group_id"]].append(r)
    by_group_split = defaultdict(set)
    for r in qa:
        by_group_split[r["group_id"]].add(r["official_split"])
    crossing = sorted(gid for gid, splits in by_group_split.items() if len(splits) > 1)
    if crossing:
        raise ValueError(f"Official train/test overlap in source or exact evidence: {crossing[:10]}")
    training_groups = sorted(
        gid for gid, members in components.items()
        if members[0]["official_split"] == "train"
    )
    random.Random(seed).shuffle(training_groups)
    target = round(sum(r["official_split"] == "train" for r in qa) * val_fraction)
    val_groups, n_val = set(), 0
    for group in training_groups:
        if n_val >= target:
            break
        val_groups.add(group)
        n_val += len(components[group])
    if not val_groups or len(val_groups) == len(training_groups):
        raise ValueError("Cannot form nonempty train/validation groups")
    for r in qa:
        r["split"] = ("test" if r["official_split"] == "test" else
                      "val" if r["group_id"] in val_groups else "train")
    group_overlap = {
        split: {r["group_id"] for r in qa if r["split"] == split}
        for split in ("train", "val", "test")
    }
    if any(group_overlap[a] & group_overlap[b] for a, b in
           (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Source/evidence leakage in assigned partitions")
    return qa, {
        "seed": seed, "fraction_requested": val_fraction,
        "fraction_achieved_of_original_train_responses": round(n_val / sum(
            r["official_split"] == "train" for r in qa), 5),
        "groups_total": len(components),
        "groups_original_train": len(training_groups),
        "groups_original_test": sum(g not in training_groups for g in components),
        "groups_validation": len(val_groups),
        "source_or_exact_evidence_cross_split_overlap": 0,
        "validation_selection": "seeded shuffle of sorted, source-linked groups; no test reassignment",
    }


def summary(rows: list[dict], field: str) -> dict:
    partitions = defaultdict(list)
    for row in rows:
        partitions[str(row[field])].append(row)
    result = {}
    for split, subset in sorted(partitions.items()):
        counts = Counter(r["label"] for r in subset)
        total = len(subset)
        result[split] = {
            "rows": total, "supported": counts[SUPPORTED], "unsupported": counts[UNSUPPORTED],
            "unsupported_rate": round(counts[UNSUPPORTED] / total, 5),
            "source_ids": len({r["source_id"] for r in subset}),
            "quality": dict(sorted(Counter(str(r["quality"]) for r in subset).items())),
            "models": dict(sorted(Counter(str(r["model"]) for r in subset).items())),
            "source_corpora": dict(sorted(Counter(str(r["source_corpus"]) for r in subset).items())),
        }
    return result


def decode_spans(item):
    if isinstance(item, str):
        item = json.loads(item)
    if not isinstance(item, list):
        raise ValueError("Original processed hallucination_labels must be a list")
    return item


def canonical_qa_evidence(text: str) -> str:
    """Remove only RAGTruth's *line-leading* numbered passage headers.

    This is a reconciliation view, not a replacement for the original evidence used
    for training, hashing, or leakage checks. It does not paraphrase or edit content.
    """
    if not isinstance(text, str):
        raise TypeError("QA evidence must be text")
    without_headers = re.sub(r"(?m)^[ \t]*passage[ \t]+[0-9]+[ \t]*:[ \t]*", "", text, flags=re.I)
    return normalize(without_headers)


def original_annotation_signature(spans: list[dict]) -> str:
    """Compare every original annotation attribute, not just binary labels."""
    if not isinstance(spans, list):
        raise ValueError("Annotations must be a list")
    return json.dumps(spans, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def annotation_presence(spans: list[dict]) -> dict[str, int]:
    flags = {"evident_conflict": 0, "baseless_info": 0}
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError("Each processed annotation must be a dictionary")
        bucket = type_bucket(str(span.get("label_type", "<MISSING>")))
        if bucket is None:
            raise ValueError(f"Unknown processed annotation type: {span.get('label_type')!r}")
        flags[bucket] = 1
    return flags


def reconciliation_summary(
    original_records: list[dict], processed_records: list[dict], expected_counts: dict[str, int]
) -> dict:
    """Deterministic multiset reconciliation, including repeated/ambiguous responses.

    Responders may share identical answers. We do not map processed rows to source
    IDs by row position or assign an arbitrary one-to-one match. Equal Counters
    prove multiplicities match, including such duplicate records.
    """
    def basic_key(r: dict) -> tuple:
        return (r["split"], r["task"], r["model"], r["quality"], r["answer"], r["label"])

    def annotation_key(r: dict) -> tuple:
        return basic_key(r) + (original_annotation_signature(r["raw_annotations"]),)

    def qa_key(r: dict, evidence_func) -> tuple:
        return annotation_key(r) + (r["question"], evidence_func(r["context"]))

    orig_all = Counter(basic_key(r) for r in original_records)
    proc_all = Counter(basic_key(r) for r in processed_records)
    orig_ann = Counter(annotation_key(r) for r in original_records)
    proc_ann = Counter(annotation_key(r) for r in processed_records)
    oq = [r for r in original_records if r["task"] == "QA"]
    pq = [r for r in processed_records if r["task"] == "QA"]

    orig_q_question = Counter(annotation_key(r) + (r["question"],) for r in oq)
    proc_q_question = Counter(annotation_key(r) + (r["question"],) for r in pq)
    orig_q_exact = Counter(qa_key(r, lambda t: t) for r in oq)
    proc_q_exact = Counter(qa_key(r, lambda t: t) for r in pq)
    orig_q_canon = Counter(qa_key(r, canonical_qa_evidence) for r in oq)
    proc_q_canon = Counter(qa_key(r, canonical_qa_evidence) for r in pq)

    # Compare all records with their raw span annotations; for QA also confirm
    # questions and passage text, allowing only header/whitespace formatting.
    counts = {
        "all_tasks_original_missing": sum((orig_all - proc_all).values()),
        "all_tasks_processed_extra": sum((proc_all - orig_all).values()),
        "raw_annotations_original_missing": sum((orig_ann - proc_ann).values()),
        "raw_annotations_processed_extra": sum((proc_ann - orig_ann).values()),
        "qa_question_annotations_original_missing": sum((orig_q_question - proc_q_question).values()),
        "qa_question_annotations_processed_extra": sum((proc_q_question - orig_q_question).values()),
        "qa_exact_context_original_missing": sum((orig_q_exact - proc_q_exact).values()),
        "qa_exact_context_processed_extra": sum((proc_q_exact - orig_q_exact).values()),
        "qa_context_and_labels_original_missing": sum((orig_q_canon - proc_q_canon).values()),
        "qa_context_and_labels_processed_extra": sum((proc_q_canon - orig_q_canon).values()),
    }
    # Duplicated broad keys are expected. They are accounted for in the exact
    # multi-sets rather than dropped like in the diagnostic's unique-only loop.
    counts["ambiguous_qa_broad_keys"] = sum(v > 1 for v in Counter(basic_key(r) for r in oq).values())
    counts["ambiguous_qa_rows_accounted_for"] = sum(v for v in Counter(basic_key(r) for r in oq).values() if v > 1)
    counts["qa_originals_with_passage_headers"] = sum(
        canonical_qa_evidence(r["context"]) != normalize(r["context"]) for r in oq
    )
    fatal_keys = (
        "all_tasks_original_missing", "all_tasks_processed_extra",
        "raw_annotations_original_missing", "raw_annotations_processed_extra",
        "qa_question_annotations_original_missing", "qa_question_annotations_processed_extra",
        "qa_context_and_labels_original_missing", "qa_context_and_labels_processed_extra",
    )
    actual_counts = dict(sorted(Counter(r["split"] for r in processed_records).items()))
    return {
        **counts,
        "rows_by_split": actual_counts,
        "expected_rows_by_split": expected_counts,
        "pass": all(counts[k] == 0 for k in fatal_keys) and actual_counts == expected_counts,
        "matching_strategy": (
            "Exact multiset of all response metadata and full raw annotation JSON; QA additionally "
            "requires exact question and evidence content after removing only line-leading "
            "'passage N:' headers and normalizing whitespace. No source ID inference, "
            "and no dropped ambiguous rows."
        ),
        "qa_exact_evidence_difference_is_diagnostic_only": True,
        "qa_canonical_context_is_for_reconciliation_only": True,
    }


def audit_processed(rows: list[dict]) -> dict:
    from datasets import load_dataset
    dataset = load_dataset("wandb/RAGTruth-processed", revision=PROCESSED_REVISION)
    mandatory = {"id", "query", "context", "output", "task_type", "quality", "model",
                 "hallucination_labels", "hallucination_labels_processed"}

    original_records = [
        {"split": r["official_split"], "task": r["task"], "model": r["model"],
         "quality": r["quality"], "answer": r["answer"], "label": r["label"],
         "question": r["question"], "context": r["context"],
         "raw_annotations": r["raw_annotations"]}
        for r in rows
    ]
    processed_records = []
    missing_columns = {}
    row_validation_errors = Counter()
    valid_row_count = 0
    for split in ("train", "test"):
        ds = dataset[split]
        missing = sorted(mandatory - set(ds.column_names))
        if missing:
            missing_columns[split] = missing
            continue
        for r in ds:
            raw_spans = decode_spans(r["hallucination_labels"])
            counts = r["hallucination_labels_processed"]
            if isinstance(counts, str):
                counts = json.loads(counts)
            if not isinstance(counts, dict) or set(counts) != {"evident_conflict", "baseless_info"}:
                row_validation_errors["invalid_processed_category_fields"] += 1
                continue
            if any(type(value) is not int or value not in (0, 1) for value in counts.values()):
                row_validation_errors["non_binary_processed_category_flags"] += 1
                continue
            try:
                expected_presence = annotation_presence(raw_spans)
            except ValueError:
                row_validation_errors["invalid_processed_raw_annotation_types"] += 1
                continue
            if expected_presence != counts:
                row_validation_errors["category_presence_disagreements"] += 1
            processed_records.append({
                "split": split, "task": r["task_type"], "model": r["model"],
                "quality": r["quality"], "answer": r["output"],
                "label": UNSUPPORTED if raw_spans else SUPPORTED,
                "question": r["query"], "context": r["context"],
                "raw_annotations": raw_spans,
            })
            valid_row_count += 1
    audit = reconciliation_summary(original_records, processed_records, EXPECTED_OFFICIAL_SPLITS)
    audit.update({
        "revision": PROCESSED_REVISION, "columns_missing": missing_columns,
        "processed_annotation_count_mismatches": row_validation_errors["category_presence_disagreements"],
        "processed_annotation_presence_mismatches": row_validation_errors["category_presence_disagreements"],
        "processed_row_validation_errors": dict(sorted(row_validation_errors.items())),
        "rows_inspected": valid_row_count,
        "all_non_qa_rows_checked": sum(r["task"] != "QA" for r in processed_records),
    })
    audit["pass"] = audit["pass"] and not missing_columns and not row_validation_errors
    return audit

def diagnostics_duplicates(qa: list[dict]) -> dict:
    """Report suspicious shared questions and high word-shingle overlap; do not silently dedupe."""
    grouped = defaultdict(list)
    for r in qa:
        grouped[r["group_id"]].append(r)
    keys = sorted(grouped)
    reps = {gid: grouped[gid][0] for gid in keys}
    by_question = defaultdict(list)
    for gid, r in reps.items():
        by_question[r["question_hash"]].append(gid)
    same_question_pairs = []
    for ids in by_question.values():
        if len(ids) < 2:
            continue
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if reps[a]["split"] != reps[b]["split"]:
                    same_question_pairs.append((a, b))

    # Bottom-k stable word 5-shingle sketches generate near-duplicate candidates.
    # High Jaccard near matches are only warnings: this is NOT semantic deduplication.
    shingles = {}
    signatures = defaultdict(list)
    for gid, r in reps.items():
        words = re.findall(r"\w+", normalize(r["context"]).lower(), flags=re.UNICODE)
        chunks = (" ".join(words[i:i + 5]) for i in range(max(1, len(words) - 4)))
        doc = {int.from_bytes(hashlib.blake2b(chunk.encode("utf-8"), digest_size=8).digest(), "big")
               for chunk in chunks}
        shingles[gid] = doc
        for fingerprint in sorted(doc)[:24]:
            signatures[fingerprint].append(gid)
    pairs = Counter()
    for ids in signatures.values():
        if len(ids) > 40:  # Frequent boilerplate: not discriminative enough to be a candidate.
            continue
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if reps[a]["split"] != reps[b]["split"]:
                    pairs[(a, b)] += 1
    close = []
    for (a, b), shared_bottom in pairs.items():
        if shared_bottom < 3:
            continue
        sa, sb = shingles[a], shingles[b]
        score = len(sa & sb) / len(sa | sb) if sa or sb else 0.0
        if score >= 0.8:
            close.append({"group_a": a, "split_a": reps[a]["split"],
                          "group_b": b, "split_b": reps[b]["split"],
                          "word_5gram_jaccard": round(score, 4)})
    close.sort(key=lambda x: (-x["word_5gram_jaccard"], x["group_a"], x["group_b"]))
    return {
        "distinct_source_and_exact_evidence_groups": len(keys),
        "exact_same_question_cross_split_pairs": len(same_question_pairs),
        "example_exact_same_question_cross_split": [{"group_a": a, "group_b": b} for a, b in same_question_pairs[:20]],
        "high_lexical_evidence_overlap_cross_split_pairs": len(close),
        "example_high_lexical_evidence_overlap_cross_split": close[:30],
        "method": "stable 24-bottom-hash candidate sketch on lowercase word 5-grams; verify candidate Jaccard >= 0.8; not exhaustive and cannot detect semantic paraphrases",
        "interpretation": "Review high-overlap pairs before baselines; shared questions alone may be legitimate but merit inspection",
    }


def format_qa_messages(r: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Question:\n{r['question']}\n\nEvidence:\n{r['context']}\n\n"
            f"Answer to verify:\n{r['answer']}")},
        {"role": "assistant", "content": r["label"]},
    ]


def stats_lengths(values: list[int], budgets=(512, 1024, 1536, 2048, 4096)) -> dict:
    ordered = sorted(values)
    def quantile(f):
        return ordered[round(f * (len(ordered) - 1))]
    return {
        "min": ordered[0], "p50": quantile(.5), "p90": quantile(.9),
        "p95": quantile(.95), "p99": quantile(.99), "max": ordered[-1],
        "percent_over_budget": {
            str(b): round(100 * sum(v > b for v in ordered) / len(ordered), 2)
            for b in budgets
        },
    }


def count_token_ids(encoded) -> int:
    """Count actual token IDs, NOT the number of keys in a BatchEncoding.

    Transformers v5 returns a dict-like BatchEncoding with `input_ids` and
    `attention_mask` by default. Calling len(encoded) returned 2 for every
    example in our v3 audit and silently invalidated the length distribution.
    Only a single unbatched list of token IDs is supported by this audit.
    """
    if not isinstance(encoded, Mapping):
        raise TypeError("Expected tokenizer output to be a BatchEncoding/mapping")
    if "input_ids" not in encoded:
        raise ValueError("Tokenizer output is missing input_ids")
    ids = encoded["input_ids"]
    if not isinstance(ids, list) or not ids or not all(isinstance(x, int) for x in ids):
        raise TypeError("Expected a single unbatched list[int] of input_ids")
    if len(ids) < 16:
        raise ValueError(f"Unrealistically short QA chat template: {len(ids)} tokens")
    return len(ids)


def audit_tokens(qa: list[dict], limit: int = 0) -> dict:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=TOKENIZER_REVISION)
    subset = qa if limit <= 0 else qa[:limit]
    if not subset:
        raise ValueError("No examples for token audit")
    records = defaultdict(lambda: {"inference_prompt": [], "sft_full_example": []})
    for i, row in enumerate(subset, 1):
        messages = format_qa_messages(row)
        prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True,
                                               return_dict=True,
                                               add_generation_prompt=True,
                                               enable_thinking=False)
        full = tokenizer.apply_chat_template(messages, tokenize=True,
                                             return_dict=True,
                                             add_generation_prompt=False,
                                             enable_thinking=False)
        prompt_tokens = count_token_ids(prompt)
        full_tokens = count_token_ids(full)
        if full_tokens <= prompt_tokens:
            raise ValueError(
                f"SFT example is not longer than inference prompt for QA response {row['id']!r}: "
                f"prompt={prompt_tokens}, full={full_tokens}"
            )
        records[row["split"]]["inference_prompt"].append(prompt_tokens)
        records[row["split"]]["sft_full_example"].append(full_tokens)
        if i % 1000 == 0:
            print(f"Tokenized {i}/{len(subset)} examples", flush=True)
    return {
        "model": MODEL_ID, "tokenizer_revision_requested": TOKENIZER_REVISION,
        "tokenizer_revision_loaded": tokenizer.init_kwargs.get("_commit_hash"),
        "token_length_method": "len(tokenizer.apply_chat_template(..., return_dict=True)['input_ids'])",
        "training_target_included_in_sft_length": True,
        "inference_length_excludes_answer_label": True,
        "no_truncation_applied": True,
        "rows_sampled": len(subset), "is_full_qa_audit": len(subset) == len(qa),
        "by_split": {
            key: {"rows": len(measures["sft_full_example"]),
                  **{metric: stats_lengths(lengths) for metric, lengths in measures.items()}}
            for key, measures in sorted(records.items())
        },
    }


def save_manifest(path: Path, qa: list[dict]) -> None:
    cols = ("id", "source_id", "group_id", "official_split", "split", "source_corpus",
            "model", "temperature", "quality", "label", "span_count",
            "evident_conflict_count", "baseless_info_count", "has_implicit_true",
            "has_due_to_null", "evidence_hash", "question_hash", "question_evidence_hash")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=cols)
        writer.writeheader()
        for row in sorted(qa, key=lambda x: (x["split"], x["id"])):
            rendered = {key: row.get(key) for key in cols}
            rendered["evident_conflict_count"] = row["label_counts"].get("evident_conflict", 0)
            rendered["baseless_info_count"] = row["label_counts"].get("baseless_info", 0)
            writer.writerow(rendered)


def versions() -> dict:
    result = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("datasets", "transformers", "huggingface-hub", "tokenizers", "torch"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "not installed"
    return result


def report_markdown(report: dict) -> str:
    lines = ["# RAGTruth Milestone A — audit", "",
             "This report describes data integrity; **it does not show model accuracy**.", "",
             "## QA splits", "",
             "| Split | Rows | Supported (no span) | Unsupported (>=1 span) | Unsupported % | Sources |",
             "|---|---:|---:|---:|---:|---:|"]
    for split, s in sorted(report["qa_splits"].items()):
        lines.append(f"| {split} | {s['rows']} | {s['supported']} | {s['unsupported']} | "
                     f"{100*s['unsupported_rate']:.1f}% | {s['source_ids']} |")
    lines.extend(["", "## Automated gate checks", ""])
    for key, result in report["automated_gate_checks"].items():
        lines.append(f"- **{key}**: {'PASS' if result else 'FAIL / NOT RUN'}")
    lines += ["", "## Diagnostics to review before training", "",
              "- The `SUPPORTED` label means no annotated hallucination; it does **not** verify answer usefulness, factual correctness, or completeness.",
              "- `incorrect_refusal` and `truncated` responses are preserved in the manifest, not silently removed.",
              f"- QA quality counts: `{report['qa_quality_by_split']}`",
              f"- QA original annotation type counts: `{report['qa_annotations']['label_types']}`",
              f"- Span integrity issues: `{report['annotations']['integrity_problems']}`",
              f"- Exact-question and high-overlap evidence diagnostics: `{report['duplicate_diagnostics']}`",
              "", "## Processed-data reconciliation", "",
              f"```json\n{json.dumps(report.get('processed_comparison', 'NOT RUN'), indent=2)}\n```",
              "", "## Full-template token length audit", "",
              f"```json\n{json.dumps(report.get('token_lengths', 'NOT RUN'), indent=2)}\n```",
              "", "## Provenance and decisions", "",
              f"- Original source commit: `{RAGTRUTH_COMMIT}`",
              f"- HF processed revision: `{PROCESSED_REVISION}`",
              f"- SmolLM3 tokenizer revision: `{TOKENIZER_REVISION}`",
              f"- Source hashes: `{report['provenance']['raw_sha256']}`",
              "- Training/validation splitting groups by original source ID and exact normalized evidence; preserves the official test set.",
              "- Near-duplicate screening is an imperfect lexical heuristic and **cannot prove absence of semantic leakage**.",
              "- Original evidence comes from sources such as MS MARCO; audit upstream licensing before redistribution.",
              "- No truncation or class filtering has been performed.", ""]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(args.raw_dir)
    hashes = ({name: sha256_file(raw_dir / name) for name in RAW_FILES}
              if args.offline else download_raw(raw_dir))
    responses = read_jsonl(raw_dir / "response.jsonl")
    sources = read_jsonl(raw_dir / "source_info.jsonl")
    rows, annotations = build_rows(responses, sources)
    qa, split_info = assign_qa_splits(rows, args.seed, args.validation_fraction)
    original = summary(rows, "official_split")
    qa_splits = summary(qa, "split")
    good = summary([r for r in qa if r["quality"] == "good"], "split")
    qa_types = Counter()
    tasks_by_source_id = {str(s["source_id"]): s["task_type"] for s in sources}
    for response in responses:
        if tasks_by_source_id[str(response["source_id"])] == "QA":
            for label in response.get("labels", []):
                qa_types[str(label.get("label_type", "<MISSING>"))] += 1
    qa_responses_per_source = Counter(Counter(r["source_id"] for r in qa).values())
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": versions(),
        "provenance": {"original_commit": RAGTRUTH_COMMIT,
                       "processed_revision": PROCESSED_REVISION,
                       "tokenizer_revision": TOKENIZER_REVISION,
                       "raw_sha256": hashes},
        "raw_row_counts": {"responses": len(responses), "sources": len(sources)},
        "original_splits": original,
        "original_task_counts": dict(sorted(Counter(r["task"] for r in rows).items())),
        "original_task_counts_by_split": {split: dict(sorted(Counter(r["task"] for r in rows if r["official_split"] == split).items()))
                                          for split in ("train", "test")},
        "qa_distinct_sources": len({r["source_id"] for r in qa}),
        "qa_responses_per_source_histogram": dict(sorted(qa_responses_per_source.items())),
        "qa_splits": qa_splits,
        "qa_good_only_splits": good,
        "qa_by_model_and_label": {model: dict(sorted(Counter(r["label"] for r in qa if r["model"] == model).items()))
                                  for model in sorted({r["model"] for r in qa})},
        "qa_by_quality_and_label": {quality: dict(sorted(Counter(r["label"] for r in qa if r["quality"] == quality).items()))
                                    for quality in sorted({r["quality"] for r in qa})},
        "qa_quality_by_split": {k: v["quality"] for k, v in qa_splits.items()},
        "qa_annotations": {"label_types": dict(sorted(qa_types.items())),
                           "span_counts": {k: sum(r["span_count"] for r in qa if r["split"] == k)
                                           for k in ("train", "val", "test")},
                           "implicit_true_rows": sum(r["has_implicit_true"] for r in qa)},
        "annotations": annotations,
        "split_protocol": split_info,
        "duplicate_diagnostics": diagnostics_duplicates(qa),
    }
    save_manifest(out / "qa_split_manifest.csv", qa)
    if not args.skip_processed:
        print("Cross-checking original vs processed Hugging Face records ...", flush=True)
        report["processed_comparison"] = audit_processed(rows)
    if not args.skip_tokenizer:
        print("Measuring both inference and SFT chat-template token lengths ...", flush=True)
        report["token_lengths"] = audit_tokens(qa, args.max_token_rows)
    checks = {
        "expected_official_row_counts": {k: original.get(k, {}).get("rows") == expected
                                         for k, expected in EXPECTED_OFFICIAL_SPLITS.items()} == {"train": True, "test": True},
        "qa_population_matches_published": len(qa) == EXPECTED_QA_RESPONSES,
        "no_invalid_annotation_fields_or_offsets": not annotations["integrity_problems"],
        "processed_reconciliation": report.get("processed_comparison", {}).get("pass", False),
        "full_qa_token_length_audit": report.get("token_lengths", {}).get("is_full_qa_audit", False),
    }
    report["automated_gate_checks"] = checks
    report["automated_checks_passed"] = all(checks.values())
    report["requires_manual_near_duplicate_review"] = bool(
        report["duplicate_diagnostics"]["high_lexical_evidence_overlap_cross_split_pairs"])
    (out / "audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "audit_report.md").write_text(report_markdown(report), encoding="utf-8")
    print(f"Saved reports and QA split manifest in: {out}", flush=True)
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'NOT PASSED'}: {name}", flush=True)
    if report["requires_manual_near_duplicate_review"]:
        print("MANUAL REVIEW: High-overlap context pairs cross a split. See report.", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw/ragtruth")
    parser.add_argument("--output-dir", default="results/milestone_a")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--skip-processed", action="store_true")
    parser.add_argument("--skip-tokenizer", action="store_true")
    parser.add_argument("--max-token-rows", type=int, default=0)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 0.5:
        parser.error("--validation-fraction must be between 0 and 0.5")
    if args.max_token_rows < 0:
        parser.error("--max-token-rows must be nonnegative")
    report = run(args)
    if not report["automated_checks_passed"]:
        print("AUDIT NOT COMPLETE/PASSED: review report before baselines or training.", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
