"""Create a NEW source-level QA manifest from fully reviewed overlap candidates.

Never edits original data/split manifest, never changes labels, and never removes
an official test source. Requires a reviewed decision for EVERY candidate pair.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from audit_fulltext_overlap import candidate_inventory_hash
from check_semantic_leakage import load_sources

VALID_DECISIONS = {"shared_evidence", "related_only"}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def decide_exclusions(source_splits: dict[str, str], review_rows: list[dict],
                      *, candidate_hash: str):
    if candidate_inventory_hash(review_rows) != candidate_hash:
        raise ValueError("Candidate inventory altered: do not delete/edit candidate fields")
    seen = set()
    edges = []
    decision_counts = Counter()
    for row in review_rows:
        a, b = row["source_id_a"], row["source_id_b"]
        if a not in source_splits or b not in source_splits:
            raise ValueError(f"Candidate contains an unrecognized source ID: {a}, {b}")
        if a == b or source_splits[a] == source_splits[b]:
            raise ValueError("Candidate must link two distinct cross-split sources")
        if row["split_a"] != source_splits[a] or row["split_b"] != source_splits[b]:
            raise ValueError("Source split mismatch in review CSV")
        key = tuple(sorted((a, b)))
        if key in seen:
            raise ValueError(f"Duplicate candidate pair: {key}")
        seen.add(key)
        decision = row.get("review_decision", "").strip().lower()
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Unreviewed/invalid decision for pair {key}: {decision!r}. "
                             "Use shared_evidence or related_only for every pair.")
        decision_counts[decision] += 1
        if decision == "shared_evidence":
            edges.append((a, b))
    reasons = defaultdict(set)
    # Test is fixed; exclude non-test sources that share verified evidence with it.
    for a, b in edges:
        if source_splits[a] == "test":
            reasons[b].add(f"verified_test_overlap:{a}")
        elif source_splits[b] == "test":
            reasons[a].add(f"verified_test_overlap:{b}")
    # Next protect validation; drop train only if the validation group remains.
    for a, b in edges:
        sa, sb = source_splits[a], source_splits[b]
        if {sa, sb} == {"train", "val"}:
            train_id, val_id = (a, b) if sa == "train" else (b, a)
            if val_id not in reasons:
                reasons[train_id].add(f"verified_val_overlap:{val_id}")
    if any(source_splits[sid] == "test" for sid in reasons):
        raise AssertionError("Official test sources must be preserved")
    remaining = set(source_splits) - set(reasons)
    if not {"train", "val", "test"}.issubset({source_splits[s] for s in remaining}):
        raise ValueError("Exclusions would empty a partition")
    for a, b in edges:
        if a in remaining and b in remaining:
            raise AssertionError(f"Verified cross-split evidence still overlaps: {a}, {b}")
    return reasons, {"review_decisions": dict(decision_counts),
                     "verified_edges": len(edges), "excluded_sources": len(reasons)}


def finalize(*, raw: Path, manifest: Path, candidates_csv: Path,
             candidates_summary: Path, out_dir: Path):
    sources = load_sources(raw, manifest)
    source_splits = {s["source_id"]: s["split"] for s in sources}
    src_by_id = {s["source_id"]: s for s in sources}
    rows = read_csv(manifest)
    report = json.loads(candidates_summary.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if report["original_manifest_sha256"] != actual_sha:
        raise ValueError("Original split manifest changed since overlap screening")
    review_rows = read_csv(candidates_csv)
    if len(review_rows) != report["review_candidates_exported"]:
        raise ValueError("Review candidate row count changed")
    reasons, diagnostics = decide_exclusions(
        source_splits, review_rows, candidate_hash=report["candidate_inventory_sha256"])
    # If a prior exact-evidence group has multiple source IDs, remove all its
    # members as one unit. Otherwise equivalent evidence could remain in train.
    siblings = defaultdict(list)
    for s in sources:
        siblings[(s["group_id"], s["split"])].append(s["source_id"])
    for sid in list(reasons):
        for member in siblings[(src_by_id[sid]["group_id"], source_splits[sid])]:
            if member != sid:
                reasons[member].add("same_original_source_group_as_excluded:" + sid)
    if any(source_splits[sid] == "test" for sid in reasons):
        raise AssertionError("Never exclude an official test group")
    kept = [r for r in rows if r["source_id"] not in reasons]
    excluded_rows = [r for r in rows if r["source_id"] in reasons]
    test_before = {r["id"] for r in rows if r["split"] == "test"}
    test_after = {r["id"] for r in kept if r["split"] == "test"}
    if test_before != test_after:
        raise AssertionError("Original test responses changed")
    for sid in reasons:
        if sum(r["source_id"] == sid for r in kept):
            raise AssertionError("Partial source exclusion")
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0].keys())
    output = out_dir / "qa_split_manifest_overlap_filtered.csv"
    write_csv(output, kept, columns)
    excluded = out_dir / "excluded_overlap_sources.csv"
    write_csv(excluded, [
        {"source_id": sid, "original_split": source_splits[sid],
         "response_count": src_by_id[sid]["response_count"],
         "reasons": ";".join(sorted(why))} for sid, why in sorted(reasons.items())],
        ["source_id", "original_split", "response_count", "reasons"])
    summary = {
        "status": "REVIEWED_CANDIDATES_ONLY",
        "input_manifest_sha256": actual_sha,
        "review_candidate_inventory_sha256": report["candidate_inventory_sha256"],
        "review_file_sha256": hashlib.sha256(candidates_csv.read_bytes()).hexdigest(),
        "policy": "Never change test; drop test-overlapping train/val, then train overlapping remaining val",
        "responses_before": len(rows), "responses_after": len(kept),
        "responses_excluded": len(excluded_rows),
        "source_counts_before": dict(Counter(s["split"] for s in sources)),
        "source_counts_after": dict(Counter(s["split"] for s in sources if s["source_id"] not in reasons)),
        "response_counts_after": dict(Counter(r["split"] for r in kept)),
        "labels_by_split_after": {
            sp: dict(Counter(r["label"] for r in kept if r["split"] == sp))
            for sp in ("train", "val", "test")},
        "source_groups_excluded": dict(Counter(source_splits[sid] for sid in reasons)),
        "test_unchanged": test_before == test_after,
        "limitation": "Only manually reviewed candidates are handled; lexical/semantic screening cannot prove zero leakage.",
        **diagnostics,
    }
    (out_dir / "overlap_filter_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Filtered QA manifest created: {output}")
    print(f"Excluded {len(reasons)} source groups / {len(excluded_rows)} responses. Test unchanged.")
    print("Original QA manifest was not modified.")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw/ragtruth/source_info.jsonl"))
    p.add_argument("--manifest", type=Path, default=Path("results/milestone_a/qa_split_manifest.csv"))
    p.add_argument("--candidates-csv", type=Path,
                   default=Path("results/milestone_a/fulltext_overlap_candidates.csv"))
    p.add_argument("--candidates-summary", type=Path,
                   default=Path("results/milestone_a/fulltext_overlap_summary.json"))
    p.add_argument("--output-dir", type=Path, default=Path("results/milestone_a"))
    args = p.parse_args()
    finalize(raw=args.raw, manifest=args.manifest,
             candidates_csv=args.candidates_csv,
             candidates_summary=args.candidates_summary, out_dir=args.output_dir)


if __name__ == "__main__":
    main()
