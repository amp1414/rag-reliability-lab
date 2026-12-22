"""RAGTruth QA: exhaustive cross-split word-overlap audit (read-only).

Unlike top-k embedding candidates, checks every cross-split source pair for 5-gram
Jaccard/containment, and uses an exact 24-word index to locate long shared spans.
Similarity flags are candidates, NEVER automatic exclusion decisions.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from collections import Counter
from hashlib import blake2b, sha256
import json
from pathlib import Path
import re

from check_semantic_leakage import load_sources  # validates the original evidence hashes

WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
REVIEW_VALUES = ("", "shared_evidence", "related_only", "uncertain")


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.casefold())


def ngram_set(tokens: list[str], n: int = 5) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


PASSAGE_RE = re.compile(r"(?im)^[ \t]*passage\s+\d+\s*:")


def evidence_passages(text: str) -> list[list[str]]:
    """Split numbered QA passages, retaining a fallback for unnumbered evidence."""
    headings = list(PASSAGE_RE.finditer(text))
    if not headings:
        return [tokenize(text)]
    passages = []
    if text[:headings[0].start()].strip():
        passages.append(tokenize(text[:headings[0].start()]))
    for i, h in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        words = tokenize(text[h.end():end])
        if words:
            passages.append(words)
    return passages


def best_passage_overlap(passages_a: list[set], passages_b: list[set],
                         min_shared_ngrams: int = 8):
    """Exact 5-gram overlap of all original passages (including short passages)."""
    best = (0.0, 0.0, 0)
    for a in passages_a:
        if not a:
            continue
        for b in passages_b:
            if not b:
                continue
            common = len(a & b)
            if common < min_shared_ngrams:
                continue
            jaccard = common / (len(a) + len(b) - common)
            containment = common / min(len(a), len(b))
            best = (max(best[0], jaccard), max(best[1], containment),
                    max(best[2], common))
    return best


def exact_longest_runs(token_lists: list[list[str]], splits: list[str], seed: int = 24):
    """Find longest exact common runs for all cross-split pairs with >=seed tokens.

    A common contiguous run of >=seed tokens necessarily has a matching seed.
    12-byte hashed seeds are checked against the complete token tuple to
    defend against a hash collision. No frequency-based seed dropping.
    """
    if seed < 2:
        raise ValueError("Seed must be >=2")
    index = defaultdict(list)
    for idx, words in enumerate(token_lists):
        for pos in range(len(words) - seed + 1):
            phrase = words[pos:pos + seed]
            digest = blake2b("\x1f".join(phrase).encode("utf-8"), digest_size=12).digest()
            index[digest].append((idx, pos))
    best = {}
    for posting in index.values():
        if len(posting) < 2:
            continue
        for ix, (a, pa) in enumerate(posting):
            for b, pb in posting[ix + 1:]:
                if a == b or splits[a] == splits[b]:
                    continue
                aa, bb = (a, b) if a < b else (b, a)
                posa, posb = (pa, pb) if a < b else (pb, pa)
                wa, wb = token_lists[aa], token_lists[bb]
                if wa[posa:posa + seed] != wb[posb:posb + seed]:
                    continue
                # Ignore duplicate anchors inside the same matching run.
                if posa > 0 and posb > 0 and wa[posa - 1] == wb[posb - 1]:
                    continue
                end_a, end_b = posa + seed, posb + seed
                while end_a < len(wa) and end_b < len(wb) and wa[end_a] == wb[end_b]:
                    end_a += 1
                    end_b += 1
                length = end_a - posa
                key = (aa, bb)
                if key not in best or length > best[key][0]:
                    best[key] = (length, posa, posb)
    return best


def exhaustive_overlap(sources: list[dict], *, seed: int = 24,
                       min_long_run: int = 40, min_jaccard: float = 0.35,
                       min_containment: float = 0.65, min_shared_ngrams: int = 20,
                       min_passage_jaccard: float = 0.78,
                       min_passage_containment: float = 0.85):
    """Return *review candidates* and summary; compare EVERY cross-split source pair."""
    if len({str(s["source_id"]) for s in sources}) != len(sources):
        raise ValueError("Duplicate source IDs")
    if min_long_run < seed or min_shared_ngrams < 1:
        raise ValueError("Invalid review thresholds")
    tokens = [tokenize(s["evidence"]) for s in sources]
    grams = [ngram_set(t) for t in tokens]
    passage_grams = [[ngram_set(p) for p in evidence_passages(s["evidence"])]
                     for s in sources]
    runs = exact_longest_runs(tokens, [s["split"] for s in sources], seed)
    candidates = {}
    examined = 0
    for i, source_a in enumerate(sources):
        for j in range(i + 1, len(sources)):
            source_b = sources[j]
            if source_a["split"] == source_b["split"]:
                continue
            examined += 1
            left, right = grams[i], grams[j]
            common = len(left & right)
            union = len(left) + len(right) - common
            jaccard = (common / union) if union else 0.0
            containment = (common / min(len(left), len(right))) if left and right else 0.0
            longest, pa, pb = runs.get((i, j), (0, 0, 0))
            lexical = (common >= min_shared_ngrams and
                       (jaccard >= min_jaccard or containment >= min_containment))
            long_run = longest >= min_long_run
            pj, pc, passage_common = (0.0, 0.0, 0)
            # Sources may share *one passage* while other passages differ completely.
            # The shared source 5-gram count is a safe prefilter for passage comparison.
            if common >= 8:
                pj, pc, passage_common = best_passage_overlap(
                    passage_grams[i], passage_grams[j])
            passage_overlap = pj >= min_passage_jaccard or pc >= min_passage_containment
            if not long_run and not lexical and not passage_overlap:
                continue
            excerpt_a = " ".join(tokens[i][pa:pa + min(longest, 80)]) if longest else ""
            excerpt_b = " ".join(tokens[j][pb:pb + min(longest, 80)]) if longest else ""
            candidates[(str(source_a["source_id"]), str(source_b["source_id"]))] = {
                "source_id_a": str(source_a["source_id"]), "split_a": source_a["split"],
                "source_id_b": str(source_b["source_id"]), "split_b": source_b["split"],
                "question_a": source_a["question"], "question_b": source_b["question"],
                "max_shared_contiguous_words": longest,
                "shared_word_5grams": common,
                "jaccard_5gram": round(jaccard, 5),
                "containment_5gram": round(containment, 5),
                "best_passage_jaccard": round(pj, 5),
                "best_passage_containment": round(pc, 5),
                "best_passage_shared_5grams": passage_common,
                "embedding_similarity": "",
                "reason": "+".join(x for x, enabled in
                                   (("long_exact_run", long_run), ("high_lexical_overlap", lexical),
                                    ("high_passage_overlap", passage_overlap))
                                   if enabled),
                "matching_excerpt_a": excerpt_a,
                "matching_excerpt_b": excerpt_b,
                "review_decision": "", "review_notes": "",
            }
    return candidates, {
        "source_groups": len(sources), "cross_split_source_pairs_examined": examined,
        "exact_seed_words": seed, "long_run_review_threshold": min_long_run,
        "five_gram_jaccard_threshold": min_jaccard,
        "five_gram_containment_threshold": min_containment,
        "min_shared_five_grams": min_shared_ngrams,
        "passage_jaccard_threshold": min_passage_jaccard,
        "passage_containment_threshold": min_passage_containment,
        "long_exact_run_candidate_pairs": sum(
            v[0] >= min_long_run for v in runs.values()),
        "lexical_or_long_candidates": len(candidates),
    }


def union_semantic_candidates(candidates: dict, semantic_path: Path | None,
                              sources: list[dict]):
    """Keep *all* the previously exported embedding candidates, even if lexical checks miss them."""
    if semantic_path is None:
        return 0
    by_id = {str(s["source_id"]): s for s in sources}
    semantic_n = 0
    with semantic_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            a, b = str(row["source_id_a"]), str(row["source_id_b"])
            if a not in by_id or b not in by_id:
                raise ValueError("Semantic candidate ID not present in audited source data")
            if row["split_a"] != by_id[a]["split"] or row["split_b"] != by_id[b]["split"]:
                raise ValueError(f"Semantic candidate split changed: {a}, {b}")
            key = (a, b) if a < b else (b, a)
            if key in candidates:
                v = candidates[key]
                v["embedding_similarity"] = row["similarity"]
                v["reason"] += "+embedding_candidate"
            else:
                a, b = key
                v = {
                    "source_id_a": a, "split_a": by_id[a]["split"],
                    "source_id_b": b, "split_b": by_id[b]["split"],
                    "question_a": by_id[a]["question"], "question_b": by_id[b]["question"],
                    "max_shared_contiguous_words": 0,
                    "shared_word_5grams": "", "jaccard_5gram": "", "containment_5gram": "",
                "best_passage_jaccard": "", "best_passage_containment": "",
                "best_passage_shared_5grams": "",
                    "embedding_similarity": row["similarity"],
                    "reason": "embedding_candidate_only",
                    "matching_excerpt_a": row.get("evidence_excerpt_a", ""),
                    "matching_excerpt_b": row.get("evidence_excerpt_b", ""),
                    "review_decision": "", "review_notes": "",
                }
                candidates[key] = v
            semantic_n += 1
    return semantic_n


def candidate_inventory_hash(rows: list[dict]) -> str:
    """Fingerprint all review inputs except human decision and notes."""
    fields = ("source_id_a", "split_a", "source_id_b", "split_b", "question_a",
              "question_b", "max_shared_contiguous_words", "shared_word_5grams",
              "jaccard_5gram", "containment_5gram", "best_passage_jaccard",
              "best_passage_containment", "best_passage_shared_5grams",
              "embedding_similarity", "reason",
              "matching_excerpt_a", "matching_excerpt_b")
    ordered = sorted([tuple(str(row.get(f, "")) for f in fields) for row in rows])
    return sha256(json.dumps(ordered, ensure_ascii=False).encode("utf-8")).hexdigest()


def audit(args):
    raw = Path(args.raw)
    manifest = Path(args.manifest)
    report = Path(args.report)
    if not report.exists():
        raise ValueError("The original integrity audit report is required")
    integrity = json.loads(report.read_text(encoding="utf-8"))
    if not integrity.get("automated_checks_passed"):
        raise ValueError("Original integrity audit is not passed; stop")
    sources = load_sources(raw, manifest)
    original_manifest_hash = sha256(manifest.read_bytes()).hexdigest()
    candidates, summary = exhaustive_overlap(
        sources, seed=args.seed, min_long_run=args.min_long_run,
        min_jaccard=args.min_jaccard, min_containment=args.min_containment,
        min_shared_ngrams=args.min_shared_ngrams,
        min_passage_jaccard=getattr(args, "min_passage_jaccard", 0.78),
        min_passage_containment=getattr(args, "min_passage_containment", 0.85))
    semantic_path = Path(args.semantic_csv) if args.semantic_csv else None
    if semantic_path is not None and not semantic_path.exists():
        raise FileNotFoundError(f"Missing semantic candidate file: {semantic_path}")
    semantic_n = union_semantic_candidates(candidates, semantic_path, sources)
    ordered = sorted(candidates.values(), key=lambda r: (
        -int(r["max_shared_contiguous_words"]),
        -float(r["best_passage_containment"] or 0),
        -float(r["best_passage_jaccard"] or 0),
        -float(r["embedding_similarity"] or 0),
        -float(r["jaccard_5gram"] or 0),
        r["source_id_a"], r["source_id_b"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "fulltext_overlap_candidates.csv"
    headers = ["source_id_a", "split_a", "source_id_b", "split_b", "question_a", "question_b",
               "max_shared_contiguous_words", "shared_word_5grams", "jaccard_5gram",
               "containment_5gram", "best_passage_jaccard",
               "best_passage_containment", "best_passage_shared_5grams",
               "embedding_similarity", "reason",
               "matching_excerpt_a", "matching_excerpt_b", "review_decision", "review_notes"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(ordered)
    summary.update({
        "schema_version": "1", "original_manifest_sha256": original_manifest_hash,
        "original_qa_manifest_response_count": sum(int(s["response_count"]) for s in sources),
        "semantic_pairs_imported": semantic_n,
        "review_candidates_exported": len(ordered),
        "status": "REQUIRES_HUMAN_REVIEW",
        "note": "This is NOT proof that all semantic leakage has been eliminated. "
                "Do not remove data until candidate pairs are reviewed.",
        "candidate_counts_by_split_pair": dict(sorted(Counter(
            "/".join(sorted((r["split_a"], r["split_b"]))) for r in ordered).items())),
        "candidate_source_ids": len({sid for row in ordered for sid in
                                     (row["source_id_a"], row["source_id_b"])})})
    summary["candidate_inventory_sha256"] = candidate_inventory_hash(ordered)
    summary_path = args.output_dir / "fulltext_overlap_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Checked all {summary['cross_split_source_pairs_examined']:,} cross-split source pairs.")
    print(f"Exported {len(ordered)} review candidates; imported {semantic_n} embedding candidates.")
    print("No labels or split assignments were changed.")
    print(f"Saved: {csv_path} and {summary_path}")
    return ordered, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw/ragtruth/source_info.jsonl")
    parser.add_argument("--manifest", default="results/milestone_a/qa_split_manifest.csv")
    parser.add_argument("--report", default="results/milestone_a/audit_report.json")
    parser.add_argument("--semantic-csv", default="results/milestone_a/semantic_overlap_review.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("results/milestone_a"))
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--min-long-run", type=int, default=40)
    parser.add_argument("--min-jaccard", type=float, default=0.35)
    parser.add_argument("--min-containment", type=float, default=0.65)
    parser.add_argument("--min-shared-ngrams", type=int, default=20)
    parser.add_argument("--min-passage-jaccard", type=float, default=0.78)
    parser.add_argument("--min-passage-containment", type=float, default=0.85)
    args = parser.parse_args()
    audit(args)


if __name__ == "__main__":
    main()
