"""Read-only, candidate-generating semantic overlap screen for RAGTruth QA sources.

Does NOT change split membership, labels or source files. Reports pairs for manual review;
cosine similarity is not proof of leakage. Uses short evidence chunks to avoid
silently truncating long evidence inputs in a small embedding model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPLITS = {"train", "val", "test"}


def normalized(text: str) -> str:
    return " ".join(text.split())


def source_hash(text: str) -> str:
    return hashlib.sha256(normalized(text).encode("utf-8")).hexdigest()


def load_sources(raw_path: Path, manifest_path: Path) -> list[dict]:
    # Assert original source IDs and content match the audited split manifest.
    groups: dict[str, dict] = {}
    response_counts: dict[str, int] = defaultdict(int)
    with manifest_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"source_id", "split", "evidence_hash", "group_id"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest lacks required fields: {sorted(required)}")
        for row in reader:
            sid = str(row["source_id"])
            split = row["split"]
            if split not in SPLITS:
                raise ValueError(f"Unexpected split for source {sid}: {split}")
            response_counts[sid] += 1
            attrs = {k: row[k] for k in ("split", "evidence_hash", "group_id")}
            if sid in groups and groups[sid] != attrs:
                raise ValueError(f"Source {sid} has inconsistent split/hash/group rows")
            groups[sid] = attrs
    if not groups:
        raise ValueError("Empty QA manifest")
    # Original QA source_info contains each source exactly once.
    sources: dict[str, dict] = {}
    with raw_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("task_type") != "QA":
                continue
            sid = str(item["source_id"])
            if sid in sources:
                raise ValueError(f"Duplicate QA source {sid} in original file")
            info = item.get("source_info") or {}
            question, evidence = info.get("question"), info.get("passages")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Source {sid} lacks question")
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError(f"Source {sid} lacks evidence")
            sources[sid] = {"source_id": sid, "question": question, "evidence": evidence}
    if set(sources) != set(groups):
        missing = set(groups) - set(sources)
        extra = set(sources) - set(groups)
        raise ValueError(f"QA ID mismatch; manifest-only={len(missing)}, source-only={len(extra)}")
    results = []
    for sid in sorted(groups):
        source = sources[sid]
        attrs = groups[sid]
        if source_hash(source["evidence"]) != attrs["evidence_hash"]:
            raise ValueError(f"Source {sid} has changed since manifest creation")
        results.append({**source, **attrs, "response_count": response_counts[sid]})
    # Check no group crosses partitions, even for different source IDs.
    by_group = defaultdict(set)
    for s in results:
        by_group[s["group_id"]].add(s["split"])
    crossing = [gid for gid, ss in by_group.items() if len(ss) > 1]
    if crossing:
        raise ValueError(f"Manifest group crosses splits: {crossing[:5]}")
    return results


def word_chunks(text: str, max_words: int = 100, overlap_words: int = 20) -> list[str]:
    """Short overlapping context windows; do not use source-level average embeddings."""
    if max_words < 10 or not (0 <= overlap_words < max_words):
        raise ValueError("Require max_words >= 10 and 0 <= overlap_words < max_words")
    words = text.split()
    if not words:
        raise ValueError("Cannot embed empty evidence")
    if len(words) <= max_words:
        return [" ".join(words)]
    chunks = []
    step = max_words - overlap_words
    for start in range(0, len(words), step):
        part = words[start:start + max_words]
        if not part:
            break
        chunks.append(" ".join(part))
        if start + max_words >= len(words):
            break
    return chunks


def top_cross_split_pairs(
    vectors: np.ndarray,
    chunk_source_indices: list[int],
    sources: list[dict],
    top_k_per_chunk: int = 3,
    block_size: int = 64,
) -> list[tuple[float, int, int, int, int]]:
    """Finds candidate source pairs ranked by their best cross-split chunk similarity.

    top_k is candidate generation, NOT an exhaustive assertion of no leakage.
    Each output is (cosine_similarity, source_index_a, source_index_b, chunk_a, chunk_b).
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(chunk_source_indices):
        raise ValueError("Expected one 2D embedding vector per evidence chunk")
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite embedding values")
    if top_k_per_chunk < 1 or block_size < 1:
        raise ValueError("top_k_per_chunk and block_size must be positive")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero-length embedding")
    unit = vectors / norms
    splits = np.asarray([sources[i]["split"] for i in chunk_source_indices])
    best: dict[tuple[int, int], tuple[float, int, int, int, int]] = {}
    for left in range(0, len(unit), block_size):
        right = min(left + block_size, len(unit))
        scores = unit[left:right] @ unit.T
        allowed = splits[left:right, None] != splits[None, :]
        scores[~allowed] = -np.inf
        for local, row in enumerate(scores):
            chunk_a = left + local
            k = min(top_k_per_chunk, int(np.isfinite(row).sum()))
            if k == 0:
                continue
            candidate_positions = np.argpartition(row, -k)[-k:]
            for chunk_b in candidate_positions:
                if not np.isfinite(row[chunk_b]):
                    continue
                src_a, src_b = chunk_source_indices[chunk_a], chunk_source_indices[int(chunk_b)]
                if src_a == src_b:
                    continue
                pair = tuple(sorted((src_a, src_b)))
                item = (float(row[chunk_b]), src_a, src_b, chunk_a, int(chunk_b))
                if pair not in best or item[0] > best[pair][0]:
                    best[pair] = item
    return sorted(best.values(), key=lambda v: (-v[0], str(sources[v[1]]["source_id"]), str(sources[v[2]]["source_id"])))


def build_review_rows(pairs, sources, chunks, threshold: float, max_pairs: int) -> list[dict]:
    results = []
    for rank, (score, a, b, ca, cb) in enumerate(pairs[:max_pairs], 1):
        sa, sb = sources[a], sources[b]
        results.append({
            "rank": rank, "similarity": round(score, 5),
            "above_review_threshold": score >= threshold,
            "source_id_a": sa["source_id"], "split_a": sa["split"],
            "source_id_b": sb["source_id"], "split_b": sb["split"],
            "question_a": sa["question"], "question_b": sb["question"],
            "evidence_excerpt_a": chunks[ca][:800], "evidence_excerpt_b": chunks[cb][:800],
            "review_decision": "", "review_notes": "",
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/ragtruth/source_info.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("results/milestone_a/qa_split_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/milestone_a"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--max-words", type=int, default=100)
    parser.add_argument("--overlap-words", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--top-pairs", type=int, default=100)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.top_pairs <= 0:
        parser.error("--top-pairs must be positive")
    sources = load_sources(args.raw, args.manifest)
    chunks, chunk_sources = [], []
    for i, src in enumerate(sources):
        for part in word_chunks(src["evidence"], args.max_words, args.overlap_words):
            chunks.append(part)
            chunk_sources.append(i)
    print(f"Embedding {len(chunks)} short evidence chunks from {len(sources)} QA sources", flush=True)
    # Import only at execution time, so unit tests don't require an embedding model.
    from fastembed import TextEmbedding
    embedder = TextEmbedding(model_name=args.model)
    vectors = np.asarray(list(embedder.embed(chunks, batch_size=64)), dtype=np.float32)
    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding count mismatch")
    print("Searching for cross-split semantic overlap candidates ...", flush=True)
    pairs = top_cross_split_pairs(vectors, chunk_sources, sources)
    review_rows = build_review_rows(pairs, sources, chunks, args.threshold, args.top_pairs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "semantic_overlap_review.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        if not review_rows:
            raise ValueError("No cross-split candidates were found; unexpected for this dataset")
        writer = csv.DictWriter(f, fieldnames=list(review_rows[0]))
        writer.writeheader()
        writer.writerows(review_rows)
    report = {
        "audit": "semantic candidate screening (not proof of leakage)",
        "model": args.model,
        "method": "windowed evidence embeddings and cross-split cosine similarity",
        "max_words_per_chunk": args.max_words,
        "overlap_words": args.overlap_words,
        "source_count": len(sources),
        "chunks_embedded": len(chunks),
        "candidate_source_pairs_examined": len(pairs),
        "pairs_exported": len(review_rows),
        "review_threshold": args.threshold,
        "exported_above_threshold": sum(r["above_review_threshold"] for r in review_rows),
        "max_cosine_similarity": pairs[0][0],
        "provenance": "source_info.jsonl joined by original source_id to audited qa_split_manifest.csv",
        "limitations": [
            "Top-k candidate retrieval is not exhaustive; absence of flags does not prove no leakage.",
            "Similarity alone does not establish duplicated evidence or benchmark contamination.",
            "Human inspection of the exported high-similarity pairs is required.",
            "This does not evaluate human hallucination annotation correctness.",
            "Embedding inputs are word chunks, not full long evidence strings; very long words may still tokenize differently.",
        ],
    }
    report_path = args.output_dir / "semantic_overlap_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {csv_path} and {report_path}")
    print(f"Highest similarity: {pairs[0][0]:.4f}; exported >= {args.threshold}: {report['exported_above_threshold']}")
    print("Review flagged pairs; do not automatically change existing splits.")


if __name__ == "__main__":
    main()
