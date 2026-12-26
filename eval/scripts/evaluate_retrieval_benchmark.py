"""E5 retrieval diagnostic: frozen source-anchored questions, no Gemini/GPU needed.

Run from repository root: python eval/scripts/evaluate_retrieval_benchmark.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import argparse

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "eval" / "milestone_e" / "retrieval_benchmark_v1.json"
REPORT = ROOT / "results" / "milestone_e" / "retrieval_benchmark_v1_report.json"
DOC_PATHS = (ROOT / "README.md", ROOT / "docs" / "REPRODUCIBILITY.md")
K_VALUES = (1, 3, 6)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    cases = benchmark["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Benchmark needs cases with unique IDs")
    if len({case["question"] for case in cases}) != len(cases):
        raise ValueError("Duplicate questions in benchmark")

    originals = {}

    source_hashes = {}
    for path in DOC_PATHS:
        source = path.relative_to(ROOT).as_posix()
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        originals[source] = text
        source_hashes[source] = sha256_bytes(raw)


    # Validate gold anchors before retrieving anything: no silent bad labels.
    for case in cases:
        if set(case) != {"id", "question", "source", "anchor"}:
            raise ValueError(f"Unexpected fields in case {case.get('id')}")
        if not all(isinstance(case[k], str) and case[k].strip() for k in case):
            raise ValueError(f"Missing data in {case['id']}")
        if case["source"] not in originals:
            raise ValueError(f"Unknown source for {case['id']}: {case['source']}")
        if case["anchor"].casefold() not in originals[case["source"]].casefold():
            raise ValueError(f"Gold anchor absent from source for {case['id']}")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate anchors without embeddings")
    if parser.parse_args().check:
        print(f"Validated {len(cases)} retrieval anchors")
        return

    from langchain_core.documents import Document
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    docs = [Document(page_content=text, metadata={"source": source})
            for source, text in originals.items()]
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )
    store = InMemoryVectorStore.from_documents(chunks, embeddings)

    counts = {k: 0 for k in K_VALUES}
    records = []
    print(f"Benchmark: {benchmark['benchmark_id']}; {len(cases)} cases; {len(chunks)} chunks")
    for case in cases:
        # Retrieve all chunks to calculate gold-anchor rank without changing k.
        ranked = store.similarity_search_with_score(case["question"], k=len(chunks))
        gold_ranks = [
            rank
            for rank, (doc, _score) in enumerate(ranked, 1)
            if doc.metadata["source"].replace("\\", "/") == case["source"]
            and case["anchor"].casefold() in doc.page_content.casefold()
        ]
        first_rank = min(gold_ranks) if gold_ranks else None
        hits = {str(k): first_rank is not None and first_rank <= k for k in K_VALUES}
        for k in K_VALUES:
            counts[k] += int(hits[str(k)])
        records.append({
            "id": case["id"],
            "question": case["question"],
            "gold_source": case["source"],
            "gold_first_rank": first_rank,
            "anchor_hit_at_k": hits,
        })
        rank_text = str(first_rank) if first_rank is not None else "MISSING"
        print(f"{case['id']}: first anchor rank={rank_text:>7}  "
              f"hit@3={'yes' if hits['3'] else 'no ':>3}  "
              f"hit@6={'yes' if hits['6'] else 'no ':>3}")

    metrics = {f"anchor_hit_at_{k}": counts[k] / len(cases) for k in K_VALUES}
    report = {
        "benchmark_id": benchmark["benchmark_id"],
        "benchmark_sha256": sha256_bytes(BENCHMARK.read_bytes()),
        "corpus_sha256": source_hashes,
        "configuration": {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "model_device": "cpu",
            "splitter": "RecursiveCharacterTextSplitter",
            "chunk_size_characters": 700,
            "chunk_overlap_characters": 100,
            "chunk_count": len(chunks),
            "k_values": list(K_VALUES),
        },
        "n": len(cases),
        "metrics": metrics,
        "results": records,
        "limitations": [
            "Exact string-anchor presence is a proxy, not human-judged passage relevance.",
            "This is a small manually curated benchmark over project docs, not domain generalization.",
            "This benchmark cannot support post-hoc tuning followed by claims of independent testing.",
        ],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nAnchor-hit rates (not Recall@k of fully labeled evidence):")
    for key, value in metrics.items():
        print(f"  {key}: {value:.1%} ({round(value * len(cases))}/{len(cases)})")
    print(f"\nReport written to {REPORT.relative_to(ROOT)}")
    print(f"Benchmark sha256: {report['benchmark_sha256']}")


if __name__ == "__main__":
    main()
