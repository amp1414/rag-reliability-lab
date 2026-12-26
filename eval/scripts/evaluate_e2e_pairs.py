"""Matched development run: one Gemini candidate, with/without SmolLM3 gate.

Run from repository root in the Milestone E virtual environment:
    python eval/scripts/evaluate_e2e_pairs.py --check
    python eval/scripts/evaluate_e2e_pairs.py --run

Do not score candidate correctness using SmolLM3's own prediction. Review outputs
against their exact retrieved evidence and the question independently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "eval" / "milestone_e" / "e2e_questions_v1.json"
REPORT = ROOT / "results" / "milestone_e" / "e2e_gemini_pairs_v1.json"
SOURCE_PATHS = [ROOT / "README.md", ROOT / "docs" / "REPRODUCIBILITY.md"]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_dataset() -> tuple[dict, str]:
    raw = DATASET.read_bytes()
    dataset = json.loads(raw)
    if dataset.get("benchmark_id") != "e5-gemini-e2e-development-v1":
        raise ValueError("Unexpected dataset ID")
    cases = dataset.get("cases", [])
    if len(cases) != 8:
        raise ValueError("Expected eight fixed questions")
    ids: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        question = case.get("question")
        if not isinstance(case_id, str) or not isinstance(question, str) or not question.strip():
            raise ValueError("Missing case ID or question")
        if case_id in ids:
            raise ValueError(f"Duplicate ID: {case_id}")
        ids.add(case_id)
        kind = case.get("availability")
        if kind == "ANSWERABLE":
            source = case.get("reference_source")
            anchor = case.get("reference_anchor")
            if source not in ("README.md", "docs/REPRODUCIBILITY.md"):
                raise ValueError(f"Invalid source for {case_id}")
            if not isinstance(anchor, str) or anchor not in (ROOT / source).read_text(encoding="utf-8"):
                raise ValueError(f"Reference marker not present for {case_id}")
        elif kind == "DOCUMENTED_EVIDENCE_UNAVAILABLE":
            if case.get("reference_source") is not None or case.get("reference_anchor") is not None:
                raise ValueError(f"Unexpected reference for {case_id}")
        else:
            raise ValueError(f"Invalid availability for {case_id}")
    return dataset, sha256(raw)


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate inputs without Gemini/GPU calls")
    mode.add_argument("--run", action="store_true", help="Run all unfinished questions, saving after each")
    args = parser.parse_args()

    dataset, dataset_sha = load_dataset()
    source_sha = {str(path.relative_to(ROOT)): sha256(path.read_bytes()) for path in SOURCE_PATHS}
    graph_sha = sha256((ROOT / "app" / "rag_graph.py").read_bytes())
    cases = dataset["cases"]
    print(f"Dataset: {dataset['benchmark_id']} ({len(cases)} questions)")
    print(f"Dataset SHA256: {dataset_sha}")
    print("Reference anchors: validated (answerable questions only)")
    if args.check:
        print("PASS: no Gemini calls or GPU model loading")
        return

    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not configured in this shell")
    if not (ROOT / ".venv" / "Scripts" / "python.exe").is_file():
        raise FileNotFoundError("Original GPU .venv not found")
    if not (ROOT / "app" / "verify.py").is_file():
        raise FileNotFoundError("app/verify.py not found")

    if REPORT.exists():
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        if (report.get("dataset_sha256") != dataset_sha
                or report.get("source_sha256") != source_sha
                or report.get("rag_graph_sha256") != graph_sha):
            raise RuntimeError("Existing report has different dataset/docs/graph; refusing to mix runs")
        if not isinstance(report.get("records"), list):
            raise ValueError("Existing report has invalid records")
    else:
        report = {
            "benchmark_id": dataset["benchmark_id"],
            "dataset_sha256": dataset_sha,
            "source_sha256": source_sha,
            "rag_graph_sha256": graph_sha,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "Development sample; NOT independent held-out evaluation. Candidate support and adequacy require manual review, not the verifier's prediction.",
            "records": [],
        }
        write_atomic(REPORT, report)

    done = {r["id"] for r in report["records"]}
    pending = [case for case in cases if case["id"] not in done]
    print(f"Already collected: {len(done)}; remaining: {len(pending)}")
    if not pending:
        print(f"Report: {REPORT.relative_to(ROOT)}")
        return

    # Imported only for a real run: makes --check dependency-light.
    sys.path.insert(0, str(ROOT))
    from app.rag_graph import build_rag_graph

    graph = build_rag_graph()
    for case in pending:
        began = perf_counter()
        try:
            result = graph.invoke({"question": case["question"]})
            elapsed = round(perf_counter() - began, 3)
            candidate = result.get("candidate_answer")
            label = result.get("label")
            decision = result.get("decision")
            if not isinstance(candidate, str) or not candidate.strip():
                raise ValueError("Graph returned no candidate answer")
            if label not in ("SUPPORTED", "UNSUPPORTED", "INVALID"):
                raise ValueError(f"Unexpected verifier label: {label}")
            if decision != ("RETURN" if label == "SUPPORTED" else "ABSTAIN"):
                raise ValueError("Verifier label and graph decision disagree")
            record = {
                "id": case["id"],
                "question": case["question"],
                "availability": case["availability"],
                "status": "OK",
                "candidate_answer": candidate,
                "retrieved_evidence": result.get("evidence"),
                "retrieved_sources": result.get("sources"),
                "verifier_label": label,
                "verifier_input_tokens": result.get("input_tokens"),
                "verifier_error": result.get("error"),
                "baseline_action": "RETURN",  # Same exact Gemini candidate without the gate
                "verified_action": decision,
                "verified_final_output": result.get("final_answer"),
                "elapsed_seconds": elapsed,
                "human_evidence_support": None,  # Review independently later
                "human_answer_adequacy": None,
                "review_notes": None,
            }
            print(f"{case['id']}: {label} -> {decision}; {elapsed:.1f}s", flush=True)
        except Exception as exc:
            # Retain errors as errors. Never count this as a successful abstention.
            record = {
                "id": case["id"],
                "question": case["question"],
                "availability": case["availability"],
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
                "elapsed_seconds": round(perf_counter() - began, 3),
            }
            print(f"{case['id']}: ERROR ({record['error_type']})", flush=True)
        report["records"].append(record)
        write_atomic(REPORT, report)

    print(f"\nReport: {REPORT.relative_to(ROOT)}")
    print("Next: independently review each candidate against its retrieved evidence.")
    print("Do not use SmolLM3 predictions as reference labels.")


if __name__ == "__main__":
    main()
