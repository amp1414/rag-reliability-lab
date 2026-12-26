"""Small labeled verifier pilot; uses existing GPU environment and app/verify.py.

Runs each case in a new process (slow but avoids touching frozen research code).
Usage:
    python eval/scripts/evaluate_verifier_pilot.py --check
    python eval/scripts/evaluate_verifier_pilot.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "eval" / "milestone_e" / "verifier_pilot_v1.json"
REPORT = ROOT / "results" / "milestone_e" / "verifier_pilot_v1_report.json"
GPU_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
VERIFIER = ROOT / "app" / "verify.py"
LABELS = {"SUPPORTED", "UNSUPPORTED"}


def load_and_validate() -> tuple[dict, str]:
    raw = DATASET.read_bytes()
    dataset = json.loads(raw)
    if dataset.get("benchmark_id") != "e5-verifier-pilot-v1":
        raise ValueError("Unexpected pilot dataset ID")
    cases = dataset["cases"]
    if len(cases) != 12:
        raise ValueError("Expected exactly 12 fixed pilot cases")
    seen_ids = set()
    groups = {}
    for case in cases:
        for key in ("id", "group_id", "source", "evidence", "question", "answer", "gold_label"):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError(f"Missing or invalid {key} in {case}")
        if case["id"] in seen_ids:
            raise ValueError(f"Duplicate case ID: {case['id']}")
        seen_ids.add(case["id"])
        if case["gold_label"] not in LABELS:
            raise ValueError(f"Invalid gold label in {case['id']}")
        source = ROOT / case["source"]
        if not source.is_file() or case["evidence"] not in source.read_text(encoding="utf-8"):
            raise ValueError(f"Evidence no longer matches source for {case['id']}: {source}")
        groups.setdefault(case["group_id"], []).append(case)
    if len(groups) != 6:
        raise ValueError("Expected 6 evidence groups")
    for group, pair in groups.items():
        if len(pair) != 2 or {c["gold_label"] for c in pair} != LABELS:
            raise ValueError(f"Group must have one example of each class: {group}")
        if len({(c["source"], c["evidence"], c["question"]) for c in pair}) != 1:
            raise ValueError(f"Mismatched evidence/question in group: {group}")
    return dataset, hashlib.sha256(raw).hexdigest()


def run_case(case: dict) -> dict:
    payload = {"question": case["question"], "context": case["evidence"], "answer": case["answer"]}
    start = perf_counter()
    try:
        process = subprocess.run(
            [str(GPU_PYTHON), str(VERIFIER)],
            input=json.dumps(payload, ensure_ascii=False),
            text=True, encoding="utf-8", capture_output=True, timeout=180,
            cwd=ROOT, check=False,
        )
        seconds = perf_counter() - start
        if process.returncode != 0:
            return {"prediction": "ERROR", "latency_seconds": round(seconds, 3),
                    "error": f"Verifier subprocess exited {process.returncode}"}
        parsed = json.loads(process.stdout.strip().splitlines()[-1])
        prediction = parsed.get("label")
        if prediction not in LABELS | {"INVALID"}:
            raise ValueError("Verifier returned unknown label")
        return {"prediction": prediction, "input_tokens": parsed.get("input_tokens"),
                "latency_seconds": round(seconds, 3)}
    except (subprocess.TimeoutExpired, OSError, ValueError, IndexError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return {"prediction": "ERROR", "latency_seconds": round(perf_counter() - start, 3),
                "error": type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate labels/source evidence without GPU inference")
    args = parser.parse_args()
    dataset, sha = load_and_validate()
    cases = dataset["cases"]
    print(f"Pilot {dataset['benchmark_id']}: {len(cases)} cases, 6 paired evidence groups")
    print(f"Dataset SHA256: {sha}")
    if args.check:
        print("PASS: all labels and evidence passages validated; no model inference run")
        return
    if not GPU_PYTHON.is_file() or not VERIFIER.is_file():
        raise FileNotFoundError("Original GPU Python or app/verify.py missing; do not reinstall into Milestone E venv")
    records = []
    for case in cases:
        outcome = run_case(case)
        record = {"id": case["id"], "group_id": case["group_id"],
                  "gold_label": case["gold_label"], **outcome}
        records.append(record)
        status = "PASS" if outcome["prediction"] == case["gold_label"] else "MISS"
        print(f"{case['id']}: gold={case['gold_label']:11s} pred={outcome['prediction']:11s} "
              f"{status} ({outcome['latency_seconds']:.1f}s)", flush=True)
    counts = Counter((r["gold_label"], r["prediction"]) for r in records)
    n = len(records)
    errors = sum(r["prediction"] == "ERROR" for r in records)
    invalids = sum(r["prediction"] == "INVALID" for r in records)
    correct = sum(r["prediction"] == r["gold_label"] for r in records)
    supported_recall = counts[("SUPPORTED", "SUPPORTED")] / sum(r["gold_label"] == "SUPPORTED" for r in records)
    unsupported_recall = counts[("UNSUPPORTED", "UNSUPPORTED")] / sum(r["gold_label"] == "UNSUPPORTED" for r in records)
    report = {"benchmark_id": dataset["benchmark_id"], "dataset_sha256": sha,
              "note": "Manual diagnostic pilot, not independent held-out performance. New process/model load per case; latency includes process and weights loading.",
              "n": n, "evidence_groups": 6, "correct": correct, "accuracy": correct/n,
              "supported_recall": supported_recall, "unsupported_recall": unsupported_recall,
              "invalid_outputs": invalids, "process_errors": errors, "records": records}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nPilot accuracy: {correct}/{n} = {correct/n:.1%}")
    print(f"SUPPORTED recall: {supported_recall:.1%}; UNSUPPORTED recall: {unsupported_recall:.1%}")
    print(f"INVALID outputs: {invalids}; process errors: {errors}")
    print(f"Report: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
