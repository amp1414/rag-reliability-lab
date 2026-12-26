"""Re-run saved E5 development examples with a single-load GPU worker.

Does not alter frozen research artifacts, retrain the model, or call Gemini.
Compares the worker's predictions and token counts with saved original outcomes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
STRESS_REPORT = ROOT / "results/milestone_e/e2e_matched_stress_v1_report.json"
OUTPUT = ROOT / "results/milestone_e/worker_parity_v1_report.json"
LOG = ROOT / "results/milestone_e/worker_parity_v1_stderr.log"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Validate inputs without GPU")
    args = parser.parse_args()

    if not STRESS_REPORT.is_file():
        raise FileNotFoundError(f"Missing E5 stress report: {STRESS_REPORT}")
    report = json.loads(STRESS_REPORT.read_text(encoding="utf-8"))
    records = report.get("records")
    if not isinstance(records, list) or len(records) != 10:
        raise ValueError("Expected exactly ten original/mutated stress records")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate case IDs")

    for r in records:
        for key in ("question", "evidence", "answer", "prediction", "gold_label"):
            if not isinstance(r.get(key), str):
                raise ValueError(f"Invalid {key} on {r.get('id')}")
        if r["prediction"] not in ("SUPPORTED", "UNSUPPORTED", "INVALID"):
            raise ValueError("Unexpected original prediction")

    worker = ROOT / "app/verify_batch.py"
    if not worker.is_file():
        raise FileNotFoundError(f"Worker not found: {worker}")

    print(f"Validated {len(records)} fixed stress cases.")
    print(f"Input report SHA256: {digest(STRESS_REPORT)}")
    if args.check:
        print("PASS: no GPU model loading and no Gemini API calls")
        return

    gpu_python = ROOT / ".venv/Scripts/python.exe"
    if not gpu_python.is_file():
        raise FileNotFoundError(f"Original CUDA Python not found: {gpu_python}")

    payload = "\n".join(
        json.dumps(
            {"question": r["question"], "context": r["evidence"], "answer": r["answer"]},
            ensure_ascii=False,
        )
        for r in records
    ) + "\n"

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    print("Running original 4-bit adapter with one model load; GPU required...")
    with LOG.open("w", encoding="utf-8") as err:
        begin = time.perf_counter()
        process = subprocess.run(
            [str(gpu_python), str(worker)],
            cwd=ROOT,
            input=payload,
            encoding="utf-8",
            text=True,
            stdout=subprocess.PIPE,
            stderr=err,
            timeout=300,
            check=False,
        )
        elapsed = time.perf_counter() - begin

    if process.returncode != 0:
        raise RuntimeError(
            f"Worker exited with {process.returncode}; inspect {LOG}"
        )

    lines = [s for s in process.stdout.splitlines() if s.strip()]
    if len(lines) != len(records):
        raise RuntimeError(
            f"Expected {len(records)} JSON lines; received {len(lines)}. "
            f"Inspect {LOG} for diagnostics."
        )

    new = [json.loads(s) for s in lines]
    comparisons = []
    for original, candidate in zip(records, new):
        equal_label = original["prediction"] == candidate.get("label")
        equal_tokens = original["input_tokens"] == candidate.get("input_tokens")
        comparisons.append({
            "id": original["id"],
            "gold_label": original["gold_label"],
            "original_label": original["prediction"],
            "worker_label": candidate.get("label"),
            "original_input_tokens": original["input_tokens"],
            "worker_input_tokens": candidate.get("input_tokens"),
            "label_match": equal_label,
            "token_match": equal_tokens,
            "gpu_inference_seconds": candidate.get("inference_seconds"),
            "error": candidate.get("error"),
        })
        status = "MATCH" if equal_label and equal_tokens else "MISMATCH"
        print(f"{original['id']}: {status}, "
              f"{original['prediction']} -> {candidate.get('label')}")

    baseline = sum(float(r["latency_seconds"]) for r in records)
    summary = {
        "count": len(records),
        "label_parity_count": sum(x["label_match"] for x in comparisons),
        "token_parity_count": sum(x["token_match"] for x in comparisons),
        "original_total_wall_seconds_sum": round(baseline, 3),
        "worker_total_wall_seconds": round(elapsed, 3),
        "worker_gpu_inference_seconds_sum": round(
            sum(x["gpu_inference_seconds"] or 0 for x in comparisons), 3
        ),
    }
    result = {
        "experiment": "e5-persistent-verifier-parity-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_report_sha256": digest(STRESS_REPORT),
        "worker_sha256": digest(worker),
        "note": "Replayed development examples for implementation parity and timing, not a new independent accuracy estimate.",
        "summary": summary,
        "cases": comparisons,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("\nSummary:", json.dumps(summary, indent=2))
    print("Report:", OUTPUT)
    if summary["label_parity_count"] != len(records) or summary["token_parity_count"] != len(records):
        raise SystemExit("FAIL: worker differs from original verifier. Do not integrate.")
    print("PASS: labels and token counts match the existing verifier for all ten cases")


if __name__ == "__main__":
    main()
