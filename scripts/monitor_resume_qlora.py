"""Non-invasive GPU-memory monitoring wrapper for the ORIGINAL QLoRA --resume.

Does not edit train_qlora.py or the Trainer checkpoint; records memory diagnostics
outside the training run directory. This is a recovery experiment: record the
allocator environment variable in every diagnostic artifact.

Run from project root:
    python scripts/monitor_resume_qlora.py
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import traceback


def gib(n: int | float) -> float:
    return round(float(n) / (1024 ** 3), 3)


def source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    project = Path(__file__).resolve().parent.parent
    original = project / "scripts" / "train_qlora.py"
    if not original.is_file():
        raise FileNotFoundError(f"Original training script not found: {original}")
    report_folder = project / "results" / "milestone_c" / "memory_diagnostics"
    report_folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = report_folder / f"resume_memory_{stamp}.json"
    if report.exists():
        raise FileExistsError(report)

    # Preserve the original training script's imports under runpy.run_path.
    sys.path.insert(0, str(original.parent))
    import torch
    from transformers import Trainer
    from transformers.trainer_utils import get_last_checkpoint

    training_dir = project / "results" / "milestone_c" / "natural_1epoch"
    checkpoint = get_last_checkpoint(str(training_dir)) if training_dir.exists() else None
    if checkpoint is None:
        raise RuntimeError("No saved checkpoint to resume. Aborting without training.")

    last = deque(maxlen=48)
    counters = {"training_microbatches_observed": 0, "last_logged_step": -1}
    original_training_step = Trainer.training_step

    def capture(step: int, tokens: int) -> dict:
        item = {
            "optimizer_step_before_microbatch": step,
            "padded_tokens": tokens,
            "allocated_gib": gib(torch.cuda.memory_allocated()),
            "reserved_gib": gib(torch.cuda.memory_reserved()),
            "peak_allocated_gib": gib(torch.cuda.max_memory_allocated()),
            "peak_reserved_gib": gib(torch.cuda.max_memory_reserved()),
        }
        last.append(item)
        return item

    def monitored_training_step(self, model, inputs, *args, **kwargs):
        step = int(self.state.global_step)
        ids = inputs.get("input_ids")
        tokens = int(ids.shape[-1]) if ids is not None else -1
        counters["training_microbatches_observed"] += 1
        snap = capture(step, tokens)
        if step % 20 == 0 and counters["last_logged_step"] != step:
            counters["last_logged_step"] = step
            print(f"[MEM] step={step} tokens={tokens} "
                  f"allocated={snap['allocated_gib']}GiB "
                  f"reserved={snap['reserved_gib']}GiB "
                  f"peak={snap['peak_allocated_gib']}GiB", flush=True)
        try:
            return original_training_step(self, model, inputs, *args, **kwargs)
        except BaseException:
            # No additional CUDA allocation here; retain offending batch info.
            print(f"[MEM] Failure at optimizer step {step}, sequence tokens {tokens}.", flush=True)
            raise

    metadata = {
        "status": "STARTED",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_selected": str(checkpoint),
        "original_script_sha256": source_sha256(original),
        "monitor_script_sha256": source_sha256(Path(__file__)),
        "allocator_config": os.environ.get("PYTORCH_ALLOC_CONF", "(unset)"),
        "legacy_allocator_config": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(unset)"),
        "torch_version": torch.__version__,
        "allocator_backend": torch.cuda.memory.get_allocator_backend(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NOT CUDA",
        "note": "Trainer.training_step is wrapped for logging only. Original train_qlora.py and its provenance hash are unchanged.",
    }
    atomic_json(report, metadata)
    Trainer.training_step = monitored_training_step
    sys.argv = [str(original), "--resume"]
    try:
        # cwd is left unchanged; the user's normal project root is expected.
        runpy.run_path(str(original), run_name="__main__")
        metadata["status"] = "COMPLETED"
    except BaseException as exc:
        metadata["status"] = "FAILED"
        metadata["exception"] = f"{type(exc).__name__}: {exc}"
        metadata["traceback_tail"] = traceback.format_exc()[-6000:]
        try:
            metadata["cuda_memory_summary"] = torch.cuda.memory_summary(abbreviated=True)
        except BaseException as summary_exc:
            metadata["cuda_memory_summary_error"] = str(summary_exc)
        raise
    finally:
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["training_microbatches_observed"] = counters["training_microbatches_observed"]
        metadata["recent_microbatches"] = list(last)
        if torch.cuda.is_available():
            for key, func in (
                ("peak_cuda_allocated_gib", torch.cuda.max_memory_allocated),
                ("peak_cuda_reserved_gib", torch.cuda.max_memory_reserved),
            ):
                try:
                    metadata[key] = gib(func())
                except BaseException:
                    pass
        atomic_json(report, metadata)
        Trainer.training_step = original_training_step
        print(f"[MEM] Diagnostic report: {report}", flush=True)


if __name__ == "__main__":
    main()
