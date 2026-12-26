"""Single-client persistent SmolLM3 JSONL subprocess wrapper.

Uses the ORIGINAL CUDA .venv and existing app/verify_batch.py protocol.
This is a local development integration, not a multi-user network service.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Lock, Thread

ROOT = Path(__file__).resolve().parents[1]


class PersistentVerifier:
    def __init__(self, timeout_seconds: float = 180):
        self.timeout_seconds = timeout_seconds
        self.process: subprocess.Popen[str] | None = None
        self._lines: Queue[str | None] = Queue()
        self._lock = Lock()
        self._log_file = None

    def __enter__(self) -> "PersistentVerifier":
        python = ROOT / ".venv" / "Scripts" / "python.exe"
        script = ROOT / "app" / "verify_batch.py"
        if not python.is_file() or not script.is_file():
            raise FileNotFoundError("Original GPU Python or app/verify_batch.py is missing")

        log_path = ROOT / "results" / "milestone_e" / "live_verifier_worker.stderr.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = log_path.open("a", encoding="utf-8")
        try:
            worker_env = os.environ.copy()
            worker_env.pop("GOOGLE_API_KEY", None)  # Worker does not need the Gemini secret
            self.process = subprocess.Popen(
                [str(python), "-u", str(script)],
                cwd=ROOT,
                env=worker_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log_file,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except Exception:
            self._log_file.close()
            self._log_file = None
            raise

        def read_lines():
            assert self.process is not None and self.process.stdout is not None
            try:
                for line in self.process.stdout:
                    self._lines.put(line)
            finally:
                self._lines.put(None)

        Thread(target=read_lines, daemon=True).start()
        return self

    def predict(self, payload: dict) -> dict:
        with self._lock:
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError("Verifier worker is not running")
            assert self.process.stdin is not None
            try:
                self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
            except (OSError, ValueError) as exc:
                raise RuntimeError("Could not send verifier request") from exc

            try:
                line = self._lines.get(timeout=self.timeout_seconds)
            except Empty as exc:
                self.close()
                raise TimeoutError("Verifier worker response timed out") from exc

            if line is None:
                raise RuntimeError("Verifier worker stopped without replying")
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError("Verifier worker returned non-JSON output") from exc
            if not isinstance(result, dict):
                raise RuntimeError("Verifier worker returned a non-object response")
            return result

    def close(self) -> None:
        process = self.process
        self.process = None
        if process is not None:
            if process.stdin is not None and not process.stdin.closed:
                try:
                    process.stdin.close()  # EOF: end JSONL read loop
                except OSError:
                    pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stdout is not None:
                process.stdout.close()
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
