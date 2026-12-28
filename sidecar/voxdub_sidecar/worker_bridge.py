"""Persistent JSON-RPC bridge to the isolated `sidecar/workers/audio_ml` uv environment."""

from __future__ import annotations

import atexit
from collections import deque
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, TextIO

from voxdub_sidecar.models import SidecarError

_RPC_PREFIX = "__VOXDUB_RPC__:"
_SIDECAR_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_WORKER_DIR = _SIDECAR_ROOT / "workers" / "audio_ml"
_DEFAULT_WORKER_PYTHON = _DEFAULT_WORKER_DIR / ".venv" / "bin" / "python"
_DEFAULT_WORKER_SCRIPT = _DEFAULT_WORKER_DIR / "worker.py"


def _drain_worker_stderr(
    stream: TextIO,
    ring: deque[str],
    echo_to_stderr: bool,
) -> None:
    """Continuously drain worker stderr so >64KB logs/tqdm bars never deadlock OS pipes."""
    try:
        while True:
            chunk = stream.readline()
            if not chunk:
                break
            ring.append(chunk)
            if echo_to_stderr:
                try:
                    sys.stderr.write(chunk)
                    sys.stderr.flush()
                except Exception:
                    pass
    except Exception:
        pass


class AudioMLWorkerBridge:
    """Manages a single isolated `audio_ml` Python worker process for Demucs, pyannote, and WhisperX."""

    def __init__(
        self,
        *,
        worker_python: Path | None = None,
        worker_script: Path | None = None,
    ) -> None:
        env_py = os.environ.get("VOXDUB_AUDIO_ML_PYTHON", "").strip()
        self._worker_python = (
            worker_python
            if worker_python is not None
            else (Path(env_py) if env_py else _DEFAULT_WORKER_PYTHON)
        )
        self._worker_script = (
            worker_script if worker_script is not None else _DEFAULT_WORKER_SCRIPT
        )
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_ring: deque[str] = deque(maxlen=60)
        self._stderr_thread: threading.Thread | None = None
        atexit.register(self.shutdown)

    def _ensure_started_locked(self, *, step: str) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        if not self._worker_python.is_file():
            raise SidecarError(
                code="ML_WORKER_MISSING",
                step=step,
                message=(
                    f"Isolated audio ML runtime not found at {self._worker_python}. "
                    "Install it with: `uv sync --directory sidecar/workers/audio_ml`."
                ),
                status_code=503,
                retriable=False,
            )
        if not self._worker_script.is_file():
            raise SidecarError(
                code="ML_WORKER_MISSING",
                step=step,
                message=f"Audio ML worker script missing: {self._worker_script}",
                status_code=500,
                retriable=False,
            )

        env = os.environ.copy()
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        existing_py_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{_SIDECAR_ROOT}:{existing_py_path}" if existing_py_path else str(_SIDECAR_ROOT)
        )

        self._stderr_ring.clear()
        proc = subprocess.Popen(
            [str(self._worker_python), "-u", str(self._worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        echo = os.environ.get("VOXDUB_QUIET_WORKER_STDERR", "").strip() not in {"1", "true", "yes"}
        if proc.stderr is not None:
            t = threading.Thread(
                target=_drain_worker_stderr,
                args=(proc.stderr, self._stderr_ring, echo),
                daemon=True,
            )
            t.start()
            self._stderr_thread = t
        self._proc = proc
        return proc

    def request(self, op: str, payload: dict[str, Any], *, step: str) -> dict[str, Any]:
        """Send a synchronous JSON-RPC command to the worker and return its result dict."""
        with self._lock:
            proc = self._ensure_started_locked(step=step)
            assert proc.stdin is not None
            assert proc.stdout is not None

            msg = json.dumps({"op": op, "payload": payload}, ensure_ascii=False)
            try:
                proc.stdin.write(msg + "\n")
                proc.stdin.flush()
            except OSError as exc:
                self.shutdown()
                raise SidecarError(
                    code="ML_WORKER_CRASHED",
                    step=step,
                    message=f"Failed writing request '{op}' to audio_ml worker: {exc}",
                    status_code=500,
                    retriable=True,
                ) from exc

            while True:
                line = proc.stdout.readline()
                if not line:
                    if self._stderr_thread is not None:
                        self._stderr_thread.join(timeout=0.5)
                    stderr_tail = "".join(self._stderr_ring)[-800:].strip()
                    rc = proc.poll()
                    self.shutdown()
                    raise SidecarError(
                        code="ML_WORKER_CRASHED",
                        step=step,
                        message=(
                            f"audio_ml worker exited unexpectedly (code={rc}) during '{op}'"
                            + (f": {stderr_tail}" if stderr_tail else "")
                        ),
                        status_code=500,
                        retriable=True,
                    )
                stripped = line.strip()
                if not stripped.startswith(_RPC_PREFIX):
                    continue
                raw_json = stripped[len(_RPC_PREFIX) :]
                resp = json.loads(raw_json)
                break

            if not resp.get("ok", False):
                err = resp.get("error") or {}
                raise SidecarError(
                    code=str(err.get("code", "ML_STAGE_ERROR")),
                    step=str(err.get("step", step)),
                    message=str(err.get("message", f"audio_ml worker error in {op}")),
                    status_code=int(err.get("status_code", 500)),
                    retriable=bool(err.get("retriable", False)),
                )

            result = resp.get("result")
            return result if isinstance(result, dict) else {"value": result}

    def shutdown(self) -> None:
        """Terminate the worker subprocess so macOS unified memory is 100% reclaimed."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception:
            pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
