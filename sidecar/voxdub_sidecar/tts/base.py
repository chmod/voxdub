"""TTSAdapter protocol, Apple Silicon unified-memory single-model manager, and external worker helper."""

from __future__ import annotations

import gc
import json
import os
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import soundfile as sf

from voxdub_sidecar.models import EmotionTag, SidecarError

if TYPE_CHECKING:
    from voxdub_sidecar.memory import UnifiedMemoryCoordinator


@dataclass(frozen=True)
class SynthesisMetrics:
    output_wav_path: str
    duration_ms: int
    sample_rate_hz: int
    rtf: float


class TTSAdapter(Protocol):
    """Zero-shot voice cloning adapter interface."""

    name: str
    is_loaded: bool

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def synthesize(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: Path,
        emotion: EmotionTag,
        output_wav_path: Path,
    ) -> SynthesisMetrics: ...


def detect_compute_device() -> str:
    """Detect active Apple Silicon compute backend (`mlx`, `mps`, or `cpu`)."""
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        if hasattr(mx, "metal") and mx.metal.is_available():
            return "mlx"
    except Exception:
        pass

    try:
        import torch  # type: ignore[import-not-found]

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass

    return "cpu"


def clear_unified_memory_caches() -> None:
    """Release Python objects and flush MLX / PyTorch MPS Metal buffer caches."""
    gc.collect()
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass

    try:
        import torch  # type: ignore[import-not-found]

        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
    except Exception:
        pass


def run_external_tts_worker(
    *,
    engine_name: str,
    worker_cmd: str,
    payload: dict[str, Any],
    output_wav_path: Path,
    timeout_s: float = 180.0,
) -> SynthesisMetrics:
    """Execute an isolated `uv` / venv TTS worker subprocess over JSON stdin and atomic `.tmp` output."""
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav_path = output_wav_path.with_name(
        f".{output_wav_path.stem}.tmp.{os.getpid()}{output_wav_path.suffix or '.wav'}"
    )
    worker_payload = {**payload, "output_wav_path": str(tmp_wav_path)}
    argv = shlex.split(worker_cmd)
    if not argv:
        raise SidecarError(
            code="TTS_WORKER_CONFIG_ERROR",
            step="synthesize",
            message=f"Empty worker command configured for {engine_name}.",
            status_code=500,
            retriable=False,
        )

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            input=json.dumps(worker_payload, ensure_ascii=False),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            stderr_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise SidecarError(
                code="TTS_ENGINE_ERROR",
                step="synthesize",
                message=f"{engine_name} worker exited with code {proc.returncode}: {stderr_tail}",
                status_code=500,
                retriable=False,
            )
        if not tmp_wav_path.is_file():
            raise SidecarError(
                code="TTS_ENGINE_ERROR",
                step="synthesize",
                message=f"{engine_name} worker completed without creating output WAV.",
                status_code=500,
                retriable=False,
            )
        os.replace(tmp_wav_path, output_wav_path)
    except subprocess.TimeoutExpired as exc:
        raise SidecarError(
            code="TTS_TIMEOUT",
            step="synthesize",
            message=f"{engine_name} synthesis timed out after {timeout_s:.1f}s.",
            status_code=504,
            retriable=True,
        ) from exc
    finally:
        if tmp_wav_path.exists():
            tmp_wav_path.unlink(missing_ok=True)

    elapsed_s = max(0.0, time.perf_counter() - t0)
    info = sf.info(str(output_wav_path))
    duration_s = max(1e-3, float(info.frames) / float(info.samplerate))
    duration_ms = max(1, int(round(duration_s * 1000.0)))
    rtf = round(elapsed_s / duration_s, 4)
    return SynthesisMetrics(
        output_wav_path=str(output_wav_path),
        duration_ms=duration_ms,
        sample_rate_hz=int(info.samplerate),
        rtf=rtf,
    )


class TTSManager:
    """Single-model unified-memory guard ensuring at most one heavy TTS model stays resident."""

    def __init__(
        self,
        adapters: dict[str, TTSAdapter],
        coordinator: UnifiedMemoryCoordinator | None = None,
    ) -> None:
        from voxdub_sidecar.memory import UnifiedMemoryCoordinator as _Coordinator

        self._adapters = dict(adapters)
        self._coordinator: UnifiedMemoryCoordinator = (
            coordinator if coordinator is not None else _Coordinator()
        )
        self._loaded_name: str | None = None
        self._lock = threading.RLock()

    @property
    def coordinator(self) -> UnifiedMemoryCoordinator:
        return self._coordinator

    @property
    def available_tts(self) -> list[str]:
        return list(self._adapters.keys())

    @property
    def loaded_tts(self) -> str | None:
        return self._loaded_name

    @property
    def device(self) -> str:
        return detect_compute_device()

    def unload_current(self) -> None:
        with self._lock:
            self._unload_current_locked()

    def _unload_current_locked(self) -> None:
        if self._loaded_name is not None:
            stage_key = f"tts:{self._loaded_name}"
            if self._coordinator.loaded_stage == stage_key:
                self._coordinator.unload_all()
            else:
                current = self._adapters.get(self._loaded_name)
                self._loaded_name = None
                if current is not None and current.is_loaded:
                    current.unload()
                clear_unified_memory_caches()

    def ensure_loaded(self, tts_engine: str) -> tuple[TTSAdapter, float]:
        """Ensure `tts_engine` is loaded, unloading any previously loaded stage first."""
        with self._lock:
            return self._ensure_loaded_locked(tts_engine)

    def _ensure_loaded_locked(self, tts_engine: str) -> tuple[TTSAdapter, float]:
        adapter = self._adapters.get(tts_engine)
        if adapter is None:
            raise SidecarError(
                code="INVALID_TTS_ENGINE",
                step="synthesize",
                message=(
                    f"Unknown tts_engine '{tts_engine}'. "
                    f"Available engines: {', '.join(self.available_tts)}"
                ),
                status_code=400,
                retriable=False,
            )

        stage_key = f"tts:{tts_engine}"
        if (
            self._loaded_name == tts_engine
            and adapter.is_loaded
            and self._coordinator.loaded_stage == stage_key
        ):
            return adapter, 0.0

        load_elapsed = 0.0

        def _load() -> TTSAdapter:
            nonlocal load_elapsed
            t0 = time.perf_counter()
            adapter.load()
            load_elapsed = max(0.0, time.perf_counter() - t0)
            self._loaded_name = tts_engine
            return adapter

        def _unload() -> None:
            if self._loaded_name == tts_engine:
                self._loaded_name = None
            if adapter.is_loaded:
                adapter.unload()

        loaded_adapter = self._coordinator.acquire(stage_key, _load, _unload)
        return loaded_adapter, load_elapsed

    def synthesize(
        self,
        *,
        tts_engine: str,
        text: str,
        target_lang: str,
        ref_wav_path: Path,
        emotion: EmotionTag,
        output_wav_path: Path,
    ) -> SynthesisMetrics:
        if not ref_wav_path.is_file():
            raise SidecarError(
                code="INPUT_FILE_NOT_FOUND",
                step="synthesize",
                message=f"Reference voice WAV does not exist: {ref_wav_path}",
                status_code=404,
                retriable=False,
            )
        if not text.strip():
            raise SidecarError(
                code="EMPTY_SYNTHESIS_TEXT",
                step="synthesize",
                message="Synthesis text must not be empty.",
                status_code=400,
                retriable=False,
            )

        with self._lock:
            adapter, _ = self._ensure_loaded_locked(tts_engine)
            return adapter.synthesize(
                text=text,
                target_lang=target_lang,
                ref_wav_path=ref_wav_path,
                emotion=emotion,
                output_wav_path=output_wav_path,
            )
