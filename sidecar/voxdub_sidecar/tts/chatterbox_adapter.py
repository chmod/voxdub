"""Local Apple Silicon Chatterbox Multilingual zero-shot TTS adapter (`chatterbox-mlx` / `chatterbox-tts`)."""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from voxdub_sidecar.audio_stubs import atomic_write_wav
from voxdub_sidecar.models import EmotionTag, SidecarError
from voxdub_sidecar.tts.base import (
    SynthesisMetrics,
    clear_unified_memory_caches,
    detect_compute_device,
    run_external_tts_worker,
)

CHATTERBOX_EMOTION_PARAMS: dict[EmotionTag, dict[str, float]] = {
    EmotionTag.NEUTRAL: {"exaggeration": 0.45, "cfg_weight": 0.50},
    EmotionTag.EXCITED: {"exaggeration": 0.80, "cfg_weight": 0.38},
    EmotionTag.ANGRY: {"exaggeration": 0.85, "cfg_weight": 0.55},
    EmotionTag.WHISPER: {"exaggeration": 0.25, "cfg_weight": 0.65},
}


class ChatterboxMultilingualAdapter:
    """Zero-shot voice cloning via Resemble AI Chatterbox Multilingual on Apple Silicon (MLX / MPS)."""

    name = "chatterbox"

    def __init__(self) -> None:
        self.is_loaded = False
        self._backend: str | None = None
        self._model: Any = None
        self._worker_cmd: str | None = None

    def load(self) -> None:
        worker_cmd = os.environ.get("VOXDUB_CHATTERBOX_CMD", "").strip()
        if worker_cmd:
            self._worker_cmd = worker_cmd
            self._backend = "worker"
            self.is_loaded = True
            return

        has_mlx = importlib.util.find_spec("chatterbox_mlx") is not None
        has_torch = importlib.util.find_spec("chatterbox") is not None

        if not has_mlx and not has_torch:
            raise SidecarError(
                code="TTS_DEPENDENCY_MISSING",
                step="synthesize",
                message=(
                    "Chatterbox Multilingual is not installed in the active sidecar environment. "
                    "Install Apple Silicon MLX backend with: "
                    "`uv sync --directory sidecar --extra chatterbox-mlx` "
                    "(or PyTorch MPS backend with: `uv sync --directory sidecar --extra chatterbox-torch`), "
                    "or set VOXDUB_CHATTERBOX_CMD to an isolated worker executable."
                ),
                status_code=503,
                retriable=False,
            )

        if has_mlx:
            try:
                import chatterbox_mlx  # type: ignore[import-not-found]

                repo_id = os.environ.get(
                    "VOXDUB_CHATTERBOX_MLX_REPO",
                    "mlx-community/Chatterbox-Multilingual-TTS-bf16",
                )
                model_cls = getattr(
                    chatterbox_mlx,
                    "ChatterboxMultilingualTTS",
                    getattr(chatterbox_mlx, "ChatterboxTTS", None),
                )
                if model_cls is None:
                    raise RuntimeError("chatterbox_mlx exposes no ChatterboxTTS class")
                if hasattr(model_cls, "from_pretrained"):
                    self._model = model_cls.from_pretrained(repo_id)
                else:
                    self._model = model_cls(repo_id)
                self._backend = "mlx"
                self.is_loaded = True
                return
            except Exception as exc:
                if not has_torch:
                    raise SidecarError(
                        code="TTS_ENGINE_ERROR",
                        step="synthesize",
                        message=f"Failed to load chatterbox-mlx model: {exc}",
                        status_code=503,
                        retriable=False,
                    ) from exc

        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore[import-not-found]

            device = "mps" if detect_compute_device() == "mps" else "cpu"
            self._model = ChatterboxMultilingualTTS.from_pretrained(device=device)
            self._backend = "torch"
            self.is_loaded = True
        except Exception as exc:
            raise SidecarError(
                code="TTS_ENGINE_ERROR",
                step="synthesize",
                message=f"Failed to load ChatterboxMultilingualTTS weights: {exc}",
                status_code=503,
                retriable=False,
            ) from exc

    def unload(self) -> None:
        self._model = None
        self._backend = None
        self._worker_cmd = None
        self.is_loaded = False
        clear_unified_memory_caches()

    def synthesize(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: Path,
        emotion: EmotionTag,
        output_wav_path: Path,
    ) -> SynthesisMetrics:
        if not self.is_loaded:
            self.load()

        params = CHATTERBOX_EMOTION_PARAMS[emotion]
        if self._backend == "worker" and self._worker_cmd:
            return run_external_tts_worker(
                engine_name=self.name,
                worker_cmd=self._worker_cmd,
                payload={
                    "engine": self.name,
                    "text": text,
                    "target_lang": target_lang.lower(),
                    "ref_wav_path": str(ref_wav_path),
                    "emotion": emotion.value,
                    "exaggeration": params["exaggeration"],
                    "cfg_weight": params["cfg_weight"],
                },
                output_wav_path=output_wav_path,
            )

        t0 = time.perf_counter()
        try:
            wav_obj = self._model.generate(
                text,
                language_id=target_lang.lower(),
                audio_prompt_path=str(ref_wav_path),
                exaggeration=params["exaggeration"],
                cfg_weight=params["cfg_weight"],
            )
            if hasattr(wav_obj, "detach"):
                samples = wav_obj.detach().cpu().numpy()
            else:
                samples = np.asarray(wav_obj)
            samples = np.squeeze(samples).astype(np.float32)
            sr = int(getattr(self._model, "sr", 24000))
        except Exception as exc:
            raise SidecarError(
                code="TTS_ENGINE_ERROR",
                step="synthesize",
                message=f"Chatterbox synthesis failed: {exc}",
                status_code=500,
                retriable=False,
            ) from exc

        atomic_write_wav(output_wav_path, samples, sr)
        elapsed_s = max(0.0, time.perf_counter() - t0)
        duration_s = max(1e-3, len(samples) / float(sr))
        return SynthesisMetrics(
            output_wav_path=str(output_wav_path),
            duration_ms=max(1, int(round(duration_s * 1000.0))),
            sample_rate_hz=sr,
            rtf=round(elapsed_s / duration_s, 4),
        )
