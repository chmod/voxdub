"""Local Apple Silicon adapters for Zyphra ZONOS3-Mini (`zonos`) and OpenMOSS (`moss_tts`)."""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from voxdub_sidecar.audio_stubs import atomic_write_wav
from voxdub_sidecar.models import EmotionTag, SidecarError
from voxdub_sidecar.tts.base import (
    SynthesisMetrics,
    clear_unified_memory_caches,
    detect_compute_device,
    run_external_tts_worker,
)

# Zonos 8-dim emotion conditioning vector:
# [happiness, sadness, disgust, fear, surprise, anger, other, neutral]
ZONOS_EMOTION_VECTORS: dict[EmotionTag, list[float]] = {
    EmotionTag.NEUTRAL: [0.05, 0.02, 0.0, 0.0, 0.03, 0.0, 0.05, 0.85],
    EmotionTag.EXCITED: [0.65, 0.0, 0.0, 0.0, 0.25, 0.0, 0.05, 0.05],
    EmotionTag.ANGRY: [0.0, 0.02, 0.08, 0.0, 0.05, 0.78, 0.05, 0.02],
    EmotionTag.WHISPER: [0.02, 0.08, 0.0, 0.15, 0.05, 0.0, 0.25, 0.45],
}

MOSS_EMOTION_STYLE: dict[EmotionTag, dict[str, Any]] = {
    EmotionTag.NEUTRAL: {"style": "conversational cartoon speech", "temperature": 0.65},
    EmotionTag.EXCITED: {"style": "energetic enthusiastic cartoon exclamation", "temperature": 0.82},
    EmotionTag.ANGRY: {"style": "intense frustrated cartoon shouting", "temperature": 0.78},
    EmotionTag.WHISPER: {"style": "soft hushed sneaky cartoon whisper", "temperature": 0.55},
}


class ZonosAdapter:
    """Zyphra ZONOS3-Mini / Zonos local zero-shot voice cloning adapter (MLX / PyTorch / worker)."""

    name = "zonos"

    def __init__(self) -> None:
        self.is_loaded = False
        self._backend: str | None = None
        self._model: Any = None
        self._worker_cmd: str | None = None

    def load(self) -> None:
        worker_cmd = os.environ.get("VOXDUB_ZONOS_CMD", "").strip()
        if worker_cmd:
            self._worker_cmd = worker_cmd
            self._backend = "worker"
            self.is_loaded = True
            return

        has_zonos3_mlx = importlib.util.find_spec("zonos3_mlx") is not None
        has_zonos = importlib.util.find_spec("zonos") is not None

        if not has_zonos3_mlx and not has_zonos:
            raise SidecarError(
                code="TTS_DEPENDENCY_MISSING",
                step="synthesize",
                message=(
                    "Zyphra Zonos / ZONOS3-Mini runtime is not installed in the sidecar environment. "
                    "Install into an isolated Apple Silicon tool/venv (e.g. `uv pip install zonos3-mlx` "
                    "or Zyphra/Zonos) or set `VOXDUB_ZONOS_CMD` to an isolated `uv run` worker command."
                ),
                status_code=503,
                retriable=False,
            )

        if has_zonos3_mlx:
            try:
                import zonos3_mlx  # type: ignore[import-not-found]

                repo_id = os.environ.get("VOXDUB_ZONOS_MODEL", "Zyphra/ZONOS3-Mini")
                loader = getattr(zonos3_mlx, "load_model", getattr(zonos3_mlx, "Zonos", None))
                if loader is None:
                    raise RuntimeError("zonos3_mlx exposes no load_model / Zonos entrypoint")
                self._model = (
                    loader.from_pretrained(repo_id)
                    if hasattr(loader, "from_pretrained")
                    else loader(repo_id)
                )
                self._backend = "mlx"
                self.is_loaded = True
                return
            except Exception as exc:
                if not has_zonos:
                    raise SidecarError(
                        code="TTS_ENGINE_ERROR",
                        step="synthesize",
                        message=f"Failed to load zonos3-mlx model: {exc}",
                        status_code=503,
                        retriable=False,
                    ) from exc

        try:
            from zonos.model import Zonos  # type: ignore[import-not-found]

            device = "mps" if detect_compute_device() == "mps" else "cpu"
            repo_id = os.environ.get("VOXDUB_ZONOS_MODEL", "Zyphra/Zonos-v0.1-transformer")
            self._model = Zonos.from_pretrained(repo_id, device=device)
            self._backend = "torch"
            self.is_loaded = True
        except Exception as exc:
            raise SidecarError(
                code="TTS_ENGINE_ERROR",
                step="synthesize",
                message=f"Failed to load Zonos model: {exc}",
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

        emotion_vec = ZONOS_EMOTION_VECTORS[emotion]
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
                    "emotion_vector": emotion_vec,
                },
                output_wav_path=output_wav_path,
            )

        t0 = time.perf_counter()
        try:
            if self._backend == "mlx":
                audio_out = self._model.generate(
                    text=text,
                    language=target_lang.lower(),
                    speaker_audio_path=str(ref_wav_path),
                    emotion=emotion_vec,
                )
                samples = np.squeeze(np.asarray(audio_out)).astype(np.float32)
                sr = int(getattr(self._model, "sample_rate", 44100))
            else:
                import torch  # type: ignore[import-not-found]
                from zonos.conditioning import make_cond_dict  # type: ignore[import-not-found]

                ref_audio, ref_sr = sf.read(str(ref_wav_path), dtype="float32", always_2d=True)
                wav_tensor = torch.from_numpy(ref_audio.T)
                speaker = self._model.make_speaker_embedding(wav_tensor, ref_sr)
                cond_dict = make_cond_dict(
                    text=text,
                    speaker=speaker,
                    language=target_lang.lower(),
                    emotion=emotion_vec,
                )
                conditioning = self._model.prepare_conditioning(cond_dict)
                codes = self._model.generate(conditioning)
                wavs = self._model.autoencoder.decode(codes).cpu().numpy()
                samples = np.squeeze(wavs[0]).astype(np.float32)
                sr = int(self._model.autoencoder.sampling_rate)
        except Exception as exc:
            raise SidecarError(
                code="TTS_ENGINE_ERROR",
                step="synthesize",
                message=f"Zonos synthesis failed: {exc}",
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


class MossTTSAdapter:
    """OpenMOSS MOSS-TTS local zero-shot voice cloning adapter (`moss_tts` / isolated worker)."""

    name = "moss_tts"

    def __init__(self) -> None:
        self.is_loaded = False
        self._backend: str | None = None
        self._model: Any = None
        self._worker_cmd: str | None = None

    def load(self) -> None:
        worker_cmd = os.environ.get("VOXDUB_MOSS_TTS_CMD", "").strip()
        if worker_cmd:
            self._worker_cmd = worker_cmd
            self._backend = "worker"
            self.is_loaded = True
            return

        has_moss = importlib.util.find_spec("moss_tts") is not None
        if not has_moss:
            raise SidecarError(
                code="TTS_DEPENDENCY_MISSING",
                step="synthesize",
                message=(
                    "OpenMOSS MOSS-TTS runtime is not installed in the sidecar environment. "
                    "Install OpenMOSS-Team/MOSS-TTS into an isolated `uv` venv (e.g. `uv venv` + "
                    "`uv pip install moss-tts`) and set `VOXDUB_MOSS_TTS_CMD` to the worker command."
                ),
                status_code=503,
                retriable=False,
            )

        try:
            import moss_tts  # type: ignore[import-not-found]

            repo_id = os.environ.get("VOXDUB_MOSS_TTS_MODEL", "OpenMOSS-Team/MOSS-TTS")
            loader = getattr(moss_tts, "MossTTS", getattr(moss_tts, "load_model", None))
            if loader is None:
                raise RuntimeError("moss_tts exposes no MossTTS / load_model entrypoint")
            self._model = (
                loader.from_pretrained(repo_id)
                if hasattr(loader, "from_pretrained")
                else loader(repo_id)
            )
            self._backend = "native"
            self.is_loaded = True
        except Exception as exc:
            raise SidecarError(
                code="TTS_ENGINE_ERROR",
                step="synthesize",
                message=f"Failed to load OpenMOSS MOSS-TTS model: {exc}",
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

        style_cfg = MOSS_EMOTION_STYLE[emotion]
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
                    "style": style_cfg["style"],
                    "temperature": style_cfg["temperature"],
                },
                output_wav_path=output_wav_path,
            )

        t0 = time.perf_counter()
        try:
            audio_out = self._model.synthesize(
                text=text,
                language=target_lang.lower(),
                prompt_wav_path=str(ref_wav_path),
                style=style_cfg["style"],
                temperature=style_cfg["temperature"],
            )
            samples = np.squeeze(np.asarray(audio_out)).astype(np.float32)
            sr = int(getattr(self._model, "sample_rate", 24000))
        except Exception as exc:
            raise SidecarError(
                code="TTS_ENGINE_ERROR",
                step="synthesize",
                message=f"MOSS-TTS synthesis failed: {exc}",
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
