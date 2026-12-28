"""Local Apple Silicon Chatterbox Multilingual zero-shot TTS adapter (`chatterbox-mlx` / `chatterbox-tts`)."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
import tempfile
import time
import unicodedata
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

CHATTERBOX_EMOTION_PARAMS: dict[EmotionTag, dict[str, float]] = {
    EmotionTag.NEUTRAL: {"exaggeration": 0.35, "cfg_weight": 0.55},
    EmotionTag.EXCITED: {"exaggeration": 0.55, "cfg_weight": 0.50},
    EmotionTag.ANGRY: {"exaggeration": 0.60, "cfg_weight": 0.55},
    EmotionTag.WHISPER: {"exaggeration": 0.25, "cfg_weight": 0.60},
}


def prepare_text_for_chatterbox(text: str, target_lang: str) -> str:
    """Normalize punctuation so Chatterbox `punc_norm` never turns Greek ';' into a trailing comma ','."""
    cleaned = text.strip()
    if not cleaned:
        return cleaned
    if target_lang.lower().startswith("el"):
        # Standard Greek uses ';' (U+003B) or ';' (U+037E) as its question mark,
        # whereas Chatterbox's English `punc_norm` replaces ';' with ',' (causing post-comma babble!).
        cleaned = cleaned.replace("\u037e", "?").replace(";", "?")
    return cleaned


def ensure_nfkd_multilingual_tokenizer(model: Any) -> None:
    """Restore ResembleAI's training-time NFKD normalization on `chatterbox-mlx`'s MTLTokenizer.

    `chatterbox-mlx` changed `MTLTokenizer.preprocess_text` from `NFKD` to `NFC`, which routes
    composed Greek accented vowels (`ά, έ, ή, ί, ό, ύ, ώ` -> IDs 2395..2401) to untrained
    embedding rows instead of trained base letters + combining diacritics (`U+0301` ID 764).
    """
    tok = getattr(model, "tokenizer", None)
    if tok is None or getattr(tok, "_voxdub_nfkd_patched", False):
        return
    if not hasattr(tok, "preprocess_text"):
        return

    def _nfkd_preprocess_text(
        raw_text: str,
        language_id: str | None = None,
        lowercase: bool = True,
        normalize_unicode: bool = True,
    ) -> str:
        out = raw_text.lower() if lowercase else raw_text
        if normalize_unicode:
            out = unicodedata.normalize("NFKD", out)
        return out

    tok.preprocess_text = _nfkd_preprocess_text
    tok._voxdub_nfkd_patched = True


def _compact_internal_dead_pauses(
    arr: np.ndarray,
    *,
    sample_rate: int,
    gate: float,
    max_pause_ms: int = 75,
    trigger_pause_ms: int = 150,
) -> np.ndarray:
    """Shorten unnatural mid-utterance dead pauses (>150 ms below gate) down to 75 ms with 10 ms crossfade."""
    hop = max(32, int(0.01 * sample_rate))  # 10 ms hop
    if arr.size <= hop * 16:
        return arr

    n_frames = (len(arr) + hop - 1) // hop
    active = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        s = i * hop
        e = min(len(arr), s + hop * 2)
        rms = float(np.sqrt(np.mean(np.square(arr[s:e], dtype=np.float64))))
        active[i] = rms >= gate

    trigger_frames = max(2, trigger_pause_ms // 10)
    keep_pause_samples = max(hop, int((max_pause_ms / 1000.0) * sample_rate))
    fade_samples = min(keep_pause_samples // 2, max(16, int(0.008 * sample_rate)))

    pieces: list[np.ndarray] = []
    idx = 0
    cursor_sample = 0
    while idx < n_frames:
        if active[idx]:
            idx += 1
            continue
        run_start = idx
        while idx < n_frames and not active[idx]:
            idx += 1
        run_len = idx - run_start
        # Only compact internal pauses (strictly between active regions) exceeding trigger_frames
        if run_start > 0 and idx < n_frames and run_len >= trigger_frames:
            gap_start = run_start * hop
            gap_end = min(len(arr), idx * hop)
            if (gap_end - gap_start) > keep_pause_samples + fade_samples:
                half_keep = keep_pause_samples // 2
                left_end = min(len(arr), gap_start + half_keep)
                right_start = max(left_end, gap_end - (keep_pause_samples - half_keep))
                seg_left = arr[cursor_sample:left_end].copy()
                if len(seg_left) > fade_samples > 1:
                    seg_left[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
                pieces.append(seg_left)
                cursor_sample = right_start
                # Smooth fade-in applied at start of next piece via in-place ramp below
    if not pieces:
        return arr

    tail = arr[cursor_sample:].copy()
    if len(tail) > fade_samples > 1:
        tail[:fade_samples] *= np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    pieces.append(tail)
    return np.concatenate(pieces).astype(np.float32)


def normalize_speech_audio(
    samples: np.ndarray,
    *,
    sample_rate: int = 24000,
    target_rms_db: float = -18.0,
    peak_limit_db: float = -1.5,
    trim_silence: bool = True,
) -> np.ndarray:
    """Trim dead leading/trailing silence, compact internal stalls, and RMS-normalize speech to `-18 dBFS`."""
    arr = np.squeeze(np.asarray(samples, dtype=np.float32))
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1).astype(np.float32)
    if arr.size == 0:
        return arr

    if trim_silence and arr.size > int(0.12 * sample_rate):
        win = max(64, int(0.02 * sample_rate))
        sq = np.square(arr, dtype=np.float64)
        csum = np.empty(len(arr) + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(sq, out=csum[1:])
        starts = np.arange(0, len(arr), win // 2)
        ends = np.minimum(starts + win, len(arr))
        frame_rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / np.maximum(1, ends - starts)))
        peak_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0
        gate = max(10.0 ** (-44.0 / 20.0), peak_rms * 0.055)
        active_idx = np.flatnonzero(frame_rms >= gate)
        if active_idx.size > 0:
            margin = int(0.040 * sample_rate)
            s_pos = max(0, int(starts[active_idx[0]]) - margin)
            e_pos = min(len(arr), int(ends[active_idx[-1]]) + margin)
            if e_pos > s_pos:
                arr = arr[s_pos:e_pos]
        arr = _compact_internal_dead_pauses(arr, sample_rate=sample_rate, gate=gate)

    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if rms < 1e-6:
        return arr

    target_rms = float(10.0 ** (target_rms_db / 20.0))
    gain = min(float(10.0 ** (22.0 / 20.0)), target_rms / rms)
    scaled = arr * gain

    peak_limit = float(10.0 ** (peak_limit_db / 20.0))
    max_abs = float(np.max(np.abs(scaled)))
    if max_abs > peak_limit:
        scaled = (peak_limit * np.tanh(scaled / peak_limit)).astype(np.float32)

    return np.clip(scaled, -peak_limit, peak_limit).astype(np.float32)


def estimate_multilingual_max_tokens(text: str) -> int:
    """Compute character/word-aware speech token ceiling so polysyllabic Greek lines reach EOS naturally."""
    stripped = text.strip()
    return min(900, max(160, len(stripped) * 4, len(stripped.split()) * 28))


class ChatterboxMultilingualAdapter:
    """Zero-shot voice cloning via Resemble AI Chatterbox Multilingual on Apple Silicon (MLX / MPS)."""

    name = "chatterbox"

    def __init__(self) -> None:
        self.is_loaded = False
        self._backend: str | None = None
        self._model: Any = None
        self._worker_cmd: str | None = None
        self._active_ref_wav: str | None = None
        self._conds_cache: dict[str, Any] = {}
        self._norm_ref_cache: dict[str, Path] = {}
        self._norm_ref_dir: tempfile.TemporaryDirectory[str] | None = None

    def _get_normalized_ref_path(self, ref_wav_path: Path) -> str:
        raw_key = str(ref_wav_path.resolve()) if ref_wav_path.exists() else str(ref_wav_path)
        cached = self._norm_ref_cache.get(raw_key)
        if cached is not None and cached.is_file():
            return str(cached)
        if not ref_wav_path.is_file():
            return str(ref_wav_path)
        try:
            data, sr = sf.read(str(ref_wav_path), dtype="float32", always_2d=True)
            mono = np.mean(data, axis=1).astype(np.float32)
            if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-6:
                return str(ref_wav_path)
            # Keep at most the highest-SNR 6.0s contiguous slice so multi-turn clips never bleed voices
            max_prompt_samples = int(6.0 * int(sr))
            if mono.size > int(6.5 * int(sr)) and max_prompt_samples > 0:
                sq = np.square(mono, dtype=np.float64)
                csum = np.empty(len(mono) + 1, dtype=np.float64)
                csum[0] = 0.0
                np.cumsum(sq, out=csum[1:])
                hop = max(1, int(0.1 * int(sr)))
                starts = np.arange(0, len(mono) - max_prompt_samples + 1, hop)
                if starts.size > 0:
                    energies = csum[starts + max_prompt_samples] - csum[starts]
                    best_start = int(starts[int(np.argmax(energies))])
                    mono = mono[best_start : best_start + max_prompt_samples]
            normed = normalize_speech_audio(
                mono,
                sample_rate=int(sr),
                target_rms_db=-18.0,
                peak_limit_db=-1.5,
                trim_silence=True,
            )
            if self._norm_ref_dir is None:
                self._norm_ref_dir = tempfile.TemporaryDirectory(prefix="voxdub_cb_refs_")
            digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
            out_path = Path(self._norm_ref_dir.name) / f"norm_ref_{digest}.wav"
            atomic_write_wav(out_path, normed, int(sr))
            self._norm_ref_cache[raw_key] = out_path
            return str(out_path)
        except Exception:
            return str(ref_wav_path)

    def load(self) -> None:
        worker_cmd = os.environ.get("VOXDUB_CHATTERBOX_CMD", "").strip()
        if worker_cmd:
            self._worker_cmd = worker_cmd
            self._backend = "worker"
            self.is_loaded = True
            return

        has_chatterbox_pkg = importlib.util.find_spec("chatterbox") is not None
        has_legacy_mlx_pkg = importlib.util.find_spec("chatterbox_mlx") is not None
        has_mlx_submodule = (
            has_chatterbox_pkg
            and importlib.util.find_spec("chatterbox.mtl_tts_mlx") is not None
        )

        if not has_chatterbox_pkg and not has_legacy_mlx_pkg:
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

        # 1. Preferred Apple Silicon fast path: `chatterbox-mlx` (`chatterbox.mtl_tts_mlx`)
        if has_mlx_submodule:
            try:
                from chatterbox.mtl_tts_mlx import (  # type: ignore[import-not-found]
                    ChatterboxMultilingualTTSMLX,
                )

                device = "mps" if detect_compute_device() in {"mlx", "mps"} else "cpu"
                self._model = ChatterboxMultilingualTTSMLX.from_pretrained(device=device)
                ensure_nfkd_multilingual_tokenizer(self._model)
                self._backend = "mlx"
                self._active_ref_wav = None
                self._conds_cache.clear()
                self.is_loaded = True
                return
            except Exception as exc:
                raise SidecarError(
                    code="TTS_ENGINE_ERROR",
                    step="synthesize",
                    message=f"Failed to load ChatterboxMultilingualTTSMLX weights: {exc}",
                    status_code=503,
                    retriable=False,
                ) from exc

        # 2. Legacy standalone `chatterbox_mlx` module fallback
        if has_legacy_mlx_pkg:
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
                self._active_ref_wav = None
                self._conds_cache.clear()
                self.is_loaded = True
                return
            except Exception as exc:
                if not has_chatterbox_pkg:
                    raise SidecarError(
                        code="TTS_ENGINE_ERROR",
                        step="synthesize",
                        message=f"Failed to load chatterbox-mlx model: {exc}",
                        status_code=503,
                        retriable=False,
                    ) from exc

        # 3. PyTorch MPS / CPU fallback (`chatterbox.mtl_tts`)
        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore[import-not-found]

            device = "mps" if detect_compute_device() in {"mlx", "mps"} else "cpu"
            self._model = ChatterboxMultilingualTTS.from_pretrained(device=device)
            self._backend = "torch"
            self._active_ref_wav = None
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
        self._active_ref_wav = None
        self._conds_cache.clear()
        self._norm_ref_cache.clear()
        if self._norm_ref_dir is not None:
            try:
                self._norm_ref_dir.cleanup()
            except Exception:
                pass
            self._norm_ref_dir = None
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
        synth_text = prepare_text_for_chatterbox(text, target_lang)
        if self._backend == "worker" and self._worker_cmd:
            return run_external_tts_worker(
                engine_name=self.name,
                worker_cmd=self._worker_cmd,
                payload={
                    "engine": self.name,
                    "text": synth_text,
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
            ensure_nfkd_multilingual_tokenizer(self._model)
            ref_str = self._get_normalized_ref_path(ref_wav_path)
            gen_kwargs: dict[str, Any] = {
                "language_id": target_lang.lower(),
                "exaggeration": params["exaggeration"],
                "cfg_weight": params["cfg_weight"],
            }
            if hasattr(self._model, "prepare_conditionals"):
                if ref_str in self._conds_cache and hasattr(self._model, "conds"):
                    if self._active_ref_wav != ref_str:
                        self._model.conds = self._conds_cache[ref_str]
                        self._active_ref_wav = ref_str
                elif self._active_ref_wav != ref_str:
                    self._model.prepare_conditionals(
                        ref_str,
                        exaggeration=params["exaggeration"],
                    )
                    if getattr(self._model, "conds", None) is not None:
                        self._conds_cache[ref_str] = self._model.conds
                    self._active_ref_wav = ref_str
                gen_kwargs["audio_prompt_path"] = None
            else:
                gen_kwargs["audio_prompt_path"] = ref_str

            token_budget = estimate_multilingual_max_tokens(synth_text)
            if self._backend == "mlx":
                gen_kwargs["show_progress"] = False
                gen_kwargs["max_new_tokens"] = token_budget
            else:
                try:
                    sig = inspect.signature(self._model.generate)
                    if "max_new_tokens" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    ):
                        gen_kwargs["max_new_tokens"] = token_budget
                except (TypeError, ValueError):
                    pass

            wav_obj = self._model.generate(synth_text, **gen_kwargs)
            if hasattr(wav_obj, "detach"):
                samples = wav_obj.detach().cpu().numpy()
            else:
                samples = np.asarray(wav_obj)
            sr = int(getattr(self._model, "sr", 24000))
            target_rms = -23.0 if emotion == EmotionTag.WHISPER else -18.0
            samples = normalize_speech_audio(
                samples,
                sample_rate=sr,
                target_rms_db=target_rms,
                peak_limit_db=-1.5,
                trim_silence=True,
            )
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
