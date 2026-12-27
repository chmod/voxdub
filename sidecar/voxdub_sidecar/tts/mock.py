"""Deterministic voiced harmonic speech-envelope WAV synthesizer for zero-download testing."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from voxdub_sidecar.audio_stubs import atomic_write_wav
from voxdub_sidecar.models import EmotionTag, SidecarError
from voxdub_sidecar.tts.base import SynthesisMetrics


def _estimate_reference_pitch_hz(ref_wav_path: Path) -> float:
    """Estimate dominant fundamental voice pitch in [85 Hz, 420 Hz] from `ref_wav_path`."""
    if not ref_wav_path.is_file():
        raise SidecarError(
            code="INPUT_FILE_NOT_FOUND",
            step="synthesize",
            message=f"Reference WAV not found: {ref_wav_path}",
            status_code=404,
            retriable=False,
        )
    try:
        data, sr = sf.read(str(ref_wav_path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise SidecarError(
            code="INVALID_AUDIO_FILE",
            step="synthesize",
            message=f"Failed to read reference WAV {ref_wav_path}: {exc}",
            status_code=400,
            retriable=False,
        ) from exc

    if data.shape[0] < 256 or sr <= 0:
        return 190.0

    mono = np.mean(data[: min(data.shape[0], sr * 4)], axis=1)
    if float(np.max(np.abs(mono))) < 1e-4:
        return 190.0

    freqs = np.fft.rfftfreq(len(mono), d=1.0 / float(sr))
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    band = (freqs >= 85.0) & (freqs <= 420.0)
    if not np.any(band):
        return 190.0
    band_freqs = freqs[band]
    band_spec = spec[band]
    peak_hz = float(band_freqs[int(np.argmax(band_spec))])
    return float(np.clip(peak_hz, 85.0, 420.0))


class MockFormantTTSAdapter:
    """Fast deterministic speech-envelope synthesizer modulated by emotion, text length, and ref pitch."""

    name = "mock"
    SAMPLE_RATE_HZ = 24000

    def __init__(self) -> None:
        self.is_loaded = False

    def load(self) -> None:
        self.is_loaded = True

    def unload(self) -> None:
        self.is_loaded = False

    def synthesize(
        self,
        text: str,
        target_lang: str,
        ref_wav_path: Path,
        emotion: EmotionTag,
        output_wav_path: Path,
    ) -> SynthesisMetrics:
        t0 = time.perf_counter()
        base_f0 = _estimate_reference_pitch_hz(ref_wav_path)

        # Deterministic per-line RNG seeded by (target_lang, emotion, text)
        digest = hashlib.sha256(f"{target_lang}:{emotion.value}:{text}".encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)

        char_count = max(1, len(text.strip()))
        if emotion == EmotionTag.EXCITED:
            chars_per_sec = 16.0
            pitch_mult = 1.24
            amplitude = 0.42
            vibrato_hz, vibrato_depth = 6.2, 0.045
            noise_gain = 0.02
        elif emotion == EmotionTag.ANGRY:
            chars_per_sec = 14.8
            pitch_mult = 0.94
            amplitude = 0.46
            vibrato_hz, vibrato_depth = 4.5, 0.025
            noise_gain = 0.035
        elif emotion == EmotionTag.WHISPER:
            chars_per_sec = 11.8
            pitch_mult = 1.02
            amplitude = 0.13
            vibrato_hz, vibrato_depth = 3.0, 0.01
            noise_gain = 0.09
        else:  # NEUTRAL
            chars_per_sec = 13.8
            pitch_mult = 1.0
            amplitude = 0.30
            vibrato_hz, vibrato_depth = 4.8, 0.02
            noise_gain = 0.015

        duration_s = float(np.clip(0.32 + (char_count / chars_per_sec), 0.35, 12.0))
        sr = self.SAMPLE_RATE_HZ
        num_samples = max(240, int(round(duration_s * sr)))
        t = np.linspace(0.0, duration_s, num_samples, endpoint=False)

        # Intonation + vibrato instantaneous frequency -> continuous phase integral
        f0_center = base_f0 * pitch_mult
        intonation = 1.0 + 0.08 * np.sin(2.0 * np.pi * t / max(duration_s, 0.2))
        vibrato = 1.0 + vibrato_depth * np.sin(2.0 * np.pi * vibrato_hz * t)
        inst_freq = f0_center * intonation * vibrato
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)

        # Harmonic glottal-like stack
        harmonic_weights = (
            (1.0, 0.65, 0.45, 0.28, 0.16)
            if emotion in (EmotionTag.ANGRY, EmotionTag.EXCITED)
            else (1.0, 0.48, 0.24, 0.10, 0.05)
        )
        voiced = np.zeros_like(t)
        for h_idx, weight in enumerate(harmonic_weights, start=1):
            if f0_center * h_idx < (0.45 * sr):
                voiced += weight * np.sin(h_idx * phase)
        voiced /= max(1e-6, float(np.max(np.abs(voiced))))

        # Syllable cadence envelope (~4.5 syllables/sec) + soft attack/release fade
        syllable_rate = 4.8 if emotion == EmotionTag.EXCITED else 4.1
        syllable_env = 0.35 + 0.65 * np.square(np.sin(np.pi * syllable_rate * t))
        fade_len = min(int(0.025 * sr), num_samples // 4)
        edge_env = np.ones_like(t)
        if fade_len > 1:
            ramp = np.linspace(0.0, 1.0, fade_len)
            edge_env[:fade_len] = ramp
            edge_env[-fade_len:] = ramp[::-1]

        aspirated = rng.normal(0.0, 1.0, size=num_samples)
        if emotion == EmotionTag.WHISPER:
            signal = (0.35 * amplitude * voiced + noise_gain * aspirated) * syllable_env * edge_env
        else:
            signal = (amplitude * voiced + noise_gain * aspirated) * syllable_env * edge_env

        samples = np.clip(signal, -0.95, 0.95).astype(np.float32)
        atomic_write_wav(output_wav_path, samples, sr)

        elapsed_s = max(0.0, time.perf_counter() - t0)
        duration_ms = max(1, int(round(num_samples * 1000.0 / sr)))
        rtf = round(elapsed_s / max(duration_s, 1e-3), 4)
        return SynthesisMetrics(
            output_wav_path=str(output_wav_path),
            duration_ms=duration_ms,
            sample_rate_hz=sr,
            rtf=rtf,
        )
