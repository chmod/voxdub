"""Phase 1 deterministic audio-DSP implementations for separation, voice banking, and VAD segmentation."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from voxdub_sidecar.models import (
    CharacterVoiceProfile,
    EmotionTag,
    SidecarError,
    SpeakerBank,
    TranscriptSegment,
    VoiceRefClip,
)

_PLACEHOLDER_PHRASES_EN = (
    "Watch out!",
    "Hold on tight everyone!",
    "Look over there by the launchpad, something strange is glowing!",
    "We have to recalibrate the booster rockets before the countdown reaches zero!",
)

_PLACEHOLDER_PHRASES_GENERIC = (
    "Line one!",
    "Ready for the next cartoon scene!",
    "Let us hurry over to the control tower right away!",
    "Keep steady on course while we check every signal on the radar screen!",
)


def atomic_write_wav(target_path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write a PCM_16 WAV file atomically via a PID-scoped `.tmp` file and `os.replace`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(
        f".{target_path.stem}.tmp.{os.getpid()}{target_path.suffix or '.wav'}"
    )
    try:
        sf.write(str(tmp_path), samples, sample_rate, format="WAV", subtype="PCM_16")
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _read_audio_checked(wav_path: Path, step: str) -> tuple[np.ndarray, int]:
    if not wav_path.is_file():
        raise SidecarError(
            code="INPUT_FILE_NOT_FOUND",
            step=step,
            message=f"Audio file does not exist: {wav_path}",
            status_code=404,
            retriable=False,
        )
    try:
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise SidecarError(
            code="INVALID_AUDIO_FILE",
            step=step,
            message=f"Failed to decode WAV file {wav_path}: {exc}",
            status_code=400,
            retriable=False,
        ) from exc

    if data.shape[0] == 0 or sr <= 0:
        raise SidecarError(
            code="EMPTY_AUDIO_FILE",
            step=step,
            message=f"Audio file contains zero samples: {wav_path}",
            status_code=400,
            retriable=False,
        )
    return data, int(sr)


def _build_vocal_bandpass_mask(num_samples: int, sample_rate: int) -> np.ndarray:
    """Build smooth-edged FFT bandpass mask for 250 Hz - 3800 Hz vocal fundamental + formants."""
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / float(sample_rate))
    mask = np.zeros_like(freqs, dtype=np.float32)

    low_stop, low_pass = 200.0, 250.0
    high_pass, high_stop = 3800.0, 4100.0

    in_pass = (freqs >= low_pass) & (freqs <= high_pass)
    mask[in_pass] = 1.0

    low_taper = (freqs > low_stop) & (freqs < low_pass)
    if np.any(low_taper):
        phase = (freqs[low_taper] - low_stop) / (low_pass - low_stop)
        mask[low_taper] = 0.5 * (1.0 - np.cos(np.pi * phase))

    high_taper = (freqs > high_pass) & (freqs < high_stop)
    if np.any(high_taper):
        phase = (high_stop - freqs[high_taper]) / (high_stop - high_pass)
        mask[high_taper] = 0.5 * (1.0 - np.cos(np.pi * phase))

    return mask


def separate_vocals_and_background(
    input_wav_path: Path,
    output_dir: Path,
    *,
    step: str = "separate",
) -> tuple[Path, Path]:
    """Separate input WAV into vocal-band stem and -9 dB attenuated complement background stem."""
    data, sr = _read_audio_checked(input_wav_path, step=step)
    num_samples, num_channels = data.shape

    mask = _build_vocal_bandpass_mask(num_samples, sr)[:, np.newaxis]
    spectrum = np.fft.rfft(data, axis=0)
    vocals = np.fft.irfft(spectrum * mask, n=num_samples, axis=0).astype(np.float32)

    attenuation = float(10.0 ** (-9.0 / 20.0))
    background = ((data - vocals) * attenuation).astype(np.float32)

    vocals = np.clip(vocals, -1.0, 1.0)
    background = np.clip(background, -1.0, 1.0)

    if num_channels == 1:
        vocals_out: np.ndarray = vocals[:, 0]
        background_out: np.ndarray = background[:, 0]
    else:
        vocals_out = vocals
        background_out = background

    stem = input_wav_path.stem
    vocals_path = output_dir / f"{stem}_vocals.wav"
    background_path = output_dir / f"{stem}_background.wav"

    atomic_write_wav(vocals_path, vocals_out, sr)
    atomic_write_wav(background_path, background_out, sr)
    return vocals_path, background_path


def _classify_emotion_and_energy(mono_slice: np.ndarray) -> tuple[EmotionTag, float]:
    if mono_slice.size == 0:
        return EmotionTag.NEUTRAL, -60.0
    rms = float(np.sqrt(np.mean(np.square(mono_slice, dtype=np.float64))))
    energy_db = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    peak = float(np.max(np.abs(mono_slice)))
    crest_db = 20.0 * math.log10(max(peak, 1e-6) / max(rms, 1e-6))

    if energy_db < -28.0:
        emotion = EmotionTag.WHISPER
    elif energy_db > -10.5 and crest_db < 8.5:
        emotion = EmotionTag.ANGRY
    elif energy_db > -13.5 or crest_db > 11.5:
        emotion = EmotionTag.EXCITED
    else:
        emotion = EmotionTag.NEUTRAL
    return emotion, energy_db


def _detect_speech_windows_ms(
    mono: np.ndarray,
    sr: int,
    *,
    min_gap_ms: int = 160,
    min_window_ms: int = 180,
) -> list[tuple[int, int]]:
    total_ms = max(1, int(round(len(mono) * 1000.0 / sr)))
    hop = max(1, int(round(0.02 * sr)))  # 20 ms hop
    win = max(hop, int(round(0.04 * sr)))  # 40 ms window

    frame_dbs: list[float] = []
    frame_starts: list[int] = []
    for start in range(0, len(mono), hop):
        chunk = mono[start : start + win]
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))) if chunk.size else 0.0
        frame_dbs.append(20.0 * math.log10(max(rms, 1e-7)))
        frame_starts.append(start)

    if not frame_dbs:
        return [(0, total_ms)]

    db_arr = np.asarray(frame_dbs, dtype=np.float64)
    peak_db = float(np.max(db_arr))
    if peak_db < -65.0:
        return [(0, total_ms)]

    threshold_db = max(-48.0, peak_db - 16.0)
    active_flags = db_arr >= threshold_db

    raw_windows: list[tuple[int, int]] = []
    in_run = False
    run_start_ms = 0

    for idx, is_active in enumerate(active_flags):
        t_ms = int(round(frame_starts[idx] * 1000.0 / sr))
        if is_active and not in_run:
            in_run = True
            run_start_ms = t_ms
        elif not is_active and in_run:
            in_run = False
            raw_windows.append((run_start_ms, max(run_start_ms + 1, min(total_ms, t_ms))))
    if in_run:
        raw_windows.append((run_start_ms, total_ms))

    if not raw_windows:
        return [(0, total_ms)]

    merged: list[tuple[int, int]] = [raw_windows[0]]
    for start_ms, end_ms in raw_windows[1:]:
        prev_start, prev_end = merged[-1]
        if start_ms - prev_end <= min_gap_ms:
            merged[-1] = (prev_start, max(prev_end, end_ms))
        else:
            merged.append((start_ms, end_ms))

    filtered = [(s, e) for (s, e) in merged if (e - s) >= min_window_ms]
    return filtered if filtered else [(0, total_ms)]


def _slice_reference_windows_ms(
    windows: list[tuple[int, int]],
    total_ms: int,
) -> list[tuple[int, int]]:
    """Select clean 6-12s voice reference windows, falling back cleanly for short <6s test tracks."""
    if total_ms <= 6000:
        # Short test fixture (<6s): choose longest active window >= 800 ms, or full track
        longest = max(windows, key=lambda w: w[1] - w[0]) if windows else (0, total_ms)
        if (longest[1] - longest[0]) >= 800:
            return [longest]
        return [(0, total_ms)]

    clips: list[tuple[int, int]] = []
    acc_start: int | None = None
    acc_end: int = 0
    for start_ms, end_ms in windows:
        # Subdivide very long continuous windows into <=10s reference clips
        cursor = start_ms
        while (end_ms - cursor) > 12000:
            if acc_start is not None and (acc_end - acc_start) >= 3000:
                clips.append((acc_start, acc_end))
                acc_start = None
            clips.append((cursor, cursor + 10000))
            cursor += 10000

        if acc_start is None:
            acc_start = cursor
            acc_end = end_ms
        elif (end_ms - acc_start) <= 12000:
            acc_end = end_ms
        else:
            clips.append((acc_start, acc_end))
            acc_start = cursor
            acc_end = end_ms

        if acc_start is not None and (acc_end - acc_start) >= 6000:
            clips.append((acc_start, acc_end))
            acc_start = None

    if acc_start is not None and (acc_end - acc_start) >= 1000:
        clips.append((acc_start, acc_end))

    if not clips:
        clips.append((0, min(total_ms, 10000)))
    return clips[:4]


def diarize_and_bank(
    series_id: str,
    target_lang: str,
    vocals_wav_paths: list[Path],
    output_dir: Path,
    *,
    step: str = "diarize-and-bank",
) -> SpeakerBank:
    """Slice clean speech reference clips across target-language vocals into `<LANG>_CHAR_*` profiles."""
    if not vocals_wav_paths:
        raise SidecarError(
            code="EMPTY_VOCALS_LIST",
            step=step,
            message="At least one vocals_wav_path is required for speaker banking.",
            status_code=400,
            retriable=False,
        )

    lang_prefix = target_lang.strip().upper()
    output_dir.mkdir(parents=True, exist_ok=True)

    characters_by_id: dict[str, list[VoiceRefClip]] = {}
    clip_counter = 0

    for track_idx, wav_path in enumerate(vocals_wav_paths):
        data, sr = _read_audio_checked(wav_path, step=step)
        mono = np.mean(data, axis=1).astype(np.float32)
        total_ms = max(1, int(round(len(mono) * 1000.0 / sr)))
        vad_windows = _detect_speech_windows_ms(mono, sr)
        ref_windows = _slice_reference_windows_ms(vad_windows, total_ms)

        speaker_slot = 1 if track_idx == 0 else min(2, track_idx + 1)
        speaker_id = f"{lang_prefix}_CHAR_{speaker_slot:02d}"

        for start_ms, end_ms in ref_windows:
            start_idx = max(0, int(round(start_ms * sr / 1000.0)))
            end_idx = min(len(mono), max(start_idx + 1, int(round(end_ms * sr / 1000.0))))
            clip_samples = mono[start_idx:end_idx]
            duration_ms = max(1, int(round(len(clip_samples) * 1000.0 / sr)))
            emotion, energy_db = _classify_emotion_and_energy(clip_samples)

            clip_counter += 1
            clip_id = f"clip_{clip_counter:03d}"
            clip_wav_path = output_dir / f"{speaker_id}_{clip_id}.wav"
            atomic_write_wav(clip_wav_path, clip_samples, sr)

            characters_by_id.setdefault(speaker_id, []).append(
                VoiceRefClip(
                    clip_id=clip_id,
                    wav_path=str(clip_wav_path.resolve()),
                    duration_ms=duration_ms,
                    emotion=emotion,
                    energy_db=energy_db,
                )
            )

    characters = [
        CharacterVoiceProfile(
            speaker_id=spk_id,
            display_name=f"Character {idx}",
            clips=clips,
        )
        for idx, (spk_id, clips) in enumerate(sorted(characters_by_id.items()), start=1)
    ]

    return SpeakerBank(
        series_id=series_id,
        target_lang=target_lang,
        characters=characters,
    )


def _placeholder_text_for_budget(lang: str, budget_ms: int) -> str:
    phrases = _PLACEHOLDER_PHRASES_EN if lang.lower().startswith("en") else _PLACEHOLDER_PHRASES_GENERIC
    if budget_ms < 900:
        return phrases[0]
    if budget_ms < 2000:
        return phrases[1]
    if budget_ms < 3500:
        return phrases[2]
    return phrases[3]


def transcribe_speech_windows(
    lang: str,
    vocals_wav_path: Path,
    *,
    step: str = "transcribe",
) -> list[TranscriptSegment]:
    """Detect active speech windows via RMS-energy VAD and emit timed `TranscriptSegment` items."""
    data, sr = _read_audio_checked(vocals_wav_path, step=step)
    mono = np.mean(data, axis=1).astype(np.float32)
    raw_windows = _detect_speech_windows_ms(mono, sr)

    # Split overly long continuous speech windows (>5.5s) into natural cartoon utterance chunks
    bounded_windows: list[tuple[int, int]] = []
    for start_ms, end_ms in raw_windows:
        cursor = start_ms
        while (end_ms - cursor) > 5500:
            bounded_windows.append((cursor, cursor + 3500))
            cursor += 3500
        if end_ms > cursor:
            bounded_windows.append((cursor, end_ms))

    segments: list[TranscriptSegment] = []
    for idx, (start_ms, end_ms) in enumerate(bounded_windows, start=1):
        safe_end_ms = max(start_ms + 1, end_ms)
        budget_ms = safe_end_ms - start_ms
        s_idx = max(0, int(round(start_ms * sr / 1000.0)))
        e_idx = min(len(mono), max(s_idx + 1, int(round(safe_end_ms * sr / 1000.0))))
        emotion, _ = _classify_emotion_and_energy(mono[s_idx:e_idx])

        segments.append(
            TranscriptSegment(
                segment_id=f"seg_{idx:04d}",
                start_ms=start_ms,
                end_ms=safe_end_ms,
                duration_budget_ms=budget_ms,
                source_speaker_cluster="SRC_SPK_01",
                emotion=emotion,
                source_text=_placeholder_text_for_budget(lang, budget_ms),
                translated_text=None,
                synthesized_wav_path=None,
            )
        )

    return segments
