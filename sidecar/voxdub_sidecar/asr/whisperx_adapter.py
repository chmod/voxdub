"""WhisperX (`large-v3-turbo` + Wav2Vec2 alignment + `pyannote` speaker assignment) ASR adapter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from voxdub_sidecar.audio_stubs import _classify_emotion_and_energy, _read_audio_checked
from voxdub_sidecar.diarization.pyannote_adapter import l2_normalize
from voxdub_sidecar.hf_auth import require_hf_token
from voxdub_sidecar.memory import UnifiedMemoryCoordinator
from voxdub_sidecar.models import TranscriptSegment
from voxdub_sidecar.worker_bridge import AudioMLWorkerBridge


def build_transcribe_output_from_raw(
    *,
    vocals_wav_path: Path,
    raw_segments: list[dict[str, Any]],
    raw_speaker_embeddings: dict[str, list[float]] | None = None,
    diarize: bool = True,
    step: str = "transcribe",
) -> tuple[list[TranscriptSegment], dict[str, list[float]]]:
    """Normalize WhisperX + diarization segments into `TranscriptSegment` items and `SRC_SPK_*` centroids."""
    data, sr = _read_audio_checked(vocals_wav_path, step=step)
    mono = np.mean(data, axis=1).astype(np.float32)

    cleaned: list[tuple[int, int, str, str]] = []
    talk_time_by_raw_spk: dict[str, int] = {}

    for seg in raw_segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        start_s = max(0.0, float(seg.get("start") or 0.0))
        end_s = max(start_s, float(seg.get("end") or start_s))
        start_ms = max(0, int(round(start_s * 1000.0)))
        end_ms = max(start_ms + 1, int(round(end_s * 1000.0)))
        raw_spk = str(seg.get("speaker") or "SPEAKER_00") if diarize else "SPEAKER_00"
        cleaned.append((start_ms, end_ms, text, raw_spk))
        talk_time_by_raw_spk[raw_spk] = talk_time_by_raw_spk.get(raw_spk, 0) + (end_ms - start_ms)

    if diarize and talk_time_by_raw_spk:
        ranked_raw_speakers = sorted(
            talk_time_by_raw_spk.keys(),
            key=lambda spk: (-talk_time_by_raw_spk[spk], spk),
        )
        speaker_map = {
            raw_spk: f"SRC_SPK_{rank:02d}"
            for rank, raw_spk in enumerate(ranked_raw_speakers, start=1)
        }
    else:
        speaker_map = {"SPEAKER_00": "SRC_SPK_01"}

    segments: list[TranscriptSegment] = []
    for idx, (start_ms, end_ms, text, raw_spk) in enumerate(cleaned, start=1):
        budget_ms = max(1, end_ms - start_ms)
        s_idx = max(0, int(round(start_ms * sr / 1000.0)))
        e_idx = min(len(mono), max(s_idx + 1, int(round(end_ms * sr / 1000.0))))
        emotion, _ = _classify_emotion_and_energy(mono[s_idx:e_idx])
        cluster_id = speaker_map.get(raw_spk, "SRC_SPK_01")

        segments.append(
            TranscriptSegment(
                segment_id=f"seg_{idx:04d}",
                start_ms=start_ms,
                end_ms=end_ms,
                duration_budget_ms=budget_ms,
                source_speaker_cluster=cluster_id,
                emotion=emotion,
                source_text=text,
                translated_text=None,
                synthesized_wav_path=None,
            )
        )

    speaker_centroids: dict[str, list[float]] = {}
    if diarize and raw_speaker_embeddings:
        for raw_spk, norm_spk in speaker_map.items():
            vec = raw_speaker_embeddings.get(raw_spk)
            if vec:
                arr = l2_normalize(np.asarray(vec, dtype=np.float32))
                if float(np.linalg.norm(arr)) > 1e-6:
                    speaker_centroids[norm_spk] = [round(float(x), 6) for x in arr.tolist()]

    return segments, speaker_centroids


class WhisperXTranscriber:
    """Managed WhisperX + Wav2Vec2 alignment + optional `pyannote` speaker diarization adapter."""

    stage_key = "whisperx"

    def __init__(
        self,
        *,
        coordinator: UnifiedMemoryCoordinator,
        worker_bridge: AudioMLWorkerBridge,
    ) -> None:
        self._coordinator = coordinator
        self._bridge = worker_bridge

    def transcribe(
        self,
        *,
        lang: str,
        vocals_wav_path: Path,
        diarize: bool = True,
        step: str = "transcribe",
    ) -> tuple[list[TranscriptSegment], dict[str, list[float]]]:
        hf_token = require_hf_token(step=step) if diarize else None
        _read_audio_checked(vocals_wav_path, step=step)
        whisper_model = os.environ.get("VOXDUB_WHISPER_MODEL", "large-v3-turbo").strip() or "large-v3-turbo"

        def _load() -> AudioMLWorkerBridge:
            self._bridge.request(
                "load_stage",
                {
                    "stage": "whisperx",
                    "whisper_model": whisper_model,
                },
                step=step,
            )
            return self._bridge

        def _unload() -> None:
            self._bridge.shutdown()

        bridge = self._coordinator.acquire(self.stage_key, _load, _unload)
        res = bridge.request(
            "whisperx_transcribe",
            {
                "lang": lang,
                "vocals_wav_path": str(vocals_wav_path),
                "whisper_model": whisper_model,
                "diarize": diarize,
                "hf_token": hf_token,
            },
            step=step,
        )
        return build_transcribe_output_from_raw(
            vocals_wav_path=vocals_wav_path,
            raw_segments=res.get("segments", []),
            raw_speaker_embeddings=res.get("speaker_embeddings") or {},
            diarize=diarize,
            step=step,
        )
