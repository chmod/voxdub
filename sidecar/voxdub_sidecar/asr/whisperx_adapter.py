"""WhisperX (`large-v3-turbo` + Wav2Vec2 alignment + `pyannote` speaker assignment) ASR adapter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from voxdub_sidecar.audio_stubs import _classify_emotion_and_energy, _read_audio_checked
from voxdub_sidecar.diarization.pyannote_adapter import l2_normalize
from voxdub_sidecar.hf_auth import require_hf_token
from voxdub_sidecar.memory import UnifiedMemoryCoordinator
from voxdub_sidecar.models import TranscriptSegment
from voxdub_sidecar.worker_bridge import AudioMLWorkerBridge


def cluster_segment_embeddings(
    raw_segments: list[dict[str, Any]],
    segment_embeddings: list[np.ndarray | list[float] | None],
    *,
    anchor_min_duration_s: float = 1.1,
    distance_threshold: float = 0.62,
    min_anchor_cluster_size: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Cluster per-ASR-segment speaker embeddings via anchor-based cosine agglomerative clustering.

    Avoids `pyannote/speaker-diarization-3.1`'s macro 2-speaker over-merging on fast multi-character
    cartoon dialogue by clustering clean anchor utterances (>= `anchor_min_duration_s`) first, then
    assigning all utterances (including short <1.1s exclamations) to their nearest anchor centroid.
    """
    if not raw_segments:
        return [], {}

    n = len(raw_segments)
    valid_indices: list[int] = []
    norm_vecs: list[np.ndarray] = []
    durations: list[float] = []

    for idx, seg in enumerate(raw_segments):
        emb = segment_embeddings[idx] if idx < len(segment_embeddings) else None
        if emb is None:
            continue
        arr = np.asarray(emb, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if arr.size == 0 or not np.all(np.isfinite(arr)) or norm <= 1e-8:
            continue
        start_s = float(seg.get("start") or 0.0)
        end_s = max(start_s, float(seg.get("end") or start_s))
        valid_indices.append(idx)
        norm_vecs.append(arr / norm)
        durations.append(max(0.05, end_s - start_s))

    if not valid_indices:
        fallback = [dict(s, speaker=str(s.get("speaker") or "SPEAKER_00")) for s in raw_segments]
        return fallback, {}

    embs_mat = np.stack(norm_vecs, axis=0)  # (M, D) float64
    dur_arr = np.asarray(durations, dtype=np.float64)

    if len(valid_indices) == 1:
        labeled = [dict(s, speaker="SPEAKER_00") for s in raw_segments]
        return labeled, {"SPEAKER_00": [round(float(x), 6) for x in embs_mat[0].tolist()]}

    anchor_pos = [i for i, d in enumerate(durations) if d >= anchor_min_duration_s]
    if len(anchor_pos) < 4:
        anchor_pos = list(range(len(valid_indices)))

    anchor_embs = embs_mat[anchor_pos]
    anchor_durs = dur_arr[anchor_pos]

    if len(anchor_pos) == 1:
        anchor_labels = np.zeros(1, dtype=np.int64)
    else:
        anchor_labels = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=distance_threshold,
        ).fit_predict(anchor_embs)

    uniq_ids, counts = np.unique(anchor_labels, return_counts=True)
    qualifying = [int(u) for u, c in zip(uniq_ids, counts, strict=True) if int(c) >= min_anchor_cluster_size]
    if not qualifying:
        qualifying = [int(u) for u in uniq_ids]

    centroids_f64: list[np.ndarray] = []
    for cid in qualifying:
        mask = anchor_labels == cid
        weights = anchor_durs[mask][:, np.newaxis]
        weighted_sum = np.sum(anchor_embs[mask] * weights, axis=0)
        c_norm = float(np.linalg.norm(weighted_sum))
        centroids_f64.append(weighted_sum / max(1e-12, c_norm))

    centroid_mat = np.stack(centroids_f64, axis=0)  # (K, D) float64
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sims = np.einsum("md,kd->mk", embs_mat, centroid_mat)
    sims = np.nan_to_num(sims, nan=-1.0, posinf=1.0, neginf=-1.0)
    best_cluster = np.argmax(sims, axis=1)

    assigned_by_seg_idx: dict[int, str] = {}
    for pos, seg_idx in enumerate(valid_indices):
        assigned_by_seg_idx[seg_idx] = f"SPEAKER_{int(best_cluster[pos]):02d}"

    labeled_segments: list[dict[str, Any]] = []
    last_spk = assigned_by_seg_idx.get(valid_indices[0], "SPEAKER_00")
    for idx, seg in enumerate(raw_segments):
        spk = assigned_by_seg_idx.get(idx)
        if spk is None:
            # Nearest valid segment in index space
            nearest_idx = min(valid_indices, key=lambda vi: abs(vi - idx))
            spk = assigned_by_seg_idx.get(nearest_idx, last_spk)
        last_spk = spk
        updated = dict(seg)
        updated["speaker"] = spk
        labeled_segments.append(updated)

    speaker_embeddings: dict[str, list[float]] = {}
    used_speakers = {s["speaker"] for s in labeled_segments}
    for k_idx, c_vec in enumerate(centroids_f64):
        spk_key = f"SPEAKER_{k_idx:02d}"
        if spk_key in used_speakers:
            speaker_embeddings[spk_key] = [round(float(x), 6) for x in c_vec.tolist()]

    return labeled_segments, speaker_embeddings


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
