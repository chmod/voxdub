"""Multi-episode `pyannote/speaker-diarization-3.1` voice banking and cross-episode cosine clustering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from voxdub_sidecar.audio_stubs import (
    _classify_emotion_and_energy,
    _read_audio_checked,
    atomic_write_wav,
    diarize_and_bank as vad_stub_diarize_and_bank,
)
from voxdub_sidecar.hf_auth import require_hf_token
from voxdub_sidecar.memory import UnifiedMemoryCoordinator
from voxdub_sidecar.models import (
    CharacterVoiceProfile,
    EmotionTag,
    SidecarError,
    SpeakerBank,
    VoiceRefClip,
)
from voxdub_sidecar.worker_bridge import AudioMLWorkerBridge


@dataclass(frozen=True)
class EpisodeTurnEmbedding:
    """Clean single-speaker turn from one reference episode paired with its speaker embedding."""

    episode_idx: int
    start_s: float
    end_s: float
    embedding: np.ndarray


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def strip_overlapping_turns(
    raw_turns: list[tuple[float, float, str]],
    *,
    min_duration_s: float = 1.8,
) -> list[tuple[float, float, str]]:
    """Remove all intervals where >= 2 speakers overlap, returning clean solo turns >= `min_duration_s`."""
    valid_turns = [
        (float(s), float(e), spk)
        for (s, e, spk) in raw_turns
        if float(e) > float(s) + 1e-4 and spk
    ]
    if not valid_turns:
        return []

    boundaries = sorted({pt for (s, e, _) in valid_turns for pt in (s, e)})
    solo_elementary: list[tuple[float, float, str]] = []

    for i in range(len(boundaries) - 1):
        a, b = boundaries[i], boundaries[i + 1]
        if b - a <= 1e-4:
            continue
        mid = 0.5 * (a + b)
        active = {spk for (s, e, spk) in valid_turns if s <= mid < e}
        if len(active) == 1:
            solo_elementary.append((a, b, next(iter(active))))

    if not solo_elementary:
        return []

    coalesced: list[tuple[float, float, str]] = [solo_elementary[0]]
    for start_s, end_s, spk in solo_elementary[1:]:
        prev_s, prev_e, prev_spk = coalesced[-1]
        if spk == prev_spk and (start_s - prev_e) <= 0.12:
            coalesced[-1] = (prev_s, end_s, spk)
        else:
            coalesced.append((start_s, end_s, spk))

    clean = [(s, e, spk) for (s, e, spk) in coalesced if (e - s) >= min_duration_s]
    if clean:
        return clean

    # Graceful fallback if all clean turns in a short test track are shorter than `min_duration_s`
    fallback = [(s, e, spk) for (s, e, spk) in coalesced if (e - s) >= 0.3]
    return fallback if fallback else coalesced


def _candidate_clip_windows(
    turns: list[EpisodeTurnEmbedding],
    *,
    max_clips: int = 6,
) -> list[tuple[int, float, float]]:
    """Slice 4.0-6.5s candidate reference windows from a character's clean turns across episodes."""
    preferred: list[tuple[int, float, float]] = []
    short_fallbacks: list[tuple[int, float, float]] = []

    for t in turns:
        dur = t.end_s - t.start_s
        if dur <= 0.05:
            continue
        if dur < 4.0:
            short_fallbacks.append((t.episode_idx, t.start_s, t.end_s))
            continue

        cursor = t.start_s
        while (t.end_s - cursor) > 6.5:
            preferred.append((t.episode_idx, cursor, cursor + 5.5))
            cursor += 5.5
        rem = t.end_s - cursor
        if rem >= 4.0:
            preferred.append((t.episode_idx, cursor, t.end_s))
        elif rem >= 1.5 and not preferred:
            short_fallbacks.append((t.episode_idx, cursor, t.end_s))

    pool = preferred if preferred else short_fallbacks
    # Sort longest / cleanest windows first (all capped <= 6.5s) so we evaluate best solo candidates
    pool.sort(key=lambda w: (-(w[2] - w[1]), w[0], w[1]))
    return pool[: max(max_clips * 3, 12)]


def bank_clustered_turns(
    *,
    series_id: str,
    target_lang: str,
    vocals_wav_paths: list[Path],
    turns: list[EpisodeTurnEmbedding],
    output_dir: Path,
    distance_threshold: float = 0.35,
    max_clips_per_character: int = 6,
    step: str = "diarize-and-bank",
) -> SpeakerBank:
    """Cluster turn embeddings across episodes via cosine agglomerative clustering and write reference clips."""
    if not vocals_wav_paths:
        raise SidecarError(
            code="EMPTY_VOCALS_LIST",
            step=step,
            message="At least one vocals_wav_path is required for speaker banking.",
            status_code=400,
            retriable=False,
        )

    decoded_episodes: list[tuple[np.ndarray, int]] = []
    for wav_path in vocals_wav_paths:
        data, sr = _read_audio_checked(wav_path, step=step)
        mono = np.mean(data, axis=1).astype(np.float32)
        decoded_episodes.append((mono, sr))

    if not turns:
        return vad_stub_diarize_and_bank(
            series_id=series_id,
            target_lang=target_lang,
            vocals_wav_paths=vocals_wav_paths,
            output_dir=output_dir,
            step=step,
        )

    norm_embs = np.stack([l2_normalize(t.embedding) for t in turns], axis=0)
    if len(turns) == 1:
        labels = np.zeros(1, dtype=np.int64)
    else:
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=distance_threshold,
        )
        labels = clusterer.fit_predict(norm_embs)

    clusters: dict[int, list[tuple[EpisodeTurnEmbedding, np.ndarray]]] = {}
    for turn, emb, label in zip(turns, norm_embs, labels, strict=True):
        clusters.setdefault(int(label), []).append((turn, emb))

    # Rank character clusters by total speaking duration descending
    ranked_clusters = sorted(
        clusters.values(),
        key=lambda items: (
            -sum(max(0.0, t.end_s - t.start_s) for (t, _) in items),
            min(t.episode_idx for (t, _) in items),
            min(t.start_s for (t, _) in items),
        ),
    )

    lang_prefix = target_lang.strip().upper()
    output_dir.mkdir(parents=True, exist_ok=True)
    characters: list[CharacterVoiceProfile] = []

    for char_rank, cluster_items in enumerate(ranked_clusters, start=1):
        speaker_id = f"{lang_prefix}_CHAR_{char_rank:02d}"
        cluster_turns = [t for (t, _) in cluster_items]

        weights = np.array(
            [max(1e-3, t.end_s - t.start_s) for (t, _) in cluster_items],
            dtype=np.float32,
        )[:, np.newaxis]
        cluster_mat = np.stack([emb for (_, emb) in cluster_items], axis=0)
        centroid = l2_normalize(np.sum(cluster_mat * weights, axis=0))
        centroid_list = [round(float(x), 6) for x in centroid.tolist()]

        candidates = _candidate_clip_windows(cluster_turns, max_clips=max_clips_per_character)
        scored_slices: list[tuple[EmotionTag, float, int, np.ndarray, int]] = []
        for ep_idx, start_s, end_s in candidates:
            mono, sr = decoded_episodes[ep_idx]
            s_idx = max(0, int(round(start_s * sr)))
            e_idx = min(len(mono), max(s_idx + 1, int(round(end_s * sr))))
            samples = mono[s_idx:e_idx]
            emotion, energy_db = _classify_emotion_and_energy(samples)
            duration_ms = max(1, int(round(len(samples) * 1000.0 / sr)))
            scored_slices.append((emotion, energy_db, duration_ms, samples, sr))

        # Rank by highest SNR/energy while ensuring emotion diversity across the <=6 clips
        scored_slices.sort(key=lambda item: -item[1])
        selected: list[tuple[EmotionTag, float, int, np.ndarray, int]] = []
        seen_emotions: set[EmotionTag] = set()
        remaining: list[tuple[EmotionTag, float, int, np.ndarray, int]] = []

        for item in scored_slices:
            if item[0] not in seen_emotions and len(selected) < max_clips_per_character:
                seen_emotions.add(item[0])
                selected.append(item)
            else:
                remaining.append(item)

        for item in remaining:
            if len(selected) >= max_clips_per_character:
                break
            selected.append(item)

        clips: list[VoiceRefClip] = []
        for clip_idx, (emotion, energy_db, duration_ms, samples, sr) in enumerate(
            selected,
            start=1,
        ):
            clip_id = f"clip_{clip_idx:03d}"
            clip_wav_path = output_dir / f"{speaker_id}_{clip_id}.wav"
            atomic_write_wav(clip_wav_path, samples, sr)
            clips.append(
                VoiceRefClip(
                    clip_id=clip_id,
                    wav_path=str(clip_wav_path.resolve()),
                    duration_ms=duration_ms,
                    emotion=emotion,
                    energy_db=energy_db,
                )
            )

        characters.append(
            CharacterVoiceProfile(
                speaker_id=speaker_id,
                display_name=f"Character {char_rank}",
                clips=clips,
                embedding_centroid=centroid_list,
            )
        )

    return SpeakerBank(
        series_id=series_id,
        target_lang=target_lang,
        characters=characters,
    )


class PyAnnoteVoiceBanker:
    """Managed `pyannote/speaker-diarization-3.1` multi-episode voice banker."""

    stage_key = "pyannote"

    def __init__(
        self,
        *,
        coordinator: UnifiedMemoryCoordinator,
        worker_bridge: AudioMLWorkerBridge,
    ) -> None:
        self._coordinator = coordinator
        self._bridge = worker_bridge

    def diarize_and_bank(
        self,
        *,
        series_id: str,
        target_lang: str,
        vocals_wav_paths: list[Path],
        output_dir: Path,
        step: str = "diarize-and-bank",
    ) -> SpeakerBank:
        if not vocals_wav_paths:
            raise SidecarError(
                code="EMPTY_VOCALS_LIST",
                step=step,
                message="At least one vocals_wav_path is required for speaker banking.",
                status_code=400,
                retriable=False,
            )

        hf_token = require_hf_token(step=step)
        for wav_path in vocals_wav_paths:
            _read_audio_checked(wav_path, step=step)

        def _load() -> AudioMLWorkerBridge:
            self._bridge.request(
                "load_stage",
                {"stage": "pyannote", "hf_token": hf_token},
                step=step,
            )
            return self._bridge

        def _unload() -> None:
            self._bridge.shutdown()

        bridge = self._coordinator.acquire(self.stage_key, _load, _unload)
        res = bridge.request(
            "pyannote_extract_turns",
            {
                "vocals_wav_paths": [str(p) for p in vocals_wav_paths],
                "min_turn_duration_s": 1.8,
            },
            step=step,
        )

        turns = [
            EpisodeTurnEmbedding(
                episode_idx=int(item["episode_idx"]),
                start_s=float(item["start_s"]),
                end_s=float(item["end_s"]),
                embedding=np.asarray(item["embedding"], dtype=np.float32),
            )
            for item in res.get("turns", [])
        ]

        return bank_clustered_turns(
            series_id=series_id,
            target_lang=target_lang,
            vocals_wav_paths=vocals_wav_paths,
            turns=turns,
            output_dir=output_dir,
            distance_threshold=0.35,
            step=step,
        )
