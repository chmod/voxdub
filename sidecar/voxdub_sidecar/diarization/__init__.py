"""Speaker diarization and voice banking adapters (`pyannote` and `vad_stub`)."""

from __future__ import annotations

from voxdub_sidecar.diarization.pyannote_adapter import (
    EpisodeTurnEmbedding,
    PyAnnoteVoiceBanker,
    bank_clustered_turns,
    strip_overlapping_turns,
)

__all__ = [
    "EpisodeTurnEmbedding",
    "PyAnnoteVoiceBanker",
    "bank_clustered_turns",
    "strip_overlapping_turns",
]
