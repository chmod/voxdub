"""LLMAdapter protocol and mapping helpers for style guide extraction and cartoon dub translation."""

from __future__ import annotations

from typing import Protocol

from voxdub_sidecar.models import (
    MappingTable,
    SeriesStyleGuide,
    SpeakerBank,
    SpeakerMapEntry,
    TranscriptSegment,
)


class LLMAdapter(Protocol):
    """Swappable LLM interface supporting offline stubs and OpenAI-compatible servers."""

    def extract_style_guide(
        self,
        series_id: str,
        source_lang: str,
        target_lang: str,
        reference_segments: list[TranscriptSegment],
        speaker_bank: SpeakerBank,
        model: str,
    ) -> SeriesStyleGuide: ...

    def translate_segments(
        self,
        source_lang: str,
        target_lang: str,
        segments: list[TranscriptSegment],
        style_guide: SeriesStyleGuide,
        mapping: MappingTable,
        model: str,
    ) -> list[TranscriptSegment]: ...


def should_translate_segment(
    segment: TranscriptSegment,
    mapping_by_cluster: dict[str, SpeakerMapEntry],
    has_explicit_entries: bool,
) -> bool:
    """Return True iff `segment` maps to a dubbed speaker rather than `skip_sfx`."""
    entry = mapping_by_cluster.get(segment.source_speaker_cluster)
    if entry is not None:
        return entry.action == "map"
    return not has_explicit_entries
