"""Offline deterministic cartoon style-guide and duration-calibrated translation stub."""

from __future__ import annotations

from voxdub_sidecar.llm.base import should_translate_segment
from voxdub_sidecar.models import (
    EmotionTag,
    GlossaryTerm,
    MappingTable,
    SeriesStyleGuide,
    SpeakerBank,
    StyleCharacterEntry,
    TranscriptSegment,
)

_GREEK_LINES_BY_BUCKET: dict[tuple[str, EmotionTag], str] = {
    ("short", EmotionTag.NEUTRAL): "Πάμε τώρα!",
    ("short", EmotionTag.EXCITED): "Τέλεια, φύγαμε!",
    ("short", EmotionTag.ANGRY): "Σταμάτα αμέσως!",
    ("short", EmotionTag.WHISPER): "Σσσς, άκου εκεί...",
    ("medium", EmotionTag.NEUTRAL): "Κράτα σταθερή πορεία προς τον πύργο ελέγχου.",
    ("medium", EmotionTag.EXCITED): "Κοίτα πόσο γρήγορα ανεβαίνει η ενέργεια!",
    ("medium", EmotionTag.ANGRY): "Ποιος πείραξε πάλι τα κουμπιά της κονσόλας;",
    ("medium", EmotionTag.WHISPER): "Πέρασε σιγά από τη σκιά χωρίς να κάνεις θόρυβο.",
    ("long", EmotionTag.NEUTRAL): "Πρέπει να ελέγξουμε όλους τους προωθητήρες πριν ανάψει το πράσινο σήμα εκτόξευσης.",
    ("long", EmotionTag.EXCITED): "Απίστευτο, το σκάφος μας έσπασε κάθε ρεκόρ ταχύτητας σε ολόκληρο τον γαλαξία!",
    ("long", EmotionTag.ANGRY): "Σας είπα χίλιες φορές να μην πατάτε τον κόκκινο μοχλό την ώρα της στροφής!",
    ("long", EmotionTag.WHISPER): "Μείνετε όλοι χαμηλά πίσω από την πύλη μέχρι να περάσει το ρομπότ περιπολίας.",
}


def _budget_bucket(budget_ms: int) -> str:
    if budget_ms < 1200:
        return "short"
    if budget_ms < 2600:
        return "medium"
    return "long"


def _generic_target_line(target_lang: str, bucket: str, emotion: EmotionTag, source_text: str) -> str:
    lang = target_lang.lower()
    if lang == "el":
        return _GREEK_LINES_BY_BUCKET[(bucket, emotion)]

    cleaned = source_text.strip() or "Ready!"
    if bucket == "short":
        words = cleaned.split()[:3]
        return f"[{lang}] {' '.join(words)}"
    if bucket == "medium":
        words = cleaned.split()[:8]
        return f"[{lang}] {' '.join(words)}"
    return f"[{lang}] {cleaned}"


class StubLLMAdapter:
    """Deterministic zero-network LLM stub for Phase 1 tests and offline PoC runs."""

    def extract_style_guide(
        self,
        series_id: str,
        source_lang: str,
        target_lang: str,
        reference_segments: list[TranscriptSegment],
        speaker_bank: SpeakerBank,
        model: str,
    ) -> SeriesStyleGuide:
        _ = (reference_segments, model)
        is_greek = target_lang.lower() == "el"
        speaker_ids = [c.speaker_id for c in speaker_bank.characters] or [
            f"{target_lang.upper()}_CHAR_01"
        ]

        characters: list[StyleCharacterEntry] = []
        for idx, spk_id in enumerate(speaker_ids, start=1):
            if is_greek:
                characters.append(
                    StyleCharacterEntry(
                        speaker_id=spk_id,
                        canonical_name=f"Ήρωας {idx}",
                        grammatical_gender="masculine" if idx % 2 == 1 else "feminine",
                        register_notes="Φυσικός, ζωντανός προφορικός λόγος κινουμένων σχεδίων.",
                        catchphrases=["Πάμε δυνατά!"],
                    )
                )
            else:
                characters.append(
                    StyleCharacterEntry(
                        speaker_id=spk_id,
                        canonical_name=f"Hero {idx}",
                        grammatical_gender="neutral",
                        register_notes="Expressive colloquial cartoon dialogue.",
                        catchphrases=["Here we go!"],
                    )
                )

        glossary = [
            GlossaryTerm(
                source_term="booster",
                target_term="προωθητήρας" if is_greek else f"booster-{target_lang.lower()}",
                notes="Recurring cartoon vehicle gadget",
            )
        ]
        tone_notes = (
            "Ζωντανός κωμικός ρυθμός καρτούν με αυστηρό σεβασμό στη διάρκεια κάθε ατάκας."
            if is_greek
            else "Upbeat cartoon pacing matched tightly to utterance duration budgets."
        )
        return SeriesStyleGuide(
            series_id=series_id,
            source_lang=source_lang,
            target_lang=target_lang,
            characters=characters,
            glossary=glossary,
            general_tone_notes=tone_notes,
        )

    def translate_segments(
        self,
        source_lang: str,
        target_lang: str,
        segments: list[TranscriptSegment],
        style_guide: SeriesStyleGuide,
        mapping: MappingTable,
        model: str,
    ) -> list[TranscriptSegment]:
        _ = (source_lang, style_guide, model)
        mapping_by_cluster = {entry.source_speaker_cluster: entry for entry in mapping.entries}
        has_entries = len(mapping.entries) > 0

        results: list[TranscriptSegment] = []
        for seg in segments:
            if not should_translate_segment(seg, mapping_by_cluster, has_entries):
                results.append(seg.model_copy(update={"translated_text": None}))
                continue

            bucket = _budget_bucket(seg.duration_budget_ms)
            line = _generic_target_line(target_lang, bucket, seg.emotion, seg.source_text)
            results.append(seg.model_copy(update={"translated_text": line}))

        return results
