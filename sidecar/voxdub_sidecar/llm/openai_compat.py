"""OpenAI-compatible `/chat/completions` adapter (Ollama, mlx_lm.server, LM Studio, vLLM, APIs)."""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

import httpx
from pydantic import ValidationError

from voxdub_sidecar.llm.base import should_translate_segment
from voxdub_sidecar.models import (
    MappingTable,
    SeriesStyleGuide,
    SidecarError,
    SpeakerBank,
    TranscriptSegment,
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)

_BIBLE_SAMPLE_LIMIT = 120
_BIBLE_MAX_SPEAKERS = 16
_TRANSLATE_BATCH_SIZE = 20
_TRANSLATE_CONTEXT_LOOKBACK = 3
_MAX_BATCH_RETRIES = 2


def _extract_json_payload(raw_content: str, *, step: str) -> Any:
    text = raw_content.strip()
    match = _FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    else:
        # Also tolerate prose wrapping a JSON object or array
        first_brace = min(
            [pos for pos in (text.find("{"), text.find("[")) if pos != -1],
            default=-1,
        )
        if first_brace > 0:
            last_obj = text.rfind("}")
            last_arr = text.rfind("]")
            end_pos = max(last_obj, last_arr)
            if end_pos > first_brace:
                text = text[first_brace : end_pos + 1]

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SidecarError(
            code="LLM_INVALID_JSON",
            step=step,
            message=f"LLM response was not valid JSON: {exc}",
            status_code=502,
            retriable=True,
        ) from exc


def _sample_reference_utterances(
    reference_segments: list[TranscriptSegment],
    *,
    limit: int = _BIBLE_SAMPLE_LIMIT,
) -> list[dict[str, str]]:
    """Uniformly sample up to `limit` non-empty utterances across the multi-episode timeline."""
    non_empty = [seg for seg in reference_segments if seg.source_text.strip()]
    if len(non_empty) > limit:
        if limit <= 1:
            selected = [non_empty[0]]
        else:
            indices = [
                round(i * (len(non_empty) - 1) / (limit - 1))
                for i in range(limit)
            ]
            selected = [non_empty[idx] for idx in indices]
    else:
        selected = non_empty

    return [
        {
            "segment_id": s.segment_id,
            "speaker_cluster": s.source_speaker_cluster,
            "emotion": s.emotion.value,
            "text": s.source_text,
        }
        for s in selected
    ]


class OpenAICompatibleLLMAdapter:
    """Routes `/extract-bible` and `/translate` to an OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.Client | None = None,
        timeout_s: float = 600.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._timeout_s = timeout_s

    def _chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        step: str,
    ) -> str:
        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = os.environ.get("VOXDUB_LLM_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
        }

        try:
            if self._client is not None:
                resp = self._client.post(url, headers=headers, json=payload, timeout=self._timeout_s)
            else:
                with httpx.Client(timeout=self._timeout_s) as client:
                    resp = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise SidecarError(
                code="LLM_UPSTREAM_UNREACHABLE",
                step=step,
                message=f"Failed to contact LLM server at {url}: {exc}",
                status_code=502,
                retriable=True,
            ) from exc

        if resp.status_code >= 400:
            raise SidecarError(
                code="LLM_UPSTREAM_HTTP_ERROR",
                step=step,
                message=f"LLM server returned HTTP {resp.status_code}: {resp.text[:300]}",
                status_code=502,
                retriable=resp.status_code >= 500 or resp.status_code == 429,
            )

        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise KeyError("empty assistant message content")
            return content
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise SidecarError(
                code="LLM_MALFORMED_RESPONSE",
                step=step,
                message=f"Unexpected chat completion structure from {url}: {exc}",
                status_code=502,
                retriable=True,
            ) from exc

    def extract_style_guide(
        self,
        series_id: str,
        source_lang: str,
        target_lang: str,
        reference_segments: list[TranscriptSegment],
        speaker_bank: SpeakerBank,
        model: str,
    ) -> SeriesStyleGuide:
        speaker_ids = [c.speaker_id for c in speaker_bank.characters][:_BIBLE_MAX_SPEAKERS]
        sample_lines = _sample_reference_utterances(reference_segments, limit=_BIBLE_SAMPLE_LIMIT)
        print(
            f"[llm] Extracting SeriesStyleGuide via {model} ({len(speaker_ids)} primary voice profile(s), {len(sample_lines)} sample utterance(s))...",
            file=sys.stderr,
            flush=True,
        )
        system_prompt = (
            "You are a senior cartoon localization director. "
            "Output ONLY a single JSON object matching SeriesStyleGuide with exact keys: "
            "series_id, source_lang, target_lang, characters (each with speaker_id, canonical_name, "
            "grammatical_gender, register_notes, catchphrases), glossary (each with source_term, "
            "target_term, notes), and general_tone_notes. No extra keys or prose."
        )
        base_payload = {
            "series_id": series_id,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "target_speaker_ids": speaker_ids,
            "reference_utterances": sample_lines,
        }

        last_err: SidecarError | None = None
        retry_note: str | None = None
        for attempt in range(_MAX_BATCH_RETRIES + 1):
            payload_obj = dict(base_payload)
            if retry_note:
                payload_obj["retry_instruction"] = retry_note
            raw = self._chat_completion(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(payload_obj, ensure_ascii=False)},
                ],
                step="extract-bible",
            )
            try:
                parsed = _extract_json_payload(raw, step="extract-bible")
                if isinstance(parsed, dict):
                    parsed.setdefault("series_id", series_id)
                    parsed.setdefault("source_lang", source_lang)
                    parsed.setdefault("target_lang", target_lang)
                    parsed.setdefault("glossary", [])
                    parsed.setdefault("general_tone_notes", "")
                return SeriesStyleGuide.model_validate(parsed)
            except ValidationError as exc:
                last_err = SidecarError(
                    code="LLM_SCHEMA_MISMATCH",
                    step="extract-bible",
                    message=f"LLM SeriesStyleGuide JSON failed schema validation: {exc}",
                    status_code=502,
                    retriable=True,
                )
            except SidecarError as exc:
                if exc.code != "LLM_INVALID_JSON":
                    raise
                last_err = exc

            if attempt < _MAX_BATCH_RETRIES and last_err is not None:
                retry_note = (
                    f"Previous output failed validation ({last_err.code}). "
                    "Return ONLY a valid SeriesStyleGuide JSON object with non-empty canonical_name strings."
                )
                continue
            break

        assert last_err is not None
        raise last_err

    def _translate_single_batch(
        self,
        *,
        model: str,
        system_prompt: str,
        style_guide_json: dict[str, Any],
        preceding_context: list[dict[str, Any]],
        batch_items: list[dict[str, Any]],
    ) -> dict[str, str]:
        expected_ids = [item["segment_id"] for item in batch_items]
        retry_hint: str | None = None
        last_error: SidecarError | None = None

        for attempt in range(_MAX_BATCH_RETRIES + 1):
            payload_obj: dict[str, Any] = {
                "style_guide": style_guide_json,
                "preceding_context": preceding_context,
                "segments": batch_items,
            }
            if retry_hint is not None:
                payload_obj["retry_hint"] = retry_hint

            raw = self._chat_completion(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(payload_obj, ensure_ascii=False)},
                ],
                step="translate",
            )
            try:
                parsed = _extract_json_payload(raw, step="translate")
                items = parsed.get("translations") if isinstance(parsed, dict) else parsed
                if not isinstance(items, list):
                    raise SidecarError(
                        code="LLM_SCHEMA_MISMATCH",
                        step="translate",
                        message="Expected JSON object with 'translations' list from LLM.",
                        status_code=502,
                        retriable=True,
                    )

                batch_translations: dict[str, str] = {}
                for item in items:
                    if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                        txt = item.get("translated_text")
                        if isinstance(txt, str) and txt.strip():
                            batch_translations[item["segment_id"]] = txt.strip()

                missing_ids = [sid for sid in expected_ids if sid not in batch_translations]
                if missing_ids:
                    raise SidecarError(
                        code="LLM_MISSING_SEGMENT_TRANSLATION",
                        step="translate",
                        message=f"LLM omitted translation for segment_id={missing_ids[0]}",
                        status_code=502,
                        retriable=True,
                    )
                return batch_translations
            except SidecarError as exc:
                if exc.code not in {
                    "LLM_INVALID_JSON",
                    "LLM_SCHEMA_MISMATCH",
                    "LLM_MISSING_SEGMENT_TRANSLATION",
                }:
                    raise
                last_error = exc
                if attempt < _MAX_BATCH_RETRIES:
                    retry_hint = (
                        f"Previous response failed ({exc.code}: {exc.message}). "
                        f"Return strictly valid JSON containing non-empty translated_text "
                        f"for every requested segment_id: {', '.join(expected_ids)}."
                    )
                    continue
                raise

        assert last_error is not None
        raise last_error

    def translate_segments(
        self,
        source_lang: str,
        target_lang: str,
        segments: list[TranscriptSegment],
        style_guide: SeriesStyleGuide,
        mapping: MappingTable,
        model: str,
    ) -> list[TranscriptSegment]:
        mapping_by_cluster = {entry.source_speaker_cluster: entry for entry in mapping.entries}
        has_entries = len(mapping.entries) > 0

        to_translate: list[TranscriptSegment] = [
            seg
            for seg in segments
            if should_translate_segment(seg, mapping_by_cluster, has_entries)
        ]
        if not to_translate:
            return [seg.model_copy(update={"translated_text": None}) for seg in segments]

        syllables_per_sec = 13.0 if target_lang.lower() == "el" else 12.0
        request_items: list[dict[str, Any]] = []
        for seg in to_translate:
            entry = mapping_by_cluster.get(seg.source_speaker_cluster)
            max_syllables = max(2, int(round((seg.duration_budget_ms / 1000.0) * syllables_per_sec)))
            request_items.append(
                {
                    "segment_id": seg.segment_id,
                    "target_speaker_id": entry.target_speaker_id if entry else None,
                    "emotion": seg.emotion.value,
                    "duration_budget_ms": seg.duration_budget_ms,
                    "target_syllable_ceiling": max_syllables,
                    "source_text": seg.source_text,
                }
            )

        system_prompt = (
            f"You are an expert cartoon dubbing adapter translating from '{source_lang}' to '{target_lang}'. "
            "Respect character grammatical gender, register notes, glossary terms, and strict isochrony: "
            "each line MUST fit comfortably within its duration_budget_ms and target_syllable_ceiling "
            "when spoken aloud with natural cartoon acting. "
            "Use 'preceding_context' strictly as read-only continuity context; translate ONLY 'segments'. "
            'Return ONLY JSON in the form: {"translations": [{"segment_id": "...", "translated_text": "..."}]}.'
        )
        style_guide_json = style_guide.model_dump(mode="json")

        translated_by_id: dict[str, str] = {}
        recent_context: list[dict[str, Any]] = []

        total_batches = (len(request_items) + _TRANSLATE_BATCH_SIZE - 1) // _TRANSLATE_BATCH_SIZE
        for b_idx, start in enumerate(range(0, len(request_items), _TRANSLATE_BATCH_SIZE), start=1):
            batch_items = request_items[start : start + _TRANSLATE_BATCH_SIZE]
            print(
                f"[llm] Translating dialogue batch {b_idx}/{total_batches} ({len(batch_items)} line(s) via {model})...",
                file=sys.stderr,
                flush=True,
            )
            preceding_context = list(recent_context[-_TRANSLATE_CONTEXT_LOOKBACK:])
            batch_map = self._translate_single_batch(
                model=model,
                system_prompt=system_prompt,
                style_guide_json=style_guide_json,
                preceding_context=preceding_context,
                batch_items=batch_items,
            )
            translated_by_id.update(batch_map)
            for item in batch_items:
                sid = item["segment_id"]
                recent_context.append(
                    {
                        "segment_id": sid,
                        "target_speaker_id": item["target_speaker_id"],
                        "source_text": item["source_text"],
                        "translated_text": batch_map[sid],
                    }
                )

        output: list[TranscriptSegment] = []
        for seg in segments:
            if not should_translate_segment(seg, mapping_by_cluster, has_entries):
                output.append(seg.model_copy(update={"translated_text": None}))
                continue
            output.append(
                seg.model_copy(update={"translated_text": translated_by_id[seg.segment_id]})
            )
        return output
