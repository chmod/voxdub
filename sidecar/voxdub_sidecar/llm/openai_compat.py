"""OpenAI-compatible `/chat/completions` adapter (Ollama, mlx_lm.server, LM Studio, vLLM, APIs)."""

from __future__ import annotations

import json
import os
import re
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


class OpenAICompatibleLLMAdapter:
    """Routes `/extract-bible` and `/translate` to an OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.Client | None = None,
        timeout_s: float = 90.0,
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
        speaker_ids = [c.speaker_id for c in speaker_bank.characters]
        sample_lines = [
            {
                "segment_id": s.segment_id,
                "emotion": s.emotion.value,
                "text": s.source_text,
            }
            for s in reference_segments[:25]
        ]
        system_prompt = (
            "You are a senior cartoon localization director. "
            "Output ONLY a single JSON object matching SeriesStyleGuide with exact keys: "
            "series_id, source_lang, target_lang, characters (each with speaker_id, canonical_name, "
            "grammatical_gender, register_notes, catchphrases), glossary (each with source_term, "
            "target_term, notes), and general_tone_notes. No extra keys or prose."
        )
        user_prompt = json.dumps(
            {
                "series_id": series_id,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "target_speaker_ids": speaker_ids,
                "reference_utterances": sample_lines,
            },
            ensure_ascii=False,
        )

        raw = self._chat_completion(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            step="extract-bible",
        )
        parsed = _extract_json_payload(raw, step="extract-bible")
        try:
            return SeriesStyleGuide.model_validate(parsed)
        except ValidationError as exc:
            raise SidecarError(
                code="LLM_SCHEMA_MISMATCH",
                step="extract-bible",
                message=f"LLM SeriesStyleGuide JSON failed schema validation: {exc}",
                status_code=502,
                retriable=True,
            ) from exc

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
        request_items = []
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
            'Return ONLY JSON in the form: {"translations": [{"segment_id": "...", "translated_text": "..."}]}.'
        )
        user_prompt = json.dumps(
            {
                "style_guide": style_guide.model_dump(mode="json"),
                "segments": request_items,
            },
            ensure_ascii=False,
        )

        raw = self._chat_completion(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            step="translate",
        )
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

        translated_by_id: dict[str, str] = {}
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                txt = item.get("translated_text")
                if isinstance(txt, str) and txt.strip():
                    translated_by_id[item["segment_id"]] = txt.strip()

        output: list[TranscriptSegment] = []
        for seg in segments:
            if not should_translate_segment(seg, mapping_by_cluster, has_entries):
                output.append(seg.model_copy(update={"translated_text": None}))
                continue
            if seg.segment_id not in translated_by_id:
                raise SidecarError(
                    code="LLM_MISSING_SEGMENT_TRANSLATION",
                    step="translate",
                    message=f"LLM omitted translation for segment_id={seg.segment_id}",
                    status_code=502,
                    retriable=True,
                )
            output.append(
                seg.model_copy(update={"translated_text": translated_by_id[seg.segment_id]})
            )
        return output
