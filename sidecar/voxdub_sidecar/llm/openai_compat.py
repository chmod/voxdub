"""OpenAI-compatible `/chat/completions` adapter (Ollama, mlx_lm.server, LM Studio, vLLM, APIs)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import urllib.parse
from pathlib import Path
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
_GREEK_SYLLABLE_RE = re.compile(
    r"(?:ού|αί|εί|οί|υί|αύ|εύ|ου|αι|ει|οι|υι|αυ|ευ|[αεηιουωάέήίόύώϊϋΐΰ]|[aeiouy]+)",
    re.IGNORECASE,
)


def count_greek_syllables(text: str) -> int:
    """Estimate spoken Greek (or Latin fallback) syllable nuclei count for dubbing duration checks."""
    return len(_GREEK_SYLLABLE_RE.findall(text))


def evict_local_ollama_model(base_url: str, model: str, *, timeout_s: float = 4.0) -> bool:
    """Free a resident local Ollama model from unified GPU memory (`keep_alive: 0`) before TTS/ASR loads."""
    if not model.strip():
        return False
    parsed = urllib.parse.urlparse(base_url.strip())
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost"}:
        return False
    if parsed.port != 11434:
        return False
    root = f"{parsed.scheme}://{parsed.netloc}"
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(
                f"{root}/api/generate",
                json={"model": model, "prompt": "", "keep_alive": 0},
            )
            return resp.status_code < 400
    except Exception:
        return False

_BIBLE_SAMPLE_LIMIT = 120
_BIBLE_MAX_SPEAKERS = 16
_TRANSLATE_BATCH_SIZE = 20
_TRANSLATE_CONTEXT_LOOKBACK = 3
_MAX_BATCH_RETRIES = 2

_STYLE_GUIDE_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "SeriesStyleGuide",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["characters", "glossary", "general_tone_notes"],
            "properties": {
                "characters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "speaker_id",
                            "canonical_name",
                            "grammatical_gender",
                            "register_notes",
                            "catchphrases",
                        ],
                        "properties": {
                            "speaker_id": {"type": "string"},
                            "canonical_name": {"type": "string"},
                            "grammatical_gender": {"type": "string"},
                            "register_notes": {"type": "string"},
                            "catchphrases": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                    },
                },
                "glossary": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["source_term", "target_term", "notes"],
                        "properties": {
                            "source_term": {"type": "string"},
                            "target_term": {"type": "string"},
                            "notes": {"type": "string"},
                        },
                    },
                },
                "general_tone_notes": {"type": "string"},
            },
        },
    },
}


def _build_translate_response_format(
    expected_ids: list[str],
    *,
    exact_single: bool = False,
) -> dict[str, Any]:
    seg_id_schema: dict[str, Any] = {"type": "string"}
    if expected_ids:
        seg_id_schema["enum"] = list(expected_ids)
    arr_schema: dict[str, Any] = {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["segment_id", "translated_text"],
            "properties": {
                "segment_id": seg_id_schema,
                "translated_text": {"type": "string"},
            },
        },
    }
    if exact_single and len(expected_ids) == 1:
        arr_schema["minItems"] = 1
        arr_schema["maxItems"] = 1
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "BatchTranslations",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["translations"],
                "properties": {
                    "translations": arr_schema,
                },
            },
        },
    }


def _normalize_style_guide_dict(
    parsed: Any,
    *,
    series_id: str,
    source_lang: str,
    target_lang: str,
    fallback_speaker_ids: list[str],
) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise SidecarError(
            code="LLM_SCHEMA_MISMATCH",
            step="extract-bible",
            message="Expected a JSON object for SeriesStyleGuide.",
            status_code=502,
            retriable=True,
        )

    raw_chars = parsed.get("characters")
    if not isinstance(raw_chars, list):
        raise SidecarError(
            code="LLM_SCHEMA_MISMATCH",
            step="extract-bible",
            message="SeriesStyleGuide JSON missing 'characters' array.",
            status_code=502,
            retriable=True,
        )

    clean_chars: list[dict[str, Any]] = []
    for idx, ch in enumerate(raw_chars, start=1):
        if not isinstance(ch, dict):
            continue
        default_spk = (
            fallback_speaker_ids[idx - 1]
            if (idx - 1) < len(fallback_speaker_ids)
            else f"{target_lang.upper()}_CHAR_{idx:02d}"
        )
        spk_id = str(ch.get("speaker_id") or "").strip() or default_spk
        cname = str(ch.get("canonical_name") or "").strip() or f"Character {idx}"
        gender = str(ch.get("grammatical_gender") or "unspecified").strip()
        reg_notes = str(ch.get("register_notes") or "").strip()
        raw_cp = ch.get("catchphrases")
        catchphrases = (
            [str(x).strip() for x in raw_cp if str(x).strip()]
            if isinstance(raw_cp, list)
            else []
        )
        clean_chars.append(
            {
                "speaker_id": spk_id,
                "canonical_name": cname,
                "grammatical_gender": gender,
                "register_notes": reg_notes,
                "catchphrases": catchphrases,
            }
        )

    raw_glossary = parsed.get("glossary")
    clean_glossary: list[dict[str, str]] = []
    if isinstance(raw_glossary, list):
        for g in raw_glossary:
            if not isinstance(g, dict):
                continue
            st = str(g.get("source_term") or "").strip()
            tt = str(g.get("target_term") or "").strip()
            if not st or not tt:
                continue
            clean_glossary.append(
                {
                    "source_term": st,
                    "target_term": tt,
                    "notes": str(g.get("notes") or "").strip(),
                }
            )

    tone_notes = str(
        parsed.get("general_tone_notes")
        or parsed.get("description")
        or ""
    ).strip()

    return {
        "series_id": series_id,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "characters": clean_chars,
        "glossary": clean_glossary,
        "general_tone_notes": tone_notes,
    }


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
        cache_dir: Path | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._timeout_s = timeout_s
        self._cache_dir = cache_dir

    def _resolve_batch_cache_file(self, job_id: str) -> Path | None:
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            safe_job = re.sub(r"[^A-Za-z0-9_.-]", "_", job_id or "default")
            return self._cache_dir / f"partial_translations_{safe_job}.json"
        if self._client is not None or not job_id:
            return None
        # Only checkpoint inside an ALREADY-EXISTING `.voxdub-data/jobs/<job_id>` directory
        # so `voxdub purge` always cleans 100% of persisted batch checkpoints.
        search_roots = [Path.cwd(), *Path(__file__).resolve().parents[:4]]
        for root in search_roots:
            cand_dir = root / ".voxdub-data" / "jobs" / job_id
            if cand_dir.is_dir():
                return cand_dir / "partial_translations_cache.json"
        return None

    @staticmethod
    def _item_cache_key(
        *,
        model: str,
        source_lang: str,
        target_lang: str,
        style_guide_sha: str,
        item: dict[str, Any],
    ) -> str:
        raw = json.dumps(
            [
                model,
                source_lang,
                target_lang,
                style_guide_sha,
                item.get("segment_id"),
                item.get("target_speaker_id"),
                item.get("max_words"),
                item.get("target_syllable_ceiling"),
                item.get("source_text"),
            ],
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        step: str,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> str:
        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = os.environ.get("VOXDUB_LLM_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        def _post(body: dict[str, Any]) -> httpx.Response:
            if self._client is not None:
                return self._client.post(url, headers=headers, json=body, timeout=self._timeout_s)
            with httpx.Client(timeout=self._timeout_s) as client:
                return client.post(url, headers=headers, json=body)

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        try:
            resp = _post(payload)
            if resp.status_code in {400, 422} and response_format is not None:
                fallback_payload = {k: v for k, v in payload.items() if k != "response_format"}
                resp = _post(fallback_payload)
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
                response_format=_STYLE_GUIDE_RESPONSE_FORMAT,
            )
            try:
                parsed = _extract_json_payload(raw, step="extract-bible")
                normalized = _normalize_style_guide_dict(
                    parsed,
                    series_id=series_id,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    fallback_speaker_ids=speaker_ids,
                )
                return SeriesStyleGuide.model_validate(normalized)
            except ValidationError as exc:
                last_err = SidecarError(
                    code="LLM_SCHEMA_MISMATCH",
                    step="extract-bible",
                    message=f"LLM SeriesStyleGuide JSON failed schema validation: {exc}",
                    status_code=502,
                    retriable=True,
                )
            except SidecarError as exc:
                if exc.code not in {"LLM_INVALID_JSON", "LLM_SCHEMA_MISMATCH"}:
                    raise
                last_err = exc

            if attempt < _MAX_BATCH_RETRIES and last_err is not None:
                retry_note = (
                    f"Previous output failed ({last_err.code}: {last_err.message[:200]}). "
                    "Return a JSON object with keys: characters (list of speaker_id, canonical_name, "
                    "grammatical_gender, register_notes, catchphrases), glossary (list of source_term, "
                    "target_term, notes), and general_tone_notes."
                )
                continue
            break

        assert last_err is not None
        raise last_err

    def _recover_single_missing_item(
        self,
        *,
        model: str,
        system_prompt: str,
        style_guide_json: dict[str, Any],
        item: dict[str, Any],
    ) -> str | None:
        sid = str(item["segment_id"])
        for attempt in range(2):
            payload_obj: dict[str, Any] = {
                "style_guide": style_guide_json,
                "preceding_context": [],
                "segments": [item],
            }
            if attempt > 0:
                payload_obj["retry_hint"] = (
                    f"Return a single non-empty translated_text for segment_id='{sid}'."
                )
            raw = self._chat_completion(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(payload_obj, ensure_ascii=False)},
                ],
                step="translate",
                response_format=_build_translate_response_format([sid], exact_single=True),
                temperature=0.3 + 0.2 * attempt,
            )
            try:
                parsed = _extract_json_payload(raw, step="translate")
                items = parsed.get("translations") if isinstance(parsed, dict) else parsed
                if isinstance(items, list):
                    for entry in items:
                        if isinstance(entry, dict):
                            txt = entry.get("translated_text")
                            entry_id = entry.get("segment_id")
                            if (
                                isinstance(txt, str)
                                and txt.strip()
                                and (entry_id == sid or len(items) == 1)
                            ):
                                return txt.strip()
            except SidecarError as exc:
                if exc.code not in {"LLM_INVALID_JSON", "LLM_SCHEMA_MISMATCH"}:
                    raise
        return None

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
        expected_set = set(expected_ids)
        accumulated: dict[str, str] = {}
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
                response_format=_build_translate_response_format(expected_ids),
                temperature=min(0.5, 0.2 + 0.15 * attempt),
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

                for item in items:
                    if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                        sid = item["segment_id"]
                        txt = item.get("translated_text")
                        if sid in expected_set and isinstance(txt, str) and txt.strip():
                            accumulated[sid] = txt.strip()

                missing_ids = [sid for sid in expected_ids if sid not in accumulated]
                if missing_ids:
                    raise SidecarError(
                        code="LLM_MISSING_SEGMENT_TRANSLATION",
                        step="translate",
                        message=f"LLM omitted translation for segment_id={missing_ids[0]}",
                        status_code=502,
                        retriable=True,
                    )
                return accumulated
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

        # Targeted 1-segment recovery for any segment_ids still omitted after full-batch retries
        if last_error is not None and last_error.code == "LLM_MISSING_SEGMENT_TRANSLATION":
            still_missing_items = [
                item for item in batch_items if item["segment_id"] not in accumulated
            ]
            for missing_item in still_missing_items:
                sid = missing_item["segment_id"]
                print(
                    f"[llm] Recovering omitted segment {sid} via targeted 1-line translation...",
                    file=sys.stderr,
                    flush=True,
                )
                recovered = self._recover_single_missing_item(
                    model=model,
                    system_prompt=system_prompt,
                    style_guide_json=style_guide_json,
                    item=missing_item,
                )
                if recovered is None:
                    raise SidecarError(
                        code="LLM_MISSING_SEGMENT_TRANSLATION",
                        step="translate",
                        message=f"LLM omitted translation for segment_id={sid}",
                        status_code=502,
                        retriable=True,
                    )
                accumulated[sid] = recovered
            return accumulated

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

        syllables_per_sec = 4.8 if target_lang.lower() == "el" else 4.5
        words_per_sec = 2.3 if target_lang.lower() == "el" else 2.5
        request_items: list[dict[str, Any]] = []
        for seg in to_translate:
            entry = mapping_by_cluster.get(seg.source_speaker_cluster)
            dur_s = seg.duration_budget_ms / 1000.0
            src_words = max(1, len(seg.source_text.split()))
            max_words = max(1, min(src_words + 1, int(round(dur_s * words_per_sec)) + 1))
            max_syllables = max(2, int(round(dur_s * syllables_per_sec)) + 1)
            request_items.append(
                {
                    "segment_id": seg.segment_id,
                    "target_speaker_id": entry.target_speaker_id if entry else None,
                    "emotion": seg.emotion.value,
                    "duration_budget_ms": seg.duration_budget_ms,
                    "max_words": max_words,
                    "target_syllable_ceiling": max_syllables,
                    "source_text": seg.source_text,
                }
            )

        lang_idiom_rule = (
            "Write 100% natural, grammatically correct, everyday spoken Modern Greek (Ελληνικά) suitable for children's cartoons. "
            "Translate cheers and interjections idiomatically for children (e.g. 'Yay!' / 'Hooray!' -> 'Ζήτω!', never 'Υπέρ!'). "
            "NEVER invent nonexistent or archaic words, NEVER mistranslate days of the week or common nouns, and NEVER add extra filler/singing words. "
            if target_lang.lower() == "el"
            else f"Write 100% natural, grammatically correct, everyday spoken '{target_lang}' suitable for cartoons. Never add filler words. "
        )
        system_prompt = (
            f"You are an expert cartoon dubbing translator adapting dialogue from '{source_lang}' to '{target_lang}'. "
            + lang_idiom_rule
            + "Keep translations concise and punchy: each translated_text MUST stay at or below max_words words "
            "and target_syllable_ceiling syllables so spoken audio fits strictly inside duration_budget_ms without overlapping the next line. "
            "Respect character grammatical gender, register notes, and glossary terms. "
            "Use 'preceding_context' strictly as read-only continuity context; translate ONLY 'segments'. "
            'Return ONLY JSON in the form: {"translations": [{"segment_id": "...", "translated_text": "..."}]}.'
        )
        style_guide_json = style_guide.model_dump(mode="json")
        style_guide_sha = hashlib.sha256(
            json.dumps(style_guide_json, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        cache_file = self._resolve_batch_cache_file(mapping.job_id)
        persisted_cache: dict[str, str] = {}
        if cache_file is not None and cache_file.is_file():
            try:
                loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    persisted_cache = {
                        str(k): str(v) for k, v in loaded.items() if isinstance(v, str) and v.strip()
                    }
            except Exception:
                persisted_cache = {}

        translated_by_id: dict[str, str] = {}
        recent_context: list[dict[str, Any]] = []

        total_batches = (len(request_items) + _TRANSLATE_BATCH_SIZE - 1) // _TRANSLATE_BATCH_SIZE
        for b_idx, start in enumerate(range(0, len(request_items), _TRANSLATE_BATCH_SIZE), start=1):
            batch_items = request_items[start : start + _TRANSLATE_BATCH_SIZE]
            item_keys = {
                item["segment_id"]: self._item_cache_key(
                    model=model,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    style_guide_sha=style_guide_sha,
                    item=item,
                )
                for item in batch_items
            }
            if cache_file is not None and all(k in persisted_cache for k in item_keys.values()):
                batch_map = {sid: persisted_cache[k] for sid, k in item_keys.items()}
                print(
                    f"[llm] Reusing cached dialogue batch {b_idx}/{total_batches} ({len(batch_items)} line(s))...",
                    file=sys.stderr,
                    flush=True,
                )
            else:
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
                batch_map = self._maybe_shorten_overlong_items(
                    model=model,
                    target_lang=target_lang,
                    batch_items=batch_items,
                    batch_map=batch_map,
                )
                if cache_file is not None:
                    for sid, k in item_keys.items():
                        persisted_cache[k] = batch_map[sid]
                    try:
                        tmp_cache = cache_file.with_suffix(".tmp")
                        tmp_cache.write_text(
                            json.dumps(persisted_cache, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        tmp_cache.replace(cache_file)
                    except Exception:
                        pass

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

    def _maybe_shorten_overlong_items(
        self,
        *,
        model: str,
        target_lang: str,
        batch_items: list[dict[str, Any]],
        batch_map: dict[str, str],
    ) -> dict[str, str]:
        overlong: list[dict[str, Any]] = []
        for item in batch_items:
            sid = item["segment_id"]
            cand = batch_map.get(sid, "")
            syllables = count_greek_syllables(cand)
            ceiling = int(item.get("target_syllable_ceiling") or 8)
            if syllables > max(ceiling + 3, int(round(ceiling * 1.28))):
                overlong.append(
                    {
                        "segment_id": sid,
                        "source_text": item["source_text"],
                        "draft_translation": cand,
                        "current_syllables": syllables,
                        "target_syllable_ceiling": ceiling,
                        "max_words": item.get("max_words", 4),
                    }
                )

        if not overlong:
            return batch_map

        shorten_ids = [x["segment_id"] for x in overlong]
        shorten_sys = (
            f"You are a cartoon dubbing script editor shortening overlong '{target_lang}' lines so they fit character lip timing. "
            "Rephrase each draft_translation into shorter, natural, complete everyday spoken words (at or below max_words and target_syllable_ceiling) "
            "preserving the meaning. NEVER abbreviate or cut words in half — always write complete grammatical words. "
            'Return ONLY JSON: {"translations": [{"segment_id": "...", "translated_text": "..."}]}.'
        )
        try:
            raw = self._chat_completion(
                model=model,
                messages=[
                    {"role": "system", "content": shorten_sys},
                    {"role": "user", "content": json.dumps({"overlong_segments": overlong}, ensure_ascii=False)},
                ],
                step="translate",
                response_format=_build_translate_response_format(shorten_ids),
            )
            parsed = _extract_json_payload(raw, step="translate")
            items = parsed.get("translations") if isinstance(parsed, dict) else parsed
            if isinstance(items, list):
                updated = dict(batch_map)
                for entry in items:
                    if isinstance(entry, dict):
                        sid = entry.get("segment_id")
                        txt = entry.get("translated_text")
                        if (
                            isinstance(sid, str)
                            and sid in updated
                            and isinstance(txt, str)
                            and txt.strip()
                            and count_greek_syllables(txt.strip()) < count_greek_syllables(updated[sid])
                        ):
                            updated[sid] = txt.strip()
                return updated
        except Exception:
            pass
        return batch_map
