"""Canonical Pydantic v2 contract DTOs and sidecar HTTP payloads."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]
LangCode = Annotated[str, Field(min_length=2)]


class StrictContractModel(BaseModel):
    """Base model forbidding undeclared properties to match JSON Schema `additionalProperties: false`."""

    model_config = ConfigDict(extra="forbid")


class EmotionTag(StrEnum):
    NEUTRAL = "neutral"
    EXCITED = "excited"
    ANGRY = "angry"
    WHISPER = "whisper"


class DagStep(StrEnum):
    CREATED = "created"
    ATTESTED = "attested"
    DEMUXED = "demuxed"
    SEPARATED = "separated"
    VOICE_BANKED = "voice_banked"
    TRANSCRIBED = "transcribed"
    STYLE_GUIDE_EXTRACTED = "style_guide_extracted"
    TRANSLATED = "translated"
    SYNTHESIZED = "synthesized"
    MIXED_AND_MUXED = "mixed_and_muxed"
    COMPLETED = "completed"
    FAILED = "failed"


class SeriesProfile(StrictContractModel):
    series_id: NonEmptyStr
    source_lang: LangCode
    target_lang: LangCode
    reference_media_hashes: list[NonEmptyStr]
    speaker_bank_path: NonEmptyStr
    style_guide_path: NonEmptyStr
    created_at_utc: NonEmptyStr


class VoiceRefClip(StrictContractModel):
    clip_id: NonEmptyStr
    wav_path: NonEmptyStr
    duration_ms: Annotated[int, Field(ge=1)]
    emotion: EmotionTag
    energy_db: float


class CharacterVoiceProfile(StrictContractModel):
    speaker_id: NonEmptyStr
    display_name: str | None = None
    clips: list[VoiceRefClip]
    embedding_centroid: list[float] | None = None


class SpeakerBank(StrictContractModel):
    series_id: NonEmptyStr
    target_lang: LangCode
    characters: list[CharacterVoiceProfile]


class StyleCharacterEntry(StrictContractModel):
    speaker_id: NonEmptyStr
    canonical_name: NonEmptyStr
    grammatical_gender: str
    register_notes: str
    catchphrases: list[str]


class GlossaryTerm(StrictContractModel):
    source_term: NonEmptyStr
    target_term: NonEmptyStr
    notes: str


class SeriesStyleGuide(StrictContractModel):
    series_id: NonEmptyStr
    source_lang: LangCode
    target_lang: LangCode
    characters: list[StyleCharacterEntry]
    glossary: list[GlossaryTerm]
    general_tone_notes: str


class TranscriptSegment(StrictContractModel):
    segment_id: NonEmptyStr
    start_ms: Annotated[int, Field(ge=0)]
    end_ms: Annotated[int, Field(ge=1)]
    duration_budget_ms: Annotated[int, Field(ge=1)]
    source_speaker_cluster: NonEmptyStr
    emotion: EmotionTag
    source_text: str
    translated_text: str | None = None
    synthesized_wav_path: str | None = None

    @model_validator(mode="after")
    def _validate_window(self) -> TranscriptSegment:
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be strictly greater than start_ms")
        return self


class SpeakerMapEntry(StrictContractModel):
    source_speaker_cluster: NonEmptyStr
    action: Literal["map", "skip_sfx"]
    target_speaker_id: str | None = None


class MappingTable(StrictContractModel):
    job_id: NonEmptyStr
    entries: list[SpeakerMapEntry]


class LlmJobConfig(StrictContractModel):
    backend: Literal["stub", "openai-compat"]
    base_url: NonEmptyStr
    bible_model: NonEmptyStr
    translate_model: NonEmptyStr


class RightsAttestation(StrictContractModel):
    attested: bool
    attested_at_utc: NonEmptyStr
    method: Literal["interactive_prompt", "cli_flag"]


class StepRecord(StrictContractModel):
    status: Literal["pending", "running", "completed", "failed"]
    updated_at_utc: NonEmptyStr
    artifact_paths: list[str]
    error: str | None = None


class DubJobManifest(StrictContractModel):
    job_id: NonEmptyStr
    source_video_path: NonEmptyStr
    source_video_sha256: NonEmptyStr
    reference_video_paths: list[NonEmptyStr] = Field(default_factory=list)
    reference_video_sha256s: list[NonEmptyStr] = Field(default_factory=list)
    series_id: str | None = None
    separate_engine: NonEmptyStr = "demucs"
    diarize_engine: NonEmptyStr = "pyannote"
    asr_engine: NonEmptyStr = "whisperx"
    source_lang: LangCode
    target_lang: LangCode
    tts_engine: NonEmptyStr
    llm_config: LlmJobConfig
    attestation: RightsAttestation
    current_step: DagStep
    steps: dict[str, StepRecord]
    output_video_path: NonEmptyStr


# --- HTTP Endpoint Payloads & Structured Errors ---


class ErrorResponse(StrictContractModel):
    code: NonEmptyStr
    step: NonEmptyStr
    message: NonEmptyStr
    retriable: bool


class SidecarError(Exception):
    """Structured domain exception converted to uniform JSON error payloads."""

    def __init__(
        self,
        *,
        code: str,
        step: str,
        message: str,
        status_code: int = 400,
        retriable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.step = step
        self.message = message
        self.status_code = status_code
        self.retriable = retriable


class HealthResponse(StrictContractModel):
    status: Literal["ok"]
    loaded_tts: str | None
    loaded_stage: str | None = None
    available_tts: list[str]
    available_separate_engines: list[str] = Field(
        default_factory=lambda: ["demucs", "dsp_stub"]
    )
    available_diarize_engines: list[str] = Field(
        default_factory=lambda: ["pyannote", "vad_stub"]
    )
    available_asr_engines: list[str] = Field(
        default_factory=lambda: ["whisperx", "vad_stub"]
    )
    hf_token_configured: bool = False
    device: str


class SeparateRequest(StrictContractModel):
    job_id: NonEmptyStr
    input_wav_path: NonEmptyStr
    output_dir: NonEmptyStr
    engine: NonEmptyStr = "demucs"


class SeparateResponse(StrictContractModel):
    vocals_wav_path: NonEmptyStr
    background_wav_path: NonEmptyStr


class DiarizeAndBankRequest(StrictContractModel):
    job_id: NonEmptyStr
    series_id: NonEmptyStr
    target_lang: LangCode
    vocals_wav_paths: Annotated[list[NonEmptyStr], Field(min_length=1)]
    output_dir: NonEmptyStr
    engine: NonEmptyStr = "pyannote"


class TranscribeRequest(StrictContractModel):
    job_id: NonEmptyStr
    lang: LangCode
    vocals_wav_path: NonEmptyStr
    engine: NonEmptyStr = "whisperx"
    diarize: bool = True


class TranscribeResponse(StrictContractModel):
    segments: list[TranscriptSegment]
    speaker_centroids: dict[str, list[float]] = Field(default_factory=dict)


class ExtractBibleRequest(StrictContractModel):
    job_id: NonEmptyStr
    series_id: NonEmptyStr
    source_lang: LangCode
    target_lang: LangCode
    reference_segments: list[TranscriptSegment]
    speaker_bank: SpeakerBank
    llm_config: LlmJobConfig


class TranslateRequest(StrictContractModel):
    job_id: NonEmptyStr
    source_lang: LangCode
    target_lang: LangCode
    segments: list[TranscriptSegment]
    style_guide: SeriesStyleGuide
    mapping: MappingTable
    llm_config: LlmJobConfig


class TranslateResponse(StrictContractModel):
    segments: list[TranscriptSegment]


class SynthesizeRequest(StrictContractModel):
    job_id: NonEmptyStr
    tts_engine: NonEmptyStr
    target_lang: LangCode
    text: NonEmptyStr
    ref_wav_path: NonEmptyStr
    emotion: EmotionTag
    output_wav_path: NonEmptyStr


class SynthesizeResponse(StrictContractModel):
    output_wav_path: NonEmptyStr
    duration_ms: Annotated[int, Field(ge=1)]
    sample_rate_hz: Annotated[int, Field(ge=1)]
    rtf: Annotated[float, Field(ge=0.0)]
