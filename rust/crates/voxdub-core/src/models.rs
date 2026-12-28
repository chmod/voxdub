use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EmotionTag {
    Neutral,
    Excited,
    Angry,
    Whisper,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesProfile {
    pub series_id: String,
    pub source_lang: String,
    pub target_lang: String,
    pub reference_media_hashes: Vec<String>,
    pub speaker_bank_path: String,
    pub style_guide_path: String,
    pub created_at_utc: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoiceRefClip {
    pub clip_id: String,
    pub wav_path: String,
    pub duration_ms: u64,
    pub emotion: EmotionTag,
    pub energy_db: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CharacterVoiceProfile {
    pub speaker_id: String,
    pub display_name: Option<String>,
    pub clips: Vec<VoiceRefClip>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_centroid: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpeakerBank {
    pub series_id: String,
    pub target_lang: String,
    pub characters: Vec<CharacterVoiceProfile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StyleCharacterEntry {
    pub speaker_id: String,
    pub canonical_name: String,
    pub grammatical_gender: String,
    pub register_notes: String,
    pub catchphrases: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GlossaryTerm {
    pub source_term: String,
    pub target_term: String,
    pub notes: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesStyleGuide {
    pub series_id: String,
    pub source_lang: String,
    pub target_lang: String,
    pub characters: Vec<StyleCharacterEntry>,
    pub glossary: Vec<GlossaryTerm>,
    pub general_tone_notes: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TranscriptSegment {
    pub segment_id: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub duration_budget_ms: u64,
    pub source_speaker_cluster: String,
    pub emotion: EmotionTag,
    pub source_text: String,
    pub translated_text: Option<String>,
    pub synthesized_wav_path: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MapAction {
    Map,
    SkipSfx,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpeakerMapEntry {
    pub source_speaker_cluster: String,
    pub action: MapAction,
    pub target_speaker_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MappingTable {
    pub job_id: String,
    pub entries: Vec<SpeakerMapEntry>,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum DagStep {
    Created,
    Attested,
    Demuxed,
    Separated,
    VoiceBanked,
    Transcribed,
    StyleGuideExtracted,
    Translated,
    Synthesized,
    MixedAndMuxed,
    Completed,
    Failed,
}

impl DagStep {
    pub const ORDERED_PIPELINE: [DagStep; 11] = [
        DagStep::Created,
        DagStep::Attested,
        DagStep::Demuxed,
        DagStep::Separated,
        DagStep::VoiceBanked,
        DagStep::Transcribed,
        DagStep::StyleGuideExtracted,
        DagStep::Translated,
        DagStep::Synthesized,
        DagStep::MixedAndMuxed,
        DagStep::Completed,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            DagStep::Created => "created",
            DagStep::Attested => "attested",
            DagStep::Demuxed => "demuxed",
            DagStep::Separated => "separated",
            DagStep::VoiceBanked => "voice_banked",
            DagStep::Transcribed => "transcribed",
            DagStep::StyleGuideExtracted => "style_guide_extracted",
            DagStep::Translated => "translated",
            DagStep::Synthesized => "synthesized",
            DagStep::MixedAndMuxed => "mixed_and_muxed",
            DagStep::Completed => "completed",
            DagStep::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum LlmBackend {
    Stub,
    OpenaiCompat,
}

impl LlmBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            LlmBackend::Stub => "stub",
            LlmBackend::OpenaiCompat => "openai-compat",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LlmJobConfig {
    pub backend: LlmBackend,
    pub base_url: String,
    pub bible_model: String,
    pub translate_model: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AttestationMethod {
    InteractivePrompt,
    CliFlag,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RightsAttestation {
    pub attested: bool,
    pub attested_at_utc: String,
    pub method: AttestationMethod,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Pending,
    Running,
    Completed,
    Failed,
}

impl StepStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            StepStatus::Pending => "pending",
            StepStatus::Running => "running",
            StepStatus::Completed => "completed",
            StepStatus::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepRecord {
    pub status: StepStatus,
    pub updated_at_utc: String,
    pub artifact_paths: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DubJobManifest {
    pub job_id: String,
    pub source_video_path: String,
    pub source_video_sha256: String,
    pub reference_video_paths: Vec<String>,
    pub reference_video_sha256s: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separate_engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diarize_engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_engine: Option<String>,
    pub source_lang: String,
    pub target_lang: String,
    pub tts_engine: String,
    pub llm_config: LlmJobConfig,
    pub attestation: RightsAttestation,
    pub current_step: DagStep,
    pub steps: BTreeMap<DagStep, StepRecord>,
    pub output_video_path: String,
}
