use std::collections::BTreeMap;
use std::path::Path;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::models::{
    EmotionTag, LlmJobConfig, MappingTable, SeriesStyleGuide, SpeakerBank, TranscriptSegment,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaProbe {
    pub duration_ms: u64,
    pub has_video: bool,
    pub has_audio: bool,
    pub format_tags: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceMetadata {
    pub job_id: String,
    pub source_lang: String,
    pub target_lang: String,
    pub tts_engine: String,
}

#[async_trait]
pub trait MediaEngine: Send + Sync {
    async fn probe_media(&self, path: &Path) -> Result<MediaProbe>;

    async fn demux_to_wav(&self, input_media: &Path, out_wav: &Path) -> Result<()>;

    async fn assemble_and_mix_dub(
        &self,
        background_wav: &Path,
        synthesized_segments: &[TranscriptSegment],
        out_wav: &Path,
        total_duration_ms: u64,
    ) -> Result<()>;

    async fn mux_with_provenance(
        &self,
        source_video: &Path,
        dubbed_wav: &Path,
        out_mp4: &Path,
        provenance: &ProvenanceMetadata,
    ) -> Result<()>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    #[serde(default)]
    pub loaded_tts: Option<String>,
    #[serde(default)]
    pub loaded_stage: Option<String>,
    #[serde(default)]
    pub available_tts: Vec<String>,
    #[serde(default)]
    pub available_separate_engines: Vec<String>,
    #[serde(default)]
    pub available_diarize_engines: Vec<String>,
    #[serde(default)]
    pub available_asr_engines: Vec<String>,
    #[serde(default)]
    pub hf_token_configured: bool,
    pub device: String,
}

fn default_separate_engine() -> String {
    "demucs".to_string()
}

fn default_diarize_engine() -> String {
    "pyannote".to_string()
}

fn default_asr_engine() -> String {
    "whisperx".to_string()
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeparateRequest {
    pub job_id: String,
    pub input_wav_path: String,
    pub output_dir: String,
    #[serde(default = "default_separate_engine")]
    pub engine: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeparateResponse {
    pub vocals_wav_path: String,
    pub background_wav_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiarizeAndBankRequest {
    pub job_id: String,
    pub series_id: String,
    pub target_lang: String,
    pub vocals_wav_paths: Vec<String>,
    pub output_dir: String,
    #[serde(default = "default_diarize_engine")]
    pub engine: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeRequest {
    pub job_id: String,
    pub lang: String,
    pub vocals_wav_path: String,
    #[serde(default = "default_asr_engine")]
    pub engine: String,
    #[serde(default = "default_true")]
    pub diarize: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscribeResponse {
    pub segments: Vec<TranscriptSegment>,
    #[serde(default)]
    pub speaker_centroids: BTreeMap<String, Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractBibleRequest {
    pub job_id: String,
    pub series_id: String,
    pub source_lang: String,
    pub target_lang: String,
    pub reference_segments: Vec<TranscriptSegment>,
    pub speaker_bank: SpeakerBank,
    pub llm_config: LlmJobConfig,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslateRequest {
    pub job_id: String,
    pub source_lang: String,
    pub target_lang: String,
    pub segments: Vec<TranscriptSegment>,
    pub style_guide: SeriesStyleGuide,
    pub mapping: MappingTable,
    pub llm_config: LlmJobConfig,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslateResponse {
    pub segments: Vec<TranscriptSegment>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthesizeRequest {
    pub job_id: String,
    pub tts_engine: String,
    pub target_lang: String,
    pub text: String,
    pub ref_wav_path: String,
    pub emotion: EmotionTag,
    pub output_wav_path: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesizeResponse {
    pub output_wav_path: String,
    pub duration_ms: u64,
    pub sample_rate_hz: u32,
    pub rtf: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarErrorPayload {
    pub code: String,
    pub step: String,
    pub message: String,
    pub retriable: bool,
}

#[async_trait]
pub trait SidecarApi: Send + Sync {
    async fn health(&self) -> Result<HealthResponse>;
    async fn separate(&self, req: &SeparateRequest) -> Result<SeparateResponse>;
    async fn diarize_and_bank(&self, req: &DiarizeAndBankRequest) -> Result<SpeakerBank>;
    async fn transcribe(&self, req: &TranscribeRequest) -> Result<TranscribeResponse>;
    async fn extract_bible(&self, req: &ExtractBibleRequest) -> Result<SeriesStyleGuide>;
    async fn translate(&self, req: &TranslateRequest) -> Result<TranslateResponse>;
    async fn synthesize(&self, req: &SynthesizeRequest) -> Result<SynthesizeResponse>;
}
