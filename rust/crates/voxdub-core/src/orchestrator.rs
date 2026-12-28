use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::error::{Result, VoxdubError};
use crate::fs_atomic::{atomic_write_json, read_json_file};
use crate::hash::{JobIdInputs, compute_job_id, compute_series_id, sha256_file};
use crate::models::{
    CharacterVoiceProfile, DagStep, DubJobManifest, EmotionTag, LlmJobConfig, MapAction,
    MappingTable, RightsAttestation, SeriesProfile, SeriesStyleGuide, SpeakerBank, SpeakerMapEntry,
    StepRecord, StepStatus, TranscriptSegment, VoiceRefClip,
};
use crate::store::JobStore;
use crate::traits::{
    DiarizeAndBankRequest, ExtractBibleRequest, MediaEngine, ProvenanceMetadata, SeparateRequest,
    SidecarApi, SynthesizeRequest, TranscribeRequest, TranslateRequest,
};

pub const MAPPING_USER_OVERRIDE_FILE: &str = "mapping_user_override.json";

pub fn normalize_engine_name(raw: &str) -> String {
    raw.trim().replace('-', "_")
}

#[derive(Debug, Clone)]
pub struct DubJobRequest {
    pub source_video_path: PathBuf,
    pub reference_video_paths: Vec<PathBuf>,
    pub series_id: Option<String>,
    pub source_lang: String,
    pub target_lang: String,
    pub separate_engine: String,
    pub diarize_engine: String,
    pub asr_engine: String,
    pub tts_engine: String,
    pub llm_config: LlmJobConfig,
    pub attestation: RightsAttestation,
    pub preview_seconds: Option<u64>,
    pub output_video_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct SeriesProfileBuildRequest {
    pub series_id: Option<String>,
    pub reference_video_paths: Vec<PathBuf>,
    pub source_lang: String,
    pub target_lang: String,
    pub separate_engine: String,
    pub diarize_engine: String,
    pub asr_engine: String,
    pub llm_config: LlmJobConfig,
    pub attestation: RightsAttestation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SeparatedStemsIndex {
    source_vocals_wav_path: String,
    source_background_wav_path: String,
    ref_vocals_wav_paths: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressPhase {
    CachedSkip,
    Started,
    Detail,
    Completed,
}

#[derive(Debug, Clone)]
pub struct ProgressEvent {
    pub step_index: usize,
    pub total_steps: usize,
    pub step: DagStep,
    pub phase: ProgressPhase,
    pub message: String,
}

pub struct PostTranscribeContext<'a> {
    pub job_id: &'a str,
    pub job_dir: &'a Path,
    pub source_segments: &'a [TranscriptSegment],
    pub source_centroids: &'a BTreeMap<String, Vec<f32>>,
    pub speaker_bank: &'a SpeakerBank,
    pub mapping: MappingTable,
}

type ProgressCallback<'a> = Box<dyn Fn(ProgressEvent) + Send + Sync + 'a>;
type PostTranscribeHook<'a> =
    Box<dyn Fn(PostTranscribeContext<'_>) -> Result<Option<MappingTable>> + Send + Sync + 'a>;

pub async fn load_valid_cached_series_profile(
    store: &JobStore,
    series_id: &str,
) -> Result<Option<SeriesProfile>> {
    let Some(profile) = store.get_series_profile(series_id).await? else {
        return Ok(None);
    };
    let bank_path = Path::new(&profile.speaker_bank_path);
    let guide_path = Path::new(&profile.style_guide_path);
    if !bank_path.exists() || !guide_path.exists() {
        return Ok(None);
    }
    let Ok(bank) = read_json_file::<SpeakerBank>(bank_path) else {
        return Ok(None);
    };
    // Propagate JSON syntax errors in style_guide.json so manual user edits with typos fail clearly
    // rather than silently clobbering their edited file.
    let _: SeriesStyleGuide = read_json_file(guide_path)?;
    if bank.characters.is_empty() {
        return Ok(None);
    }
    for ch in &bank.characters {
        for clip in &ch.clips {
            if !Path::new(&clip.wav_path).exists() {
                return Ok(None);
            }
        }
    }
    Ok(Some(profile))
}

pub struct DubOrchestrator<'a> {
    store: JobStore,
    media: &'a dyn MediaEngine,
    sidecar: &'a dyn SidecarApi,
    progress_cb: Option<ProgressCallback<'a>>,
    post_transcribe_hook: Option<PostTranscribeHook<'a>>,
}

impl<'a> DubOrchestrator<'a> {
    pub fn new(store: JobStore, media: &'a dyn MediaEngine, sidecar: &'a dyn SidecarApi) -> Self {
        Self {
            store,
            media,
            sidecar,
            progress_cb: None,
            post_transcribe_hook: None,
        }
    }

    pub fn with_progress<F>(mut self, callback: F) -> Self
    where
        F: Fn(ProgressEvent) + Send + Sync + 'a,
    {
        self.progress_cb = Some(Box::new(callback));
        self
    }

    pub fn with_post_transcribe_hook<F>(mut self, hook: F) -> Self
    where
        F: Fn(PostTranscribeContext<'_>) -> Result<Option<MappingTable>> + Send + Sync + 'a,
    {
        self.post_transcribe_hook = Some(Box::new(hook));
        self
    }

    fn emit_progress(&self, step: DagStep, phase: ProgressPhase, message: impl Into<String>) {
        if let Some(cb) = &self.progress_cb {
            let total_steps = DagStep::ORDERED_PIPELINE.len();
            let step_index = DagStep::ORDERED_PIPELINE
                .iter()
                .position(|s| *s == step)
                .map(|i| i + 1)
                .unwrap_or(total_steps);
            cb(ProgressEvent {
                step_index,
                total_steps,
                step,
                phase,
                message: message.into(),
            });
        }
    }

    pub async fn build_series_profile(
        &self,
        req: SeriesProfileBuildRequest,
    ) -> Result<SeriesProfile> {
        if !req.attestation.attested {
            return Err(VoxdubError::RightsNotAttested);
        }
        if req.reference_video_paths.is_empty() {
            return Err(VoxdubError::InvalidInput(
                "at least one reference video path is required to build a series profile"
                    .to_string(),
            ));
        }

        let separate_engine = normalize_engine_name(&req.separate_engine);
        let diarize_engine = normalize_engine_name(&req.diarize_engine);
        let asr_engine = normalize_engine_name(&req.asr_engine);

        let mut ref_shas = Vec::with_capacity(req.reference_video_paths.len());
        for ref_path in &req.reference_video_paths {
            ref_shas.push(sha256_file(ref_path)?);
        }

        let series_id = req
            .series_id
            .clone()
            .unwrap_or_else(|| compute_series_id(&req.source_lang, &req.target_lang, &ref_shas));

        let profile_dir = self.store.profile_dir(&series_id);
        let work_dir = profile_dir.join("work");
        let bank_dir = profile_dir.join("voice_bank");
        fs::create_dir_all(&work_dir).map_err(|source| VoxdubError::Io {
            path: work_dir.clone(),
            source,
        })?;
        fs::create_dir_all(&bank_dir).map_err(|source| VoxdubError::Io {
            path: bank_dir.clone(),
            source,
        })?;

        let build_job_id = format!("profile_{series_id}");
        let total_refs = req.reference_video_paths.len();

        // 1. Demux reference episodes
        self.emit_progress(
            DagStep::Demuxed,
            ProgressPhase::Started,
            format!("Demuxing {total_refs} reference video(s) for {series_id}..."),
        );
        let mut raw_wavs = Vec::with_capacity(total_refs);
        for (idx, ref_video) in req.reference_video_paths.iter().enumerate() {
            self.emit_progress(
                DagStep::Demuxed,
                ProgressPhase::Detail,
                format!(
                    "Demuxing reference video ({}/{total_refs}): {}",
                    idx + 1,
                    ref_video.display()
                ),
            );
            let ref_wav = work_dir.join(format!("ref_{idx:02}_raw.wav"));
            self.media.demux_to_wav(ref_video, &ref_wav).await?;
            raw_wavs.push(ref_wav);
        }
        self.emit_progress(
            DagStep::Demuxed,
            ProgressPhase::Completed,
            format!("Demuxed {total_refs} reference track(s)"),
        );

        // 2. Separate reference vocals
        self.emit_progress(
            DagStep::Separated,
            ProgressPhase::Started,
            format!("Separating vocals on {total_refs} reference track(s) ({separate_engine})..."),
        );
        let mut ref_vocals = Vec::with_capacity(total_refs);
        for (idx, raw_wav) in raw_wavs.iter().enumerate() {
            self.emit_progress(
                DagStep::Separated,
                ProgressPhase::Detail,
                format!(
                    "Separating vocals on reference track ({}/{total_refs})...",
                    idx + 1
                ),
            );
            let ref_stems_dir = work_dir.join(format!("stems/ref_{idx:02}"));
            let sep = self
                .sidecar
                .separate(&SeparateRequest {
                    job_id: build_job_id.clone(),
                    input_wav_path: raw_wav.to_string_lossy().into_owned(),
                    output_dir: ref_stems_dir.to_string_lossy().into_owned(),
                    engine: separate_engine.clone(),
                })
                .await?;
            ref_vocals.push(sep.vocals_wav_path);
        }
        self.emit_progress(
            DagStep::Separated,
            ProgressPhase::Completed,
            format!("Separated {total_refs} reference vocal track(s)"),
        );

        // 3. Diarize and bank into profiles/<series_id>/voice_bank
        self.emit_progress(
            DagStep::VoiceBanked,
            ProgressPhase::Started,
            format!("Diarizing & banking reference voices ({diarize_engine})..."),
        );
        let bank = self
            .sidecar
            .diarize_and_bank(&DiarizeAndBankRequest {
                job_id: build_job_id.clone(),
                series_id: series_id.clone(),
                target_lang: req.target_lang.clone(),
                vocals_wav_paths: ref_vocals.clone(),
                output_dir: bank_dir.to_string_lossy().into_owned(),
                engine: diarize_engine,
            })
            .await?;
        self.emit_progress(
            DagStep::VoiceBanked,
            ProgressPhase::Completed,
            format!("Banked {} character profile(s)", bank.characters.len()),
        );

        // 4. Transcribe reference vocals (diarize=false) for style guide
        self.emit_progress(
            DagStep::Transcribed,
            ProgressPhase::Started,
            format!("Transcribing reference episodes ({asr_engine})..."),
        );
        let mut ref_segments = Vec::new();
        for (idx, ref_vocal) in ref_vocals.iter().enumerate() {
            self.emit_progress(
                DagStep::Transcribed,
                ProgressPhase::Detail,
                format!(
                    "Transcribing reference vocal track ({}/{total_refs})...",
                    idx + 1
                ),
            );
            let tx = self
                .sidecar
                .transcribe(&TranscribeRequest {
                    job_id: build_job_id.clone(),
                    lang: req.target_lang.clone(),
                    vocals_wav_path: ref_vocal.clone(),
                    engine: asr_engine.clone(),
                    diarize: false,
                })
                .await?;
            ref_segments.extend(tx.segments);
        }
        self.emit_progress(
            DagStep::Transcribed,
            ProgressPhase::Completed,
            format!("Transcribed {} reference utterance(s)", ref_segments.len()),
        );

        // 5. Extract SeriesStyleGuide
        self.emit_progress(
            DagStep::StyleGuideExtracted,
            ProgressPhase::Started,
            "Extracting series style guide & glossary...".to_string(),
        );
        let guide = self
            .sidecar
            .extract_bible(&ExtractBibleRequest {
                job_id: build_job_id,
                series_id: series_id.clone(),
                source_lang: req.source_lang.clone(),
                target_lang: req.target_lang.clone(),
                reference_segments: ref_segments,
                speaker_bank: bank.clone(),
                llm_config: req.llm_config,
            })
            .await?;

        let bank_path = profile_dir.join("speaker_bank.json");
        let guide_path = profile_dir.join("style_guide.json");
        let profile_path = profile_dir.join("series_profile.json");
        atomic_write_json(&bank_path, &bank)?;
        atomic_write_json(&guide_path, &guide)?;

        let profile = SeriesProfile {
            series_id: series_id.clone(),
            source_lang: req.source_lang,
            target_lang: req.target_lang,
            reference_media_hashes: ref_shas,
            speaker_bank_path: bank_path.to_string_lossy().into_owned(),
            style_guide_path: guide_path.to_string_lossy().into_owned(),
            created_at_utc: Utc::now().to_rfc3339(),
        };
        atomic_write_json(&profile_path, &profile)?;
        self.store.upsert_series_profile(&profile).await?;
        let _ = fs::remove_dir_all(&work_dir);

        self.emit_progress(
            DagStep::StyleGuideExtracted,
            ProgressPhase::Completed,
            format!("Saved series profile {series_id}"),
        );
        Ok(profile)
    }

    pub async fn run(&self, mut req: DubJobRequest) -> Result<DubJobManifest> {
        if !req.attestation.attested {
            return Err(VoxdubError::RightsNotAttested);
        }
        if req.preview_seconds == Some(0) {
            return Err(VoxdubError::InvalidInput(
                "--preview-seconds must be greater than 0".to_string(),
            ));
        }

        req.separate_engine = normalize_engine_name(&req.separate_engine);
        req.diarize_engine = normalize_engine_name(&req.diarize_engine);
        req.asr_engine = normalize_engine_name(&req.asr_engine);

        let mut ref_shas = Vec::with_capacity(req.reference_video_paths.len());
        for ref_path in &req.reference_video_paths {
            ref_shas.push(sha256_file(ref_path)?);
        }

        let (series_id, cached_profile) = match &req.series_id {
            Some(explicit_sid) => {
                let cached = load_valid_cached_series_profile(&self.store, explicit_sid).await?;
                if req.reference_video_paths.is_empty() && cached.is_none() {
                    return Err(VoxdubError::InvalidInput(format!(
                        "series profile '{explicit_sid}' does not exist in store (or is missing artifacts on disk) and no --refs were provided"
                    )));
                }
                (explicit_sid.clone(), cached)
            }
            None => {
                if req.reference_video_paths.is_empty() {
                    return Err(VoxdubError::InvalidInput(
                        "at least one reference video path (--refs) or an existing --series profile is required"
                            .to_string(),
                    ));
                }
                let computed = compute_series_id(&req.source_lang, &req.target_lang, &ref_shas);
                let cached = load_valid_cached_series_profile(&self.store, &computed).await?;
                (computed, cached)
            }
        };

        let source_sha = sha256_file(&req.source_video_path)?;
        let job_id = compute_job_id(&JobIdInputs {
            source_video_sha256: source_sha.clone(),
            reference_video_sha256s: ref_shas.clone(),
            series_id: Some(series_id.clone()),
            source_lang: req.source_lang.clone(),
            target_lang: req.target_lang.clone(),
            separate_engine: req.separate_engine.clone(),
            diarize_engine: req.diarize_engine.clone(),
            asr_engine: req.asr_engine.clone(),
            tts_engine: req.tts_engine.clone(),
            llm_config: req.llm_config.clone(),
            preview_seconds: req.preview_seconds,
        });

        let job_dir = self.store.job_dir(&job_id);
        fs::create_dir_all(&job_dir).map_err(|source| VoxdubError::Io {
            path: job_dir.clone(),
            source,
        })?;
        let manifest_path = job_dir.join("dub_job_manifest.json");

        let mut manifest = match self.store.get_job_manifest(&job_id).await? {
            Some(mut existing) => {
                existing.source_video_path = req.source_video_path.to_string_lossy().into_owned();
                existing.reference_video_paths = req
                    .reference_video_paths
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect();
                existing.series_id = Some(series_id.clone());
                existing.separate_engine = Some(req.separate_engine.clone());
                existing.diarize_engine = Some(req.diarize_engine.clone());
                existing.asr_engine = Some(req.asr_engine.clone());
                existing.output_video_path = req.output_video_path.to_string_lossy().into_owned();
                existing.attestation = req.attestation.clone();
                existing
            }
            None => build_initial_manifest(&job_id, &series_id, &req, &source_sha, &ref_shas),
        };

        let mut force_downstream = false;
        for step in DagStep::ORDERED_PIPELINE {
            if !force_downstream
                && self
                    .can_skip_step(&job_id, step, &req.output_video_path)
                    .await?
            {
                if let Some(done_rec) = self.store.get_step(&job_id, step).await? {
                    manifest.steps.insert(step, done_rec);
                    manifest.current_step = step;
                }
                self.emit_progress(
                    step,
                    ProgressPhase::CachedSkip,
                    format!("{} (cached checkpoint found — skipping)", step_label(step)),
                );
                if step == DagStep::Transcribed
                    && self.maybe_invoke_post_transcribe_hook(&job_id, &job_dir)?
                {
                    force_downstream = true;
                }
                continue;
            }
            force_downstream = true;

            let step_started = Instant::now();
            self.emit_progress(
                step,
                ProgressPhase::Started,
                format!("Starting {}...", step_label(step)),
            );

            let running_rec = StepRecord {
                status: StepStatus::Running,
                updated_at_utc: Utc::now().to_rfc3339(),
                artifact_paths: vec![],
                error: None,
            };
            manifest.current_step = step;
            manifest.steps.insert(step, running_rec.clone());
            atomic_write_json(&manifest_path, &manifest)?;
            self.store.upsert_job(&manifest).await?;
            self.store.record_step(&job_id, step, &running_rec).await?;

            let exec_res = self
                .execute_step(
                    step,
                    &job_id,
                    &source_sha,
                    &series_id,
                    cached_profile.as_ref(),
                    &job_dir,
                    &manifest_path,
                    &req,
                    &ref_shas,
                )
                .await;

            match exec_res {
                Ok(artifact_paths) => {
                    let elapsed = step_started.elapsed().as_secs_f64();
                    let artifact_count = artifact_paths.len();
                    let completed_rec = StepRecord {
                        status: StepStatus::Completed,
                        updated_at_utc: Utc::now().to_rfc3339(),
                        artifact_paths,
                        error: None,
                    };
                    manifest.current_step = step;
                    manifest.steps.insert(step, completed_rec.clone());
                    atomic_write_json(&manifest_path, &manifest)?;
                    self.store.upsert_job(&manifest).await?;
                    self.store
                        .record_step(&job_id, step, &completed_rec)
                        .await?;
                    self.emit_progress(
                        step,
                        ProgressPhase::Completed,
                        format!(
                            "Finished {} in {:.1}s ({} artifact(s))",
                            step_label(step),
                            elapsed,
                            artifact_count
                        ),
                    );
                    if step == DagStep::Transcribed {
                        let _ = self.maybe_invoke_post_transcribe_hook(&job_id, &job_dir)?;
                    }
                }
                Err(err) => {
                    let failed_rec = StepRecord {
                        status: StepStatus::Failed,
                        updated_at_utc: Utc::now().to_rfc3339(),
                        artifact_paths: vec![],
                        error: Some(err.to_string()),
                    };
                    manifest.current_step = DagStep::Failed;
                    manifest.steps.insert(step, failed_rec.clone());
                    atomic_write_json(&manifest_path, &manifest)?;
                    self.store.upsert_job(&manifest).await?;
                    self.store.record_step(&job_id, step, &failed_rec).await?;
                    return Err(err);
                }
            }
        }

        Ok(manifest)
    }

    fn maybe_invoke_post_transcribe_hook(&self, job_id: &str, job_dir: &Path) -> Result<bool> {
        let Some(hook) = &self.post_transcribe_hook else {
            return Ok(false);
        };
        let source_segments: Vec<TranscriptSegment> =
            read_json_file(&job_dir.join("source_segments.json"))?;
        let centroids_path = job_dir.join("source_centroids.json");
        let source_centroids: BTreeMap<String, Vec<f32>> = if centroids_path.exists() {
            read_json_file(&centroids_path)?
        } else {
            BTreeMap::new()
        };
        let speaker_bank: SpeakerBank = read_json_file(&job_dir.join("speaker_bank.json"))?;
        let mapping: MappingTable = read_json_file(&job_dir.join("mapping_table.json"))?;

        let ctx = PostTranscribeContext {
            job_id,
            job_dir,
            source_segments: &source_segments,
            source_centroids: &source_centroids,
            speaker_bank: &speaker_bank,
            mapping,
        };
        if let Some(updated_mapping) = hook(ctx)? {
            atomic_write_json(&job_dir.join("mapping_table.json"), &updated_mapping)?;
            atomic_write_json(&job_dir.join(MAPPING_USER_OVERRIDE_FILE), &updated_mapping)?;
            return Ok(true);
        }
        Ok(false)
    }

    async fn can_skip_step(
        &self,
        job_id: &str,
        step: DagStep,
        expected_output_path: &Path,
    ) -> Result<bool> {
        let Some(rec) = self.store.get_step(job_id, step).await? else {
            return Ok(false);
        };
        if rec.status != StepStatus::Completed || rec.artifact_paths.is_empty() {
            return Ok(false);
        }
        if matches!(step, DagStep::MixedAndMuxed | DagStep::Completed) {
            let expected = expected_output_path.to_string_lossy();
            if !rec.artifact_paths.iter().any(|p| p == expected.as_ref()) {
                return Ok(false);
            }
        }
        Ok(rec.artifact_paths.iter().all(|p| Path::new(p).exists()))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_step(
        &self,
        step: DagStep,
        job_id: &str,
        source_sha: &str,
        series_id: &str,
        cached_profile: Option<&SeriesProfile>,
        job_dir: &Path,
        manifest_path: &Path,
        req: &DubJobRequest,
        ref_shas: &[String],
    ) -> Result<Vec<String>> {
        match step {
            DagStep::Created => Ok(vec![manifest_path.to_string_lossy().into_owned()]),
            DagStep::Attested => {
                if !req.attestation.attested {
                    return Err(VoxdubError::RightsNotAttested);
                }
                Ok(vec![manifest_path.to_string_lossy().into_owned()])
            }
            DagStep::Demuxed => {
                let reuse_profile = cached_profile.is_some();
                let total_videos = if reuse_profile {
                    1
                } else {
                    1 + req.reference_video_paths.len()
                };
                let mut artifacts = Vec::with_capacity(total_videos);
                let src_wav = job_dir.join("source_raw.wav");
                if let Some(cached_src_wav) = self
                    .find_cached_source_demux_wav(job_id, source_sha)
                    .await?
                {
                    self.emit_progress(
                        step,
                        ProgressPhase::Detail,
                        format!(
                            "Reusing cached source demux WAV from {}",
                            cached_src_wav.display()
                        ),
                    );
                    link_or_copy_file(&cached_src_wav, &src_wav)?;
                } else {
                    self.emit_progress(
                        step,
                        ProgressPhase::Detail,
                        format!(
                            "Demuxing source video (1/{total_videos}): {}",
                            req.source_video_path.display()
                        ),
                    );
                    self.media
                        .demux_to_wav(&req.source_video_path, &src_wav)
                        .await?;
                }
                artifacts.push(src_wav.to_string_lossy().into_owned());

                if !reuse_profile {
                    for (idx, ref_video) in req.reference_video_paths.iter().enumerate() {
                        self.emit_progress(
                            step,
                            ProgressPhase::Detail,
                            format!(
                                "Demuxing reference video ({}/{total_videos}): {}",
                                idx + 2,
                                ref_video.display()
                            ),
                        );
                        let ref_wav = job_dir.join(format!("ref_{idx:02}_raw.wav"));
                        self.media.demux_to_wav(ref_video, &ref_wav).await?;
                        artifacts.push(ref_wav.to_string_lossy().into_owned());
                    }
                }
                Ok(artifacts)
            }
            DagStep::Separated => {
                let reuse_profile = cached_profile.is_some();
                let total_tracks = if reuse_profile {
                    1
                } else {
                    1 + req.reference_video_paths.len()
                };
                let src_raw = job_dir.join("source_raw.wav");
                let src_stems_dir = job_dir.join("stems/source");
                let src_sep = if let Some((cached_voc, cached_bg)) = self
                    .find_cached_source_stems(job_id, source_sha, &req.separate_engine)
                    .await?
                {
                    self.emit_progress(
                        step,
                        ProgressPhase::Detail,
                        format!(
                            "Reusing cached {} stems for source video...",
                            req.separate_engine
                        ),
                    );
                    let dst_voc = src_stems_dir.join("source_raw_vocals.wav");
                    let dst_bg = src_stems_dir.join("source_raw_background.wav");
                    link_or_copy_file(&cached_voc, &dst_voc)?;
                    link_or_copy_file(&cached_bg, &dst_bg)?;
                    crate::traits::SeparateResponse {
                        vocals_wav_path: dst_voc.to_string_lossy().into_owned(),
                        background_wav_path: dst_bg.to_string_lossy().into_owned(),
                    }
                } else {
                    self.emit_progress(
                        step,
                        ProgressPhase::Detail,
                        format!(
                            "Separating vocals & background on source track (1/{total_tracks})..."
                        ),
                    );
                    self.sidecar
                        .separate(&SeparateRequest {
                            job_id: job_id.to_string(),
                            input_wav_path: src_raw.to_string_lossy().into_owned(),
                            output_dir: src_stems_dir.to_string_lossy().into_owned(),
                            engine: req.separate_engine.clone(),
                        })
                        .await?
                };

                let mut ref_vocals = Vec::new();
                if !reuse_profile {
                    ref_vocals.reserve(req.reference_video_paths.len());
                    for idx in 0..req.reference_video_paths.len() {
                        self.emit_progress(
                            step,
                            ProgressPhase::Detail,
                            format!(
                                "Separating vocals on reference track ({}/{total_tracks})...",
                                idx + 2
                            ),
                        );
                        let ref_raw = job_dir.join(format!("ref_{idx:02}_raw.wav"));
                        let ref_stems_dir = job_dir.join(format!("stems/ref_{idx:02}"));
                        let ref_sep = self
                            .sidecar
                            .separate(&SeparateRequest {
                                job_id: job_id.to_string(),
                                input_wav_path: ref_raw.to_string_lossy().into_owned(),
                                output_dir: ref_stems_dir.to_string_lossy().into_owned(),
                                engine: req.separate_engine.clone(),
                            })
                            .await?;
                        ref_vocals.push(ref_sep.vocals_wav_path);
                    }
                }

                let index = SeparatedStemsIndex {
                    source_vocals_wav_path: src_sep.vocals_wav_path.clone(),
                    source_background_wav_path: src_sep.background_wav_path.clone(),
                    ref_vocals_wav_paths: ref_vocals.clone(),
                };
                let index_path = job_dir.join("separated_stems.json");
                atomic_write_json(&index_path, &index)?;

                let mut artifacts = vec![
                    index_path.to_string_lossy().into_owned(),
                    src_sep.vocals_wav_path,
                    src_sep.background_wav_path,
                ];
                artifacts.extend(ref_vocals);
                Ok(artifacts)
            }
            DagStep::VoiceBanked => {
                let bank = if let Some(profile) = cached_profile {
                    self.emit_progress(
                        step,
                        ProgressPhase::Detail,
                        format!(
                            "Reusing cached SeriesProfile speaker bank for {series_id}: {}",
                            profile.speaker_bank_path
                        ),
                    );
                    read_json_file::<SpeakerBank>(Path::new(&profile.speaker_bank_path))?
                } else {
                    let stems: SeparatedStemsIndex =
                        read_json_file(&job_dir.join("separated_stems.json"))?;
                    let profile_dir = self.store.profile_dir(series_id);
                    let shared_bank_dir = profile_dir.join("voice_bank");
                    fs::create_dir_all(&shared_bank_dir).map_err(|source| VoxdubError::Io {
                        path: shared_bank_dir.clone(),
                        source,
                    })?;
                    let banked = self
                        .sidecar
                        .diarize_and_bank(&DiarizeAndBankRequest {
                            job_id: job_id.to_string(),
                            series_id: series_id.to_string(),
                            target_lang: req.target_lang.clone(),
                            vocals_wav_paths: stems.ref_vocals_wav_paths,
                            output_dir: shared_bank_dir.to_string_lossy().into_owned(),
                            engine: req.diarize_engine.clone(),
                        })
                        .await?;
                    atomic_write_json(&profile_dir.join("speaker_bank.json"), &banked)?;
                    banked
                };

                let job_bank_path = job_dir.join("speaker_bank.json");
                atomic_write_json(&job_bank_path, &bank)?;

                let mut artifacts = vec![job_bank_path.to_string_lossy().into_owned()];
                for ch in &bank.characters {
                    for clip in &ch.clips {
                        artifacts.push(clip.wav_path.clone());
                    }
                }
                Ok(artifacts)
            }
            DagStep::Transcribed => {
                let stems: SeparatedStemsIndex =
                    read_json_file(&job_dir.join("separated_stems.json"))?;
                let bank: SpeakerBank = read_json_file(&job_dir.join("speaker_bank.json"))?;

                let src_tx = if let Some(cached_tx) = self
                    .find_cached_source_transcript(
                        job_id,
                        source_sha,
                        &req.source_lang,
                        &req.separate_engine,
                        &req.asr_engine,
                    )
                    .await?
                {
                    self.emit_progress(
                        step,
                        ProgressPhase::Detail,
                        format!(
                            "Reusing cached {} source transcript ({} segment(s))...",
                            req.asr_engine,
                            cached_tx.segments.len()
                        ),
                    );
                    cached_tx
                } else {
                    self.sidecar
                        .transcribe(&TranscribeRequest {
                            job_id: job_id.to_string(),
                            lang: req.source_lang.clone(),
                            vocals_wav_path: stems.source_vocals_wav_path,
                            engine: req.asr_engine.clone(),
                            diarize: true,
                        })
                        .await?
                };

                let mut mapping = build_auto_mapping_table_with_centroids(
                    job_id,
                    &src_tx.segments,
                    &src_tx.speaker_centroids,
                    &bank,
                );
                let override_path = job_dir.join(MAPPING_USER_OVERRIDE_FILE);
                if override_path.exists()
                    && let Ok(saved_override) = read_json_file::<MappingTable>(&override_path)
                {
                    mapping = overlay_mapping_overrides(mapping, &saved_override);
                }

                let src_seg_path = job_dir.join("source_segments.json");
                let src_centroids_path = job_dir.join("source_centroids.json");
                let mapping_path = job_dir.join("mapping_table.json");
                atomic_write_json(&src_seg_path, &src_tx.segments)?;
                atomic_write_json(&src_centroids_path, &src_tx.speaker_centroids)?;
                atomic_write_json(&mapping_path, &mapping)?;

                let mut artifacts = vec![
                    src_seg_path.to_string_lossy().into_owned(),
                    src_centroids_path.to_string_lossy().into_owned(),
                    mapping_path.to_string_lossy().into_owned(),
                ];

                if cached_profile.is_none() {
                    let mut ref_segments = Vec::new();
                    for ref_vocal in &stems.ref_vocals_wav_paths {
                        let ref_tx = self
                            .sidecar
                            .transcribe(&TranscribeRequest {
                                job_id: job_id.to_string(),
                                lang: req.target_lang.clone(),
                                vocals_wav_path: ref_vocal.clone(),
                                engine: req.asr_engine.clone(),
                                diarize: false,
                            })
                            .await?;
                        ref_segments.extend(ref_tx.segments);
                    }
                    let ref_seg_path = job_dir.join("reference_segments.json");
                    atomic_write_json(&ref_seg_path, &ref_segments)?;
                    artifacts.push(ref_seg_path.to_string_lossy().into_owned());
                }

                Ok(artifacts)
            }
            DagStep::StyleGuideExtracted => {
                let job_guide_path = job_dir.join("style_guide.json");
                let job_profile_path = job_dir.join("series_profile.json");

                if let Some(profile) = cached_profile {
                    self.emit_progress(
                        step,
                        ProgressPhase::Detail,
                        format!(
                            "Loading SeriesStyleGuide from disk for {series_id}: {}",
                            profile.style_guide_path
                        ),
                    );
                    let latest_guide: SeriesStyleGuide =
                        read_json_file(Path::new(&profile.style_guide_path))?;
                    atomic_write_json(&job_guide_path, &latest_guide)?;
                    atomic_write_json(&job_profile_path, profile)?;
                } else {
                    let ref_segments: Vec<TranscriptSegment> =
                        read_json_file(&job_dir.join("reference_segments.json"))?;
                    let bank: SpeakerBank = read_json_file(&job_dir.join("speaker_bank.json"))?;

                    let guide: SeriesStyleGuide = self
                        .sidecar
                        .extract_bible(&ExtractBibleRequest {
                            job_id: job_id.to_string(),
                            series_id: series_id.to_string(),
                            source_lang: req.source_lang.clone(),
                            target_lang: req.target_lang.clone(),
                            reference_segments: ref_segments,
                            speaker_bank: bank.clone(),
                            llm_config: req.llm_config.clone(),
                        })
                        .await?;

                    let profile_dir = self.store.profile_dir(series_id);
                    fs::create_dir_all(&profile_dir).map_err(|source| VoxdubError::Io {
                        path: profile_dir.clone(),
                        source,
                    })?;
                    let shared_bank_path = profile_dir.join("speaker_bank.json");
                    if !shared_bank_path.exists() {
                        atomic_write_json(&shared_bank_path, &bank)?;
                    }
                    let shared_guide_path = profile_dir.join("style_guide.json");
                    let shared_profile_path = profile_dir.join("series_profile.json");
                    atomic_write_json(&shared_guide_path, &guide)?;

                    let profile = SeriesProfile {
                        series_id: series_id.to_string(),
                        source_lang: req.source_lang.clone(),
                        target_lang: req.target_lang.clone(),
                        reference_media_hashes: ref_shas.to_vec(),
                        speaker_bank_path: shared_bank_path.to_string_lossy().into_owned(),
                        style_guide_path: shared_guide_path.to_string_lossy().into_owned(),
                        created_at_utc: Utc::now().to_rfc3339(),
                    };
                    atomic_write_json(&shared_profile_path, &profile)?;
                    self.store.upsert_series_profile(&profile).await?;

                    atomic_write_json(&job_guide_path, &guide)?;
                    atomic_write_json(&job_profile_path, &profile)?;
                }

                Ok(vec![
                    job_guide_path.to_string_lossy().into_owned(),
                    job_profile_path.to_string_lossy().into_owned(),
                ])
            }
            DagStep::Translated => {
                let mut source_segments: Vec<TranscriptSegment> =
                    read_json_file(&job_dir.join("source_segments.json"))?;
                if let Some(secs) = req.preview_seconds {
                    let limit_ms = secs.saturating_mul(1000);
                    source_segments.retain(|seg| seg.start_ms < limit_ms);
                    for seg in &mut source_segments {
                        if seg.end_ms > limit_ms {
                            seg.end_ms = limit_ms.max(seg.start_ms + 1);
                        }
                        seg.duration_budget_ms = seg.end_ms.saturating_sub(seg.start_ms).max(1);
                    }
                    self.emit_progress(
                        step,
                        ProgressPhase::Detail,
                        format!(
                            "Preview window (0..{secs}s): translating {} dialogue line(s)...",
                            source_segments.len()
                        ),
                    );
                }
                let shared_guide_path = self.store.profile_dir(series_id).join("style_guide.json");
                let style_guide: SeriesStyleGuide = if shared_guide_path.exists() {
                    let latest = read_json_file(&shared_guide_path)?;
                    atomic_write_json(&job_dir.join("style_guide.json"), &latest)?;
                    latest
                } else {
                    read_json_file(&job_dir.join("style_guide.json"))?
                };
                let mapping: MappingTable = read_json_file(&job_dir.join("mapping_table.json"))?;

                let resp = self
                    .sidecar
                    .translate(&TranslateRequest {
                        job_id: job_id.to_string(),
                        source_lang: req.source_lang.clone(),
                        target_lang: req.target_lang.clone(),
                        segments: source_segments,
                        style_guide,
                        mapping,
                        llm_config: req.llm_config.clone(),
                    })
                    .await?;

                let translated_path = job_dir.join("translated_segments.json");
                atomic_write_json(&translated_path, &resp.segments)?;
                Ok(vec![translated_path.to_string_lossy().into_owned()])
            }
            DagStep::Synthesized => {
                let mut segments: Vec<TranscriptSegment> =
                    read_json_file(&job_dir.join("translated_segments.json"))?;
                let bank: SpeakerBank = read_json_file(&job_dir.join("speaker_bank.json"))?;
                let mapping: MappingTable = read_json_file(&job_dir.join("mapping_table.json"))?;

                let synth_dir = job_dir.join("synth");
                fs::create_dir_all(&synth_dir).map_err(|source| VoxdubError::Io {
                    path: synth_dir.clone(),
                    source,
                })?;

                let total_segs = segments.len();
                let synth_t0 = Instant::now();
                let mut synth_wav_artifacts = Vec::new();
                for (idx, seg) in segments.iter_mut().enumerate() {
                    let Some(profile) = select_character_for_segment(seg, &mapping, &bank) else {
                        seg.synthesized_wav_path = None;
                        continue;
                    };
                    let Some(ref_clip) = select_voice_ref_clip(profile, seg.emotion) else {
                        seg.synthesized_wav_path = None;
                        continue;
                    };

                    let text = seg
                        .translated_text
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(&seg.source_text)
                        .to_string();
                    if text.trim().is_empty() {
                        seg.synthesized_wav_path = None;
                        continue;
                    }

                    let elapsed_s = synth_t0.elapsed().as_secs_f64();
                    let eta_note = if idx > 0 {
                        let per_item = elapsed_s / (idx as f64);
                        let rem = per_item * ((total_segs - idx) as f64);
                        format!(", elapsed {:.1}s, ETA {:.0}s", elapsed_s, rem)
                    } else if idx == 0 {
                        " (first line loads/downloads TTS model if needed)".to_string()
                    } else {
                        String::new()
                    };
                    self.emit_progress(
                        step,
                        ProgressPhase::Detail,
                        format!(
                            "Synthesizing line {}/{} [{} | {:?} | {}..{} ms]{}",
                            idx + 1,
                            total_segs,
                            profile.speaker_id,
                            seg.emotion,
                            seg.start_ms,
                            seg.end_ms,
                            eta_note
                        ),
                    );

                    let safe_id: String = seg
                        .segment_id
                        .chars()
                        .map(|c| {
                            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                                c
                            } else {
                                '_'
                            }
                        })
                        .collect();
                    let out_wav = synth_dir.join(format!("synth_{idx:04}_{safe_id}.wav"));

                    let resp = self
                        .sidecar
                        .synthesize(&SynthesizeRequest {
                            job_id: job_id.to_string(),
                            tts_engine: req.tts_engine.clone(),
                            target_lang: req.target_lang.clone(),
                            text,
                            ref_wav_path: ref_clip.wav_path.clone(),
                            emotion: seg.emotion,
                            output_wav_path: out_wav.to_string_lossy().into_owned(),
                        })
                        .await?;

                    seg.synthesized_wav_path = Some(resp.output_wav_path.clone());
                    synth_wav_artifacts.push(resp.output_wav_path);
                }

                let synth_segments_path = job_dir.join("synthesized_segments.json");
                atomic_write_json(&synth_segments_path, &segments)?;

                let mut artifacts = vec![synth_segments_path.to_string_lossy().into_owned()];
                artifacts.extend(synth_wav_artifacts);
                Ok(artifacts)
            }
            DagStep::MixedAndMuxed => {
                let stems: SeparatedStemsIndex =
                    read_json_file(&job_dir.join("separated_stems.json"))?;
                let segments: Vec<TranscriptSegment> =
                    read_json_file(&job_dir.join("synthesized_segments.json"))?;

                let probe = self.media.probe_media(&req.source_video_path).await?;
                let max_seg_end = segments.iter().map(|s| s.end_ms).max().unwrap_or(0);
                let full_duration_ms = probe.duration_ms.max(max_seg_end).max(100);
                let total_duration_ms = match req.preview_seconds {
                    Some(secs) => {
                        let limit_ms = secs.saturating_mul(1000).max(100);
                        full_duration_ms.min(limit_ms).max(100)
                    }
                    None => full_duration_ms,
                };

                let dubbed_mix_wav = job_dir.join("dubbed_mix.wav");
                self.media
                    .assemble_and_mix_dub(
                        Path::new(&stems.source_background_wav_path),
                        &segments,
                        &dubbed_mix_wav,
                        total_duration_ms,
                    )
                    .await?;

                if let Some(out_parent) = req.output_video_path.parent()
                    && !out_parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(out_parent).map_err(|source| VoxdubError::Io {
                        path: out_parent.to_path_buf(),
                        source,
                    })?;
                }

                let provenance = ProvenanceMetadata {
                    job_id: job_id.to_string(),
                    source_lang: req.source_lang.clone(),
                    target_lang: req.target_lang.clone(),
                    tts_engine: req.tts_engine.clone(),
                };
                self.media
                    .mux_with_provenance(
                        &req.source_video_path,
                        &dubbed_mix_wav,
                        &req.output_video_path,
                        &provenance,
                    )
                    .await?;

                Ok(vec![
                    dubbed_mix_wav.to_string_lossy().into_owned(),
                    req.output_video_path.to_string_lossy().into_owned(),
                ])
            }
            DagStep::Completed => Ok(vec![
                manifest_path.to_string_lossy().into_owned(),
                req.output_video_path.to_string_lossy().into_owned(),
            ]),
            DagStep::Failed => Err(VoxdubError::InvalidInput(
                "DagStep::Failed is not an executable pipeline stage".to_string(),
            )),
        }
    }

    async fn find_cached_source_demux_wav(
        &self,
        current_job_id: &str,
        source_sha: &str,
    ) -> Result<Option<PathBuf>> {
        for other_id in self.store.list_job_ids().await? {
            if other_id == current_job_id {
                continue;
            }
            let Some(m) = self.store.get_job_manifest(&other_id).await? else {
                continue;
            };
            if m.source_video_sha256 != source_sha {
                continue;
            }
            if let Some(rec) = self.store.get_step(&other_id, DagStep::Demuxed).await?
                && rec.status == StepStatus::Completed
            {
                let cand = self.store.job_dir(&other_id).join("source_raw.wav");
                if cand.is_file() {
                    return Ok(Some(cand));
                }
            }
        }
        Ok(None)
    }

    async fn find_cached_source_stems(
        &self,
        current_job_id: &str,
        source_sha: &str,
        separate_engine: &str,
    ) -> Result<Option<(PathBuf, PathBuf)>> {
        for other_id in self.store.list_job_ids().await? {
            if other_id == current_job_id {
                continue;
            }
            let Some(m) = self.store.get_job_manifest(&other_id).await? else {
                continue;
            };
            if m.source_video_sha256 != source_sha
                || m.separate_engine.as_deref() != Some(separate_engine)
            {
                continue;
            }
            if let Some(rec) = self.store.get_step(&other_id, DagStep::Separated).await?
                && rec.status == StepStatus::Completed
            {
                let idx_path = self.store.job_dir(&other_id).join("separated_stems.json");
                if idx_path.is_file()
                    && let Ok(stems) = read_json_file::<SeparatedStemsIndex>(&idx_path)
                {
                    let voc = PathBuf::from(stems.source_vocals_wav_path);
                    let bg = PathBuf::from(stems.source_background_wav_path);
                    if voc.is_file() && bg.is_file() {
                        return Ok(Some((voc, bg)));
                    }
                }
            }
        }
        Ok(None)
    }

    async fn find_cached_source_transcript(
        &self,
        current_job_id: &str,
        source_sha: &str,
        source_lang: &str,
        separate_engine: &str,
        asr_engine: &str,
    ) -> Result<Option<crate::traits::TranscribeResponse>> {
        for other_id in self.store.list_job_ids().await? {
            if other_id == current_job_id {
                continue;
            }
            let Some(m) = self.store.get_job_manifest(&other_id).await? else {
                continue;
            };
            if m.source_video_sha256 != source_sha
                || m.source_lang != source_lang
                || m.separate_engine.as_deref() != Some(separate_engine)
                || m.asr_engine.as_deref() != Some(asr_engine)
            {
                continue;
            }
            if let Some(rec) = self.store.get_step(&other_id, DagStep::Transcribed).await?
                && rec.status == StepStatus::Completed
            {
                let odir = self.store.job_dir(&other_id);
                let seg_p = odir.join("source_segments.json");
                let cen_p = odir.join("source_centroids.json");
                if seg_p.is_file()
                    && let Ok(mut segments) = read_json_file::<Vec<TranscriptSegment>>(&seg_p)
                {
                    // Clean up legacy pre-calibration crest-factor over-tagging where >55% of segments were marked Excited
                    let excited_n = segments
                        .iter()
                        .filter(|s| s.emotion == EmotionTag::Excited)
                        .count();
                    if segments.len() >= 10 && excited_n * 100 / segments.len() > 55 {
                        for seg in &mut segments {
                            if seg.emotion == EmotionTag::Excited && !seg.source_text.ends_with('!')
                            {
                                seg.emotion = EmotionTag::Neutral;
                            }
                            seg.translated_text = None;
                            seg.synthesized_wav_path = None;
                        }
                    } else {
                        for seg in &mut segments {
                            seg.translated_text = None;
                            seg.synthesized_wav_path = None;
                        }
                    }
                    let speaker_centroids = if cen_p.is_file() {
                        read_json_file(&cen_p).unwrap_or_default()
                    } else {
                        BTreeMap::new()
                    };
                    return Ok(Some(crate::traits::TranscribeResponse {
                        segments,
                        speaker_centroids,
                    }));
                }
            }
        }
        Ok(None)
    }
}

fn link_or_copy_file(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| VoxdubError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    if fs::hard_link(src, dst).is_ok() {
        return Ok(());
    }
    fs::copy(src, dst)
        .map(|_| ())
        .map_err(|source| VoxdubError::Io {
            path: dst.to_path_buf(),
            source,
        })
}

fn overlay_mapping_overrides(mut base: MappingTable, overrides: &MappingTable) -> MappingTable {
    for ov in &overrides.entries {
        if let Some(existing) = base
            .entries
            .iter_mut()
            .find(|e| e.source_speaker_cluster == ov.source_speaker_cluster)
        {
            existing.action = ov.action;
            existing.target_speaker_id = ov.target_speaker_id.clone();
        } else {
            base.entries.push(ov.clone());
        }
    }
    base
}

fn build_initial_manifest(
    job_id: &str,
    series_id: &str,
    req: &DubJobRequest,
    source_sha: &str,
    ref_shas: &[String],
) -> DubJobManifest {
    let now = Utc::now().to_rfc3339();
    let mut steps = BTreeMap::new();
    for step in DagStep::ORDERED_PIPELINE {
        steps.insert(
            step,
            StepRecord {
                status: StepStatus::Pending,
                updated_at_utc: now.clone(),
                artifact_paths: vec![],
                error: None,
            },
        );
    }

    DubJobManifest {
        job_id: job_id.to_string(),
        source_video_path: req.source_video_path.to_string_lossy().into_owned(),
        source_video_sha256: source_sha.to_string(),
        reference_video_paths: req
            .reference_video_paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        reference_video_sha256s: ref_shas.to_vec(),
        series_id: Some(series_id.to_string()),
        separate_engine: Some(req.separate_engine.clone()),
        diarize_engine: Some(req.diarize_engine.clone()),
        asr_engine: Some(req.asr_engine.clone()),
        source_lang: req.source_lang.clone(),
        target_lang: req.target_lang.clone(),
        tts_engine: req.tts_engine.clone(),
        llm_config: req.llm_config.clone(),
        attestation: req.attestation.clone(),
        current_step: DagStep::Created,
        steps,
        output_video_path: req.output_video_path.to_string_lossy().into_owned(),
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        return None;
    }
    Some(((dot / denom).clamp(-1.0, 1.0)) as f32)
}

pub fn rank_source_clusters_by_duration(
    source_segments: &[TranscriptSegment],
) -> Vec<(String, u64)> {
    let mut durations: BTreeMap<String, u64> = BTreeMap::new();
    for seg in source_segments {
        let dur = seg.end_ms.saturating_sub(seg.start_ms);
        *durations
            .entry(seg.source_speaker_cluster.clone())
            .or_insert(0) += dur;
    }
    let mut ranked: Vec<(String, u64)> = durations.into_iter().collect();
    ranked.sort_by(|(a_name, a_dur), (b_name, b_dur)| {
        b_dur.cmp(a_dur).then_with(|| a_name.cmp(b_name))
    });
    ranked
}

fn max_clip_energy_db(ch: &CharacterVoiceProfile) -> f64 {
    ch.clips
        .iter()
        .map(|c| c.energy_db)
        .fold(f64::NEG_INFINITY, f64::max)
}

fn is_main_cast_character(ch: &CharacterVoiceProfile) -> bool {
    let total_ms: u64 = ch.clips.iter().map(|c| c.duration_ms).sum();
    max_clip_energy_db(ch) >= -27.0 && ch.clips.len() >= 3 && total_ms >= 15_000
}

fn is_primary_qualified_character(ch: &CharacterVoiceProfile) -> bool {
    let total_ms: u64 = ch.clips.iter().map(|c| c.duration_ms).sum();
    max_clip_energy_db(ch) >= -27.5 && (ch.clips.len() >= 2 || total_ms >= 5500)
}

pub fn build_auto_mapping_table_with_centroids(
    job_id: &str,
    source_segments: &[TranscriptSegment],
    source_centroids: &BTreeMap<String, Vec<f32>>,
    speaker_bank: &SpeakerBank,
) -> MappingTable {
    let non_empty: Vec<&CharacterVoiceProfile> = speaker_bank
        .characters
        .iter()
        .filter(|c| !c.clips.is_empty())
        .collect();

    // When >= 4 multi-clip (>= 3 clips, >= 15s) main-cast voices exist across episodes,
    // restrict auto-mapping strictly to recurring main-cast profiles so 1-clip cameo gags
    // (like EL_CHAR_24 / EL_CHAR_26) never steal lead roles.
    let main_cast_pool: Vec<&CharacterVoiceProfile> = non_empty
        .iter()
        .copied()
        .filter(|c| is_main_cast_character(c))
        .take(10)
        .collect();

    let primary_pool: Vec<&CharacterVoiceProfile> = non_empty
        .iter()
        .copied()
        .filter(|c| is_primary_qualified_character(c))
        .take(12)
        .collect();

    let has_quiet_tail = non_empty.iter().any(|c| max_clip_energy_db(c) < -27.5);
    let available_chars: Vec<&CharacterVoiceProfile> = if main_cast_pool.len() >= 4 {
        main_cast_pool
    } else if primary_pool.len() >= 2
        || (!primary_pool.is_empty() && non_empty.len() > primary_pool.len() && has_quiet_tail)
    {
        primary_pool
    } else {
        non_empty
    };

    let ranked_clusters = rank_source_clusters_by_duration(source_segments);
    if available_chars.is_empty() {
        let entries = ranked_clusters
            .into_iter()
            .map(|(cluster, _)| SpeakerMapEntry {
                source_speaker_cluster: cluster,
                action: MapAction::SkipSfx,
                target_speaker_id: None,
            })
            .collect();
        return MappingTable {
            job_id: job_id.to_string(),
            entries,
        };
    }

    let mut assigned = vec![false; available_chars.len()];
    let mut entries = Vec::with_capacity(ranked_clusters.len());

    for (rank_idx, (cluster, _dur)) in ranked_clusters.into_iter().enumerate() {
        let chosen_idx = if let Some(src_vec) =
            source_centroids.get(&cluster).filter(|v| !v.is_empty())
        {
            // 1. Prefer highest cosine-similarity among unassigned characters first (distinct primary voices when M <= K).
            let best_unassigned = available_chars
                .iter()
                .enumerate()
                .filter(|(idx, _)| !assigned[*idx])
                .filter_map(|(idx, ch)| {
                    let cvec = ch.embedding_centroid.as_deref()?;
                    let score = cosine_similarity(src_vec, cvec)?;
                    Some((idx, score))
                })
                .max_by(|(ia, sa), (ib, sb)| {
                    sa.partial_cmp(sb)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| ib.cmp(ia))
                })
                .map(|(idx, _)| idx);

            if let Some(idx) = best_unassigned {
                Some(idx)
            } else {
                // 2. Once all K characters with centroids are assigned (M > K), pick best cosine among all characters.
                available_chars
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, ch)| {
                        let cvec = ch.embedding_centroid.as_deref()?;
                        let score = cosine_similarity(src_vec, cvec)?;
                        Some((idx, score))
                    })
                    .max_by(|(ia, sa), (ib, sb)| {
                        sa.partial_cmp(sb)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| ib.cmp(ia))
                    })
                    .map(|(idx, _)| idx)
            }
        } else {
            None
        };

        let target_idx = match chosen_idx {
            Some(idx) => idx,
            None => {
                // Fallback to first unassigned character, or speaking-duration rank round-robin once all K are used.
                assigned
                    .iter()
                    .position(|used| !*used)
                    .unwrap_or(rank_idx % available_chars.len())
            }
        };
        assigned[target_idx] = true;

        entries.push(SpeakerMapEntry {
            source_speaker_cluster: cluster,
            action: MapAction::Map,
            target_speaker_id: Some(available_chars[target_idx].speaker_id.clone()),
        });
    }

    MappingTable {
        job_id: job_id.to_string(),
        entries,
    }
}

pub fn build_auto_mapping_table(
    job_id: &str,
    source_segments: &[TranscriptSegment],
    speaker_bank: &SpeakerBank,
) -> MappingTable {
    build_auto_mapping_table_with_centroids(job_id, source_segments, &BTreeMap::new(), speaker_bank)
}

fn select_character_for_segment<'b>(
    seg: &TranscriptSegment,
    mapping: &MappingTable,
    bank: &'b SpeakerBank,
) -> Option<&'b CharacterVoiceProfile> {
    if let Some(entry) = mapping
        .entries
        .iter()
        .find(|e| e.source_speaker_cluster == seg.source_speaker_cluster)
    {
        match entry.action {
            MapAction::SkipSfx => return None,
            MapAction::Map => {
                if let Some(target_id) = &entry.target_speaker_id
                    && let Some(found) = bank
                        .characters
                        .iter()
                        .find(|c| &c.speaker_id == target_id && !c.clips.is_empty())
                {
                    return Some(found);
                }
            }
        }
    }
    bank.characters.iter().find(|c| !c.clips.is_empty())
}

fn highest_energy<'a, I: IntoIterator<Item = &'a VoiceRefClip>>(iter: I) -> Option<&'a VoiceRefClip> {
    let mut it = iter.into_iter();
    let mut best = it.next()?;
    for candidate in it {
        if candidate.energy_db > best.energy_db {
            best = candidate;
        }
    }
    Some(best)
}

pub fn select_voice_ref_clip(
    profile: &CharacterVoiceProfile,
    desired_emotion: EmotionTag,
) -> Option<&VoiceRefClip> {
    // Prefer clean, well-projected clips (>= -26.5 dB, >= 2.5 s) so zero-shot TTS never clones
    // a faint -30 dB whisper/breath fragment; let TTS emotion parameters control whisper/intensity.
    let audible_clean: Vec<&VoiceRefClip> = profile
        .clips
        .iter()
        .filter(|c| c.energy_db >= -26.5 && c.duration_ms >= 2500)
        .collect();
    if !audible_clean.is_empty() {
        if let Some(matched) = highest_energy(
            audible_clean
                .iter()
                .copied()
                .filter(|c| c.emotion == desired_emotion),
        ) {
            return Some(matched);
        }
        return highest_energy(audible_clean.iter().copied());
    }

    if let Some(matched) =
        highest_energy(profile.clips.iter().filter(|c| c.emotion == desired_emotion))
    {
        return Some(matched);
    }
    highest_energy(profile.clips.iter())
}

fn step_label(step: DagStep) -> &'static str {
    match step {
        DagStep::Created => "job initialization",
        DagStep::Attested => "rights attestation verification",
        DagStep::Demuxed => "audio demuxing (ffmpeg)",
        DagStep::Separated => "vocal & background stem separation",
        DagStep::VoiceBanked => "target-language speaker diarization & voice banking",
        DagStep::Transcribed => "speech window transcription",
        DagStep::StyleGuideExtracted => "series style guide extraction",
        DagStep::Translated => "duration-budgeted cartoon translation",
        DagStep::Synthesized => "zero-shot character voice synthesis",
        DagStep::MixedAndMuxed => "timeline alignment, background ducking, loudnorm & MP4 muxing",
        DagStep::Completed => "job finalization",
        DagStep::Failed => "failed",
    }
}
