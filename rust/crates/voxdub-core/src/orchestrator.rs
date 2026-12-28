use std::collections::{BTreeMap, BTreeSet};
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

#[derive(Debug, Clone)]
pub struct DubJobRequest {
    pub source_video_path: PathBuf,
    pub reference_video_paths: Vec<PathBuf>,
    pub source_lang: String,
    pub target_lang: String,
    pub tts_engine: String,
    pub llm_config: LlmJobConfig,
    pub attestation: RightsAttestation,
    pub output_video_path: PathBuf,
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

type ProgressCallback<'a> = Box<dyn Fn(ProgressEvent) + Send + Sync + 'a>;

pub struct DubOrchestrator<'a> {
    store: JobStore,
    media: &'a dyn MediaEngine,
    sidecar: &'a dyn SidecarApi,
    progress_cb: Option<ProgressCallback<'a>>,
}

impl<'a> DubOrchestrator<'a> {
    pub fn new(store: JobStore, media: &'a dyn MediaEngine, sidecar: &'a dyn SidecarApi) -> Self {
        Self {
            store,
            media,
            sidecar,
            progress_cb: None,
        }
    }

    pub fn with_progress<F>(mut self, callback: F) -> Self
    where
        F: Fn(ProgressEvent) + Send + Sync + 'a,
    {
        self.progress_cb = Some(Box::new(callback));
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

    pub async fn run(&self, req: DubJobRequest) -> Result<DubJobManifest> {
        if !req.attestation.attested {
            return Err(VoxdubError::RightsNotAttested);
        }
        if req.reference_video_paths.is_empty() {
            return Err(VoxdubError::InvalidInput(
                "at least one reference video path is required".to_string(),
            ));
        }

        let source_sha = sha256_file(&req.source_video_path)?;
        let mut ref_shas = Vec::with_capacity(req.reference_video_paths.len());
        for ref_path in &req.reference_video_paths {
            ref_shas.push(sha256_file(ref_path)?);
        }

        let job_id = compute_job_id(&JobIdInputs {
            source_video_sha256: source_sha.clone(),
            reference_video_sha256s: ref_shas.clone(),
            source_lang: req.source_lang.clone(),
            target_lang: req.target_lang.clone(),
            tts_engine: req.tts_engine.clone(),
            llm_config: req.llm_config.clone(),
        });
        let series_id = compute_series_id(&req.source_lang, &req.target_lang, &ref_shas);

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
                existing.output_video_path = req.output_video_path.to_string_lossy().into_owned();
                existing.attestation = req.attestation.clone();
                existing
            }
            None => build_initial_manifest(&job_id, &req, &source_sha, &ref_shas),
        };

        let mut force_downstream = false;
        for step in DagStep::ORDERED_PIPELINE {
            if !force_downstream && self.can_skip_step(&job_id, step).await? {
                if let Some(done_rec) = self.store.get_step(&job_id, step).await? {
                    manifest.steps.insert(step, done_rec);
                    manifest.current_step = step;
                }
                self.emit_progress(
                    step,
                    ProgressPhase::CachedSkip,
                    format!("{} (cached checkpoint found — skipping)", step_label(step)),
                );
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
                .execute_step(step, &job_id, &series_id, &job_dir, &manifest_path, &req, &ref_shas)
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

    async fn can_skip_step(&self, job_id: &str, step: DagStep) -> Result<bool> {
        let Some(rec) = self.store.get_step(job_id, step).await? else {
            return Ok(false);
        };
        if rec.status != StepStatus::Completed || rec.artifact_paths.is_empty() {
            return Ok(false);
        }
        Ok(rec
            .artifact_paths
            .iter()
            .all(|p| Path::new(p).exists()))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_step(
        &self,
        step: DagStep,
        job_id: &str,
        series_id: &str,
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
                let total_videos = 1 + req.reference_video_paths.len();
                let mut artifacts = Vec::with_capacity(total_videos);
                let src_wav = job_dir.join("source_raw.wav");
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
                artifacts.push(src_wav.to_string_lossy().into_owned());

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
                Ok(artifacts)
            }
            DagStep::Separated => {
                let total_tracks = 1 + req.reference_video_paths.len();
                let src_raw = job_dir.join("source_raw.wav");
                let src_stems_dir = job_dir.join("stems/source");
                self.emit_progress(
                    step,
                    ProgressPhase::Detail,
                    format!("Separating vocals & background on source track (1/{total_tracks})..."),
                );
                let src_sep = self
                    .sidecar
                    .separate(&SeparateRequest {
                        job_id: job_id.to_string(),
                        input_wav_path: src_raw.to_string_lossy().into_owned(),
                        output_dir: src_stems_dir.to_string_lossy().into_owned(),
                    })
                    .await?;

                let mut ref_vocals = Vec::with_capacity(req.reference_video_paths.len());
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
                        })
                        .await?;
                    ref_vocals.push(ref_sep.vocals_wav_path);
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
                let stems: SeparatedStemsIndex =
                    read_json_file(&job_dir.join("separated_stems.json"))?;
                let bank_dir = job_dir.join("voice_bank");
                let bank = self
                    .sidecar
                    .diarize_and_bank(&DiarizeAndBankRequest {
                        job_id: job_id.to_string(),
                        series_id: series_id.to_string(),
                        target_lang: req.target_lang.clone(),
                        vocals_wav_paths: stems.ref_vocals_wav_paths,
                        output_dir: bank_dir.to_string_lossy().into_owned(),
                    })
                    .await?;

                let bank_path = job_dir.join("speaker_bank.json");
                atomic_write_json(&bank_path, &bank)?;

                let mut artifacts = vec![bank_path.to_string_lossy().into_owned()];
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

                let src_tx = self
                    .sidecar
                    .transcribe(&TranscribeRequest {
                        job_id: job_id.to_string(),
                        lang: req.source_lang.clone(),
                        vocals_wav_path: stems.source_vocals_wav_path,
                    })
                    .await?;

                let mut ref_segments = Vec::new();
                for ref_vocal in &stems.ref_vocals_wav_paths {
                    let ref_tx = self
                        .sidecar
                        .transcribe(&TranscribeRequest {
                            job_id: job_id.to_string(),
                            lang: req.target_lang.clone(),
                            vocals_wav_path: ref_vocal.clone(),
                        })
                        .await?;
                    ref_segments.extend(ref_tx.segments);
                }

                let mapping = build_auto_mapping_table(job_id, &src_tx.segments, &bank);

                let src_seg_path = job_dir.join("source_segments.json");
                let ref_seg_path = job_dir.join("reference_segments.json");
                let mapping_path = job_dir.join("mapping_table.json");
                atomic_write_json(&src_seg_path, &src_tx.segments)?;
                atomic_write_json(&ref_seg_path, &ref_segments)?;
                atomic_write_json(&mapping_path, &mapping)?;

                Ok(vec![
                    src_seg_path.to_string_lossy().into_owned(),
                    ref_seg_path.to_string_lossy().into_owned(),
                    mapping_path.to_string_lossy().into_owned(),
                ])
            }
            DagStep::StyleGuideExtracted => {
                let ref_segments: Vec<TranscriptSegment> =
                    read_json_file(&job_dir.join("reference_segments.json"))?;
                let bank_path = job_dir.join("speaker_bank.json");
                let bank: SpeakerBank = read_json_file(&bank_path)?;

                let guide: SeriesStyleGuide = self
                    .sidecar
                    .extract_bible(&ExtractBibleRequest {
                        job_id: job_id.to_string(),
                        series_id: series_id.to_string(),
                        source_lang: req.source_lang.clone(),
                        target_lang: req.target_lang.clone(),
                        reference_segments: ref_segments,
                        speaker_bank: bank,
                        llm_config: req.llm_config.clone(),
                    })
                    .await?;

                let guide_path = job_dir.join("style_guide.json");
                atomic_write_json(&guide_path, &guide)?;

                let profile = SeriesProfile {
                    series_id: series_id.to_string(),
                    source_lang: req.source_lang.clone(),
                    target_lang: req.target_lang.clone(),
                    reference_media_hashes: ref_shas.to_vec(),
                    speaker_bank_path: bank_path.to_string_lossy().into_owned(),
                    style_guide_path: guide_path.to_string_lossy().into_owned(),
                    created_at_utc: Utc::now().to_rfc3339(),
                };
                let profile_path = job_dir.join("series_profile.json");
                atomic_write_json(&profile_path, &profile)?;

                Ok(vec![
                    guide_path.to_string_lossy().into_owned(),
                    profile_path.to_string_lossy().into_owned(),
                ])
            }
            DagStep::Translated => {
                let source_segments: Vec<TranscriptSegment> =
                    read_json_file(&job_dir.join("source_segments.json"))?;
                let style_guide: SeriesStyleGuide =
                    read_json_file(&job_dir.join("style_guide.json"))?;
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
                        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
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
                let total_duration_ms = probe.duration_ms.max(max_seg_end).max(100);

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
}

fn build_initial_manifest(
    job_id: &str,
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

pub fn build_auto_mapping_table(
    job_id: &str,
    source_segments: &[TranscriptSegment],
    speaker_bank: &SpeakerBank,
) -> MappingTable {
    let available_chars: Vec<&CharacterVoiceProfile> = speaker_bank
        .characters
        .iter()
        .filter(|c| !c.clips.is_empty())
        .collect();

    let mut seen = BTreeSet::new();
    let mut ordered_clusters = Vec::new();
    for seg in source_segments {
        if seen.insert(seg.source_speaker_cluster.clone()) {
            ordered_clusters.push(seg.source_speaker_cluster.clone());
        }
    }

    let entries = ordered_clusters
        .into_iter()
        .enumerate()
        .map(|(idx, cluster)| {
            if available_chars.is_empty() {
                SpeakerMapEntry {
                    source_speaker_cluster: cluster,
                    action: MapAction::SkipSfx,
                    target_speaker_id: None,
                }
            } else {
                let target = available_chars[idx % available_chars.len()];
                SpeakerMapEntry {
                    source_speaker_cluster: cluster,
                    action: MapAction::Map,
                    target_speaker_id: Some(target.speaker_id.clone()),
                }
            }
        })
        .collect();

    MappingTable {
        job_id: job_id.to_string(),
        entries,
    }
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
