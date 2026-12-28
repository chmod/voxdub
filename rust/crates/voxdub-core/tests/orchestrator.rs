use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use tempfile::TempDir;
use voxdub_core::{
    AttestationMethod, CharacterVoiceProfile, DagStep, DiarizeAndBankRequest, DubJobManifest,
    DubJobRequest, DubOrchestrator, EmotionTag, ExtractBibleRequest, GlossaryTerm, HealthResponse,
    JobStore, LlmBackend, LlmJobConfig, MapAction, MediaEngine, MediaProbe,
    PostTranscribeContext, ProvenanceMetadata, Result, RightsAttestation, SeparateRequest,
    SeparateResponse, SeriesProfileBuildRequest, SeriesStyleGuide, SidecarApi, SpeakerBank,
    SpeakerMapEntry, StepStatus, StyleCharacterEntry, SynthesizeRequest, SynthesizeResponse,
    TranscribeRequest, TranscribeResponse, TranscriptSegment, TranslateRequest, TranslateResponse,
    VoiceRefClip, VoxdubError, atomic_write_json, build_auto_mapping_table_with_centroids,
    cosine_similarity, read_json_file,
};

#[derive(Default)]
struct CallCounters {
    probe: usize,
    demux: usize,
    mix: usize,
    mix_durations_ms: Vec<u64>,
    mux: usize,
    separate: usize,
    separate_requests: Vec<SeparateRequest>,
    diarize: usize,
    diarize_requests: Vec<DiarizeAndBankRequest>,
    transcribe: usize,
    transcribe_requests: Vec<TranscribeRequest>,
    extract_bible: usize,
    translate: usize,
    translate_requests: Vec<TranslateRequest>,
    synthesize: Vec<SynthesizeRequest>,
}

struct FakeMedia {
    counters: Arc<Mutex<CallCounters>>,
}

#[async_trait]
impl MediaEngine for FakeMedia {
    async fn probe_media(&self, _path: &Path) -> Result<MediaProbe> {
        self.counters.lock().unwrap().probe += 1;
        Ok(MediaProbe {
            duration_ms: 3000,
            has_video: true,
            has_audio: true,
            format_tags: BTreeMap::new(),
        })
    }

    async fn demux_to_wav(&self, _input_media: &Path, out_wav: &Path) -> Result<()> {
        self.counters.lock().unwrap().demux += 1;
        if let Some(p) = out_wav.parent() {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(out_wav, b"RIFF_FAKE_DEMUX_WAV").unwrap();
        Ok(())
    }

    async fn assemble_and_mix_dub(
        &self,
        _background_wav: &Path,
        _synthesized_segments: &[TranscriptSegment],
        out_wav: &Path,
        total_duration_ms: u64,
    ) -> Result<()> {
        {
            let mut c = self.counters.lock().unwrap();
            c.mix += 1;
            c.mix_durations_ms.push(total_duration_ms);
        }
        if let Some(p) = out_wav.parent() {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(out_wav, b"RIFF_FAKE_MIXED_WAV").unwrap();
        Ok(())
    }

    async fn mux_with_provenance(
        &self,
        _source_video: &Path,
        _dubbed_wav: &Path,
        out_mp4: &Path,
        _provenance: &ProvenanceMetadata,
    ) -> Result<()> {
        self.counters.lock().unwrap().mux += 1;
        if let Some(p) = out_mp4.parent() {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(out_mp4, b"FAKE_MP4_CONTAINER").unwrap();
        Ok(())
    }
}

struct FakeSidecar {
    counters: Arc<Mutex<CallCounters>>,
    fail_translate_once: Arc<Mutex<bool>>,
}

#[async_trait]
impl SidecarApi for FakeSidecar {
    async fn health(&self) -> Result<HealthResponse> {
        Ok(HealthResponse {
            status: "ok".to_string(),
            loaded_tts: None,
            loaded_stage: None,
            available_tts: vec!["mock".to_string()],
            available_separate_engines: vec!["demucs".to_string(), "dsp_stub".to_string()],
            available_diarize_engines: vec!["pyannote".to_string(), "vad_stub".to_string()],
            available_asr_engines: vec!["whisperx".to_string(), "vad_stub".to_string()],
            hf_token_configured: true,
            device: "mps".to_string(),
        })
    }

    async fn separate(&self, req: &SeparateRequest) -> Result<SeparateResponse> {
        {
            let mut c = self.counters.lock().unwrap();
            c.separate += 1;
            c.separate_requests.push(req.clone());
        }
        let out_dir = Path::new(&req.output_dir);
        fs::create_dir_all(out_dir).unwrap();
        let vocals = out_dir.join("vocals.wav");
        let bg = out_dir.join("background.wav");
        fs::write(&vocals, b"VOCALS_WAV").unwrap();
        fs::write(&bg, b"BACKGROUND_WAV").unwrap();
        Ok(SeparateResponse {
            vocals_wav_path: vocals.to_string_lossy().into_owned(),
            background_wav_path: bg.to_string_lossy().into_owned(),
        })
    }

    async fn diarize_and_bank(&self, req: &DiarizeAndBankRequest) -> Result<SpeakerBank> {
        {
            let mut c = self.counters.lock().unwrap();
            c.diarize += 1;
            c.diarize_requests.push(req.clone());
        }
        let out_dir = Path::new(&req.output_dir);
        fs::create_dir_all(out_dir).unwrap();
        let c1_neutral = out_dir.join("el_char_01_neutral.wav");
        let c1_excited = out_dir.join("el_char_01_excited.wav");
        let c2_low = out_dir.join("el_char_02_low.wav");
        let c2_high = out_dir.join("el_char_02_high.wav");
        for p in [&c1_neutral, &c1_excited, &c2_low, &c2_high] {
            fs::write(p, b"REF_CLIP_WAV").unwrap();
        }

        Ok(SpeakerBank {
            series_id: req.series_id.clone(),
            target_lang: req.target_lang.clone(),
            characters: vec![
                CharacterVoiceProfile {
                    speaker_id: "EL_CHAR_01".to_string(),
                    display_name: Some("Ήρωας".to_string()),
                    clips: vec![
                        VoiceRefClip {
                            clip_id: "c1_n".to_string(),
                            wav_path: c1_neutral.to_string_lossy().into_owned(),
                            duration_ms: 6500,
                            emotion: EmotionTag::Neutral,
                            energy_db: -20.0,
                        },
                        VoiceRefClip {
                            clip_id: "c1_e".to_string(),
                            wav_path: c1_excited.to_string_lossy().into_owned(),
                            duration_ms: 7000,
                            emotion: EmotionTag::Excited,
                            energy_db: -15.0,
                        },
                    ],
                    embedding_centroid: None,
                },
                CharacterVoiceProfile {
                    speaker_id: "EL_CHAR_02".to_string(),
                    display_name: None,
                    clips: vec![
                        VoiceRefClip {
                            clip_id: "c2_low".to_string(),
                            wav_path: c2_low.to_string_lossy().into_owned(),
                            duration_ms: 6000,
                            emotion: EmotionTag::Whisper,
                            energy_db: -29.0,
                        },
                        VoiceRefClip {
                            clip_id: "c2_high".to_string(),
                            wav_path: c2_high.to_string_lossy().into_owned(),
                            duration_ms: 6400,
                            emotion: EmotionTag::Neutral,
                            energy_db: -12.5,
                        },
                    ],
                    embedding_centroid: None,
                },
            ],
        })
    }

    async fn transcribe(&self, req: &TranscribeRequest) -> Result<TranscribeResponse> {
        {
            let mut c = self.counters.lock().unwrap();
            c.transcribe += 1;
            c.transcribe_requests.push(req.clone());
        }
        if req.lang == "en" {
            Ok(TranscribeResponse {
                segments: vec![
                    TranscriptSegment {
                        segment_id: "seg_01".to_string(),
                        start_ms: 100,
                        end_ms: 1300,
                        duration_budget_ms: 1200,
                        source_speaker_cluster: "SRC_SPK_01".to_string(),
                        emotion: EmotionTag::Excited,
                        source_text: "Let's go!".to_string(),
                        translated_text: None,
                        synthesized_wav_path: None,
                    },
                    TranscriptSegment {
                        segment_id: "seg_02".to_string(),
                        start_ms: 1300,
                        end_ms: 2400,
                        duration_budget_ms: 1100,
                        source_speaker_cluster: "SRC_SPK_02".to_string(),
                        emotion: EmotionTag::Angry, // EL_CHAR_02 has no Angry clip -> should fallback to c2_high (-12.5 dB)
                        source_text: "Stop right there!".to_string(),
                        translated_text: None,
                        synthesized_wav_path: None,
                    },
                    TranscriptSegment {
                        segment_id: "seg_03".to_string(),
                        start_ms: 2500,
                        end_ms: 2950,
                        duration_budget_ms: 450,
                        source_speaker_cluster: "SRC_SPK_03".to_string(), // Round-robins back to EL_CHAR_01
                        emotion: EmotionTag::Neutral,
                        source_text: "Okay!".to_string(),
                        translated_text: None,
                        synthesized_wav_path: None,
                    },
                ],
                speaker_centroids: BTreeMap::new(),
            })
        } else {
            Ok(TranscribeResponse {
                segments: vec![TranscriptSegment {
                    segment_id: "ref_seg_01".to_string(),
                    start_ms: 0,
                    end_ms: 1500,
                    duration_budget_ms: 1500,
                    source_speaker_cluster: "REF_SPK_01".to_string(),
                    emotion: EmotionTag::Neutral,
                    source_text: "Πάμε παιδιά!".to_string(),
                    translated_text: None,
                    synthesized_wav_path: None,
                }],
                speaker_centroids: BTreeMap::new(),
            })
        }
    }

    async fn extract_bible(&self, req: &ExtractBibleRequest) -> Result<SeriesStyleGuide> {
        self.counters.lock().unwrap().extract_bible += 1;
        Ok(SeriesStyleGuide {
            series_id: req.series_id.clone(),
            source_lang: req.source_lang.clone(),
            target_lang: req.target_lang.clone(),
            characters: vec![StyleCharacterEntry {
                speaker_id: "EL_CHAR_01".to_string(),
                canonical_name: "Ήρωας".to_string(),
                grammatical_gender: "masculine".to_string(),
                register_notes: "Energetic".to_string(),
                catchphrases: vec!["Πάμε!".to_string()],
            }],
            glossary: vec![GlossaryTerm {
                source_term: "base".to_string(),
                target_term: "βάση".to_string(),
                notes: "HQ".to_string(),
            }],
            general_tone_notes: "Cartoon adventure".to_string(),
        })
    }

    async fn translate(&self, req: &TranslateRequest) -> Result<TranslateResponse> {
        {
            let mut c = self.counters.lock().unwrap();
            c.translate += 1;
            c.translate_requests.push(req.clone());
        }
        {
            let mut fail = self.fail_translate_once.lock().unwrap();
            if *fail {
                *fail = false;
                return Err(VoxdubError::Sidecar {
                    code: "LLM_TIMEOUT".to_string(),
                    step: "translate".to_string(),
                    message: "simulated transient LLM failure".to_string(),
                    retriable: true,
                });
            }
        }
        let translated = req
            .segments
            .iter()
            .map(|seg| {
                let mut cloned = seg.clone();
                cloned.translated_text = Some(format!("EL({})", seg.source_text));
                cloned
            })
            .collect();
        Ok(TranslateResponse {
            segments: translated,
        })
    }

    async fn synthesize(&self, req: &SynthesizeRequest) -> Result<SynthesizeResponse> {
        self.counters.lock().unwrap().synthesize.push(req.clone());
        let out_path = Path::new(&req.output_wav_path);
        if let Some(p) = out_path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(out_path, b"SYNTH_SEGMENT_WAV").unwrap();
        Ok(SynthesizeResponse {
            output_wav_path: req.output_wav_path.clone(),
            duration_ms: 900,
            sample_rate_hz: 24000,
            rtf: 0.35,
        })
    }
}

fn build_fixture_files(dir: &Path) -> (PathBuf, Vec<PathBuf>, PathBuf) {
    let src = dir.join("en_src.mp4");
    let ref1 = dir.join("el_ref1.mp4");
    let ref2 = dir.join("el_ref2.mp4");
    fs::write(&src, b"fake_source_mp4_bytes").unwrap();
    fs::write(&ref1, b"fake_ref1_mp4_bytes").unwrap();
    fs::write(&ref2, b"fake_ref2_mp4_bytes").unwrap();
    let out = dir.join("output/dubbed_el.mp4");
    (src, vec![ref1, ref2], out)
}

fn make_request(
    src: PathBuf,
    refs: Vec<PathBuf>,
    out: PathBuf,
    attested: bool,
) -> DubJobRequest {
    DubJobRequest {
        source_video_path: src,
        reference_video_paths: refs,
        series_id: None,
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        separate_engine: "demucs".to_string(),
        diarize_engine: "pyannote".to_string(),
        asr_engine: "whisperx".to_string(),
        tts_engine: "mock".to_string(),
        llm_config: LlmJobConfig {
            backend: LlmBackend::Stub,
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            bible_model: "qwen2.5:14b".to_string(),
            translate_model: "qwen2.5:14b".to_string(),
        },
        attestation: RightsAttestation {
            attested,
            attested_at_utc: "2026-12-27T08:30:00Z".to_string(),
            method: AttestationMethod::CliFlag,
        },
        preview_seconds: None,
        output_video_path: out,
    }
}

#[tokio::test]
async fn rejects_unattested_job_before_any_media_or_sidecar_calls() {
    let tmp = TempDir::new().unwrap();
    let (src, refs, out) = build_fixture_files(tmp.path());
    let store = JobStore::open(&tmp.path().join("data")).await.unwrap();
    let counters = Arc::new(Mutex::new(CallCounters::default()));
    let media = FakeMedia {
        counters: counters.clone(),
    };
    let sidecar = FakeSidecar {
        counters: counters.clone(),
        fail_translate_once: Arc::new(Mutex::new(false)),
    };

    let orchestrator = DubOrchestrator::new(store.clone(), &media, &sidecar);
    let err = orchestrator
        .run(make_request(src, refs, out, false))
        .await
        .expect_err("unattested job must fail");
    assert!(matches!(err, VoxdubError::RightsNotAttested));

    let c = counters.lock().unwrap();
    assert_eq!(c.demux, 0);
    assert_eq!(c.separate, 0);
    assert!(store.list_job_ids().await.unwrap().is_empty());
    store.close().await;
}

#[tokio::test]
async fn executes_full_dag_round_robins_speakers_and_selects_emotion_or_highest_energy_clip() {
    let tmp = TempDir::new().unwrap();
    let (src, refs, out) = build_fixture_files(tmp.path());
    let store = JobStore::open(&tmp.path().join("data")).await.unwrap();
    let counters = Arc::new(Mutex::new(CallCounters::default()));
    let media = FakeMedia {
        counters: counters.clone(),
    };
    let sidecar = FakeSidecar {
        counters: counters.clone(),
        fail_translate_once: Arc::new(Mutex::new(false)),
    };

    let orchestrator = DubOrchestrator::new(store.clone(), &media, &sidecar);
    let manifest = orchestrator
        .run(make_request(src, refs, out.clone(), true))
        .await
        .unwrap();

    assert_eq!(manifest.current_step, DagStep::Completed);
    assert!(out.exists());

    // Validate persisted manifest JSON against canonical dub_job_manifest.schema.json
    let manifest_path = store.job_dir(&manifest.job_id).join("dub_job_manifest.json");
    let disk_manifest: DubJobManifest = read_json_file(&manifest_path).unwrap();
    assert_eq!(disk_manifest.current_step, DagStep::Completed);
    for step in DagStep::ORDERED_PIPELINE {
        assert_eq!(disk_manifest.steps[&step].status, StepStatus::Completed);
    }

    let schema_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../contract/schemas/dub_job_manifest.schema.json");
    let schema_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(schema_path).unwrap()).unwrap();
    let validator = jsonschema::validator_for(&schema_val).unwrap();
    let instance_val = serde_json::to_value(&disk_manifest).unwrap();
    assert!(validator.is_valid(&instance_val));

    // Verify speaker mapping & emotion/energy clip selection
    let synth_calls = counters.lock().unwrap().synthesize.clone();
    assert_eq!(synth_calls.len(), 3);
    // seg_01 (SRC_SPK_01 -> EL_CHAR_01, Excited -> el_char_01_excited.wav)
    assert!(synth_calls[0].ref_wav_path.ends_with("el_char_01_excited.wav"));
    assert_eq!(synth_calls[0].text, "EL(Let's go!)");
    // seg_02 (SRC_SPK_02 -> EL_CHAR_02, Angry missing -> highest energy el_char_02_high.wav)
    assert!(synth_calls[1].ref_wav_path.ends_with("el_char_02_high.wav"));
    assert_eq!(synth_calls[1].text, "EL(Stop right there!)");
    // seg_03 (SRC_SPK_03 -> round-robin EL_CHAR_01, Neutral -> el_char_01_neutral.wav)
    assert!(synth_calls[2].ref_wav_path.ends_with("el_char_01_neutral.wav"));
    assert_eq!(synth_calls[2].text, "EL(Okay!)");

    store.close().await;
}

#[tokio::test]
async fn resumes_cleanly_after_mid_dag_failure_and_regenerates_if_artifact_deleted() {
    let tmp = TempDir::new().unwrap();
    let (src, refs, out) = build_fixture_files(tmp.path());
    let store = JobStore::open(&tmp.path().join("data")).await.unwrap();
    let counters = Arc::new(Mutex::new(CallCounters::default()));
    let fail_once = Arc::new(Mutex::new(true));
    let media = FakeMedia {
        counters: counters.clone(),
    };
    let sidecar = FakeSidecar {
        counters: counters.clone(),
        fail_translate_once: fail_once.clone(),
    };

    let orchestrator = DubOrchestrator::new(store.clone(), &media, &sidecar);
    let req = make_request(src, refs, out.clone(), true);

    // First run fails at Translated
    let err = orchestrator.run(req.clone()).await.unwrap_err();
    assert!(matches!(err, VoxdubError::Sidecar { .. }));

    {
        let c = counters.lock().unwrap();
        assert_eq!(c.demux, 3); // 1 source + 2 refs
        assert_eq!(c.separate, 3);
        assert_eq!(c.diarize, 1);
        assert_eq!(c.transcribe, 3); // 1 source + 2 refs
        assert_eq!(c.extract_bible, 1);
        assert_eq!(c.translate, 1);
        assert_eq!(c.synthesize.len(), 0);
        assert_eq!(c.mux, 0);
    }

    // Check SQLite recorded Translated as Failed while earlier steps are Completed
    let job_ids = store.list_job_ids().await.unwrap();
    assert_eq!(job_ids.len(), 1);
    let job_id = &job_ids[0];
    assert_eq!(
        store
            .get_step(job_id, DagStep::StyleGuideExtracted)
            .await
            .unwrap()
            .unwrap()
            .status,
        StepStatus::Completed
    );
    assert_eq!(
        store
            .get_step(job_id, DagStep::Translated)
            .await
            .unwrap()
            .unwrap()
            .status,
        StepStatus::Failed
    );

    // Second run resumes directly at Translated without re-running earlier completed steps!
    let manifest = orchestrator.run(req.clone()).await.unwrap();
    assert_eq!(manifest.current_step, DagStep::Completed);
    {
        let c = counters.lock().unwrap();
        assert_eq!(c.demux, 3, "demux must be skipped on resume");
        assert_eq!(c.separate, 3, "separate must be skipped on resume");
        assert_eq!(c.diarize, 1, "diarize must be skipped on resume");
        assert_eq!(c.transcribe, 3, "transcribe must be skipped on resume");
        assert_eq!(c.extract_bible, 1, "extract_bible must be skipped on resume");
        assert_eq!(c.translate, 2, "translate retried once and succeeded");
        assert_eq!(c.synthesize.len(), 3);
        assert_eq!(c.mux, 1);
    }

    // Third run on completed job with all artifacts intact does zero work
    let _ = orchestrator.run(req.clone()).await.unwrap();
    {
        let c = counters.lock().unwrap();
        assert_eq!(c.translate, 2);
        assert_eq!(c.mux, 1);
    }

    // If output mp4 is deleted from disk, MixedAndMuxed re-runs to restore it!
    fs::remove_file(&out).unwrap();
    let _ = orchestrator.run(req).await.unwrap();
    assert!(out.exists());
    {
        let c = counters.lock().unwrap();
        assert_eq!(c.translate, 2, "upstream steps still skipped");
        assert_eq!(c.mux, 2, "MixedAndMuxed re-executed due to missing output artifact");
    }

    store.close().await;
}

#[tokio::test]
async fn orchestrator_emits_step_and_substep_progress_events() {
    use voxdub_core::{ProgressEvent, ProgressPhase};

    let tmp = TempDir::new().unwrap();
    let (src, refs, out) = build_fixture_files(tmp.path());
    let store = JobStore::open(&tmp.path().join("data")).await.unwrap();
    let counters = Arc::new(Mutex::new(CallCounters::default()));
    let media = FakeMedia {
        counters: counters.clone(),
    };
    let sidecar = FakeSidecar {
        counters: counters.clone(),
        fail_translate_once: Arc::new(Mutex::new(false)),
    };

    let events: Arc<Mutex<Vec<ProgressEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let events_sink = events.clone();
    let orchestrator = DubOrchestrator::new(store.clone(), &media, &sidecar).with_progress(
        move |ev: ProgressEvent| {
            events_sink.lock().unwrap().push(ev);
        },
    );

    let req = make_request(src, refs, out, true);
    let _ = orchestrator.run(req.clone()).await.unwrap();

    {
        let captured = events.lock().unwrap();
        assert!(
            captured
                .iter()
                .any(|e| e.step == DagStep::Separated && e.phase == ProgressPhase::Detail),
            "must emit per-track detail events during separation"
        );
        assert!(
            captured
                .iter()
                .any(|e| e.step == DagStep::Synthesized && e.phase == ProgressPhase::Detail),
            "must emit per-segment detail events during synthesis"
        );
        assert!(
            captured
                .iter()
                .any(|e| e.step == DagStep::Completed && e.phase == ProgressPhase::Completed),
            "must emit final Completed event"
        );
    }

    events.lock().unwrap().clear();
    let _ = orchestrator.run(req).await.unwrap();
    {
        let cached_events = events.lock().unwrap();
        assert!(
            cached_events
                .iter()
                .any(|e| e.step == DagStep::Demuxed && e.phase == ProgressPhase::CachedSkip),
            "second run must report CachedSkip for cached steps"
        );
    }

    store.close().await;
}

#[test]
fn cosine_similarity_auto_mapping_assigns_distinct_primary_voices_and_falls_back_by_speaking_duration()
{
    let clip = VoiceRefClip {
        clip_id: "c".to_string(),
        wav_path: "/tmp/c.wav".to_string(),
        duration_ms: 5000,
        emotion: EmotionTag::Neutral,
        energy_db: -18.0,
    };
    let bank = SpeakerBank {
        series_id: "series_cos".to_string(),
        target_lang: "el".to_string(),
        characters: vec![
            CharacterVoiceProfile {
                speaker_id: "EL_CHAR_01".to_string(),
                display_name: None,
                clips: vec![clip.clone()],
                embedding_centroid: Some(vec![1.0, 0.0, 0.0]),
            },
            CharacterVoiceProfile {
                speaker_id: "EL_CHAR_02".to_string(),
                display_name: None,
                clips: vec![clip.clone()],
                embedding_centroid: Some(vec![0.0, 1.0, 0.0]),
            },
        ],
    };

    // SRC_SPK_01 speaks longest (5000 ms) and matches EL_CHAR_02 ([0.02, 0.99, 0.0]).
    // SRC_SPK_02 speaks second longest (3000 ms) and ALSO leans slightly toward EL_CHAR_02 ([0.6, 0.8, 0.0]),
    //   but because EL_CHAR_02 is claimed and EL_CHAR_01 is unassigned (M=2 <= K=2 for top-2),
    //   SRC_SPK_02 gets unassigned EL_CHAR_01!
    // SRC_SPK_03 speaks shortest (700 ms, M=3 > K=2); all K used, so gets best cosine EL_CHAR_02!
    let segments = vec![
        TranscriptSegment {
            segment_id: "s1".to_string(),
            start_ms: 0,
            end_ms: 700,
            duration_budget_ms: 700,
            source_speaker_cluster: "SRC_SPK_03".to_string(),
            emotion: EmotionTag::Neutral,
            source_text: "Minor".to_string(),
            translated_text: None,
            synthesized_wav_path: None,
        },
        TranscriptSegment {
            segment_id: "s2".to_string(),
            start_ms: 1000,
            end_ms: 6000,
            duration_budget_ms: 5000,
            source_speaker_cluster: "SRC_SPK_01".to_string(),
            emotion: EmotionTag::Neutral,
            source_text: "Lead 1".to_string(),
            translated_text: None,
            synthesized_wav_path: None,
        },
        TranscriptSegment {
            segment_id: "s3".to_string(),
            start_ms: 6500,
            end_ms: 9500,
            duration_budget_ms: 3000,
            source_speaker_cluster: "SRC_SPK_02".to_string(),
            emotion: EmotionTag::Neutral,
            source_text: "Lead 2".to_string(),
            translated_text: None,
            synthesized_wav_path: None,
        },
    ];

    let mut centroids = BTreeMap::new();
    centroids.insert("SRC_SPK_01".to_string(), vec![0.02, 0.99, 0.0]);
    centroids.insert("SRC_SPK_02".to_string(), vec![0.60, 0.80, 0.0]);
    centroids.insert("SRC_SPK_03".to_string(), vec![0.05, 0.98, 0.0]);

    assert!(cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]).unwrap() > 0.999);
    assert!(cosine_similarity(&[1.0, 0.0], &[1.0, 0.0, 0.0]).is_none());

    let mapped = build_auto_mapping_table_with_centroids("job_cos", &segments, &centroids, &bank);
    assert_eq!(mapped.entries.len(), 3);
    // Ranked by speaking duration: SRC_SPK_01 (5000ms), SRC_SPK_02 (3000ms), SRC_SPK_03 (700ms)
    assert_eq!(mapped.entries[0].source_speaker_cluster, "SRC_SPK_01");
    assert_eq!(
        mapped.entries[0].target_speaker_id.as_deref(),
        Some("EL_CHAR_02")
    );
    assert_eq!(mapped.entries[1].source_speaker_cluster, "SRC_SPK_02");
    assert_eq!(
        mapped.entries[1].target_speaker_id.as_deref(),
        Some("EL_CHAR_01")
    );
    assert_eq!(mapped.entries[2].source_speaker_cluster, "SRC_SPK_03");
    assert_eq!(
        mapped.entries[2].target_speaker_id.as_deref(),
        Some("EL_CHAR_02")
    );

    // Fallback without centroids uses speaking-duration rank round-robin (NOT timeline first-appearance!)
    let fallback =
        build_auto_mapping_table_with_centroids("job_fb", &segments, &BTreeMap::new(), &bank);
    assert_eq!(fallback.entries[0].source_speaker_cluster, "SRC_SPK_01");
    assert_eq!(
        fallback.entries[0].target_speaker_id.as_deref(),
        Some("EL_CHAR_01")
    );
    assert_eq!(fallback.entries[1].source_speaker_cluster, "SRC_SPK_02");
    assert_eq!(
        fallback.entries[1].target_speaker_id.as_deref(),
        Some("EL_CHAR_02")
    );
    assert_eq!(fallback.entries[2].source_speaker_cluster, "SRC_SPK_03");
    assert_eq!(
        fallback.entries[2].target_speaker_id.as_deref(),
        Some("EL_CHAR_01")
    );
}

#[tokio::test]
async fn cross_episode_series_profile_reuse_skips_ref_pipelines_and_honors_manual_style_guide_edits()
{
    let tmp = TempDir::new().unwrap();
    let (ep1_src, refs, ep1_out) = build_fixture_files(tmp.path());
    let ep2_src = tmp.path().join("en_ep2.mp4");
    let ep2_out = tmp.path().join("output/ep2_el.mp4");
    let ep3_src = tmp.path().join("en_ep3.mp4");
    let ep3_out = tmp.path().join("output/ep3_el.mp4");
    fs::write(&ep2_src, b"fake_source_ep2_mp4_bytes").unwrap();
    fs::write(&ep3_src, b"fake_source_ep3_mp4_bytes").unwrap();

    let store = JobStore::open(&tmp.path().join("data")).await.unwrap();
    let counters = Arc::new(Mutex::new(CallCounters::default()));
    let media = FakeMedia {
        counters: counters.clone(),
    };
    let sidecar = FakeSidecar {
        counters: counters.clone(),
        fail_translate_once: Arc::new(Mutex::new(false)),
    };
    let orchestrator = DubOrchestrator::new(store.clone(), &media, &sidecar);

    // Episode 1 builds and caches SeriesProfile in <data_dir>/profiles/<series_id>/
    let mut req_ep1 = make_request(ep1_src, refs.clone(), ep1_out, true);
    req_ep1.separate_engine = "dsp-stub".to_string();
    req_ep1.diarize_engine = "vad-stub".to_string();
    req_ep1.asr_engine = "vad-stub".to_string();

    let m1 = orchestrator.run(req_ep1).await.unwrap();
    let series_id = m1.series_id.clone().expect("manifest must record series_id");
    assert_eq!(m1.separate_engine.as_deref(), Some("dsp_stub"));
    assert_eq!(m1.diarize_engine.as_deref(), Some("vad_stub"));
    assert_eq!(m1.asr_engine.as_deref(), Some("vad_stub"));
    assert!(
        store
            .job_dir(&m1.job_id)
            .join("source_centroids.json")
            .exists(),
        "Transcribed must persist source_centroids.json"
    );

    let cached_profile = store
        .get_series_profile(&series_id)
        .await
        .unwrap()
        .expect("Episode 1 must cache SeriesProfile in SQLite");
    assert!(Path::new(&cached_profile.speaker_bank_path).exists());
    assert!(Path::new(&cached_profile.style_guide_path).exists());

    {
        let c = counters.lock().unwrap();
        assert_eq!(c.demux, 3);
        assert_eq!(c.separate, 3);
        assert!(c.separate_requests.iter().all(|r| r.engine == "dsp_stub"));
        assert_eq!(c.diarize, 1);
        assert_eq!(c.diarize_requests[0].engine, "vad_stub");
        assert_eq!(c.transcribe, 3);
        // Source transcribe has diarize=true; reference transcribes have diarize=false
        assert!(c.transcribe_requests[0].diarize);
        assert!(!c.transcribe_requests[1].diarize);
        assert!(!c.transcribe_requests[2].diarize);
        assert_eq!(c.extract_bible, 1);
        assert_eq!(c.translate, 1);
    }

    // User manually edits <data_dir>/profiles/<series_id>/style_guide.json on disk!
    let mut edited_guide: SeriesStyleGuide =
        read_json_file(Path::new(&cached_profile.style_guide_path)).unwrap();
    edited_guide.general_tone_notes = "USER_EDITED_PIRATE_SLANG".to_string();
    atomic_write_json(Path::new(&cached_profile.style_guide_path), &edited_guide).unwrap();

    // Episode 2 passes --series <series_id> with ZERO reference_video_paths!
    let mut req_ep2 = make_request(ep2_src, vec![], ep2_out.clone(), true);
    req_ep2.series_id = Some(series_id.clone());
    req_ep2.separate_engine = "dsp_stub".to_string();
    req_ep2.diarize_engine = "vad_stub".to_string();
    req_ep2.asr_engine = "vad_stub".to_string();

    let m2 = orchestrator.run(req_ep2).await.unwrap();
    assert_eq!(m2.current_step, DagStep::Completed);
    assert!(ep2_out.exists());

    {
        let c = counters.lock().unwrap();
        assert_eq!(c.demux, 4, "Episode 2 must demux ONLY source video (0 refs)");
        assert_eq!(
            c.separate, 4,
            "Episode 2 must separate ONLY source video (0 refs)"
        );
        assert_eq!(
            c.diarize, 1,
            "Episode 2 must make ZERO /diarize-and-bank calls"
        );
        assert_eq!(
            c.transcribe, 4,
            "Episode 2 must transcribe ONLY source video (0 refs)"
        );
        assert_eq!(
            c.extract_bible, 1,
            "Episode 2 must make ZERO /extract-bible calls"
        );
        assert_eq!(c.translate, 2);
        assert_eq!(
            c.translate_requests[1].style_guide.general_tone_notes,
            "USER_EDITED_PIRATE_SLANG",
            "Episode 2 must pick up manual user edits to profiles/<series_id>/style_guide.json"
        );
    }

    // Episode 3 passes the same refs WITHOUT explicit --series: hash match ALSO reuses cached profile!
    let req_ep3 = make_request(ep3_src, refs, ep3_out.clone(), true);
    let m3 = orchestrator.run(req_ep3).await.unwrap();
    assert_eq!(m3.current_step, DagStep::Completed);
    assert!(ep3_out.exists());
    {
        let c = counters.lock().unwrap();
        assert_eq!(c.demux, 5, "Episode 3 must also skip reference demux");
        assert_eq!(c.separate, 5, "Episode 3 must also skip reference separate");
        assert_eq!(c.diarize, 1, "Episode 3 must also skip diarize_and_bank");
        assert_eq!(
            c.transcribe, 5,
            "Episode 3 must also skip reference transcribe"
        );
        assert_eq!(c.extract_bible, 1, "Episode 3 must also skip extract_bible");
    }

    store.close().await;
}

#[tokio::test]
async fn standalone_build_series_profile_and_post_transcribe_hook_override() {
    let tmp = TempDir::new().unwrap();
    let (src, refs, out) = build_fixture_files(tmp.path());
    let store = JobStore::open(&tmp.path().join("data")).await.unwrap();
    let counters = Arc::new(Mutex::new(CallCounters::default()));
    let media = FakeMedia {
        counters: counters.clone(),
    };
    let sidecar = FakeSidecar {
        counters: counters.clone(),
        fail_translate_once: Arc::new(Mutex::new(false)),
    };
    let orchestrator = DubOrchestrator::new(store.clone(), &media, &sidecar);

    // Rejects empty refs when series_id does not exist
    let missing_err = orchestrator
        .run(make_request(src.clone(), vec![], out.clone(), true))
        .await
        .unwrap_err();
    assert!(matches!(missing_err, VoxdubError::InvalidInput(_)));

    // Build standalone SeriesProfile via `build_series_profile`
    let profile = orchestrator
        .build_series_profile(SeriesProfileBuildRequest {
            series_id: None,
            reference_video_paths: refs,
            source_lang: "en".to_string(),
            target_lang: "el".to_string(),
            separate_engine: "dsp-stub".to_string(),
            diarize_engine: "vad-stub".to_string(),
            asr_engine: "vad-stub".to_string(),
            llm_config: LlmJobConfig {
                backend: LlmBackend::Stub,
                base_url: "http://127.0.0.1:11434/v1".to_string(),
                bible_model: "qwen2.5:14b".to_string(),
                translate_model: "qwen2.5:14b".to_string(),
            },
            attestation: RightsAttestation {
                attested: true,
                attested_at_utc: "2026-12-28T09:00:00Z".to_string(),
                method: AttestationMethod::CliFlag,
            },
        })
        .await
        .unwrap();

    assert!(profile.series_id.starts_with("series_"));
    assert!(Path::new(&profile.speaker_bank_path).exists());
    assert!(Path::new(&profile.style_guide_path).exists());

    // Now run episode with post-transcribe interactive hook overriding SRC_SPK_01=EL_CHAR_02 and SRC_SPK_03=skip
    let orchestrator_with_hook = DubOrchestrator::new(store.clone(), &media, &sidecar)
        .with_post_transcribe_hook(|ctx: PostTranscribeContext<'_>| {
            let mut updated = ctx.mapping.clone();
            updated.entries = vec![
                SpeakerMapEntry {
                    source_speaker_cluster: "SRC_SPK_01".to_string(),
                    action: MapAction::Map,
                    target_speaker_id: Some("EL_CHAR_02".to_string()),
                },
                SpeakerMapEntry {
                    source_speaker_cluster: "SRC_SPK_02".to_string(),
                    action: MapAction::Map,
                    target_speaker_id: Some("EL_CHAR_01".to_string()),
                },
                SpeakerMapEntry {
                    source_speaker_cluster: "SRC_SPK_03".to_string(),
                    action: MapAction::SkipSfx,
                    target_speaker_id: None,
                },
            ];
            Ok(Some(updated))
        });

    let mut req = make_request(src, vec![], out, true);
    req.series_id = Some(profile.series_id.clone());
    let manifest = orchestrator_with_hook.run(req).await.unwrap();
    assert_eq!(manifest.current_step, DagStep::Completed);

    let synth_calls = counters.lock().unwrap().synthesize.clone();
    // SRC_SPK_03 was skipped, so only 2 segments synthesized!
    assert_eq!(synth_calls.len(), 2);
    // seg_01 (SRC_SPK_01 -> overridden to EL_CHAR_02 -> highest energy el_char_02_high.wav)
    assert!(synth_calls[0].ref_wav_path.ends_with("el_char_02_high.wav"));
    // seg_02 (SRC_SPK_02 -> overridden to EL_CHAR_01 -> Angry fallback highest energy el_char_01_excited.wav)
    assert!(synth_calls[1].ref_wav_path.ends_with("el_char_01_excited.wav"));

    store.close().await;
}

#[tokio::test]
async fn auto_mapping_filters_quiet_tail_fragments_and_reuses_source_media_across_llm_models() {
    use voxdub_core::{build_auto_mapping_table_with_centroids, select_voice_ref_clip};

    // 1. Reproduce exact EL_CHAR_127 failure: 2 rich multi-clip main characters + 1 quiet 1-clip -30.2dB fragment
    // whose centroid happens to align closely with SRC_SPK_01.
    let bank = SpeakerBank {
        series_id: "s1".to_string(),
        target_lang: "el".to_string(),
        characters: vec![
            CharacterVoiceProfile {
                speaker_id: "EL_CHAR_01".to_string(),
                display_name: None,
                clips: vec![
                    VoiceRefClip {
                        clip_id: "c1".to_string(),
                        wav_path: "/tmp/el1_clean.wav".to_string(),
                        duration_ms: 8500,
                        emotion: EmotionTag::Neutral,
                        energy_db: -23.5,
                    },
                    VoiceRefClip {
                        clip_id: "c2".to_string(),
                        wav_path: "/tmp/el1_whisper.wav".to_string(),
                        duration_ms: 6000,
                        emotion: EmotionTag::Whisper,
                        energy_db: -29.8,
                    },
                ],
                embedding_centroid: Some(vec![0.80, 0.60]),
            },
            CharacterVoiceProfile {
                speaker_id: "EL_CHAR_02".to_string(),
                display_name: None,
                clips: vec![
                    VoiceRefClip {
                        clip_id: "c3".to_string(),
                        wav_path: "/tmp/el2_clean.wav".to_string(),
                        duration_ms: 6200,
                        emotion: EmotionTag::Excited,
                        energy_db: -22.7,
                    },
                    VoiceRefClip {
                        clip_id: "c4".to_string(),
                        wav_path: "/tmp/el2_b.wav".to_string(),
                        duration_ms: 5100,
                        emotion: EmotionTag::Neutral,
                        energy_db: -23.1,
                    },
                ],
                embedding_centroid: Some(vec![0.60, 0.80]),
            },
            CharacterVoiceProfile {
                speaker_id: "EL_CHAR_127".to_string(),
                display_name: None,
                clips: vec![VoiceRefClip {
                    clip_id: "c127".to_string(),
                    wav_path: "/tmp/el127_whisper.wav".to_string(),
                    duration_ms: 2261,
                    emotion: EmotionTag::Whisper,
                    energy_db: -30.17,
                }],
                embedding_centroid: Some(vec![0.99, 0.14]),
            },
        ],
    };

    let segs = vec![TranscriptSegment {
        segment_id: "seg_0001".to_string(),
        start_ms: 0,
        end_ms: 4000,
        duration_budget_ms: 4000,
        source_speaker_cluster: "SRC_SPK_01".to_string(),
        emotion: EmotionTag::Whisper,
        source_text: "Hello".to_string(),
        translated_text: None,
        synthesized_wav_path: None,
    }];
    let mut src_centroids = BTreeMap::new();
    src_centroids.insert("SRC_SPK_01".to_string(), vec![0.99, 0.14]);

    let mapping = build_auto_mapping_table_with_centroids("job_x", &segs, &src_centroids, &bank);
    assert_ne!(
        mapping.entries[0].target_speaker_id.as_deref(),
        Some("EL_CHAR_127"),
        "must never auto-map main speaker onto a quiet 1-clip -30dB tail fragment"
    );
    assert_eq!(
        mapping.entries[0].target_speaker_id.as_deref(),
        Some("EL_CHAR_01")
    );

    // Even when desired_emotion == Whisper, select_voice_ref_clip must prefer audible clean speech (>= -26.5 dB)
    // over a -29.8 dB quiet fragment so zero-shot TTS doesn't clone a faint -30 dB murmur!
    let picked = select_voice_ref_clip(&bank.characters[0], EmotionTag::Whisper).unwrap();
    assert_eq!(picked.clip_id, "c1");

    // When >= 4 multi-clip (>=3 clips, >=15s) main-cast profiles exist, 1-clip 6s cameo voices (e.g. EL_CHAR_24)
    // must NOT steal lead speaker assignments from the main cast!
    let mut rich_chars = Vec::new();
    for i in 1..=4 {
        rich_chars.push(CharacterVoiceProfile {
            speaker_id: format!("EL_CHAR_0{i}"),
            display_name: None,
            clips: vec![
                VoiceRefClip {
                    clip_id: "a".to_string(),
                    wav_path: format!("/tmp/c{i}_a.wav"),
                    duration_ms: 6000,
                    emotion: EmotionTag::Neutral,
                    energy_db: -22.0,
                },
                VoiceRefClip {
                    clip_id: "b".to_string(),
                    wav_path: format!("/tmp/c{i}_b.wav"),
                    duration_ms: 6000,
                    emotion: EmotionTag::Neutral,
                    energy_db: -22.0,
                },
                VoiceRefClip {
                    clip_id: "c".to_string(),
                    wav_path: format!("/tmp/c{i}_c.wav"),
                    duration_ms: 6000,
                    emotion: EmotionTag::Neutral,
                    energy_db: -22.0,
                },
            ],
            embedding_centroid: Some(vec![0.8, 0.6]),
        });
    }
    rich_chars.push(CharacterVoiceProfile {
        speaker_id: "EL_CHAR_24".to_string(),
        display_name: None,
        clips: vec![VoiceRefClip {
            clip_id: "cameo".to_string(),
            wav_path: "/tmp/cameo24.wav".to_string(),
            duration_ms: 5800,
            emotion: EmotionTag::Excited,
            energy_db: -22.0,
        }],
        embedding_centroid: Some(vec![0.99, 0.14]),
    });
    let rich_bank = SpeakerBank {
        series_id: "s_rich".to_string(),
        target_lang: "el".to_string(),
        characters: rich_chars,
    };
    let rich_map = build_auto_mapping_table_with_centroids("job_rich", &segs, &src_centroids, &rich_bank);
    assert_ne!(
        rich_map.entries[0].target_speaker_id.as_deref(),
        Some("EL_CHAR_24"),
        "1-clip 5.8s cameo voice must not outrank 3-clip 18s main-cast profiles"
    );

    // 2. Changing translate_model/bible_model on the SAME source video reuses source Demucs stems & WhisperX transcript!
    let tmp = TempDir::new().unwrap();
    let (src, refs, out1) = build_fixture_files(tmp.path());
    let out2 = tmp.path().join("output/dubbed_krikri.mp4");
    let store = JobStore::open(&tmp.path().join("data")).await.unwrap();
    let counters = Arc::new(Mutex::new(CallCounters::default()));
    let media = FakeMedia {
        counters: counters.clone(),
    };
    let sidecar = FakeSidecar {
        counters: counters.clone(),
        fail_translate_once: Arc::new(Mutex::new(false)),
    };
    let orchestrator = DubOrchestrator::new(store.clone(), &media, &sidecar);

    let req1 = make_request(src.clone(), refs.clone(), out1, true);
    orchestrator.run(req1).await.unwrap();
    let (demux_after_1, sep_after_1, tx_after_1) = {
        let c = counters.lock().unwrap();
        (c.demux, c.separate, c.transcribe)
    };

    let mut req2 = make_request(src, refs, out2, true);
    req2.llm_config.bible_model = "ilsp/llama-krikri-8b-instruct".to_string();
    req2.llm_config.translate_model = "ilsp/llama-krikri-8b-instruct".to_string();
    orchestrator.run(req2).await.unwrap();

    {
        let c = counters.lock().unwrap();
        assert_eq!(c.demux, demux_after_1, "must reuse cached source demux across LLM changes");
        assert_eq!(c.separate, sep_after_1, "must reuse cached source Demucs stems across LLM changes");
        assert_eq!(c.transcribe, tx_after_1, "must reuse cached source WhisperX transcript across LLM changes");
    }
    store.close().await;
}

#[tokio::test]
async fn preview_seconds_filters_segments_to_window_and_caps_mix_duration() {
    let tmp = TempDir::new().unwrap();
    let (src, refs, _out) = build_fixture_files(tmp.path());
    let out_mp3 = tmp.path().join("output/preview.mp3");
    let out_mp4 = tmp.path().join("output/preview.mp4");
    let store = JobStore::open(&tmp.path().join("data")).await.unwrap();
    let counters = Arc::new(Mutex::new(CallCounters::default()));
    let media = FakeMedia {
        counters: counters.clone(),
    };
    let sidecar = FakeSidecar {
        counters: counters.clone(),
        fail_translate_once: Arc::new(Mutex::new(false)),
    };
    let orchestrator = DubOrchestrator::new(store.clone(), &media, &sidecar);

    // Rejects preview_seconds = Some(0)
    let mut zero_req = make_request(src.clone(), refs.clone(), out_mp3.clone(), true);
    zero_req.preview_seconds = Some(0);
    let err = orchestrator.run(zero_req).await.unwrap_err();
    assert!(matches!(err, VoxdubError::InvalidInput(_)));

    // FakeSidecar emits segments at start_ms = 100..1300, 1300..2400, 2500..2950 and probe duration = 3000ms.
    // Setting preview_seconds = Some(2) (2000 ms) must:
    // - filter out seg_03 (start_ms = 2500),
    // - clamp seg_02.end_ms to 2000 (duration_budget_ms = 700),
    // - synthesize only 2 segments,
    // - cap assemble_and_mix_dub total_duration_ms to 2000ms!
    let mut req = make_request(src.clone(), refs.clone(), out_mp3.clone(), true);
    req.preview_seconds = Some(2);
    let manifest = orchestrator.run(req.clone()).await.unwrap();
    assert_eq!(manifest.current_step, DagStep::Completed);
    assert!(out_mp3.exists());

    {
        let c = counters.lock().unwrap();
        assert_eq!(c.translate_requests.len(), 1);
        assert_eq!(c.translate_requests[0].segments.len(), 2);
        assert_eq!(c.translate_requests[0].segments[1].end_ms, 2000);
        assert_eq!(c.translate_requests[0].segments[1].duration_budget_ms, 700);
        assert_eq!(
            c.synthesize.len(),
            2,
            "preview_seconds=2 must synthesize only segments starting before 2000 ms"
        );
        assert_eq!(c.mix_durations_ms, vec![2000]);
        assert_eq!(c.mux, 1);
    }

    // Re-running the same 2s preview with a different output extension (preview.mp4)
    // must skip translation & TTS and re-run ONLY MixedAndMuxed!
    let mut req_mp4 = req;
    req_mp4.output_video_path = out_mp4.clone();
    let manifest2 = orchestrator.run(req_mp4).await.unwrap();
    assert_eq!(manifest2.current_step, DagStep::Completed);
    assert!(out_mp4.exists());
    {
        let c = counters.lock().unwrap();
        assert_eq!(c.translate, 1, "must skip translation when exporting new container");
        assert_eq!(c.synthesize.len(), 2, "must skip TTS when exporting new container");
        assert_eq!(c.mux, 2, "must run mux to produce new preview.mp4 output");
    }

    store.close().await;
}
