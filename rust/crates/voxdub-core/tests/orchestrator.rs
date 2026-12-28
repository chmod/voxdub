use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use tempfile::TempDir;
use voxdub_core::{
    AttestationMethod, CharacterVoiceProfile, DagStep, DiarizeAndBankRequest, DubJobManifest,
    DubJobRequest, DubOrchestrator, EmotionTag, ExtractBibleRequest, GlossaryTerm, HealthResponse,
    JobStore, LlmBackend, LlmJobConfig, MediaEngine, MediaProbe, ProvenanceMetadata, Result,
    RightsAttestation, SeparateRequest, SeparateResponse, SeriesStyleGuide, SidecarApi,
    SpeakerBank, StepStatus, StyleCharacterEntry, SynthesizeRequest, SynthesizeResponse,
    TranscribeRequest, TranscribeResponse, TranscriptSegment, TranslateRequest, TranslateResponse,
    VoiceRefClip, VoxdubError, read_json_file,
};

#[derive(Default)]
struct CallCounters {
    probe: usize,
    demux: usize,
    mix: usize,
    mux: usize,
    separate: usize,
    diarize: usize,
    transcribe: usize,
    extract_bible: usize,
    translate: usize,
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
        _total_duration_ms: u64,
    ) -> Result<()> {
        self.counters.lock().unwrap().mix += 1;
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
            available_tts: vec!["mock".to_string()],
            device: "mps".to_string(),
        })
    }

    async fn separate(&self, req: &SeparateRequest) -> Result<SeparateResponse> {
        self.counters.lock().unwrap().separate += 1;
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
        self.counters.lock().unwrap().diarize += 1;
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
                },
            ],
        })
    }

    async fn transcribe(&self, req: &TranscribeRequest) -> Result<TranscribeResponse> {
        self.counters.lock().unwrap().transcribe += 1;
        if req.lang == "en" {
            Ok(TranscribeResponse {
                segments: vec![
                    TranscriptSegment {
                        segment_id: "seg_01".to_string(),
                        start_ms: 100,
                        end_ms: 1100,
                        duration_budget_ms: 1000,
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
        self.counters.lock().unwrap().translate += 1;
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
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        tts_engine: "mock".to_string(),
        llm_config: LlmJobConfig {
            backend: LlmBackend::Stub,
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            bible_model: "ilsp/llama-krikri-8b-instruct".to_string(),
            translate_model: "utter-project/eurollm-9b-instruct".to_string(),
        },
        attestation: RightsAttestation {
            attested,
            attested_at_utc: "2026-12-27T08:30:00Z".to_string(),
            method: AttestationMethod::CliFlag,
        },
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
