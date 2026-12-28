use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::extract::Json;
use axum::routing::{get, post};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use voxdub_core::{
    CharacterVoiceProfile, DiarizeAndBankRequest, EmotionTag, ExtractBibleRequest, GlossaryTerm,
    HealthResponse, JobStore, MapAction, MappingTable, SeparateRequest, SeparateResponse,
    SeriesStyleGuide, SpeakerBank, StyleCharacterEntry, SynthesizeRequest, SynthesizeResponse,
    TranscribeRequest, TranscribeResponse, TranscriptSegment, TranslateRequest, TranslateResponse,
    VoiceRefClip, read_json_file,
};

fn voxdub_bin() -> &'static str {
    env!("CARGO_BIN_EXE_voxdub")
}

fn generate_synthetic_mp4(path: &Path, duration_secs: u32, tone_hz: u32) {
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc=size=320x240:rate=24:duration={duration_secs}"),
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={tone_hz}:sample_rate=48000:duration={duration_secs}"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(path)
        .status()
        .expect("ffmpeg must generate synthetic mp4");
    assert!(status.success());
}

/// Writes a valid 16-bit mono PCM WAV file so real ffmpeg filters can process sidecar outputs.
fn write_pcm_sine_wav(path: &Path, sample_rate: u32, duration_ms: u64, freq_hz: f64) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let num_samples = ((sample_rate as u64) * duration_ms / 1000) as usize;
    let data_bytes = (num_samples * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);

    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes()); // PCM chunk size
    buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM format = 1
    buf.extend_from_slice(&1_u16.to_le_bytes()); // Mono = 1 channel
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    buf.extend_from_slice(&2_u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..num_samples {
        let t = (i as f64) / (sample_rate as f64);
        let sample = ((2.0 * PI * freq_hz * t).sin() * 12000.0) as i16;
        buf.extend_from_slice(&sample.to_le_bytes());
    }

    fs::write(path, &buf).unwrap();
}

#[derive(Default)]
struct MockSidecarStats {
    separate: AtomicUsize,
    diarize: AtomicUsize,
    transcribe: AtomicUsize,
    extract_bible: AtomicUsize,
    translate: AtomicUsize,
    synthesize: AtomicUsize,
}

async fn start_audio_producing_mock_sidecar() -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let (addr, handle, _) = start_configurable_mock_sidecar(true).await;
    (addr, handle)
}

async fn start_configurable_mock_sidecar(
    hf_token_configured: bool,
) -> (
    SocketAddr,
    tokio::task::JoinHandle<()>,
    Arc<MockSidecarStats>,
) {
    let stats = Arc::new(MockSidecarStats::default());
    let s_sep = stats.clone();
    let s_dia = stats.clone();
    let s_tx = stats.clone();
    let s_bib = stats.clone();
    let s_tr = stats.clone();
    let s_syn = stats.clone();

    let app = Router::new()
        .route(
            "/health",
            get(move || async move {
                Json(HealthResponse {
                    status: "ok".to_string(),
                    loaded_tts: Some("mock".to_string()),
                    loaded_stage: None,
                    available_tts: vec!["mock".to_string(), "chatterbox".to_string()],
                    available_separate_engines: vec![
                        "demucs".to_string(),
                        "dsp_stub".to_string(),
                    ],
                    available_diarize_engines: vec![
                        "pyannote".to_string(),
                        "vad_stub".to_string(),
                    ],
                    available_asr_engines: vec!["whisperx".to_string(), "vad_stub".to_string()],
                    hf_token_configured,
                    device: "mps".to_string(),
                })
            }),
        )
        .route(
            "/separate",
            post(move |Json(req): Json<SeparateRequest>| {
                let s_sep = s_sep.clone();
                async move {
                    s_sep.separate.fetch_add(1, Ordering::SeqCst);
                    let out_dir = Path::new(&req.output_dir);
                    let vocals = out_dir.join("vocals.wav");
                    let background = out_dir.join("background.wav");
                    write_pcm_sine_wav(&vocals, 48000, 3000, 440.0);
                    write_pcm_sine_wav(&background, 48000, 3000, 220.0);
                    Json(SeparateResponse {
                        vocals_wav_path: vocals.to_string_lossy().into_owned(),
                        background_wav_path: background.to_string_lossy().into_owned(),
                    })
                }
            }),
        )
        .route(
            "/diarize-and-bank",
            post(move |Json(req): Json<DiarizeAndBankRequest>| {
                let s_dia = s_dia.clone();
                async move {
                    s_dia.diarize.fetch_add(1, Ordering::SeqCst);
                    let out_dir = Path::new(&req.output_dir);
                    let c1 = out_dir.join("el_char_01_ref.wav");
                    let c2 = out_dir.join("el_char_02_ref.wav");
                    write_pcm_sine_wav(&c1, 24000, 2000, 520.0);
                    write_pcm_sine_wav(&c2, 24000, 2000, 380.0);

                    Json(SpeakerBank {
                        series_id: req.series_id,
                        target_lang: req.target_lang,
                        characters: vec![
                            CharacterVoiceProfile {
                                speaker_id: "EL_CHAR_01".to_string(),
                                display_name: Some("Σπίθας".to_string()),
                                clips: vec![VoiceRefClip {
                                    clip_id: "c1".to_string(),
                                    wav_path: c1.to_string_lossy().into_owned(),
                                    duration_ms: 2000,
                                    emotion: EmotionTag::Excited,
                                    energy_db: -16.0,
                                }],
                                embedding_centroid: Some(vec![1.0, 0.0]),
                            },
                            CharacterVoiceProfile {
                                speaker_id: "EL_CHAR_02".to_string(),
                                display_name: None,
                                clips: vec![VoiceRefClip {
                                    clip_id: "c2".to_string(),
                                    wav_path: c2.to_string_lossy().into_owned(),
                                    duration_ms: 2000,
                                    emotion: EmotionTag::Neutral,
                                    energy_db: -19.0,
                                }],
                                embedding_centroid: Some(vec![0.0, 1.0]),
                            },
                        ],
                    })
                }
            }),
        )
        .route(
            "/transcribe",
            post(move |Json(req): Json<TranscribeRequest>| {
                let s_tx = s_tx.clone();
                async move {
                    s_tx.transcribe.fetch_add(1, Ordering::SeqCst);
                    let mut speaker_centroids = BTreeMap::new();
                    let segments = if req.lang == "en" {
                        speaker_centroids.insert("SRC_SPK_01".to_string(), vec![0.141, 0.990]);
                        speaker_centroids.insert("SRC_SPK_02".to_string(), vec![0.990, 0.141]);
                        vec![
                            TranscriptSegment {
                                segment_id: "seg_001".to_string(),
                                start_ms: 200,
                                end_ms: 1400,
                                duration_budget_ms: 1200,
                                source_speaker_cluster: "SRC_SPK_01".to_string(),
                                emotion: EmotionTag::Excited,
                                source_text: "Look over there!".to_string(),
                                translated_text: None,
                                synthesized_wav_path: None,
                            },
                            TranscriptSegment {
                                segment_id: "seg_002".to_string(),
                                start_ms: 1600,
                                end_ms: 2500,
                                duration_budget_ms: 900,
                                source_speaker_cluster: "SRC_SPK_02".to_string(),
                                emotion: EmotionTag::Neutral,
                                source_text: "I see it!".to_string(),
                                translated_text: None,
                                synthesized_wav_path: None,
                            },
                        ]
                    } else {
                        vec![TranscriptSegment {
                            segment_id: "ref_001".to_string(),
                            start_ms: 100,
                            end_ms: 1100,
                            duration_budget_ms: 1000,
                            source_speaker_cluster: "REF_SPK_01".to_string(),
                            emotion: EmotionTag::Neutral,
                            source_text: "Κοίτα εκεί!".to_string(),
                            translated_text: None,
                            synthesized_wav_path: None,
                        }]
                    };
                    Json(TranscribeResponse {
                        segments,
                        speaker_centroids,
                    })
                }
            }),
        )
        .route(
            "/extract-bible",
            post(move |Json(req): Json<ExtractBibleRequest>| {
                let s_bib = s_bib.clone();
                async move {
                    s_bib.extract_bible.fetch_add(1, Ordering::SeqCst);
                    Json(SeriesStyleGuide {
                        series_id: req.series_id,
                        source_lang: req.source_lang,
                        target_lang: req.target_lang,
                        characters: vec![StyleCharacterEntry {
                            speaker_id: "EL_CHAR_01".to_string(),
                            canonical_name: "Σπίθας".to_string(),
                            grammatical_gender: "masculine".to_string(),
                            register_notes: "Upbeat".to_string(),
                            catchphrases: vec!["Πάμε!".to_string()],
                        }],
                        glossary: vec![GlossaryTerm {
                            source_term: "portal".to_string(),
                            target_term: "πύλη".to_string(),
                            notes: "".to_string(),
                        }],
                        general_tone_notes: "Lighthearted cartoon".to_string(),
                    })
                }
            }),
        )
        .route(
            "/translate",
            post(move |Json(req): Json<TranslateRequest>| {
                let s_tr = s_tr.clone();
                async move {
                    s_tr.translate.fetch_add(1, Ordering::SeqCst);
                    let mut segs = req.segments;
                    for s in &mut segs {
                        s.translated_text = Some(format!("EL: {}", s.source_text));
                    }
                    Json(TranslateResponse { segments: segs })
                }
            }),
        )
        .route(
            "/synthesize",
            post(move |Json(req): Json<SynthesizeRequest>| {
                let s_syn = s_syn.clone();
                async move {
                    s_syn.synthesize.fetch_add(1, Ordering::SeqCst);
                    let out_path = Path::new(&req.output_wav_path);
                    write_pcm_sine_wav(out_path, 24000, 850, 600.0);
                    Json(SynthesizeResponse {
                        output_wav_path: req.output_wav_path,
                        duration_ms: 850,
                        sample_rate_hz: 24000,
                        rtf: 0.25,
                    })
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, handle, stats)
}

#[test]
fn dub_run_without_attest_rights_in_non_tty_fails_with_compliance_error() {
    let tmp = tempfile::TempDir::new().unwrap();
    let src = tmp.path().join("src.mp4");
    let r1 = tmp.path().join("ref1.mp4");
    let out = tmp.path().join("out.mp4");
    let data_dir = tmp.path().join("data");
    fs::write(&src, b"dummy").unwrap();
    fs::write(&r1, b"dummy").unwrap();

    let output = Command::new(voxdub_bin())
        .args([
            "dub",
            "run",
            "--source",
            src.to_str().unwrap(),
            "--refs",
            r1.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .output()
        .expect("voxdub binary must run");

    assert!(
        !output.status.success(),
        "must fail when --attest-rights omitted in non-TTY"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--attest-rights") || stderr.to_lowercase().contains("attest"),
        "stderr should explain rights attestation requirement, got: {stderr}"
    );
    assert!(!out.exists());
}

#[test]
fn purge_enforces_mutually_exclusive_all_job_or_series_flag() {
    let tmp = tempfile::TempDir::new().unwrap();
    let neither = Command::new(voxdub_bin())
        .args(["purge", "--data-dir", tmp.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!neither.status.success());

    let both = Command::new(voxdub_bin())
        .args([
            "purge",
            "--all",
            "--job",
            "0123456789abcdef0123456789abcdef",
            "--data-dir",
            tmp.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!both.status.success());

    let all_and_series = Command::new(voxdub_bin())
        .args([
            "purge",
            "--all",
            "--series",
            "series_12345678",
            "--data-dir",
            tmp.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!all_and_series.status.success());

    let job_and_series = Command::new(voxdub_bin())
        .args([
            "purge",
            "--job",
            "0123456789abcdef0123456789abcdef",
            "--series",
            "series_12345678",
            "--data-dir",
            tmp.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!job_and_series.status.success());

    let only_series = Command::new(voxdub_bin())
        .args([
            "purge",
            "--series",
            "series_12345678",
            "--data-dir",
            tmp.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(only_series.status.success());
}

#[tokio::test]
async fn preflight_rejects_missing_hf_token_with_pyannote_before_running_demucs() {
    let tmp = tempfile::TempDir::new().unwrap();
    let src_mp4 = tmp.path().join("en_source.mp4");
    let ref1_mp4 = tmp.path().join("el_ref1.mp4");
    let out_mp4 = tmp.path().join("out/dubbed.mp4");
    let data_dir = tmp.path().join("voxdub_data");

    generate_synthetic_mp4(&src_mp4, 2, 440);
    generate_synthetic_mp4(&ref1_mp4, 2, 523);

    // Also verify missing both --refs and --series fails cleanly
    let neither_refs_nor_series = tokio::process::Command::new(voxdub_bin())
        .args([
            "dub",
            "run",
            "--source",
            src_mp4.to_str().unwrap(),
            "-o",
            out_mp4.to_str().unwrap(),
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--attest-rights",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
    assert!(!neither_refs_nor_series.status.success());

    let (addr, server, stats) = start_configurable_mock_sidecar(false).await;
    let sidecar_url = format!("http://{addr}");

    let out = tokio::process::Command::new(voxdub_bin())
        .args([
            "dub",
            "run",
            "--source",
            src_mp4.to_str().unwrap(),
            "--refs",
            ref1_mp4.to_str().unwrap(),
            "-o",
            out_mp4.to_str().unwrap(),
            "--diarize-engine",
            "pyannote",
            "--asr-engine",
            "whisperx",
            "--tts-engine",
            "mock",
            "--llm-backend",
            "stub",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--sidecar-url",
            &sidecar_url,
            "--attest-rights",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();

    assert!(
        !out.status.success(),
        "must fail pre-flight when hf_token_configured == false with pyannote/whisperx"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("pyannote/speaker-diarization-3.1"),
        "stderr must list pyannote/speaker-diarization-3.1 URL, got: {stderr}"
    );
    assert!(
        stderr.contains("pyannote/segmentation-3.0"),
        "stderr must list pyannote/segmentation-3.0 URL, got: {stderr}"
    );
    assert!(
        stderr.contains("export HF_TOKEN="),
        "stderr must show export HF_TOKEN=..., got: {stderr}"
    );
    assert_eq!(
        stats.separate.load(Ordering::SeqCst),
        0,
        "must fail BEFORE running Demucs /separate"
    );

    server.abort();
}

#[tokio::test]
async fn profile_build_list_dub_with_series_map_show_map_set_selective_invalidation_and_purge_series()
{
    let tmp = tempfile::TempDir::new().unwrap();
    let src_mp4 = tmp.path().join("en_ep1.mp4");
    let ref1_mp4 = tmp.path().join("el_ref1.mp4");
    let ref2_mp4 = tmp.path().join("el_ref2.mp4");
    let out_mp4 = tmp.path().join("out/ep1_el.mp4");
    let data_dir = tmp.path().join("voxdub_data");

    generate_synthetic_mp4(&src_mp4, 3, 440);
    generate_synthetic_mp4(&ref1_mp4, 2, 523);
    generate_synthetic_mp4(&ref2_mp4, 2, 659);

    let (addr, server, stats) = start_configurable_mock_sidecar(true).await;
    let sidecar_url = format!("http://{addr}");

    // 1. voxdub profile build
    let build_out = tokio::process::Command::new(voxdub_bin())
        .args([
            "profile",
            "build",
            "--refs",
            ref1_mp4.to_str().unwrap(),
            ref2_mp4.to_str().unwrap(),
            "--separate-engine",
            "dsp-stub",
            "--diarize-engine",
            "vad-stub",
            "--asr-engine",
            "vad-stub",
            "--llm-backend",
            "stub",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--sidecar-url",
            &sidecar_url,
            "--attest-rights",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
    assert!(
        build_out.status.success(),
        "profile build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );
    let build_stdout = String::from_utf8_lossy(&build_out.stdout);
    assert!(build_stdout.contains("series_"));
    assert!(build_stdout.contains("style_guide.json"));

    let series_id = {
        let store = JobStore::open(&data_dir).await.unwrap();
        let profiles = store.list_series_profiles().await.unwrap();
        assert_eq!(profiles.len(), 1);
        store.close().await;
        profiles[0].series_id.clone()
    };

    // 2. voxdub profile list
    let list_out = tokio::process::Command::new(voxdub_bin())
        .args(["profile", "list", "--data-dir", data_dir.to_str().unwrap()])
        .output()
        .await
        .unwrap();
    assert!(list_out.status.success());
    let list_stdout = String::from_utf8_lossy(&list_out.stdout);
    assert!(list_stdout.contains(&series_id));
    assert!(list_stdout.contains("en -> el"));
    assert!(list_stdout.contains("style_guide.json"));

    assert_eq!(stats.separate.load(Ordering::SeqCst), 2);
    assert_eq!(stats.diarize.load(Ordering::SeqCst), 1);
    assert_eq!(stats.transcribe.load(Ordering::SeqCst), 2);
    assert_eq!(stats.extract_bible.load(Ordering::SeqCst), 1);

    // 3. voxdub dub run --series <series_id> (with ZERO --refs!)
    let dub1 = tokio::process::Command::new(voxdub_bin())
        .args([
            "dub",
            "run",
            "--source",
            src_mp4.to_str().unwrap(),
            "--series",
            &series_id,
            "-o",
            out_mp4.to_str().unwrap(),
            "--separate-engine",
            "dsp-stub",
            "--diarize-engine",
            "vad-stub",
            "--asr-engine",
            "vad-stub",
            "--tts-engine",
            "mock",
            "--llm-backend",
            "stub",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--sidecar-url",
            &sidecar_url,
            "--attest-rights",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
    assert!(
        dub1.status.success(),
        "dub run --series failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&dub1.stdout),
        String::from_utf8_lossy(&dub1.stderr)
    );
    assert!(out_mp4.exists());
    // Reused cached profile: only +1 separate, +0 diarize, +1 transcribe, +0 extract_bible!
    assert_eq!(stats.separate.load(Ordering::SeqCst), 3);
    assert_eq!(stats.diarize.load(Ordering::SeqCst), 1);
    assert_eq!(stats.transcribe.load(Ordering::SeqCst), 3);
    assert_eq!(stats.extract_bible.load(Ordering::SeqCst), 1);
    assert_eq!(stats.translate.load(Ordering::SeqCst), 1);
    assert_eq!(stats.synthesize.load(Ordering::SeqCst), 2);

    let job_id = {
        let store = JobStore::open(&data_dir).await.unwrap();
        let ids = store.list_job_ids().await.unwrap();
        assert_eq!(ids.len(), 1);
        store.close().await;
        ids[0].clone()
    };

    // 4. voxdub map show --job <job_id>
    let show_out = tokio::process::Command::new(voxdub_bin())
        .args([
            "map",
            "show",
            "--job",
            &job_id,
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .output()
        .await
        .unwrap();
    assert!(
        show_out.status.success(),
        "map show failed: {}",
        String::from_utf8_lossy(&show_out.stderr)
    );
    let show_stdout = String::from_utf8_lossy(&show_out.stdout);
    assert!(show_stdout.contains("SRC_SPK_01"));
    assert!(show_stdout.contains("SRC_SPK_02"));
    assert!(show_stdout.contains("EL_CHAR_02"));
    assert!(show_stdout.contains("EL_CHAR_01"));
    assert!(show_stdout.contains("Look over there!"));
    assert!(show_stdout.contains("el_char_01_ref.wav"));
    assert!(show_stdout.contains("0.99")); // cosine similarity displayed!

    // 5. voxdub map set rejects nonexistent target speaker_id
    let bad_set = tokio::process::Command::new(voxdub_bin())
        .args([
            "map",
            "set",
            "--job",
            &job_id,
            "--assign",
            "SRC_SPK_01=EL_CHAR_999",
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .output()
        .await
        .unwrap();
    assert!(!bad_set.status.success());

    // 6. voxdub map set valid override + selective downstream invalidation
    let ok_set = tokio::process::Command::new(voxdub_bin())
        .args([
            "map",
            "set",
            "--job",
            &job_id,
            "--assign",
            "SRC_SPK_01=EL_CHAR_01",
            "--skip",
            "SRC_SPK_02",
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .output()
        .await
        .unwrap();
    assert!(
        ok_set.status.success(),
        "map set failed: {}",
        String::from_utf8_lossy(&ok_set.stderr)
    );

    // Re-running dub run ONLY re-runs Translated -> Synthesized -> MixedAndMuxed!
    let dub2 = tokio::process::Command::new(voxdub_bin())
        .args([
            "dub",
            "run",
            "--source",
            src_mp4.to_str().unwrap(),
            "--series",
            &series_id,
            "-o",
            out_mp4.to_str().unwrap(),
            "--separate-engine",
            "dsp-stub",
            "--diarize-engine",
            "vad-stub",
            "--asr-engine",
            "vad-stub",
            "--tts-engine",
            "mock",
            "--llm-backend",
            "stub",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--sidecar-url",
            &sidecar_url,
            "--attest-rights",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
    assert!(
        dub2.status.success(),
        "dub run resume after map set failed: {}",
        String::from_utf8_lossy(&dub2.stderr)
    );
    assert_eq!(
        stats.separate.load(Ordering::SeqCst),
        3,
        "Demucs/separate must NOT re-run after map set"
    );
    assert_eq!(
        stats.transcribe.load(Ordering::SeqCst),
        3,
        "WhisperX/transcribe must NOT re-run after map set"
    );
    assert_eq!(
        stats.translate.load(Ordering::SeqCst),
        2,
        "Translate MUST re-run after map set"
    );
    assert_eq!(
        stats.synthesize.load(Ordering::SeqCst),
        3,
        "Synthesize MUST re-run only the 1 non-skipped segment (2 + 1 = 3)"
    );

    // 7. voxdub purge --series <series_id>
    let purge_series = tokio::process::Command::new(voxdub_bin())
        .args([
            "purge",
            "--series",
            &series_id,
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .output()
        .await
        .unwrap();
    assert!(purge_series.status.success());
    assert!(!data_dir.join("profiles").join(&series_id).exists());

    server.abort();
}

#[tokio::test]
async fn interactive_map_flag_applies_stdin_overrides_during_dub_run() {
    let tmp = tempfile::TempDir::new().unwrap();
    let src_mp4 = tmp.path().join("en_ep.mp4");
    let ref1_mp4 = tmp.path().join("el_ref1.mp4");
    let out_mp4 = tmp.path().join("out/ep_el.mp4");
    let data_dir = tmp.path().join("voxdub_data");

    generate_synthetic_mp4(&src_mp4, 2, 440);
    generate_synthetic_mp4(&ref1_mp4, 2, 523);

    let (addr, server, stats) = start_configurable_mock_sidecar(true).await;
    let sidecar_url = format!("http://{addr}");

    let mut child = tokio::process::Command::new(voxdub_bin())
        .args([
            "dub",
            "run",
            "--source",
            src_mp4.to_str().unwrap(),
            "--refs",
            ref1_mp4.to_str().unwrap(),
            "-o",
            out_mp4.to_str().unwrap(),
            "--separate-engine",
            "dsp-stub",
            "--diarize-engine",
            "vad-stub",
            "--asr-engine",
            "vad-stub",
            "--tts-engine",
            "mock",
            "--llm-backend",
            "stub",
            "--interactive-map",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--sidecar-url",
            &sidecar_url,
            "--attest-rights",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(b"SRC_SPK_01=EL_CHAR_01 SRC_SPK_02=skip\n")
            .await
            .unwrap();
    }
    let output = child.wait_with_output().await.unwrap();
    assert!(
        output.status.success(),
        "interactive-map dub run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    // Only 1 segment synthesized because SRC_SPK_02 was interactively skipped!
    assert_eq!(stats.synthesize.load(Ordering::SeqCst), 1);

    let store = JobStore::open(&data_dir).await.unwrap();
    let job_ids = store.list_job_ids().await.unwrap();
    let mapping: MappingTable =
        read_json_file(&store.job_dir(&job_ids[0]).join("mapping_table.json")).unwrap();
    let spk2 = mapping
        .entries
        .iter()
        .find(|e| e.source_speaker_cluster == "SRC_SPK_02")
        .unwrap();
    assert_eq!(spk2.action, MapAction::SkipSfx);
    store.close().await;

    server.abort();
}

#[tokio::test]
async fn full_e2e_dub_run_against_mock_sidecar_and_synthetic_videos_then_purge_all() {
    let tmp = tempfile::TempDir::new().unwrap();
    let src_mp4 = tmp.path().join("en_source.mp4");
    let ref1_mp4 = tmp.path().join("el_ref1.mp4");
    let ref2_mp4 = tmp.path().join("el_ref2.mp4");
    let out_mp4 = tmp.path().join("dubbed_output/cartoon_el.mp4");
    let data_dir = tmp.path().join("voxdub_data");

    generate_synthetic_mp4(&src_mp4, 3, 440);
    generate_synthetic_mp4(&ref1_mp4, 2, 523);
    generate_synthetic_mp4(&ref2_mp4, 2, 659);

    let (addr, server) = start_audio_producing_mock_sidecar().await;
    let sidecar_url = format!("http://{addr}");

    let dub_output = tokio::process::Command::new(voxdub_bin())
        .args([
            "dub",
            "run",
            "--source",
            src_mp4.to_str().unwrap(),
            "--refs",
            ref1_mp4.to_str().unwrap(),
            ref2_mp4.to_str().unwrap(),
            "--source-lang",
            "en",
            "--target-lang",
            "el",
            "-o",
            out_mp4.to_str().unwrap(),
            "--tts-engine",
            "mock",
            "--llm-backend",
            "stub",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--sidecar-url",
            &sidecar_url,
            "--attest-rights",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("voxdub dub run must execute");

    assert!(
        dub_output.status.success(),
        "voxdub dub run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&dub_output.stdout),
        String::from_utf8_lossy(&dub_output.stderr)
    );
    assert!(out_mp4.exists(), "dubbed output mp4 must be created");

    // Verify output MP4 streams and EU AI Act Article 50 metadata via ffprobe
    let ffprobe_out = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(&out_mp4)
        .output()
        .unwrap();
    assert!(ffprobe_out.status.success());
    let probe_json: serde_json::Value = serde_json::from_slice(&ffprobe_out.stdout).unwrap();
    let streams = probe_json["streams"].as_array().unwrap();
    assert!(streams.iter().any(|s| s["codec_type"] == "video"));
    assert!(streams.iter().any(|s| s["codec_type"] == "audio"));
    let tags = probe_json["format"]["tags"].as_object().unwrap();
    assert_eq!(
        tags.get("ai_generated_audio").and_then(|v| v.as_str()),
        Some("true")
    );
    assert_eq!(
        tags.get("ai_provenance_standard").and_then(|v| v.as_str()),
        Some("EU-AI-Act-Article-50")
    );
    assert_eq!(
        tags.get("voxdub_tts_engine").and_then(|v| v.as_str()),
        Some("mock")
    );
    assert_eq!(
        tags.get("voxdub_target_lang").and_then(|v| v.as_str()),
        Some("el")
    );

    // Verify job exists in SQLite & disk before purge
    {
        let store = JobStore::open(&data_dir).await.unwrap();
        let ids = store.list_job_ids().await.unwrap();
        assert_eq!(ids.len(), 1);
        assert!(store.job_dir(&ids[0]).join("dub_job_manifest.json").exists());
        store.close().await;
    }

    // Run `voxdub purge --all` and verify complete cleanup
    let purge_output = tokio::process::Command::new(voxdub_bin())
        .args(["purge", "--all", "--data-dir", data_dir.to_str().unwrap()])
        .output()
        .await
        .unwrap();
    assert!(
        purge_output.status.success(),
        "voxdub purge --all failed: {}",
        String::from_utf8_lossy(&purge_output.stderr)
    );

    let jobs_dir = data_dir.join("jobs");
    let remaining_entries: Vec<_> = fs::read_dir(&jobs_dir).unwrap().collect();
    assert!(
        remaining_entries.is_empty(),
        "jobs directory must be empty after purge --all"
    );
    let profiles_dir = data_dir.join("profiles");
    let remaining_profiles: Vec<_> = fs::read_dir(&profiles_dir).unwrap().collect();
    assert!(
        remaining_profiles.is_empty(),
        "profiles directory must be empty after purge --all"
    );

    {
        let store = JobStore::open(&data_dir).await.unwrap();
        assert!(store.list_job_ids().await.unwrap().is_empty());
        assert!(store.list_series_profiles().await.unwrap().is_empty());
        store.close().await;
    }

    server.abort();
}

#[tokio::test]
async fn full_e2e_dub_run_spawning_real_python_uv_sidecar() {
    let sidecar_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../sidecar");
    assert!(
        sidecar_dir.join("pyproject.toml").exists(),
        "sidecar/pyproject.toml must exist for cross-process E2E test"
    );

    let tmp = tempfile::TempDir::new().unwrap();
    let src_mp4 = tmp.path().join("en_source.mp4");
    let ref1_mp4 = tmp.path().join("el_ref1.mp4");
    let ref2_mp4 = tmp.path().join("el_ref2.mp4");
    let out_mp4 = tmp.path().join("real_sidecar_out/cartoon_el.mp4");
    let data_dir = tmp.path().join("voxdub_data");

    generate_synthetic_mp4(&src_mp4, 3, 440);
    generate_synthetic_mp4(&ref1_mp4, 3, 523);
    generate_synthetic_mp4(&ref2_mp4, 3, 659);

    let dub_output = tokio::process::Command::new(voxdub_bin())
        .args([
            "dub",
            "run",
            "--source",
            src_mp4.to_str().unwrap(),
            "--refs",
            ref1_mp4.to_str().unwrap(),
            ref2_mp4.to_str().unwrap(),
            "--source-lang",
            "en",
            "--target-lang",
            "el",
            "-o",
            out_mp4.to_str().unwrap(),
            "--separate-engine",
            "dsp-stub",
            "--diarize-engine",
            "vad-stub",
            "--asr-engine",
            "vad-stub",
            "--tts-engine",
            "mock",
            "--llm-backend",
            "stub",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--sidecar-dir",
            sidecar_dir.to_str().unwrap(),
            "--attest-rights",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("voxdub dub run against real Python FastAPI sidecar must execute");

    assert!(
        dub_output.status.success(),
        "real Python sidecar dub run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&dub_output.stdout),
        String::from_utf8_lossy(&dub_output.stderr)
    );
    assert!(out_mp4.exists(), "dubbed output mp4 must be created");
}

#[tokio::test]
async fn dub_run_preview_seconds_exports_audio_only_mp3_with_provenance_tags() {
    let tmp = tempfile::TempDir::new().unwrap();
    let src_mp4 = tmp.path().join("en_source.mp4");
    let ref1_mp4 = tmp.path().join("el_ref1.mp4");
    let out_mp3 = tmp.path().join("preview/dubbed_preview.mp3");
    let data_dir = tmp.path().join("voxdub_data");

    generate_synthetic_mp4(&src_mp4, 3, 440);
    generate_synthetic_mp4(&ref1_mp4, 2, 523);

    let (addr, server, stats) = start_configurable_mock_sidecar(true).await;
    let sidecar_url = format!("http://{addr}");

    // Mock sidecar emits seg_001 (200..1400ms) and seg_002 (1600..2500ms).
    // With --preview-seconds 1 (1000ms), only seg_001 starts < 1000ms, and output is a 1s audio-only MP3!
    let dub_output = tokio::process::Command::new(voxdub_bin())
        .args([
            "dub",
            "run",
            "--source",
            src_mp4.to_str().unwrap(),
            "--refs",
            ref1_mp4.to_str().unwrap(),
            "--preview-seconds",
            "1",
            "-o",
            out_mp3.to_str().unwrap(),
            "--separate-engine",
            "dsp-stub",
            "--diarize-engine",
            "vad-stub",
            "--asr-engine",
            "vad-stub",
            "--tts-engine",
            "mock",
            "--llm-backend",
            "stub",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--sidecar-url",
            &sidecar_url,
            "--attest-rights",
        ])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("voxdub dub run --preview-seconds must execute");

    assert!(
        dub_output.status.success(),
        "preview dub run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&dub_output.stdout),
        String::from_utf8_lossy(&dub_output.stderr)
    );
    assert!(out_mp3.exists(), "preview.mp3 must exist");
    assert_eq!(
        stats.synthesize.load(Ordering::SeqCst),
        1,
        "--preview-seconds 1 must synthesize only the 1 segment starting in [0, 1000ms)"
    );

    let ffprobe_out = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(&out_mp3)
        .output()
        .unwrap();
    assert!(ffprobe_out.status.success());
    let probe_json: serde_json::Value = serde_json::from_slice(&ffprobe_out.stdout).unwrap();
    let streams = probe_json["streams"].as_array().unwrap();
    assert!(
        !streams.iter().any(|s| s["codec_type"] == "video"),
        "preview.mp3 must be audio-only"
    );
    assert!(
        streams
            .iter()
            .any(|s| s["codec_type"] == "audio" && s["codec_name"] == "mp3"),
        "preview.mp3 must contain an mp3 audio stream"
    );
    let dur_s: f64 = probe_json["format"]["duration"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        (0.8..=1.3).contains(&dur_s),
        "preview.mp3 duration should be ~1.0s, got {dur_s}"
    );

    server.abort();
}
