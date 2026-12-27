use std::f64::consts::PI;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::process::{Command, Stdio};

use axum::Router;
use axum::extract::Json;
use axum::routing::{get, post};
use tokio::net::TcpListener;
use voxdub_core::{
    CharacterVoiceProfile, DiarizeAndBankRequest, EmotionTag, ExtractBibleRequest, GlossaryTerm,
    HealthResponse, JobStore, SeparateRequest, SeparateResponse, SeriesStyleGuide, SpeakerBank,
    StyleCharacterEntry, SynthesizeRequest, SynthesizeResponse, TranscribeRequest,
    TranscribeResponse, TranscriptSegment, TranslateRequest, TranslateResponse, VoiceRefClip,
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

async fn start_audio_producing_mock_sidecar() -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let app = Router::new()
        .route(
            "/health",
            get(|| async {
                Json(HealthResponse {
                    status: "ok".to_string(),
                    loaded_tts: Some("mock".to_string()),
                    available_tts: vec!["mock".to_string(), "chatterbox".to_string()],
                    device: "mps".to_string(),
                })
            }),
        )
        .route(
            "/separate",
            post(|Json(req): Json<SeparateRequest>| async move {
                let out_dir = Path::new(&req.output_dir);
                let vocals = out_dir.join("vocals.wav");
                let background = out_dir.join("background.wav");
                write_pcm_sine_wav(&vocals, 48000, 3000, 440.0);
                write_pcm_sine_wav(&background, 48000, 3000, 220.0);
                Json(SeparateResponse {
                    vocals_wav_path: vocals.to_string_lossy().into_owned(),
                    background_wav_path: background.to_string_lossy().into_owned(),
                })
            }),
        )
        .route(
            "/diarize-and-bank",
            post(|Json(req): Json<DiarizeAndBankRequest>| async move {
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
                        },
                    ],
                })
            }),
        )
        .route(
            "/transcribe",
            post(|Json(req): Json<TranscribeRequest>| async move {
                let segments = if req.lang == "en" {
                    vec![
                        TranscriptSegment {
                            segment_id: "seg_001".to_string(),
                            start_ms: 200,
                            end_ms: 1200,
                            duration_budget_ms: 1000,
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
                Json(TranscribeResponse { segments })
            }),
        )
        .route(
            "/extract-bible",
            post(|Json(req): Json<ExtractBibleRequest>| async move {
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
            }),
        )
        .route(
            "/translate",
            post(|Json(req): Json<TranslateRequest>| async move {
                let mut segs = req.segments;
                for s in &mut segs {
                    s.translated_text = Some(format!("EL: {}", s.source_text));
                }
                Json(TranslateResponse { segments: segs })
            }),
        )
        .route(
            "/synthesize",
            post(|Json(req): Json<SynthesizeRequest>| async move {
                let out_path = Path::new(&req.output_wav_path);
                write_pcm_sine_wav(out_path, 24000, 850, 600.0);
                Json(SynthesizeResponse {
                    output_wav_path: req.output_wav_path,
                    duration_ms: 850,
                    sample_rate_hz: 24000,
                    rtf: 0.25,
                })
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, handle)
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
fn purge_enforces_mutually_exclusive_all_or_job_flag() {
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

    {
        let store = JobStore::open(&data_dir).await.unwrap();
        assert!(store.list_job_ids().await.unwrap().is_empty());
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
