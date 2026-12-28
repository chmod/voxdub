use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::Duration;

use axum::extract::Json;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Router, response::IntoResponse};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use voxdub_client::{HttpSidecarClient, SidecarProcessManager, allocate_loopback_port};
use voxdub_core::{
    CharacterVoiceProfile, DiarizeAndBankRequest, EmotionTag, ExtractBibleRequest, GlossaryTerm,
    HealthResponse, LlmBackend, LlmJobConfig, MapAction, MappingTable, SeparateRequest,
    SeparateResponse, SeriesStyleGuide, SidecarApi, SidecarErrorPayload, SpeakerBank,
    SpeakerMapEntry, StyleCharacterEntry, SynthesizeRequest, SynthesizeResponse,
    TranscribeRequest, TranscribeResponse, TranscriptSegment, TranslateRequest, TranslateResponse,
    VoiceRefClip, VoxdubError,
};

async fn start_mock_sidecar(fail_synthesize: bool) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let app = Router::new()
        .route(
            "/health",
            get(|| async {
                Json(HealthResponse {
                    status: "ok".to_string(),
                    loaded_tts: Some("chatterbox".to_string()),
                    loaded_stage: Some("tts:chatterbox".to_string()),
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
                    hf_token_configured: true,
                    device: "mlx".to_string(),
                })
            }),
        )
        .route(
            "/separate",
            post(|Json(payload): Json<Value>| async move {
                assert_eq!(payload["job_id"], json!("job_123"));
                assert_eq!(payload["engine"], json!("demucs"));
                assert!(payload.get("input_wav_path").is_some());
                assert!(payload.get("output_dir").is_some());
                Json(SeparateResponse {
                    vocals_wav_path: "/tmp/vocals.wav".to_string(),
                    background_wav_path: "/tmp/background.wav".to_string(),
                })
            }),
        )
        .route(
            "/diarize-and-bank",
            post(|Json(payload): Json<Value>| async move {
                assert_eq!(payload["target_lang"], json!("el"));
                assert_eq!(payload["engine"], json!("pyannote"));
                assert!(payload["vocals_wav_paths"].is_array());
                Json(SpeakerBank {
                    series_id: payload["series_id"].as_str().unwrap().to_string(),
                    target_lang: "el".to_string(),
                    characters: vec![CharacterVoiceProfile {
                        speaker_id: "EL_CHAR_01".to_string(),
                        display_name: None,
                        clips: vec![VoiceRefClip {
                            clip_id: "clip_1".to_string(),
                            wav_path: "/tmp/el_char_01.wav".to_string(),
                            duration_ms: 7000,
                            emotion: EmotionTag::Neutral,
                            energy_db: -18.0,
                        }],
                        embedding_centroid: Some(vec![0.8, 0.6]),
                    }],
                })
            }),
        )
        .route(
            "/transcribe",
            post(|Json(payload): Json<Value>| async move {
                assert_eq!(payload["lang"], json!("en"));
                assert_eq!(payload["engine"], json!("whisperx"));
                assert_eq!(payload["diarize"], json!(true));
                let mut speaker_centroids = BTreeMap::new();
                speaker_centroids.insert("SRC_SPK_01".to_string(), vec![0.8, 0.6]);
                Json(TranscribeResponse {
                    segments: vec![TranscriptSegment {
                        segment_id: "seg_01".to_string(),
                        start_ms: 0,
                        end_ms: 1200,
                        duration_budget_ms: 1200,
                        source_speaker_cluster: "SRC_SPK_01".to_string(),
                        emotion: EmotionTag::Excited,
                        source_text: "Hello world!".to_string(),
                        translated_text: None,
                        synthesized_wav_path: None,
                    }],
                    speaker_centroids,
                })
            }),
        )
        .route(
            "/extract-bible",
            post(|Json(payload): Json<Value>| async move {
                assert_eq!(payload["llm_config"]["backend"], json!("openai-compat"));
                Json(SeriesStyleGuide {
                    series_id: payload["series_id"].as_str().unwrap().to_string(),
                    source_lang: "en".to_string(),
                    target_lang: "el".to_string(),
                    characters: vec![StyleCharacterEntry {
                        speaker_id: "EL_CHAR_01".to_string(),
                        canonical_name: "Σπίθας".to_string(),
                        grammatical_gender: "masculine".to_string(),
                        register_notes: "Playful".to_string(),
                        catchphrases: vec![],
                    }],
                    glossary: vec![GlossaryTerm {
                        source_term: "world".to_string(),
                        target_term: "κόσμε".to_string(),
                        notes: "".to_string(),
                    }],
                    general_tone_notes: "Cartoon".to_string(),
                })
            }),
        )
        .route(
            "/translate",
            post(|Json(payload): Json<Value>| async move {
                assert!(payload["style_guide"].is_object());
                assert!(payload["mapping"].is_object());
                let mut segs: Vec<TranscriptSegment> =
                    serde_json::from_value(payload["segments"].clone()).unwrap();
                for s in &mut segs {
                    s.translated_text = Some("Γεια σου κόσμε!".to_string());
                }
                Json(TranslateResponse { segments: segs })
            }),
        )
        .route(
            "/synthesize",
            post(move |Json(payload): Json<Value>| async move {
                assert_eq!(payload["emotion"], json!("excited"));
                if fail_synthesize {
                    let err_body = SidecarErrorPayload {
                        code: "TTS_ENGINE_ERROR".to_string(),
                        step: "synthesize".to_string(),
                        message: "model weights missing".to_string(),
                        retriable: false,
                    };
                    (StatusCode::UNPROCESSABLE_ENTITY, Json(err_body)).into_response()
                } else {
                    Json(SynthesizeResponse {
                        output_wav_path: payload["output_wav_path"]
                            .as_str()
                            .unwrap()
                            .to_string(),
                        duration_ms: 980,
                        sample_rate_hz: 24000,
                        rtf: 0.42,
                    })
                    .into_response()
                }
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
fn rejects_non_loopback_urls_and_accepts_127_0_0_1_and_localhost() {
    assert!(HttpSidecarClient::new("http://127.0.0.1:8123").is_ok());
    assert!(HttpSidecarClient::new("http://localhost:8123/").is_ok());

    for forbidden in [
        "http://0.0.0.0:8123",
        "http://192.168.1.50:8123",
        "http://10.0.0.2:8000",
        "https://api.example.com",
        "ftp://127.0.0.1:8123",
    ] {
        let err = HttpSidecarClient::new(forbidden)
            .expect_err(&format!("must reject non-local sidecar URL: {forbidden}"));
        assert!(matches!(err, VoxdubError::InvalidInput(_)));
    }
}

#[tokio::test]
async fn round_trips_all_seven_wire_contract_endpoints_against_mock_server() {
    let (addr, server) = start_mock_sidecar(false).await;
    let client = HttpSidecarClient::new(&format!("http://{addr}")).unwrap();

    let health = client.health().await.unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.loaded_tts.as_deref(), Some("chatterbox"));
    assert_eq!(health.loaded_stage.as_deref(), Some("tts:chatterbox"));
    assert!(health.hf_token_configured);
    assert_eq!(
        health.available_separate_engines,
        vec!["demucs".to_string(), "dsp_stub".to_string()]
    );
    assert_eq!(
        health.available_diarize_engines,
        vec!["pyannote".to_string(), "vad_stub".to_string()]
    );
    assert_eq!(
        health.available_asr_engines,
        vec!["whisperx".to_string(), "vad_stub".to_string()]
    );
    assert_eq!(health.device, "mlx");

    let sep = client
        .separate(&SeparateRequest {
            job_id: "job_123".to_string(),
            input_wav_path: "/tmp/in.wav".to_string(),
            output_dir: "/tmp/stems".to_string(),
            engine: "demucs".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(sep.vocals_wav_path, "/tmp/vocals.wav");

    let bank = client
        .diarize_and_bank(&DiarizeAndBankRequest {
            job_id: "job_123".to_string(),
            series_id: "series_99".to_string(),
            target_lang: "el".to_string(),
            vocals_wav_paths: vec!["/tmp/ref_vocals.wav".to_string()],
            output_dir: "/tmp/bank".to_string(),
            engine: "pyannote".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(bank.characters[0].speaker_id, "EL_CHAR_01");
    assert_eq!(
        bank.characters[0].embedding_centroid,
        Some(vec![0.8_f32, 0.6_f32])
    );

    let tx = client
        .transcribe(&TranscribeRequest {
            job_id: "job_123".to_string(),
            lang: "en".to_string(),
            vocals_wav_path: "/tmp/vocals.wav".to_string(),
            engine: "whisperx".to_string(),
            diarize: true,
        })
        .await
        .unwrap();
    assert_eq!(tx.segments.len(), 1);
    assert_eq!(
        tx.speaker_centroids.get("SRC_SPK_01"),
        Some(&vec![0.8_f32, 0.6_f32])
    );

    let llm_config = LlmJobConfig {
        backend: LlmBackend::OpenaiCompat,
        base_url: "http://127.0.0.1:11434/v1".to_string(),
        bible_model: "krikri".to_string(),
        translate_model: "eurollm".to_string(),
    };

    let bible = client
        .extract_bible(&ExtractBibleRequest {
            job_id: "job_123".to_string(),
            series_id: "series_99".to_string(),
            source_lang: "en".to_string(),
            target_lang: "el".to_string(),
            reference_segments: tx.segments.clone(),
            speaker_bank: bank,
            llm_config: llm_config.clone(),
        })
        .await
        .unwrap();
    assert_eq!(bible.characters[0].canonical_name, "Σπίθας");

    let mapping = MappingTable {
        job_id: "job_123".to_string(),
        entries: vec![SpeakerMapEntry {
            source_speaker_cluster: "SRC_SPK_01".to_string(),
            action: MapAction::Map,
            target_speaker_id: Some("EL_CHAR_01".to_string()),
        }],
    };

    let tr = client
        .translate(&TranslateRequest {
            job_id: "job_123".to_string(),
            source_lang: "en".to_string(),
            target_lang: "el".to_string(),
            segments: tx.segments,
            style_guide: bible,
            mapping,
            llm_config,
        })
        .await
        .unwrap();
    assert_eq!(
        tr.segments[0].translated_text.as_deref(),
        Some("Γεια σου κόσμε!")
    );

    let synth = client
        .synthesize(&SynthesizeRequest {
            job_id: "job_123".to_string(),
            tts_engine: "chatterbox".to_string(),
            target_lang: "el".to_string(),
            text: "Γεια σου κόσμε!".to_string(),
            ref_wav_path: "/tmp/el_char_01.wav".to_string(),
            emotion: EmotionTag::Excited,
            output_wav_path: "/tmp/synth_01.wav".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(synth.duration_ms, 980);
    assert_eq!(synth.sample_rate_hz, 24000);

    server.abort();
}

#[tokio::test]
async fn maps_non_2xx_structured_json_error_payload_into_voxdub_sidecar_error() {
    let (addr, server) = start_mock_sidecar(true).await;
    let client = HttpSidecarClient::new(&format!("http://{addr}")).unwrap();

    let err = client
        .synthesize(&SynthesizeRequest {
            job_id: "job_123".to_string(),
            tts_engine: "chatterbox".to_string(),
            target_lang: "el".to_string(),
            text: "Γεια!".to_string(),
            ref_wav_path: "/tmp/ref.wav".to_string(),
            emotion: EmotionTag::Excited,
            output_wav_path: "/tmp/out.wav".to_string(),
        })
        .await
        .expect_err("non-2xx must fail");

    match err {
        VoxdubError::Sidecar {
            code,
            step,
            message,
            retriable,
        } => {
            assert_eq!(code, "TTS_ENGINE_ERROR");
            assert_eq!(step, "synthesize");
            assert_eq!(message, "model weights missing");
            assert!(!retriable);
        }
        other => panic!("expected VoxdubError::Sidecar, got: {other:?}"),
    }

    server.abort();
}

#[tokio::test]
async fn process_manager_attach_and_spawn_lifecycle_terminates_child_cleanly() {
    let (addr, server) = start_mock_sidecar(false).await;
    let attached = SidecarProcessManager::attach(&format!("http://{addr}"), Duration::from_secs(3))
        .await
        .unwrap();
    assert_eq!(attached.client().health().await.unwrap().status, "ok");
    server.abort();

    // Test real child process spawn + /health readiness polling + clean shutdown
    let port = allocate_loopback_port().unwrap();
    let py_script = format!(
        r#"
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({{"status":"ok","loaded_tts":None,"available_tts":["mock"],"device":"cpu"}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
HTTPServer(("127.0.0.1", {port}), H).serve_forever()
"#
    );

    let mut manager = SidecarProcessManager::spawn_command(
        "python3",
        &["-c".to_string(), py_script],
        &format!("http://127.0.0.1:{port}"),
        Duration::from_secs(5),
    )
    .await
    .unwrap();

    let health = manager.client().health().await.unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.device, "cpu");

    manager.shutdown().await.unwrap();
    // After shutdown, port is closed and health fails
    assert!(manager.client().health().await.is_err());
}

#[test]
fn default_sidecar_timeout_supports_feature_length_ml_stages() {
    assert!(
        voxdub_client::DEFAULT_SIDECAR_REQUEST_TIMEOUT >= Duration::from_secs(14_400),
        "default sidecar HTTP timeout must be >= 4 hours for feature-length WhisperX/Demucs/LLM jobs"
    );
}
