use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use schemars::schema_for;
use serde_json::{Value, json};
use voxdub_core::{
    AttestationMethod, CharacterVoiceProfile, DagStep, DubJobManifest, EmotionTag, GlossaryTerm,
    LlmBackend, LlmJobConfig, MapAction, MappingTable, RightsAttestation, SeriesProfile,
    SeriesStyleGuide, SpeakerBank, SpeakerMapEntry, StepRecord, StepStatus, StyleCharacterEntry,
    TranscriptSegment, VoiceRefClip,
};

fn schema_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../contract/schemas")
        .canonicalize()
        .expect("canonical contract/schemas directory must exist")
}

fn load_schema(filename: &str) -> Value {
    let path = schema_dir().join(filename);
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    serde_json::from_str(&raw).expect("valid JSON schema")
}

fn assert_validates_against_canonical(schema_file: &str, instance: &Value) {
    let schema_json = load_schema(schema_file);
    let validator = jsonschema::validator_for(&schema_json)
        .unwrap_or_else(|e| panic!("failed to compile {schema_file}: {e}"));
    let errors: Vec<String> = validator
        .iter_errors(instance)
        .map(|err| format!("{} at {}", err, err.instance_path))
        .collect();
    assert!(
        errors.is_empty(),
        "instance failed validation against {schema_file}:\n{}\ninstance:\n{}",
        errors.join("\n"),
        serde_json::to_string_pretty(instance).unwrap()
    );
}

fn extract_object_properties(schema: &Value) -> BTreeSet<String> {
    schema
        .get("properties")
        .and_then(Value::as_object)
        .expect("schema must have object properties")
        .keys()
        .cloned()
        .collect()
}

#[test]
fn series_profile_matches_canonical_schema_and_rejects_unknown_fields() {
    let profile = SeriesProfile {
        series_id: "series_abc123".to_string(),
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        reference_media_hashes: vec!["deadbeef01".to_string(), "deadbeef02".to_string()],
        speaker_bank_path: "/tmp/jobs/j1/speaker_bank.json".to_string(),
        style_guide_path: "/tmp/jobs/j1/style_guide.json".to_string(),
        created_at_utc: "2026-12-27T08:00:00Z".to_string(),
    };

    let serialized = serde_json::to_value(&profile).unwrap();
    assert_validates_against_canonical("series_profile.schema.json", &serialized);

    let generated = serde_json::to_value(schema_for!(SeriesProfile)).unwrap();
    let canonical = load_schema("series_profile.schema.json");
    assert_eq!(
        extract_object_properties(&generated),
        extract_object_properties(&canonical)
    );

    let mut with_extra = serialized.clone();
    with_extra["unexpected"] = json!(true);
    assert!(serde_json::from_value::<SeriesProfile>(with_extra).is_err());
}

#[test]
fn speaker_bank_matches_canonical_schema_with_nullable_display_name_and_centroids() {
    let bank = SpeakerBank {
        series_id: "series_abc123".to_string(),
        target_lang: "el".to_string(),
        characters: vec![
            CharacterVoiceProfile {
                speaker_id: "EL_CHAR_01".to_string(),
                display_name: None,
                clips: vec![VoiceRefClip {
                    clip_id: "clip_01".to_string(),
                    wav_path: "/tmp/jobs/j1/voice_bank/el_char_01_01.wav".to_string(),
                    duration_ms: 7500,
                    emotion: EmotionTag::Excited,
                    energy_db: -18.4,
                }],
                embedding_centroid: None,
            },
            CharacterVoiceProfile {
                speaker_id: "EL_CHAR_02".to_string(),
                display_name: Some("Καπετάνιος".to_string()),
                clips: vec![
                    VoiceRefClip {
                        clip_id: "clip_02".to_string(),
                        wav_path: "/tmp/jobs/j1/voice_bank/el_char_02_01.wav".to_string(),
                        duration_ms: 6200,
                        emotion: EmotionTag::Neutral,
                        energy_db: -20.1,
                    },
                    VoiceRefClip {
                        clip_id: "clip_03".to_string(),
                        wav_path: "/tmp/jobs/j1/voice_bank/el_char_02_02.wav".to_string(),
                        duration_ms: 5100,
                        emotion: EmotionTag::Angry,
                        energy_db: -14.0,
                    },
                    VoiceRefClip {
                        clip_id: "clip_04".to_string(),
                        wav_path: "/tmp/jobs/j1/voice_bank/el_char_02_03.wav".to_string(),
                        duration_ms: 4800,
                        emotion: EmotionTag::Whisper,
                        energy_db: -28.5,
                    },
                ],
                embedding_centroid: Some(vec![0.6, 0.8, 0.0]),
            },
        ],
    };

    let serialized = serde_json::to_value(&bank).unwrap();
    assert!(
        serialized["characters"][0]
            .get("embedding_centroid")
            .is_none(),
        "None embedding_centroid must be omitted via skip_serializing_if"
    );
    assert!(
        serialized["characters"][1]
            .get("embedding_centroid")
            .unwrap()
            .is_array(),
        "Some embedding_centroid must serialize as JSON number array"
    );
    assert_validates_against_canonical("speaker_bank.schema.json", &serialized);

    // Also verify explicit null in JSON deserializes cleanly to None and validates
    let mut with_explicit_null = serialized.clone();
    with_explicit_null["characters"][0]["embedding_centroid"] = Value::Null;
    assert_validates_against_canonical("speaker_bank.schema.json", &with_explicit_null);
    let parsed_null: SpeakerBank = serde_json::from_value(with_explicit_null).unwrap();
    assert_eq!(parsed_null.characters[0].embedding_centroid, None);
    assert_eq!(
        parsed_null.characters[1].embedding_centroid,
        Some(vec![0.6_f32, 0.8_f32, 0.0_f32])
    );

    let generated = serde_json::to_value(schema_for!(SpeakerBank)).unwrap();
    let canonical = load_schema("speaker_bank.schema.json");
    assert_eq!(
        extract_object_properties(&generated),
        extract_object_properties(&canonical)
    );
}

#[test]
fn series_style_guide_matches_canonical_schema() {
    let guide = SeriesStyleGuide {
        series_id: "series_abc123".to_string(),
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        characters: vec![StyleCharacterEntry {
            speaker_id: "EL_CHAR_01".to_string(),
            canonical_name: "Σπίθας".to_string(),
            grammatical_gender: "masculine".to_string(),
            register_notes: "Playful informal cartoon banter".to_string(),
            catchphrases: vec!["Πάμε δυνατά!".to_string()],
        }],
        glossary: vec![GlossaryTerm {
            source_term: "Starberry".to_string(),
            target_term: "Αστρομούρο".to_string(),
            notes: "Magical fruit".to_string(),
        }],
        general_tone_notes: "Fast-paced slapstick comedy".to_string(),
    };

    let serialized = serde_json::to_value(&guide).unwrap();
    assert_validates_against_canonical("series_style_guide.schema.json", &serialized);

    let generated = serde_json::to_value(schema_for!(SeriesStyleGuide)).unwrap();
    let canonical = load_schema("series_style_guide.schema.json");
    assert_eq!(
        extract_object_properties(&generated),
        extract_object_properties(&canonical)
    );
}

#[test]
fn transcript_segment_matches_canonical_schema_with_null_and_populated_fields() {
    let untranslated = TranscriptSegment {
        segment_id: "seg_001".to_string(),
        start_ms: 0,
        end_ms: 1850,
        duration_budget_ms: 1850,
        source_speaker_cluster: "SRC_SPK_01".to_string(),
        emotion: EmotionTag::Neutral,
        source_text: "Watch out behind you!".to_string(),
        translated_text: None,
        synthesized_wav_path: None,
    };

    let serialized_nulls = serde_json::to_value(&untranslated).unwrap();
    assert_validates_against_canonical("transcript_segment.schema.json", &serialized_nulls);

    let synthesized = TranscriptSegment {
        translated_text: Some("Πρόσεχε πίσω σου!".to_string()),
        synthesized_wav_path: Some("/tmp/jobs/j1/synth/seg_001.wav".to_string()),
        ..untranslated
    };
    let serialized_pop = serde_json::to_value(&synthesized).unwrap();
    assert_validates_against_canonical("transcript_segment.schema.json", &serialized_pop);

    let generated = serde_json::to_value(schema_for!(TranscriptSegment)).unwrap();
    let canonical = load_schema("transcript_segment.schema.json");
    assert_eq!(
        extract_object_properties(&generated),
        extract_object_properties(&canonical)
    );
}

#[test]
fn mapping_table_matches_canonical_schema() {
    let mapping = MappingTable {
        job_id: "0123456789abcdef0123456789abcdef".to_string(),
        entries: vec![
            SpeakerMapEntry {
                source_speaker_cluster: "SRC_SPK_01".to_string(),
                action: MapAction::Map,
                target_speaker_id: Some("EL_CHAR_01".to_string()),
            },
            SpeakerMapEntry {
                source_speaker_cluster: "SRC_SFX_01".to_string(),
                action: MapAction::SkipSfx,
                target_speaker_id: None,
            },
        ],
    };

    let serialized = serde_json::to_value(&mapping).unwrap();
    assert_validates_against_canonical("mapping_table.schema.json", &serialized);

    let generated = serde_json::to_value(schema_for!(MappingTable)).unwrap();
    let canonical = load_schema("mapping_table.schema.json");
    assert_eq!(
        extract_object_properties(&generated),
        extract_object_properties(&canonical)
    );
}

#[test]
fn dub_job_manifest_matches_canonical_schema_across_all_enums() {
    let mut steps = BTreeMap::new();
    for step in [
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
        DagStep::Failed,
    ] {
        steps.insert(
            step,
            StepRecord {
                status: match step {
                    DagStep::Created => StepStatus::Completed,
                    DagStep::Attested => StepStatus::Running,
                    DagStep::Failed => StepStatus::Failed,
                    _ => StepStatus::Pending,
                },
                updated_at_utc: "2026-12-27T08:15:00Z".to_string(),
                artifact_paths: vec!["/tmp/jobs/j1/dub_job_manifest.json".to_string()],
                error: if step == DagStep::Failed {
                    Some("simulated error".to_string())
                } else {
                    None
                },
            },
        );
    }

    let manifest = DubJobManifest {
        job_id: "0123456789abcdef0123456789abcdef".to_string(),
        source_video_path: "/tmp/en.mp4".to_string(),
        source_video_sha256: "aaaa".repeat(16),
        reference_video_paths: vec!["/tmp/el_1.mp4".to_string()],
        reference_video_sha256s: vec!["bbbb".repeat(16)],
        series_id: Some("series_abc12345".to_string()),
        separate_engine: Some("demucs".to_string()),
        diarize_engine: Some("pyannote".to_string()),
        asr_engine: Some("whisperx".to_string()),
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        tts_engine: "chatterbox".to_string(),
        llm_config: LlmJobConfig {
            backend: LlmBackend::OpenaiCompat,
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            bible_model: "qwen2.5:14b".to_string(),
            translate_model: "qwen2.5:14b".to_string(),
        },
        attestation: RightsAttestation {
            attested: true,
            attested_at_utc: "2026-12-27T08:14:59Z".to_string(),
            method: AttestationMethod::CliFlag,
        },
        current_step: DagStep::Attested,
        steps,
        output_video_path: "/tmp/out_el.mp4".to_string(),
    };

    let serialized = serde_json::to_value(&manifest).unwrap();
    assert_eq!(serialized["llm_config"]["backend"], json!("openai-compat"));
    assert_eq!(serialized["series_id"], json!("series_abc12345"));
    assert_eq!(serialized["separate_engine"], json!("demucs"));
    assert_eq!(serialized["diarize_engine"], json!("pyannote"));
    assert_eq!(serialized["asr_engine"], json!("whisperx"));
    assert_validates_against_canonical("dub_job_manifest.schema.json", &serialized);

    // Also verify Stub + InteractivePrompt + None optional Phase 2 fields validate cleanly
    let mut manifest_stub = manifest.clone();
    manifest_stub.llm_config.backend = LlmBackend::Stub;
    manifest_stub.attestation.method = AttestationMethod::InteractivePrompt;
    manifest_stub.series_id = None;
    manifest_stub.separate_engine = None;
    manifest_stub.diarize_engine = None;
    manifest_stub.asr_engine = None;
    manifest_stub.reference_video_paths.clear();
    manifest_stub.reference_video_sha256s.clear();
    let serialized_stub = serde_json::to_value(&manifest_stub).unwrap();
    assert_eq!(serialized_stub["llm_config"]["backend"], json!("stub"));
    assert!(serialized_stub.get("series_id").is_none());
    assert!(serialized_stub.get("separate_engine").is_none());
    assert!(serialized_stub.get("diarize_engine").is_none());
    assert!(serialized_stub.get("asr_engine").is_none());
    assert_validates_against_canonical("dub_job_manifest.schema.json", &serialized_stub);

    let generated = serde_json::to_value(schema_for!(DubJobManifest)).unwrap();
    let canonical = load_schema("dub_job_manifest.schema.json");
    assert_eq!(
        extract_object_properties(&generated),
        extract_object_properties(&canonical)
    );
}
