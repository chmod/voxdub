use std::fs;
use tempfile::TempDir;
use voxdub_core::{
    JobIdInputs, LlmBackend, LlmJobConfig, SeriesProfile, atomic_write_bytes, atomic_write_json,
    compute_job_id, compute_series_id, read_json_file, sha256_file,
};

fn base_inputs() -> JobIdInputs {
    JobIdInputs {
        source_video_sha256: "1111".repeat(16),
        reference_video_sha256s: vec!["bbbb".repeat(16), "aaaa".repeat(16)],
        series_id: Some("series_1234abcd".to_string()),
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        separate_engine: "demucs".to_string(),
        diarize_engine: "pyannote".to_string(),
        asr_engine: "whisperx".to_string(),
        tts_engine: "chatterbox".to_string(),
        llm_config: LlmJobConfig {
            backend: LlmBackend::Stub,
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            bible_model: "qwen2.5:14b".to_string(),
            translate_model: "qwen2.5:14b".to_string(),
        },
        preview_seconds: None,
    }
}

#[test]
fn compute_job_id_is_32_hex_chars_and_order_independent_for_references() {
    let a = base_inputs();
    let mut b = base_inputs();
    b.reference_video_sha256s.reverse();

    let id_a = compute_job_id(&a);
    let id_b = compute_job_id(&b);

    assert_eq!(id_a.len(), 32);
    assert!(id_a.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    assert_eq!(id_a, id_b);
}

#[test]
fn compute_job_id_changes_when_any_hashed_dimension_changes() {
    let baseline = compute_job_id(&base_inputs());

    let mut diff_src = base_inputs();
    diff_src.source_video_sha256 = "2222".repeat(16);
    assert_ne!(baseline, compute_job_id(&diff_src));

    let mut diff_refs = base_inputs();
    diff_refs.reference_video_sha256s.push("cccc".repeat(16));
    assert_ne!(baseline, compute_job_id(&diff_refs));

    let mut diff_src_lang = base_inputs();
    diff_src_lang.source_lang = "fr".to_string();
    assert_ne!(baseline, compute_job_id(&diff_src_lang));

    let mut diff_tgt_lang = base_inputs();
    diff_tgt_lang.target_lang = "es".to_string();
    assert_ne!(baseline, compute_job_id(&diff_tgt_lang));

    let mut diff_tts = base_inputs();
    diff_tts.tts_engine = "zonos".to_string();
    assert_ne!(baseline, compute_job_id(&diff_tts));

    let mut diff_backend = base_inputs();
    diff_backend.llm_config.backend = LlmBackend::OpenaiCompat;
    assert_ne!(baseline, compute_job_id(&diff_backend));

    let mut diff_bible = base_inputs();
    diff_bible.llm_config.bible_model = "meltemi-7b".to_string();
    assert_ne!(baseline, compute_job_id(&diff_bible));

    let mut diff_translate = base_inputs();
    diff_translate.llm_config.translate_model = "tower-instruct".to_string();
    assert_ne!(baseline, compute_job_id(&diff_translate));

    let mut diff_series = base_inputs();
    diff_series.series_id = Some("series_other999".to_string());
    assert_ne!(baseline, compute_job_id(&diff_series));

    let mut diff_series_none = base_inputs();
    diff_series_none.series_id = None;
    assert_ne!(baseline, compute_job_id(&diff_series_none));

    let mut diff_sep = base_inputs();
    diff_sep.separate_engine = "dsp_stub".to_string();
    assert_ne!(baseline, compute_job_id(&diff_sep));

    let mut diff_diarize = base_inputs();
    diff_diarize.diarize_engine = "vad_stub".to_string();
    assert_ne!(baseline, compute_job_id(&diff_diarize));

    let mut diff_asr = base_inputs();
    diff_asr.asr_engine = "vad_stub".to_string();
    assert_ne!(baseline, compute_job_id(&diff_asr));

    let mut diff_preview_60 = base_inputs();
    diff_preview_60.preview_seconds = Some(60);
    let preview_60_id = compute_job_id(&diff_preview_60);
    assert_ne!(baseline, preview_60_id);

    let mut diff_preview_120 = base_inputs();
    diff_preview_120.preview_seconds = Some(120);
    assert_ne!(preview_60_id, compute_job_id(&diff_preview_120));
}

#[test]
fn compute_series_id_is_deterministic_and_reference_order_independent() {
    let s1 = compute_series_id("en", "el", &["b".to_string(), "a".to_string()]);
    let s2 = compute_series_id("en", "el", &["a".to_string(), "b".to_string()]);
    let s3 = compute_series_id("en", "de", &["a".to_string(), "b".to_string()]);
    assert_eq!(s1, s2);
    assert!(s1.starts_with("series_"));
    assert_ne!(s1, s3);
}

#[test]
fn sha256_file_matches_known_nist_vector() {
    let tmp = TempDir::new().unwrap();
    let file_path = tmp.path().join("abc.txt");
    fs::write(&file_path, b"abc").unwrap();

    // Known SHA-256("abc") vector
    let digest = sha256_file(&file_path).unwrap();
    assert_eq!(
        digest,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn atomic_write_overwrites_target_and_leaves_zero_tmp_files() {
    let tmp = TempDir::new().unwrap();
    let nested_dir = tmp.path().join("jobs/job_01");
    let target = nested_dir.join("manifest.json");

    atomic_write_bytes(&target, b"initial").unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"initial");

    let profile = SeriesProfile {
        series_id: "series_1".to_string(),
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        reference_media_hashes: vec!["h1".to_string()],
        speaker_bank_path: "/a/bank.json".to_string(),
        style_guide_path: "/a/guide.json".to_string(),
        created_at_utc: "2026-12-27T00:00:00Z".to_string(),
    };
    atomic_write_json(&target, &profile).unwrap();

    let loaded: SeriesProfile = read_json_file(&target).unwrap();
    assert_eq!(loaded, profile);

    let entries: Vec<String> = fs::read_dir(&nested_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["manifest.json".to_string()]);
}
