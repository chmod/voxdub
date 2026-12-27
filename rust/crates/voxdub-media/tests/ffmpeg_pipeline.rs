use std::path::Path;
use std::process::Command;

use tempfile::TempDir;
use voxdub_core::{EmotionTag, MediaEngine, ProvenanceMetadata, TranscriptSegment};
use voxdub_media::{FfmpegMediaEngine, compute_bounded_atempo};

fn generate_synthetic_mp4(path: &Path, duration_secs: u32) {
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
            &format!("sine=frequency=440:sample_rate=48000:duration={duration_secs}"),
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
        .expect("ffmpeg must be available to generate synthetic fixture");
    assert!(status.success(), "ffmpeg synthetic mp4 generation failed");
}

fn generate_sine_wav(path: &Path, freq_hz: u32, duration_ms: u64) {
    let dur_sec = (duration_ms as f64) / 1000.0;
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={freq_hz}:sample_rate=24000:duration={dur_sec:.3}"),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(path)
        .status()
        .expect("ffmpeg must generate sine wav");
    assert!(status.success(), "ffmpeg sine wav generation failed");
}

#[test]
fn bounded_atempo_clamps_strictly_to_one_point_two() {
    assert_eq!(compute_bounded_atempo(800, 1000), None);
    assert_eq!(compute_bounded_atempo(1000, 1000), None);

    let slight = compute_bounded_atempo(1150, 1000).expect("overrun triggers atempo");
    assert!((slight - 1.15).abs() < 1e-6);

    let large = compute_bounded_atempo(1900, 1000).expect("large overrun clamps to 1.20");
    assert!((large - 1.20).abs() < 1e-6);
}

#[tokio::test]
async fn full_ffmpeg_demux_mix_duck_loudnorm_and_eu_ai_act_provenance_mux() {
    let tmp = TempDir::new().unwrap();
    let source_mp4 = tmp.path().join("synthetic_source.mp4");
    generate_synthetic_mp4(&source_mp4, 3);

    let engine = FfmpegMediaEngine::default();

    // 1. Probe source video
    let src_probe = engine.probe_media(&source_mp4).await.unwrap();
    assert!(src_probe.has_video);
    assert!(src_probe.has_audio);
    assert!(
        (2800..=3200).contains(&src_probe.duration_ms),
        "unexpected duration_ms: {}",
        src_probe.duration_ms
    );

    // 2. Demux to 48 kHz mono WAV atomically
    let demuxed_wav = tmp.path().join("demuxed/source_raw.wav");
    engine
        .demux_to_wav(&source_mp4, &demuxed_wav)
        .await
        .unwrap();
    assert!(demuxed_wav.exists());
    let wav_probe = engine.probe_media(&demuxed_wav).await.unwrap();
    assert!(!wav_probe.has_video);
    assert!(wav_probe.has_audio);

    // Ensure no .tmp files left behind
    for entry in std::fs::read_dir(demuxed_wav.parent().unwrap()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.contains(".tmp"), "leftover temp file: {name}");
    }

    // 3a. Mix with 0 segments
    let empty_mix_wav = tmp.path().join("mixed_empty.wav");
    engine
        .assemble_and_mix_dub(&demuxed_wav, &[], &empty_mix_wav, src_probe.duration_ms)
        .await
        .unwrap();
    assert!(empty_mix_wav.exists());

    // 3b. Mix with 2 segments (including 1 overrun requiring bounded atempo + ducking + loudnorm)
    let seg1_wav = tmp.path().join("seg1_overrun.wav");
    let seg2_wav = tmp.path().join("seg2_normal.wav");
    generate_sine_wav(&seg1_wav, 660, 1150); // exceeds 1000ms budget -> atempo=1.15
    generate_sine_wav(&seg2_wav, 880, 700); // within 900ms budget -> no atempo

    let segments = vec![
        TranscriptSegment {
            segment_id: "seg_1".to_string(),
            start_ms: 200,
            end_ms: 1200,
            duration_budget_ms: 1000,
            source_speaker_cluster: "SRC_SPK_01".to_string(),
            emotion: EmotionTag::Excited,
            source_text: "Hello!".to_string(),
            translated_text: Some("Γεια!".to_string()),
            synthesized_wav_path: Some(seg1_wav.to_string_lossy().into_owned()),
        },
        TranscriptSegment {
            segment_id: "seg_2".to_string(),
            start_ms: 1700,
            end_ms: 2600,
            duration_budget_ms: 900,
            source_speaker_cluster: "SRC_SPK_02".to_string(),
            emotion: EmotionTag::Neutral,
            source_text: "Ready!".to_string(),
            translated_text: Some("Έτοιμοι!".to_string()),
            synthesized_wav_path: Some(seg2_wav.to_string_lossy().into_owned()),
        },
    ];

    let dubbed_mix_wav = tmp.path().join("dubbed_mix.wav");
    engine
        .assemble_and_mix_dub(&demuxed_wav, &segments, &dubbed_mix_wav, src_probe.duration_ms)
        .await
        .unwrap();
    assert!(dubbed_mix_wav.exists());

    // 4. Mux onto original video stream with EU AI Act Article 50 provenance metadata
    let dubbed_mp4 = tmp.path().join("out/dubbed_el.mp4");
    let provenance = ProvenanceMetadata {
        job_id: "0123456789abcdef0123456789abcdef".to_string(),
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        tts_engine: "chatterbox".to_string(),
    };
    engine
        .mux_with_provenance(&source_mp4, &dubbed_mix_wav, &dubbed_mp4, &provenance)
        .await
        .unwrap();
    assert!(dubbed_mp4.exists());

    // 5. Inspect output with raw ffprobe JSON to verify streams and EU AI Act Article 50 metadata tags
    let probe_output = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(&dubbed_mp4)
        .output()
        .expect("ffprobe must succeed");
    assert!(probe_output.status.success());

    let probe_json: serde_json::Value = serde_json::from_slice(&probe_output.stdout).unwrap();
    let streams = probe_json["streams"].as_array().expect("streams array");
    assert!(
        streams.iter().any(|s| s["codec_type"] == "video"),
        "output mp4 missing video stream"
    );
    assert!(
        streams.iter().any(|s| s["codec_type"] == "audio" && s["codec_name"] == "aac"),
        "output mp4 missing AAC audio stream"
    );

    let tags = probe_json["format"]["tags"]
        .as_object()
        .expect("format.tags must exist");

    let expected_comment = "voxdub:ai_generated_audio=true;regulation=EU-AI-Act-Article-50;source_lang=en;target_lang=el;tts_engine=chatterbox;job_id=0123456789abcdef0123456789abcdef";
    assert_eq!(
        tags.get("comment").and_then(|v| v.as_str()),
        Some(expected_comment)
    );
    assert_eq!(
        tags.get("ai_generated_audio").and_then(|v| v.as_str()),
        Some("true")
    );
    assert_eq!(
        tags.get("ai_provenance_standard").and_then(|v| v.as_str()),
        Some("EU-AI-Act-Article-50")
    );
    assert_eq!(
        tags.get("voxdub_job_id").and_then(|v| v.as_str()),
        Some("0123456789abcdef0123456789abcdef")
    );
    assert_eq!(
        tags.get("voxdub_tts_engine").and_then(|v| v.as_str()),
        Some("chatterbox")
    );
    assert_eq!(
        tags.get("voxdub_target_lang").and_then(|v| v.as_str()),
        Some("el")
    );
}
