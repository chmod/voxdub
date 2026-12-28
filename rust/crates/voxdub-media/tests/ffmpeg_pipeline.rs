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

fn write_fast_pcm16_wav(path: &Path, sample_rate: u32, duration_ms: u64, freq_hz: f64) {
    let num_samples = ((sample_rate as u64) * duration_ms / 1000) as usize;
    let data_bytes = (num_samples * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2_u16.to_le_bytes());
    buf.extend_from_slice(&16_u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..num_samples {
        let t = (i as f64) / (sample_rate as f64);
        let sample = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * 9000.0) as i16;
        buf.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, &buf).unwrap();
}

#[tokio::test]
async fn assemble_and_mix_dub_handles_320_segments_without_hitting_fd_limits() {
    let tmp = TempDir::new().unwrap();
    let bg_wav = tmp.path().join("bg_18s.wav");
    write_fast_pcm16_wav(&bg_wav, 48000, 18000, 220.0);

    // Create 320 synthesized segments (exceeds macOS default ulimit -n 256!)
    let mut segments = Vec::with_capacity(320);
    for i in 0..320_u64 {
        let clip_path = tmp.path().join(format!("seg_{i:04}.wav"));
        let actual_ms = if i % 3 == 0 { 46 } else { 36 }; // every 3rd overruns 40ms budget -> bounded atempo
        write_fast_pcm16_wav(&clip_path, 24000, actual_ms, 520.0 + ((i % 7) as f64) * 30.0);
        segments.push(TranscriptSegment {
            segment_id: format!("seg_{i:04}"),
            start_ms: i * 50,
            end_ms: i * 50 + 40,
            duration_budget_ms: 40,
            source_speaker_cluster: "SRC_SPK_01".to_string(),
            emotion: EmotionTag::Neutral,
            source_text: "Line".to_string(),
            translated_text: Some("Γραμμή".to_string()),
            synthesized_wav_path: Some(clip_path.to_string_lossy().into_owned()),
        });
    }

    let out_wav = tmp.path().join("dubbed_320_mix.wav");
    let engine = FfmpegMediaEngine::default();
    engine
        .assemble_and_mix_dub(&bg_wav, &segments, &out_wav, 18000)
        .await
        .expect("320-segment feature-length mix must succeed without hitting open-FD limit");
    assert!(out_wav.exists());
    let probe = engine.probe_media(&out_wav).await.unwrap();
    assert!(probe.has_audio);
    assert!((17500..=18500).contains(&probe.duration_ms));
}

#[tokio::test]
async fn zero_overlap_guard_wsola_and_stereo_output_prevent_simultaneous_voice_pileup() {
    let tmp = TempDir::new().unwrap();
    let source_mp4 = tmp.path().join("src_3s.mp4");
    generate_synthetic_mp4(&source_mp4, 3);

    // Quiet background (-35 dB) + two back-to-back synthesized clips:
    // seg_1 starts at 200ms (budget 800ms) with a 2600ms 440Hz WAV (massive overrun!).
    // seg_2 starts at 1100ms (budget 1000ms) with a 900ms 1200Hz WAV.
    // Without zero-overlap clamping before next_segment.start_ms, seg_1 (440Hz) bleeds right through seg_2 [1200..2000ms]!
    let bg_wav = tmp.path().join("quiet_bg.wav");
    write_fast_pcm16_wav(&bg_wav, 48000, 3000, 110.0);

    let seg1_wav = tmp.path().join("seg1_440hz_2600ms.wav");
    let seg2_wav = tmp.path().join("seg2_1200hz_900ms.wav");
    write_fast_pcm16_wav(&seg1_wav, 24000, 2600, 440.0);
    write_fast_pcm16_wav(&seg2_wav, 24000, 900, 1200.0);

    let segments = vec![
        TranscriptSegment {
            segment_id: "s1".to_string(),
            start_ms: 200,
            end_ms: 1000,
            duration_budget_ms: 800,
            source_speaker_cluster: "SRC_SPK_01".to_string(),
            emotion: EmotionTag::Neutral,
            source_text: "Short".to_string(),
            translated_text: Some("Μικρό".to_string()),
            synthesized_wav_path: Some(seg1_wav.to_string_lossy().into_owned()),
        },
        TranscriptSegment {
            segment_id: "s2".to_string(),
            start_ms: 1100,
            end_ms: 2100,
            duration_budget_ms: 1000,
            source_speaker_cluster: "SRC_SPK_01".to_string(),
            emotion: EmotionTag::Neutral,
            source_text: "Next line".to_string(),
            translated_text: Some("Επόμενη πρόταση".to_string()),
            synthesized_wav_path: Some(seg2_wav.to_string_lossy().into_owned()),
        },
    ];

    let engine = FfmpegMediaEngine::default();
    let mix_wav = tmp.path().join("mix.wav");
    engine
        .assemble_and_mix_dub(&bg_wav, &segments, &mix_wav, 3000)
        .await
        .unwrap();

    // Inspect PCM samples inside seg_2's window [1250ms..1850ms]: 440Hz from seg_1 MUST NOT overlap seg_2!
    let raw = std::fs::read(&mix_wav).unwrap();
    // Skip 44-byte RIFF header (or locate "data" chunk)
    let data_pos = raw
        .windows(4)
        .position(|w| w == b"data")
        .expect("data chunk")
        + 8;
    let pcm: Vec<f64> = raw[data_pos..]
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0)
        .collect();
    let s_idx = (1250 * 48).min(pcm.len());
    let e_idx = (1850 * 48).min(pcm.len());
    let window = &pcm[s_idx..e_idx];

    // Goertzel / DFT magnitude at 440 Hz vs 1200 Hz
    let mag_at = |freq: f64| -> f64 {
        let mut re = 0.0;
        let mut im = 0.0;
        for (k, &x) in window.iter().enumerate() {
            let ang = 2.0 * std::f64::consts::PI * freq * (k as f64) / 48000.0;
            re += x * ang.cos();
            im -= x * ang.sin();
        }
        (re * re + im * im).sqrt()
    };
    let m440 = mag_at(440.0);
    let m1200 = mag_at(1200.0);
    assert!(
        m1200 > 15.0 * m440,
        "seg_1 (440Hz={m440:.1}) bled over seg_2 (1200Hz={m1200:.1})!"
    );

    // Muxed MP4 must carry 2-channel stereo AAC so all players output full loudness on both L/R channels
    let out_mp4 = tmp.path().join("stereo_out.mp4");
    engine
        .mux_with_provenance(
            &source_mp4,
            &mix_wav,
            &out_mp4,
            &ProvenanceMetadata {
                job_id: "j_stereo".to_string(),
                source_lang: "en".to_string(),
                target_lang: "el".to_string(),
                tts_engine: "chatterbox".to_string(),
            },
        )
        .await
        .unwrap();

    let probe_out = Command::new("ffprobe")
        .args(["-v", "quiet", "-print_format", "json", "-show_streams"])
        .arg(&out_mp4)
        .output()
        .unwrap();
    let pj: serde_json::Value = serde_json::from_slice(&probe_out.stdout).unwrap();
    let audio_st = pj["streams"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .expect("audio stream");
    assert_eq!(audio_st["channels"].as_i64(), Some(2), "MP4 audio must be stereo (2 channels)");
}

#[tokio::test]
async fn overlong_line_compresses_smoothly_without_chopping_final_word() {
    let tmp = TempDir::new().unwrap();
    let bg_wav = tmp.path().join("quiet_bg_4s.wav");
    write_fast_pcm16_wav(&bg_wav, 48000, 4000, 100.0);

    // Build a two-tone clip: first 1750ms = 500Hz, FINAL SYLLABLE (last 250ms = "-πές") = 1500Hz (2000ms total).
    // Slot before seg_2 (start=1525ms) is ~1100ms (needs ~1.82x compression).
    // With a 1.35x cap + `truncate`, 1750/1.35 = 1296ms > 1100ms, so 100% of the 1500Hz final syllable gets chopped off!
    let sr: u32 = 24000;
    let n1 = (sr as usize * 1750) / 1000;
    let n2 = (sr as usize * 250) / 1000;
    let total_n = n1 + n2;
    let data_bytes = (total_n * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 2).to_le_bytes());
    buf.extend_from_slice(&2_u16.to_le_bytes());
    buf.extend_from_slice(&16_u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..total_n {
        let freq = if i < n1 { 500.0 } else { 1500.0 };
        let t = (i as f64) / (sr as f64);
        let s = ((2.0 * std::f64::consts::PI * freq * t).sin() * 10000.0) as i16;
        buf.extend_from_slice(&s.to_le_bytes());
    }
    let seg1_wav = tmp.path().join("two_word_clip.wav");
    std::fs::write(&seg1_wav, &buf).unwrap();

    let seg2_wav = tmp.path().join("next_clip.wav");
    write_fast_pcm16_wav(&seg2_wav, 24000, 700, 900.0);

    let segments = vec![
        TranscriptSegment {
            segment_id: "s1".to_string(),
            start_ms: 400,
            end_ms: 1450,
            duration_budget_ms: 1050,
            source_speaker_cluster: "SRC_SPK_01".to_string(),
            emotion: EmotionTag::Neutral,
            source_text: "Mr Elf takes a holiday".to_string(),
            translated_text: Some("Ο κύριος Ξωτικός πάει διακοπές".to_string()),
            synthesized_wav_path: Some(seg1_wav.to_string_lossy().into_owned()),
        },
        TranscriptSegment {
            segment_id: "s2".to_string(),
            start_ms: 1525,
            end_ms: 2350,
            duration_budget_ms: 825,
            source_speaker_cluster: "SRC_SPK_01".to_string(),
            emotion: EmotionTag::Neutral,
            source_text: "Next".to_string(),
            translated_text: Some("Επόμενο".to_string()),
            synthesized_wav_path: Some(seg2_wav.to_string_lossy().into_owned()),
        },
    ];

    let engine = FfmpegMediaEngine::default();
    let mix_wav = tmp.path().join("no_cut_mix.wav");
    engine
        .assemble_and_mix_dub(&bg_wav, &segments, &mix_wav, 4000)
        .await
        .unwrap();

    let raw = std::fs::read(&mix_wav).unwrap();
    let data_pos = raw.windows(4).position(|w| w == b"data").unwrap() + 8;
    let pcm: Vec<f64> = raw[data_pos..]
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0)
        .collect();

    // Check [1100ms..1505ms] (the end of seg_1 BEFORE seg_2 starts at 1525ms):
    // The 1500Hz final syllable MUST be present (proving it was smoothly compressed, NOT chopped off!)
    let tail_slice = &pcm[(1100 * 48)..(1505 * 48)];
    let mut re = 0.0;
    let mut im = 0.0;
    for (k, &x) in tail_slice.iter().enumerate() {
        let ang = 2.0 * std::f64::consts::PI * 1500.0 * (k as f64) / 48000.0;
        re += x * ang.cos();
        im -= x * ang.sin();
    }
    let mag_1500 = (re * re + im * im).sqrt();
    assert!(
        mag_1500 > 200.0,
        "final word (1500Hz) was chopped off instead of smoothly compressed! mag_1500={mag_1500:.1}"
    );
}

#[tokio::test]
async fn mux_with_provenance_exports_mp3_and_wav_audio_only_outputs() {
    let tmp = TempDir::new().unwrap();
    let source_mp4 = tmp.path().join("src_2s.mp4");
    generate_synthetic_mp4(&source_mp4, 2);
    let mix_wav = tmp.path().join("mix_2s.wav");
    write_fast_pcm16_wav(&mix_wav, 48000, 2000, 440.0);

    let engine = FfmpegMediaEngine::default();
    let prov = ProvenanceMetadata {
        job_id: "job_audio_preview".to_string(),
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        tts_engine: "chatterbox".to_string(),
    };

    let out_mp3 = tmp.path().join("preview.mp3");
    engine
        .mux_with_provenance(&source_mp4, &mix_wav, &out_mp3, &prov)
        .await
        .expect("MP3 audio-only export must succeed");
    let mp3_probe = engine.probe_media(&out_mp3).await.unwrap();
    assert!(!mp3_probe.has_video, "MP3 preview must not contain a video stream");
    assert!(mp3_probe.has_audio, "MP3 preview must contain an audio stream");

    let out_wav = tmp.path().join("preview.wav");
    engine
        .mux_with_provenance(&source_mp4, &mix_wav, &out_wav, &prov)
        .await
        .expect("WAV audio-only export must succeed");
    let wav_probe = engine.probe_media(&out_wav).await.unwrap();
    assert!(!wav_probe.has_video, "WAV preview must not contain a video stream");
    assert!(wav_probe.has_audio, "WAV preview must contain an audio stream");
}
