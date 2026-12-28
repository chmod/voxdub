use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use serde::Deserialize;
use tokio::process::Command;
use voxdub_core::{
    EmotionTag, MediaEngine, MediaProbe, ProvenanceMetadata, Result, TranscriptSegment, VoxdubError,
};

static MEDIA_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn compute_bounded_atempo(actual_ms: u64, budget_ms: u64) -> Option<f64> {
    let safe_budget = budget_ms.max(1);
    if actual_ms <= safe_budget {
        return None;
    }
    let ratio = (actual_ms as f64) / (safe_budget as f64);
    Some(ratio.clamp(1.0, 1.20))
}

fn compute_slot_atempo(actual_samples: usize, target_samples: usize, avail_samples: usize) -> Option<f64> {
    let safe_avail = avail_samples.max(1);
    let safe_target = target_samples.min(safe_avail).max(1);
    if actual_samples <= safe_target {
        return None;
    }
    if actual_samples > safe_avail {
        // Compress smoothly so 100% of the final word fits before the next line WITHOUT ever truncating mid-word!
        let needed = (actual_samples as f64) / (safe_avail as f64);
        Some(needed.clamp(1.01, 3.20))
    } else {
        // Fits inside the silent gap after this line; apply only a gentle <=1.18x tighten toward lip budget
        let gentle = ((actual_samples as f64) / (safe_target as f64)).sqrt();
        Some(gentle.clamp(1.01, 1.18))
    }
}

/// Multi-pass correlation-locked WSOLA: splits >1.38x speedups into 2 or 3 gentle passes
/// so pitch, consonants, and final syllables stay crisp and whole without ever cutting words.
fn compress_speech_preserving_all_words(samples: &[f32], factor: f64, sample_rate: u32) -> Vec<f32> {
    if factor <= 1.005 || samples.len() < 256 {
        return samples.to_vec();
    }
    if factor <= 1.38 {
        return time_compress_wsola(samples, factor, sample_rate);
    }
    if factor <= 1.95 {
        let half = factor.sqrt();
        let pass1 = time_compress_wsola(samples, half, sample_rate);
        return time_compress_wsola(&pass1, half, sample_rate);
    }
    let third = factor.cbrt();
    let pass1 = time_compress_wsola(samples, third, sample_rate);
    let pass2 = time_compress_wsola(&pass1, third, sample_rate);
    time_compress_wsola(&pass2, third, sample_rate)
}

fn next_media_tmp_path(target: &Path, suffix_ext: &str) -> Result<PathBuf> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent).map_err(|source| VoxdubError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let stem = target
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            VoxdubError::InvalidInput(format!("invalid media output path: {}", target.display()))
        })?;
    let pid = std::process::id();
    let counter = MEDIA_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!("{stem}.{pid}.{counter}.tmp.{suffix_ext}")))
}

#[derive(Debug, Clone)]
pub struct FfmpegMediaEngine {
    ffmpeg_bin: PathBuf,
    ffprobe_bin: PathBuf,
}

impl Default for FfmpegMediaEngine {
    fn default() -> Self {
        Self {
            ffmpeg_bin: PathBuf::from("ffmpeg"),
            ffprobe_bin: PathBuf::from("ffprobe"),
        }
    }
}

impl FfmpegMediaEngine {
    pub fn new(ffmpeg_bin: impl Into<PathBuf>, ffprobe_bin: impl Into<PathBuf>) -> Self {
        Self {
            ffmpeg_bin: ffmpeg_bin.into(),
            ffprobe_bin: ffprobe_bin.into(),
        }
    }

    async fn run_ffmpeg(&self, args: &[String]) -> Result<()> {
        let output = Command::new(&self.ffmpeg_bin)
            .args(args)
            .output()
            .await
            .map_err(|e| VoxdubError::Media(format!("failed to invoke ffmpeg: {e}")))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(VoxdubError::Media(format!(
                "ffmpeg exited with {}: {}",
                output.status,
                stderr.trim()
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    duration: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
    #[serde(default)]
    tags: BTreeMap<String, String>,
}

#[async_trait]
impl MediaEngine for FfmpegMediaEngine {
    async fn probe_media(&self, path: &Path) -> Result<MediaProbe> {
        if !path.exists() {
            return Err(VoxdubError::InvalidInput(format!(
                "media file does not exist: {}",
                path.display()
            )));
        }

        let output = Command::new(&self.ffprobe_bin)
            .arg("-v")
            .arg("quiet")
            .arg("-print_format")
            .arg("json")
            .arg("-show_format")
            .arg("-show_streams")
            .arg(path)
            .output()
            .await
            .map_err(|e| VoxdubError::Media(format!("failed to invoke ffprobe: {e}")))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(VoxdubError::Media(format!(
                "ffprobe exited with {} on {}: {}",
                output.status,
                path.display(),
                stderr.trim()
            )));
        }

        let parsed: FfprobeOutput = serde_json::from_slice(&output.stdout)?;
        let has_video = parsed
            .streams
            .iter()
            .any(|s| s.codec_type.as_deref() == Some("video"));
        let has_audio = parsed
            .streams
            .iter()
            .any(|s| s.codec_type.as_deref() == Some("audio"));

        let duration_secs = parsed
            .format
            .as_ref()
            .and_then(|f| f.duration.as_deref())
            .and_then(|d| d.parse::<f64>().ok())
            .or_else(|| {
                parsed
                    .streams
                    .iter()
                    .filter_map(|s| s.duration.as_deref()?.parse::<f64>().ok())
                    .reduce(f64::max)
            })
            .unwrap_or(0.0);

        let duration_ms = (duration_secs.max(0.0) * 1000.0).round() as u64;
        let format_tags = parsed.format.map(|f| f.tags).unwrap_or_default();

        Ok(MediaProbe {
            duration_ms,
            has_video,
            has_audio,
            format_tags,
        })
    }

    async fn demux_to_wav(&self, input_media: &Path, out_wav: &Path) -> Result<()> {
        let tmp_wav = next_media_tmp_path(out_wav, "wav")?;
        let args = vec![
            "-y".to_string(),
            "-v".to_string(),
            "error".to_string(),
            "-i".to_string(),
            input_media.to_string_lossy().into_owned(),
            "-vn".to_string(),
            "-ac".to_string(),
            "1".to_string(),
            "-ar".to_string(),
            "48000".to_string(),
            "-c:a".to_string(),
            "pcm_s16le".to_string(),
            "-f".to_string(),
            "wav".to_string(),
            tmp_wav.to_string_lossy().into_owned(),
        ];

        if let Err(err) = self.run_ffmpeg(&args).await {
            let _ = fs::remove_file(&tmp_wav);
            return Err(err);
        }

        if let Err(source) = fs::rename(&tmp_wav, out_wav) {
            let _ = fs::remove_file(&tmp_wav);
            return Err(VoxdubError::Io {
                path: out_wav.to_path_buf(),
                source,
            });
        }
        Ok(())
    }

    async fn assemble_and_mix_dub(
        &self,
        background_wav: &Path,
        synthesized_segments: &[TranscriptSegment],
        out_wav: &Path,
        total_duration_ms: u64,
    ) -> Result<()> {
        const TARGET_SR: u32 = 48_000;
        let safe_total_ms = total_duration_ms.max(100);
        let total_sec = (safe_total_ms as f64) / 1000.0;
        let total_samples = ((safe_total_ms as u128 * TARGET_SR as u128) / 1000)
            .max(1) as usize;

        let tmp_wav = next_media_tmp_path(out_wav, "wav")?;
        let tmp_dialogue_wav = next_media_tmp_path(out_wav, "dialogue.wav")?;

        // Pre-render all synthesized clips onto a single 48 kHz mono timeline buffer so ffmpeg
        // always receives at most 2 inputs (background + dialogue), eliminating open-FD and
        // filtergraph expression AST limits on feature-length videos with 1,000+ segments.
        let mut dialogue_timeline = vec![0.0_f32; total_samples];
        let mut placed_any = false;

        // Sort segments by start_ms so every line knows the exact non-overlapping ceiling before the next line begins.
        let mut ordered_segs: Vec<&TranscriptSegment> = synthesized_segments
            .iter()
            .filter(|s| {
                s.synthesized_wav_path
                    .as_deref()
                    .map(|p| Path::new(p).exists())
                    .unwrap_or(false)
            })
            .collect();
        ordered_segs.sort_by_key(|s| (s.start_ms, s.end_ms));

        let min_gap_samples = ((20_u128 * TARGET_SR as u128) / 1000) as usize;
        let max_early_onset_samples = ((180_u128 * TARGET_SR as u128) / 1000) as usize;
        let mut prev_placed_end_sample: usize = 0;

        for (idx, seg) in ordered_segs.iter().enumerate() {
            let wav_path = Path::new(seg.synthesized_wav_path.as_deref().unwrap());
            let (mut mono_48k, _actual_ms) = match read_wav_mono_48k(wav_path) {
                Ok(decoded) => decoded,
                Err(_) => self.decode_fallback_mono_48k(wav_path).await?,
            };
            if mono_48k.is_empty() {
                continue;
            }

            let nominal_start = ((seg.start_ms as u128 * TARGET_SR as u128) / 1000) as usize;
            if nominal_start >= total_samples {
                continue;
            }
            let budget_samples = ((seg.duration_budget_ms as u128 * TARGET_SR as u128) / 1000)
                .max(1) as usize;

            let next_nominal_start = ordered_segs
                .get(idx + 1)
                .map(|next| ((next.start_ms as u128 * TARGET_SR as u128) / 1000) as usize)
                .unwrap_or(total_samples);

            // If this line is longer than its nominal window AND there is free silence before nominal_start,
            // allow pulling onset up to 180 ms earlier (never closer than 20 ms after prev_placed_end_sample).
            let earliest_allowed = if prev_placed_end_sample == 0 {
                0
            } else {
                prev_placed_end_sample + min_gap_samples
            };
            let start_sample = if mono_48k.len() > budget_samples && nominal_start > earliest_allowed {
                let extra_needed = mono_48k.len() - budget_samples;
                let pull = extra_needed
                    .min(max_early_onset_samples)
                    .min(nominal_start - earliest_allowed);
                nominal_start - pull
            } else {
                nominal_start.max(earliest_allowed.min(nominal_start))
            };

            let hard_end_limit = next_nominal_start
                .saturating_sub(min_gap_samples)
                .max(start_sample + 1)
                .min(total_samples);
            let avail_samples = hard_end_limit.saturating_sub(start_sample).max(1);

            if let Some(factor) = compute_slot_atempo(mono_48k.len(), budget_samples, avail_samples)
            {
                mono_48k = compress_speech_preserving_all_words(&mono_48k, factor, TARGET_SR);
            }

            // Gentle 8 ms de-click fade at the tail WITHOUT truncating any spoken words!
            let fade = ((TARGET_SR as usize * 8) / 1000).min(mono_48k.len() / 6);
            apply_cosine_fade_out(&mut mono_48k, fade);

            // Per-line broadcast loudness normalization (-17.5 dBFS normal / -22.5 dBFS whisper)
            let target_db = if seg.emotion == EmotionTag::Whisper {
                -22.5
            } else {
                -17.5
            };
            normalize_clip_rms_in_place(&mut mono_48k, target_db, -1.5);

            let copy_len = mono_48k.len().min(total_samples - start_sample);
            for i in 0..copy_len {
                dialogue_timeline[start_sample + i] += mono_48k[i];
            }
            prev_placed_end_sample = start_sample + copy_len;
            placed_any = true;
        }

        let mut args = vec![
            "-y".to_string(),
            "-v".to_string(),
            "error".to_string(),
            "-i".to_string(),
            background_wav.to_string_lossy().into_owned(),
        ];

        let filter_complex = if !placed_any {
            format!(
                "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono,apad,atrim=0:{total_sec:.4},loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[out]"
            )
        } else {
            write_pcm16_mono_wav(&tmp_dialogue_wav, TARGET_SR, &dialogue_timeline)?;
            args.push("-i".to_string());
            args.push(tmp_dialogue_wav.to_string_lossy().into_owned());
            format!(
                "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono,apad,atrim=0:{total_sec:.4},volume=0.65[bg_raw];\
                 [1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono,apad,atrim=0:{total_sec:.4},asplit=2[dlg][sc];\
                 [bg_raw][sc]sidechaincompress=threshold=0.012:ratio=8:attack=10:release=220[bg_ducked];\
                 [bg_ducked][dlg]amix=inputs=2:weights='0.60 1.40':duration=first:dropout_transition=0:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=9,aresample=48000[out]"
            )
        };

        args.extend([
            "-filter_complex".to_string(),
            filter_complex,
            "-map".to_string(),
            "[out]".to_string(),
            "-ac".to_string(),
            "1".to_string(),
            "-ar".to_string(),
            "48000".to_string(),
            "-c:a".to_string(),
            "pcm_s16le".to_string(),
            "-f".to_string(),
            "wav".to_string(),
            tmp_wav.to_string_lossy().into_owned(),
        ]);

        let ff_res = self.run_ffmpeg(&args).await;
        let _ = fs::remove_file(&tmp_dialogue_wav);
        if let Err(err) = ff_res {
            let _ = fs::remove_file(&tmp_wav);
            return Err(err);
        }

        if let Err(source) = fs::rename(&tmp_wav, out_wav) {
            let _ = fs::remove_file(&tmp_wav);
            return Err(VoxdubError::Io {
                path: out_wav.to_path_buf(),
                source,
            });
        }
        Ok(())
    }

    async fn mux_with_provenance(
        &self,
        source_video: &Path,
        dubbed_wav: &Path,
        out_path: &Path,
        provenance: &ProvenanceMetadata,
    ) -> Result<()> {
        let format = detect_output_format(out_path);
        let ext = match format {
            OutputContainerFormat::Mp3 => "mp3",
            OutputContainerFormat::Wav => "wav",
            OutputContainerFormat::Mp4 => "mp4",
        };
        let tmp_out = next_media_tmp_path(out_path, ext)?;
        let comment = format!(
            "voxdub:ai_generated_audio=true;regulation=EU-AI-Act-Article-50;source_lang={};target_lang={};tts_engine={};job_id={}",
            provenance.source_lang,
            provenance.target_lang,
            provenance.tts_engine,
            provenance.job_id
        );

        let metadata_args = [
            "-metadata".to_string(),
            format!("comment={comment}"),
            "-metadata".to_string(),
            "ai_generated_audio=true".to_string(),
            "-metadata".to_string(),
            "ai_provenance_standard=EU-AI-Act-Article-50".to_string(),
            "-metadata".to_string(),
            format!("voxdub_job_id={}", provenance.job_id),
            "-metadata".to_string(),
            format!("voxdub_tts_engine={}", provenance.tts_engine),
            "-metadata".to_string(),
            format!("voxdub_target_lang={}", provenance.target_lang),
        ];

        let mut args = match format {
            OutputContainerFormat::Mp3 => vec![
                "-y".to_string(),
                "-v".to_string(),
                "error".to_string(),
                "-i".to_string(),
                dubbed_wav.to_string_lossy().into_owned(),
                "-vn".to_string(),
                "-ac".to_string(),
                "2".to_string(),
                "-ar".to_string(),
                "48000".to_string(),
                "-c:a".to_string(),
                "libmp3lame".to_string(),
                "-b:a".to_string(),
                "192k".to_string(),
                "-id3v2_version".to_string(),
                "3".to_string(),
            ],
            OutputContainerFormat::Wav => vec![
                "-y".to_string(),
                "-v".to_string(),
                "error".to_string(),
                "-i".to_string(),
                dubbed_wav.to_string_lossy().into_owned(),
                "-vn".to_string(),
                "-ac".to_string(),
                "2".to_string(),
                "-ar".to_string(),
                "48000".to_string(),
                "-c:a".to_string(),
                "pcm_s16le".to_string(),
            ],
            OutputContainerFormat::Mp4 => vec![
                "-y".to_string(),
                "-v".to_string(),
                "error".to_string(),
                "-i".to_string(),
                source_video.to_string_lossy().into_owned(),
                "-i".to_string(),
                dubbed_wav.to_string_lossy().into_owned(),
                "-map".to_string(),
                "0:v:0".to_string(),
                "-map".to_string(),
                "1:a:0".to_string(),
                "-c:v".to_string(),
                "copy".to_string(),
                "-c:a".to_string(),
                "aac".to_string(),
                "-ac".to_string(),
                "2".to_string(),
                "-b:a".to_string(),
                "192k".to_string(),
                "-shortest".to_string(),
                "-movflags".to_string(),
                "+faststart+use_metadata_tags".to_string(),
            ],
        };

        args.extend(metadata_args);
        args.extend([
            "-f".to_string(),
            ext.to_string(),
            tmp_out.to_string_lossy().into_owned(),
        ]);

        if let Err(err) = self.run_ffmpeg(&args).await {
            let _ = fs::remove_file(&tmp_out);
            return Err(err);
        }

        if let Err(source) = fs::rename(&tmp_out, out_path) {
            let _ = fs::remove_file(&tmp_out);
            return Err(VoxdubError::Io {
                path: out_path.to_path_buf(),
                source,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputContainerFormat {
    Mp4,
    Mp3,
    Wav,
}

fn detect_output_format(out_path: &Path) -> OutputContainerFormat {
    match out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp3") => OutputContainerFormat::Mp3,
        Some("wav") => OutputContainerFormat::Wav,
        _ => OutputContainerFormat::Mp4,
    }
}

impl FfmpegMediaEngine {
    async fn decode_fallback_mono_48k(&self, wav_path: &Path) -> Result<(Vec<f32>, u64)> {
        let tmp_pcm = next_media_tmp_path(wav_path, "dec48k.wav")?;
        self.demux_to_wav(wav_path, &tmp_pcm).await?;
        let res = read_wav_mono_48k(&tmp_pcm);
        let _ = fs::remove_file(&tmp_pcm);
        res.map_err(VoxdubError::Media)
    }
}

/// Fast in-memory RIFF WAV decoder supporting PCM_16 and IEEE_FLOAT (mono/stereo) + linear resample to 48 kHz.
fn read_wav_mono_48k(path: &Path) -> std::result::Result<(Vec<f32>, u64), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a standard RIFF WAVE file".to_string());
    }

    let mut pos = 12_usize;
    let mut audio_format: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(chunk_len).min(bytes.len());

        if chunk_id == b"fmt " && (body_end - body_start) >= 16 {
            let fmt = &bytes[body_start..body_end];
            audio_format = u16::from_le_bytes(fmt[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(fmt[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(fmt[14..16].try_into().unwrap());
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
            break;
        }

        // RIFF chunks are word-aligned (padded to even byte boundary)
        let padded = chunk_len + (chunk_len & 1);
        pos = body_start.saturating_add(padded);
    }

    let raw = data_slice.ok_or_else(|| "missing data chunk".to_string())?;
    if channels == 0 || sample_rate == 0 {
        return Err("invalid channels or sample_rate".to_string());
    }

    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            let num_frames = raw.len() / frame_bytes;
            let mut out = Vec::with_capacity(num_frames);
            for f in 0..num_frames {
                let base = f * frame_bytes;
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let off = base + c * 2;
                    let s = i16::from_le_bytes([raw[off], raw[off + 1]]);
                    acc += (s as f32) / 32768.0;
                }
                out.push(acc / (ch as f32));
            }
            out
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            let num_frames = raw.len() / frame_bytes;
            let mut out = Vec::with_capacity(num_frames);
            for f in 0..num_frames {
                let base = f * frame_bytes;
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let off = base + c * 4;
                    let s = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    acc += s;
                }
                out.push((acc / (ch as f32)).clamp(-1.0, 1.0));
            }
            out
        }
        _ => {
            return Err(format!(
                "unsupported WAV format={audio_format} bits={bits_per_sample}"
            ));
        }
    };

    let duration_ms = ((mono.len() as u128 * 1000) / (sample_rate as u128)) as u64;
    if sample_rate == 48_000 || mono.is_empty() {
        return Ok((mono, duration_ms));
    }

    let out_len = ((mono.len() as u128 * 48_000) / (sample_rate as u128)).max(1) as usize;
    let ratio = (sample_rate as f64) / 48_000.0;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - (idx as f64)) as f32;
        let s0 = mono[idx.min(mono.len() - 1)];
        let s1 = mono[(idx + 1).min(mono.len() - 1)];
        resampled.push(s0 + (s1 - s0) * frac);
    }

    Ok((resampled, duration_ms))
}

/// Cross-correlation-synchronized WSOLA (Waveform Similarity Overlap-Add) time compression.
/// Aligns pitch periods within ±10 ms on every 30 ms Hann grain so voiced speech never comb-filters.
fn time_compress_wsola(samples: &[f32], factor: f64, sample_rate: u32) -> Vec<f32> {
    if factor <= 1.001 || samples.len() < 256 {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as f64) / factor).round().max(1.0) as usize;
    let win_len = ((sample_rate as usize * 30) / 1000)
        .min(samples.len() / 2)
        .max(64);
    let synth_hop = (win_len / 2).max(1);
    let max_seek = ((sample_rate as usize * 10) / 1000).min(synth_hop);

    let mut window = Vec::with_capacity(win_len);
    for i in 0..win_len {
        let phase = (2.0 * std::f64::consts::PI * (i as f64)) / (win_len as f64);
        window.push((0.5 * (1.0 - phase.cos())) as f32);
    }

    let mut out = vec![0.0_f32; out_len];
    let mut norm = vec![0.0_f32; out_len];

    let mut prev_chosen_in: Option<usize> = None;
    let mut frame_idx = 0_usize;
    let mut out_pos = 0_usize;

    while out_pos < out_len {
        let nominal_in = (((out_pos as f64) * factor).round() as usize)
            .min(samples.len().saturating_sub(1));

        let chosen_in = if let Some(prev_in) = prev_chosen_in {
            let natural_next = prev_in + synth_hop;
            if natural_next + synth_hop < samples.len() {
                let ref_slice = &samples[natural_next..natural_next + synth_hop];
                let lo = nominal_in.saturating_sub(max_seek);
                let hi = (nominal_in + max_seek).min(samples.len().saturating_sub(win_len));
                if lo <= hi {
                    let mut best_pos = nominal_in.min(hi).max(lo);
                    let mut best_corr = f64::NEG_INFINITY;
                    let mut cand = lo;
                    while cand <= hi {
                        let cand_slice = &samples[cand..cand + synth_hop];
                        let mut dot = 0.0_f64;
                        let mut e_cand = 1e-9_f64;
                        // Stride by 2 for sub-millisecond correlation search at 48 kHz
                        for k in (0..synth_hop).step_by(2) {
                            let r = ref_slice[k] as f64;
                            let c = cand_slice[k] as f64;
                            dot += r * c;
                            e_cand += c * c;
                        }
                        let score = dot / e_cand.sqrt();
                        if score > best_corr {
                            best_corr = score;
                            best_pos = cand;
                        }
                        cand += 2;
                    }
                    best_pos
                } else {
                    nominal_in
                }
            } else {
                nominal_in
            }
        } else {
            0
        };

        if chosen_in >= samples.len() {
            break;
        }
        let n = win_len
            .min(out_len - out_pos)
            .min(samples.len() - chosen_in);
        for i in 0..n {
            let w = window[i];
            out[out_pos + i] += samples[chosen_in + i] * w;
            norm[out_pos + i] += w;
        }
        prev_chosen_in = Some(chosen_in);
        frame_idx += 1;
        out_pos = frame_idx * synth_hop;
    }

    for i in 0..out_len {
        if norm[i] > 1e-4 {
            out[i] /= norm[i];
        }
    }
    out
}

fn apply_cosine_fade_out(samples: &mut [f32], fade_len: usize) {
    if fade_len < 2 || samples.len() <= fade_len {
        return;
    }
    let start = samples.len() - fade_len;
    for i in 0..fade_len {
        let phase = (std::f64::consts::PI * (i as f64)) / (fade_len as f64);
        let gain = (0.5 * (1.0 + phase.cos())) as f32;
        samples[start + i] *= gain;
    }
}

fn normalize_clip_rms_in_place(samples: &mut [f32], target_rms_db: f64, peak_limit_db: f64) {
    if samples.is_empty() {
        return;
    }
    let mut sum_sq = 0.0_f64;
    for &s in samples.iter() {
        let v = s as f64;
        sum_sq += v * v;
    }
    let rms = (sum_sq / (samples.len() as f64)).sqrt();
    if rms < 1e-6 {
        return;
    }
    let target_rms = 10.0_f64.powf(target_rms_db / 20.0);
    let max_boost = 10.0_f64.powf(20.0 / 20.0);
    let gain = (target_rms / rms).min(max_boost);
    let peak_limit = 10.0_f64.powf(peak_limit_db / 20.0);

    for s in samples.iter_mut() {
        let scaled = (*s as f64) * gain;
        let limited = if scaled.abs() > peak_limit {
            peak_limit * (scaled / peak_limit).tanh()
        } else {
            scaled
        };
        *s = limited.clamp(-peak_limit, peak_limit) as f32;
    }
}

fn write_pcm16_mono_wav(path: &Path, sample_rate: u32, samples: &[f32]) -> Result<()> {
    let data_bytes_u64 = (samples.len() as u64) * 2;
    let data_bytes = data_bytes_u64.min(u32::MAX as u64 - 36) as u32;
    let max_samples = (data_bytes as usize) / 2;

    let mut buf = Vec::with_capacity(44 + max_samples * 2);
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

    for &s in &samples[..max_samples] {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }

    fs::write(path, &buf).map_err(|source| VoxdubError::Io {
        path: path.to_path_buf(),
        source,
    })
}
