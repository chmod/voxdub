use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use serde::Deserialize;
use tokio::process::Command;
use voxdub_core::{
    MediaEngine, MediaProbe, ProvenanceMetadata, Result, TranscriptSegment, VoxdubError,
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

        for seg in synthesized_segments {
            let Some(wav_str) = &seg.synthesized_wav_path else {
                continue;
            };
            let wav_path = Path::new(wav_str);
            if !wav_path.exists() {
                continue;
            }

            let (mut mono_48k, actual_ms) = match read_wav_mono_48k(wav_path) {
                Ok(decoded) => decoded,
                Err(_) => self.decode_fallback_mono_48k(wav_path).await?,
            };
            if mono_48k.is_empty() {
                continue;
            }

            if let Some(factor) = compute_bounded_atempo(actual_ms, seg.duration_budget_ms) {
                mono_48k = time_compress_hann_overlap(&mono_48k, factor, TARGET_SR);
            }

            let start_sample = ((seg.start_ms as u128 * TARGET_SR as u128) / 1000) as usize;
            if start_sample >= total_samples {
                continue;
            }
            let copy_len = mono_48k.len().min(total_samples - start_sample);
            for i in 0..copy_len {
                dialogue_timeline[start_sample + i] += mono_48k[i];
            }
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
                "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono,apad,atrim=0:{total_sec:.4}[bg_raw];\
                 [1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono,apad,atrim=0:{total_sec:.4},asplit=2[dlg][sc];\
                 [bg_raw][sc]sidechaincompress=threshold=0.015:ratio=6:attack=15:release=180[bg_ducked];\
                 [bg_ducked][dlg]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[out]"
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
        out_mp4: &Path,
        provenance: &ProvenanceMetadata,
    ) -> Result<()> {
        let tmp_mp4 = next_media_tmp_path(out_mp4, "mp4")?;
        let comment = format!(
            "voxdub:ai_generated_audio=true;regulation=EU-AI-Act-Article-50;source_lang={};target_lang={};tts_engine={};job_id={}",
            provenance.source_lang,
            provenance.target_lang,
            provenance.tts_engine,
            provenance.job_id
        );

        let args = vec![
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
            "-b:a".to_string(),
            "192k".to_string(),
            "-shortest".to_string(),
            "-movflags".to_string(),
            "+faststart+use_metadata_tags".to_string(),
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
            "-f".to_string(),
            "mp4".to_string(),
            tmp_mp4.to_string_lossy().into_owned(),
        ];

        if let Err(err) = self.run_ffmpeg(&args).await {
            let _ = fs::remove_file(&tmp_mp4);
            return Err(err);
        }

        if let Err(source) = fs::rename(&tmp_mp4, out_mp4) {
            let _ = fs::remove_file(&tmp_mp4);
            return Err(VoxdubError::Io {
                path: out_mp4.to_path_buf(),
                source,
            });
        }
        Ok(())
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

/// Pitch-preserving Hann-grain overlap-add time compression for bounded `1.0 < factor <= 1.20`.
fn time_compress_hann_overlap(samples: &[f32], factor: f64, sample_rate: u32) -> Vec<f32> {
    if factor <= 1.001 || samples.len() < 256 {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as f64) / factor).round().max(1.0) as usize;
    // 25 ms grain (1200 samples @ 48 kHz), clamped for tiny clips
    let win_len = ((sample_rate as usize * 25) / 1000)
        .min(samples.len() / 2)
        .max(64);
    let synth_hop = (win_len / 2).max(1);
    let analysis_hop = ((synth_hop as f64) * factor).round().max(1.0) as usize;

    let mut window = Vec::with_capacity(win_len);
    for i in 0..win_len {
        let phase = (2.0 * std::f64::consts::PI * (i as f64)) / (win_len as f64);
        window.push((0.5 * (1.0 - phase.cos())) as f32);
    }

    let mut out = vec![0.0_f32; out_len];
    let mut norm = vec![0.0_f32; out_len];

    let mut in_pos = 0_usize;
    let mut out_pos = 0_usize;
    while out_pos < out_len && in_pos < samples.len() {
        let n = win_len
            .min(out_len - out_pos)
            .min(samples.len() - in_pos);
        for i in 0..n {
            let w = window[i];
            out[out_pos + i] += samples[in_pos + i] * w;
            norm[out_pos + i] += w;
        }
        out_pos += synth_hop;
        in_pos += analysis_hop;
    }

    for i in 0..out_len {
        if norm[i] > 1e-4 {
            out[i] /= norm[i];
        }
    }
    out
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
