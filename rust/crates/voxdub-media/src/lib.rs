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
        let total_sec = (total_duration_ms.max(100) as f64) / 1000.0;
        let tmp_wav = next_media_tmp_path(out_wav, "wav")?;

        let mut active: Vec<(&TranscriptSegment, PathBuf, Option<f64>, u64)> = Vec::new();
        for seg in synthesized_segments {
            if let Some(wav_str) = &seg.synthesized_wav_path {
                let wav_path = PathBuf::from(wav_str);
                if wav_path.exists() {
                    let probe = self.probe_media(&wav_path).await?;
                    let atempo = compute_bounded_atempo(probe.duration_ms, seg.duration_budget_ms);
                    let effective_ms = match atempo {
                        Some(factor) => ((probe.duration_ms as f64) / factor).round() as u64,
                        None => probe.duration_ms,
                    };
                    active.push((seg, wav_path, atempo, effective_ms.max(1)));
                }
            }
        }

        let mut args = vec![
            "-y".to_string(),
            "-v".to_string(),
            "error".to_string(),
            "-i".to_string(),
            background_wav.to_string_lossy().into_owned(),
        ];

        let filter_complex = if active.is_empty() {
            format!(
                "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono,apad,atrim=0:{total_sec:.4},loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[out]"
            )
        } else {
            for (_, wav_path, _, _) in &active {
                args.push("-i".to_string());
                args.push(wav_path.to_string_lossy().into_owned());
            }

            let duck_windows: Vec<String> = active
                .iter()
                .map(|(seg, _, _, eff_ms)| {
                    let start_s = (seg.start_ms as f64) / 1000.0;
                    let end_s = ((seg.start_ms + *eff_ms) as f64) / 1000.0;
                    format!("between(t,{start_s:.4},{end_s:.4})")
                })
                .collect();
            let enable_expr = duck_windows.join("+");

            let mut chains = Vec::with_capacity(active.len() + 2);
            chains.push(format!(
                "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono,apad,atrim=0:{total_sec:.4},volume=volume=-12dB:enable='{enable_expr}'[bg]"
            ));

            let mut mix_inputs = String::from("[bg]");
            for (idx, (seg, _, atempo, _)) in active.iter().enumerate() {
                let input_idx = idx + 1;
                let mut seg_chain = format!(
                    "[{input_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono"
                );
                if let Some(factor) = atempo {
                    seg_chain.push_str(&format!(",atempo={factor:.4}"));
                }
                if seg.start_ms > 0 {
                    seg_chain.push_str(&format!(",adelay={}:all=1", seg.start_ms));
                }
                seg_chain.push_str(&format!(",apad,atrim=0:{total_sec:.4}[s{input_idx}]"));
                chains.push(seg_chain);
                mix_inputs.push_str(&format!("[s{input_idx}]"));
            }

            let total_inputs = active.len() + 1;
            chains.push(format!(
                "{mix_inputs}amix=inputs={total_inputs}:duration=first:dropout_transition=0:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[out]"
            ));
            chains.join(";")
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
