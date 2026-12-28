use std::fs::File;
use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::error::{Result, VoxdubError};
use crate::models::LlmJobConfig;

#[derive(Debug, Clone)]
pub struct JobIdInputs {
    pub source_video_sha256: String,
    pub reference_video_sha256s: Vec<String>,
    pub series_id: Option<String>,
    pub source_lang: String,
    pub target_lang: String,
    pub separate_engine: String,
    pub diarize_engine: String,
    pub asr_engine: String,
    pub tts_engine: String,
    pub llm_config: LlmJobConfig,
    pub preview_seconds: Option<u64>,
}

fn update_length_prefixed(hasher: &mut Sha256, value: &str) {
    let bytes = value.as_bytes();
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

pub fn compute_job_id(inputs: &JobIdInputs) -> String {
    let mut sorted_refs = inputs.reference_video_sha256s.clone();
    sorted_refs.sort();

    let mut hasher = Sha256::new();
    update_length_prefixed(&mut hasher, &inputs.source_video_sha256);
    hasher.update((sorted_refs.len() as u64).to_le_bytes());
    for r in &sorted_refs {
        update_length_prefixed(&mut hasher, r);
    }
    match &inputs.series_id {
        Some(sid) => {
            hasher.update([1_u8]);
            update_length_prefixed(&mut hasher, sid);
        }
        None => {
            hasher.update([0_u8]);
        }
    }
    update_length_prefixed(&mut hasher, &inputs.source_lang);
    update_length_prefixed(&mut hasher, &inputs.target_lang);
    update_length_prefixed(&mut hasher, &inputs.separate_engine);
    update_length_prefixed(&mut hasher, &inputs.diarize_engine);
    update_length_prefixed(&mut hasher, &inputs.asr_engine);
    update_length_prefixed(&mut hasher, &inputs.tts_engine);
    update_length_prefixed(&mut hasher, inputs.llm_config.backend.as_str());
    update_length_prefixed(&mut hasher, &inputs.llm_config.bible_model);
    update_length_prefixed(&mut hasher, &inputs.llm_config.translate_model);
    if let Some(secs) = inputs.preview_seconds {
        hasher.update([1_u8]);
        hasher.update(secs.to_le_bytes());
    }

    let digest = hasher.finalize();
    hex::encode(&digest[..16])
}

pub fn compute_series_id(
    source_lang: &str,
    target_lang: &str,
    reference_video_sha256s: &[String],
) -> String {
    let mut sorted_refs = reference_video_sha256s.to_vec();
    sorted_refs.sort();

    let mut hasher = Sha256::new();
    update_length_prefixed(&mut hasher, source_lang);
    update_length_prefixed(&mut hasher, target_lang);
    hasher.update((sorted_refs.len() as u64).to_le_bytes());
    for r in &sorted_refs {
        update_length_prefixed(&mut hasher, r);
    }
    let digest = hasher.finalize();
    format!("series_{}", hex::encode(&digest[..8]))
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|source| VoxdubError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|source| VoxdubError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}
