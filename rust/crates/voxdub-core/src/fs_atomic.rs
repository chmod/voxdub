use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{Result, VoxdubError};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn next_atomic_tmp_path(target: &Path) -> Result<PathBuf> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent).map_err(|source| VoxdubError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| VoxdubError::InvalidInput(format!("invalid target path: {}", target.display())))?;
    let pid = std::process::id();
    let counter = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!("{file_name}.tmp.{pid}.{counter}")))
}

pub fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> Result<()> {
    let tmp_path = next_atomic_tmp_path(target)?;
    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(VoxdubError::Io {
            path: tmp_path,
            source,
        });
    }

    if let Err(source) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(VoxdubError::Io {
            path: target.to_path_buf(),
            source,
        });
    }
    Ok(())
}

pub fn atomic_write_json<T: Serialize>(target: &Path, value: &T) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    atomic_write_bytes(target, &bytes)
}

pub fn read_json_file<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).map_err(|source| VoxdubError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(serde_json::from_slice(&bytes)?)
}
