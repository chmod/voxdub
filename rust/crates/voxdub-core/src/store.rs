use std::fs;
use std::path::{Path, PathBuf};

use chrono::Utc;
use sqlx::Row;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePool, SqlitePoolOptions};

use crate::error::{Result, VoxdubError};
use crate::fs_atomic::atomic_write_json;
use crate::models::{DagStep, DubJobManifest, SeriesProfile, StepRecord, StepStatus};

#[derive(Debug, Clone)]
pub struct JobStore {
    data_dir: PathBuf,
    pool: SqlitePool,
}

fn validate_path_segment(id: &str, label: &str) -> Result<()> {
    if id.is_empty()
        || id.contains('/')
        || id.contains('\\')
        || id.contains("..")
        || id == "."
    {
        return Err(VoxdubError::InvalidInput(format!(
            "invalid {label} path segment: {id}"
        )));
    }
    Ok(())
}

fn validate_job_id_segment(job_id: &str) -> Result<()> {
    validate_path_segment(job_id, "job_id")
}

fn validate_series_id_segment(series_id: &str) -> Result<()> {
    validate_path_segment(series_id, "series_id")
}

fn parse_step_status(raw: &str) -> Result<StepStatus> {
    match raw {
        "pending" => Ok(StepStatus::Pending),
        "running" => Ok(StepStatus::Running),
        "completed" => Ok(StepStatus::Completed),
        "failed" => Ok(StepStatus::Failed),
        other => Err(VoxdubError::InvalidInput(format!(
            "unknown step status in database: {other}"
        ))),
    }
}

impl JobStore {
    pub async fn open(data_dir: &Path) -> Result<Self> {
        fs::create_dir_all(data_dir).map_err(|source| VoxdubError::Io {
            path: data_dir.to_path_buf(),
            source,
        })?;
        let jobs_root = data_dir.join("jobs");
        fs::create_dir_all(&jobs_root).map_err(|source| VoxdubError::Io {
            path: jobs_root,
            source,
        })?;
        let profiles_root = data_dir.join("profiles");
        fs::create_dir_all(&profiles_root).map_err(|source| VoxdubError::Io {
            path: profiles_root,
            source,
        })?;

        let db_path = data_dir.join("voxdub.db");
        let opts = SqliteConnectOptions::new()
            .filename(&db_path)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .foreign_keys(true);

        let pool = SqlitePoolOptions::new()
            .max_connections(4)
            .connect_with(opts)
            .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                current_step TEXT NOT NULL,
                manifest_json TEXT NOT NULL,
                attested INTEGER NOT NULL,
                attested_at_utc TEXT NOT NULL,
                attestation_method TEXT NOT NULL,
                output_video_path TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            )
            "#,
        )
        .execute(&pool)
        .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS job_steps (
                job_id TEXT NOT NULL,
                step TEXT NOT NULL,
                status TEXT NOT NULL,
                artifact_paths_json TEXT NOT NULL,
                error TEXT,
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (job_id, step),
                FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
            )
            "#,
        )
        .execute(&pool)
        .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS series_profiles (
                series_id TEXT PRIMARY KEY,
                source_lang TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                profile_json TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            )
            "#,
        )
        .execute(&pool)
        .await?;

        Ok(Self {
            data_dir: data_dir.to_path_buf(),
            pool,
        })
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn job_dir(&self, job_id: &str) -> PathBuf {
        self.data_dir.join("jobs").join(job_id)
    }

    pub fn profile_dir(&self, series_id: &str) -> PathBuf {
        self.data_dir.join("profiles").join(series_id)
    }

    pub async fn close(&self) {
        self.pool.close().await;
    }

    pub async fn upsert_job(&self, manifest: &DubJobManifest) -> Result<()> {
        validate_job_id_segment(&manifest.job_id)?;
        let manifest_json = serde_json::to_string(manifest)?;
        let method_json = serde_json::to_value(manifest.attestation.method)?;
        let method_str = method_json.as_str().unwrap_or("cli_flag");
        let now = Utc::now().to_rfc3339();

        sqlx::query(
            r#"
            INSERT INTO jobs (
                job_id,
                current_step,
                manifest_json,
                attested,
                attested_at_utc,
                attestation_method,
                output_video_path,
                updated_at_utc
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(job_id) DO UPDATE SET
                current_step = excluded.current_step,
                manifest_json = excluded.manifest_json,
                attested = excluded.attested,
                attested_at_utc = excluded.attested_at_utc,
                attestation_method = excluded.attestation_method,
                output_video_path = excluded.output_video_path,
                updated_at_utc = excluded.updated_at_utc
            "#,
        )
        .bind(&manifest.job_id)
        .bind(manifest.current_step.as_str())
        .bind(&manifest_json)
        .bind(if manifest.attestation.attested { 1_i64 } else { 0_i64 })
        .bind(&manifest.attestation.attested_at_utc)
        .bind(method_str)
        .bind(&manifest.output_video_path)
        .bind(&now)
        .execute(&self.pool)
        .await?;

        Ok(())
    }

    pub async fn get_job_manifest(&self, job_id: &str) -> Result<Option<DubJobManifest>> {
        let row = sqlx::query("SELECT manifest_json FROM jobs WHERE job_id = ?1")
            .bind(job_id)
            .fetch_optional(&self.pool)
            .await?;

        match row {
            Some(r) => {
                let raw: String = r.try_get("manifest_json")?;
                let parsed: DubJobManifest = serde_json::from_str(&raw)?;
                Ok(Some(parsed))
            }
            None => Ok(None),
        }
    }

    pub async fn record_step(
        &self,
        job_id: &str,
        step: DagStep,
        record: &StepRecord,
    ) -> Result<()> {
        validate_job_id_segment(job_id)?;
        let artifacts_json = serde_json::to_string(&record.artifact_paths)?;

        sqlx::query(
            r#"
            INSERT INTO job_steps (
                job_id,
                step,
                status,
                artifact_paths_json,
                error,
                updated_at_utc
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
            ON CONFLICT(job_id, step) DO UPDATE SET
                status = excluded.status,
                artifact_paths_json = excluded.artifact_paths_json,
                error = excluded.error,
                updated_at_utc = excluded.updated_at_utc
            "#,
        )
        .bind(job_id)
        .bind(step.as_str())
        .bind(record.status.as_str())
        .bind(&artifacts_json)
        .bind(&record.error)
        .bind(&record.updated_at_utc)
        .execute(&self.pool)
        .await?;

        Ok(())
    }

    pub async fn get_step(&self, job_id: &str, step: DagStep) -> Result<Option<StepRecord>> {
        let row = sqlx::query(
            r#"
            SELECT status, artifact_paths_json, error, updated_at_utc
            FROM job_steps
            WHERE job_id = ?1 AND step = ?2
            "#,
        )
        .bind(job_id)
        .bind(step.as_str())
        .fetch_optional(&self.pool)
        .await?;

        match row {
            Some(r) => {
                let status_str: String = r.try_get("status")?;
                let artifacts_json: String = r.try_get("artifact_paths_json")?;
                let error: Option<String> = r.try_get("error")?;
                let updated_at_utc: String = r.try_get("updated_at_utc")?;
                Ok(Some(StepRecord {
                    status: parse_step_status(&status_str)?,
                    updated_at_utc,
                    artifact_paths: serde_json::from_str(&artifacts_json)?,
                    error,
                }))
            }
            None => Ok(None),
        }
    }

    pub async fn list_job_ids(&self) -> Result<Vec<String>> {
        let rows = sqlx::query("SELECT job_id FROM jobs ORDER BY job_id ASC")
            .fetch_all(&self.pool)
            .await?;
        let mut ids = Vec::with_capacity(rows.len());
        for row in rows {
            ids.push(row.try_get("job_id")?);
        }
        Ok(ids)
    }

    pub async fn upsert_series_profile(&self, profile: &SeriesProfile) -> Result<()> {
        validate_series_id_segment(&profile.series_id)?;
        let profile_json = serde_json::to_string(profile)?;
        let now = Utc::now().to_rfc3339();

        sqlx::query(
            r#"
            INSERT INTO series_profiles (
                series_id,
                source_lang,
                target_lang,
                profile_json,
                updated_at_utc
            ) VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(series_id) DO UPDATE SET
                source_lang = excluded.source_lang,
                target_lang = excluded.target_lang,
                profile_json = excluded.profile_json,
                updated_at_utc = excluded.updated_at_utc
            "#,
        )
        .bind(&profile.series_id)
        .bind(&profile.source_lang)
        .bind(&profile.target_lang)
        .bind(&profile_json)
        .bind(&now)
        .execute(&self.pool)
        .await?;

        Ok(())
    }

    pub async fn get_series_profile(&self, series_id: &str) -> Result<Option<SeriesProfile>> {
        let row = sqlx::query("SELECT profile_json FROM series_profiles WHERE series_id = ?1")
            .bind(series_id)
            .fetch_optional(&self.pool)
            .await?;

        match row {
            Some(r) => {
                let raw: String = r.try_get("profile_json")?;
                let parsed: SeriesProfile = serde_json::from_str(&raw)?;
                Ok(Some(parsed))
            }
            None => Ok(None),
        }
    }

    pub async fn list_series_profiles(&self) -> Result<Vec<SeriesProfile>> {
        let rows = sqlx::query(
            "SELECT profile_json FROM series_profiles ORDER BY series_id ASC",
        )
        .fetch_all(&self.pool)
        .await?;
        let mut profiles = Vec::with_capacity(rows.len());
        for row in rows {
            let raw: String = row.try_get("profile_json")?;
            profiles.push(serde_json::from_str(&raw)?);
        }
        Ok(profiles)
    }

    pub async fn purge_series(&self, series_id: &str) -> Result<bool> {
        validate_series_id_segment(series_id)?;
        let dir = self.profile_dir(series_id);
        let mut existed = false;
        if dir.exists() {
            fs::remove_dir_all(&dir).map_err(|source| VoxdubError::Io {
                path: dir,
                source,
            })?;
            existed = true;
        }

        let res = sqlx::query("DELETE FROM series_profiles WHERE series_id = ?1")
            .bind(series_id)
            .execute(&self.pool)
            .await?;
        if res.rows_affected() > 0 {
            existed = true;
        }
        Ok(existed)
    }

    pub async fn invalidate_from_step(&self, job_id: &str, from_step: DagStep) -> Result<()> {
        validate_job_id_segment(job_id)?;
        let Some(pos) = DagStep::ORDERED_PIPELINE
            .iter()
            .position(|s| *s == from_step)
        else {
            return Err(VoxdubError::InvalidInput(format!(
                "step '{}' is not part of ORDERED_PIPELINE",
                from_step.as_str()
            )));
        };

        let Some(mut manifest) = self.get_job_manifest(job_id).await? else {
            return Err(VoxdubError::InvalidInput(format!(
                "job '{}' does not exist in store",
                job_id
            )));
        };

        let now = Utc::now().to_rfc3339();
        manifest.current_step = if pos > 0 {
            DagStep::ORDERED_PIPELINE[pos - 1]
        } else {
            DagStep::Created
        };
        manifest.steps.remove(&DagStep::Failed);

        for &step in &DagStep::ORDERED_PIPELINE[pos..] {
            let pending_rec = StepRecord {
                status: StepStatus::Pending,
                updated_at_utc: now.clone(),
                artifact_paths: vec![],
                error: None,
            };
            manifest.steps.insert(step, pending_rec.clone());
            self.record_step(job_id, step, &pending_rec).await?;
        }

        let job_dir = self.job_dir(job_id);
        if job_dir.exists() {
            atomic_write_json(&job_dir.join("dub_job_manifest.json"), &manifest)?;
        }
        self.upsert_job(&manifest).await?;
        Ok(())
    }

    pub async fn purge_job(&self, job_id: &str) -> Result<bool> {
        validate_job_id_segment(job_id)?;
        let dir = self.job_dir(job_id);
        let mut existed = false;
        if dir.exists() {
            fs::remove_dir_all(&dir).map_err(|source| VoxdubError::Io {
                path: dir,
                source,
            })?;
            existed = true;
        }

        sqlx::query("DELETE FROM job_steps WHERE job_id = ?1")
            .bind(job_id)
            .execute(&self.pool)
            .await?;
        let res = sqlx::query("DELETE FROM jobs WHERE job_id = ?1")
            .bind(job_id)
            .execute(&self.pool)
            .await?;

        if res.rows_affected() > 0 {
            existed = true;
        }
        Ok(existed)
    }

    pub async fn purge_all(&self) -> Result<u64> {
        let mut job_names = wipe_directory_children(&self.data_dir.join("jobs"))?;
        let mut profile_names = wipe_directory_children(&self.data_dir.join("profiles"))?;

        for id in self.list_job_ids().await? {
            job_names.insert(id);
        }
        for p in self.list_series_profiles().await? {
            profile_names.insert(p.series_id);
        }

        sqlx::query("DELETE FROM job_steps")
            .execute(&self.pool)
            .await?;
        sqlx::query("DELETE FROM jobs").execute(&self.pool).await?;
        sqlx::query("DELETE FROM series_profiles")
            .execute(&self.pool)
            .await?;

        Ok((job_names.len() + profile_names.len()) as u64)
    }
}

fn wipe_directory_children(root: &Path) -> Result<std::collections::BTreeSet<String>> {
    let mut names = std::collections::BTreeSet::new();
    if root.exists() {
        let read_dir = fs::read_dir(root).map_err(|source| VoxdubError::Io {
            path: root.to_path_buf(),
            source,
        })?;
        for entry in read_dir {
            let entry = entry.map_err(|source| VoxdubError::Io {
                path: root.to_path_buf(),
                source,
            })?;
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                names.insert(name.to_string());
            }
            if path.is_dir() {
                fs::remove_dir_all(&path).map_err(|source| VoxdubError::Io {
                    path,
                    source,
                })?;
            } else {
                fs::remove_file(&path).map_err(|source| VoxdubError::Io {
                    path,
                    source,
                })?;
            }
        }
    }
    Ok(names)
}
