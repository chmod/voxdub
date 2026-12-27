use std::collections::BTreeMap;
use std::fs;

use tempfile::TempDir;
use voxdub_core::{
    AttestationMethod, DagStep, DubJobManifest, JobStore, LlmBackend, LlmJobConfig,
    RightsAttestation, StepRecord, StepStatus,
};

fn sample_manifest(job_id: &str) -> DubJobManifest {
    let mut steps = BTreeMap::new();
    steps.insert(
        DagStep::Created,
        StepRecord {
            status: StepStatus::Completed,
            updated_at_utc: "2026-12-27T08:00:00Z".to_string(),
            artifact_paths: vec![],
            error: None,
        },
    );

    DubJobManifest {
        job_id: job_id.to_string(),
        source_video_path: "/tmp/en.mp4".to_string(),
        source_video_sha256: "1111".repeat(16),
        reference_video_paths: vec!["/tmp/el.mp4".to_string()],
        reference_video_sha256s: vec!["2222".repeat(16)],
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        tts_engine: "mock".to_string(),
        llm_config: LlmJobConfig {
            backend: LlmBackend::Stub,
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            bible_model: "ilsp/llama-krikri-8b-instruct".to_string(),
            translate_model: "utter-project/eurollm-9b-instruct".to_string(),
        },
        attestation: RightsAttestation {
            attested: true,
            attested_at_utc: "2026-12-27T08:00:00Z".to_string(),
            method: AttestationMethod::CliFlag,
        },
        current_step: DagStep::Created,
        steps,
        output_video_path: "/tmp/out.mp4".to_string(),
    }
}

#[tokio::test]
async fn store_persists_job_and_steps_across_reopen() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("voxdub-data");

    {
        let store = JobStore::open(&data_dir).await.unwrap();
        assert!(data_dir.join("voxdub.db").exists());

        let manifest = sample_manifest("job_alpha");
        store.upsert_job(&manifest).await.unwrap();

        let step_rec = StepRecord {
            status: StepStatus::Completed,
            updated_at_utc: "2026-12-27T08:01:00Z".to_string(),
            artifact_paths: vec!["/tmp/a.wav".to_string(), "/tmp/b.wav".to_string()],
            error: None,
        };
        store
            .record_step("job_alpha", DagStep::Demuxed, &step_rec)
            .await
            .unwrap();
        store.close().await;
    }

    let reopened = JobStore::open(&data_dir).await.unwrap();
    let loaded_manifest = reopened
        .get_job_manifest("job_alpha")
        .await
        .unwrap()
        .expect("job_alpha must exist");
    assert_eq!(loaded_manifest.job_id, "job_alpha");

    let loaded_step = reopened
        .get_step("job_alpha", DagStep::Demuxed)
        .await
        .unwrap()
        .expect("demuxed step must exist");
    assert_eq!(loaded_step.status, StepStatus::Completed);
    assert_eq!(
        loaded_step.artifact_paths,
        vec!["/tmp/a.wav".to_string(), "/tmp/b.wav".to_string()]
    );
    assert_eq!(loaded_step.error, None);
    reopened.close().await;
}

#[tokio::test]
async fn purge_job_deletes_only_targeted_job_directory_and_rows() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("voxdub-data");
    let store = JobStore::open(&data_dir).await.unwrap();

    for job_id in ["job_one", "job_two"] {
        let m = sample_manifest(job_id);
        store.upsert_job(&m).await.unwrap();
        store
            .record_step(
                job_id,
                DagStep::Separated,
                &StepRecord {
                    status: StepStatus::Completed,
                    updated_at_utc: "2026-12-27T08:02:00Z".to_string(),
                    artifact_paths: vec![],
                    error: None,
                },
            )
            .await
            .unwrap();

        let job_dir = store.job_dir(job_id);
        fs::create_dir_all(&job_dir).unwrap();
        fs::write(job_dir.join("stem.wav"), b"fake_wav").unwrap();
    }

    let removed = store.purge_job("job_one").await.unwrap();
    assert!(removed);
    assert!(!store.job_dir("job_one").exists());
    assert!(store.get_job_manifest("job_one").await.unwrap().is_none());
    assert!(
        store
            .get_step("job_one", DagStep::Separated)
            .await
            .unwrap()
            .is_none()
    );

    // job_two remains intact
    assert!(store.job_dir("job_two").join("stem.wav").exists());
    assert!(store.get_job_manifest("job_two").await.unwrap().is_some());
    assert!(
        store
            .get_step("job_two", DagStep::Separated)
            .await
            .unwrap()
            .is_some()
    );

    // Purging nonexistent job returns false cleanly
    assert!(!store.purge_job("nonexistent").await.unwrap());
    store.close().await;
}

#[tokio::test]
async fn purge_all_wipes_all_job_directories_and_db_rows() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("voxdub-data");
    let store = JobStore::open(&data_dir).await.unwrap();

    for job_id in ["job_a", "job_b", "job_c"] {
        store.upsert_job(&sample_manifest(job_id)).await.unwrap();
        let dir = store.job_dir(job_id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("clip.wav"), b"audio").unwrap();
    }

    let purged_count = store.purge_all().await.unwrap();
    assert_eq!(purged_count, 3);
    assert!(store.list_job_ids().await.unwrap().is_empty());
    for job_id in ["job_a", "job_b", "job_c"] {
        assert!(!store.job_dir(job_id).exists());
    }
    store.close().await;
}
