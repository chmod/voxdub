use std::collections::BTreeMap;
use std::fs;

use tempfile::TempDir;
use voxdub_core::{
    AttestationMethod, DagStep, DubJobManifest, JobStore, LlmBackend, LlmJobConfig,
    RightsAttestation, SeriesProfile, StepRecord, StepStatus, atomic_write_json, read_json_file,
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
        series_id: Some("series_sample".to_string()),
        separate_engine: Some("demucs".to_string()),
        diarize_engine: Some("pyannote".to_string()),
        asr_engine: Some("whisperx".to_string()),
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

fn sample_series_profile(series_id: &str, data_dir: &std::path::Path) -> SeriesProfile {
    let dir = data_dir.join("profiles").join(series_id);
    SeriesProfile {
        series_id: series_id.to_string(),
        source_lang: "en".to_string(),
        target_lang: "el".to_string(),
        reference_media_hashes: vec!["hash_1".to_string(), "hash_2".to_string()],
        speaker_bank_path: dir.join("speaker_bank.json").to_string_lossy().into_owned(),
        style_guide_path: dir.join("style_guide.json").to_string_lossy().into_owned(),
        created_at_utc: "2026-12-28T09:00:00Z".to_string(),
    }
}

#[tokio::test]
async fn series_profiles_persist_list_purge_series_and_purge_all() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("voxdub-data");

    {
        let store = JobStore::open(&data_dir).await.unwrap();
        for sid in ["series_beta", "series_alpha"] {
            let p = sample_series_profile(sid, &data_dir);
            let pdir = store.profile_dir(sid);
            fs::create_dir_all(pdir.join("voice_bank")).unwrap();
            fs::write(pdir.join("style_guide.json"), b"{}").unwrap();
            fs::write(pdir.join("voice_bank/clip1.wav"), b"RIFF").unwrap();
            store.upsert_series_profile(&p).await.unwrap();
        }
        store.close().await;
    }

    let store = JobStore::open(&data_dir).await.unwrap();
    let listed = store.list_series_profiles().await.unwrap();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].series_id, "series_alpha");
    assert_eq!(listed[1].series_id, "series_beta");
    assert_eq!(
        store
            .get_series_profile("series_alpha")
            .await
            .unwrap()
            .unwrap()
            .target_lang,
        "el"
    );

    // purge_series removes only series_alpha from disk and DB
    assert!(store.purge_series("series_alpha").await.unwrap());
    assert!(!store.profile_dir("series_alpha").exists());
    assert!(
        store
            .get_series_profile("series_alpha")
            .await
            .unwrap()
            .is_none()
    );
    assert!(store.profile_dir("series_beta").exists());
    assert!(
        store
            .get_series_profile("series_beta")
            .await
            .unwrap()
            .is_some()
    );
    assert!(!store.purge_series("nonexistent_series").await.unwrap());

    // purge_all removes both remaining jobs and remaining series_profiles
    store.upsert_job(&sample_manifest("job_z")).await.unwrap();
    fs::create_dir_all(store.job_dir("job_z")).unwrap();
    let total_purged = store.purge_all().await.unwrap();
    assert_eq!(total_purged, 2);
    assert!(store.list_job_ids().await.unwrap().is_empty());
    assert!(store.list_series_profiles().await.unwrap().is_empty());
    assert!(!store.profile_dir("series_beta").exists());
    assert!(!store.job_dir("job_z").exists());
    store.close().await;
}

#[tokio::test]
async fn invalidate_from_step_resets_target_and_downstream_steps_in_sqlite_and_manifest_on_disk() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("voxdub-data");
    let store = JobStore::open(&data_dir).await.unwrap();

    let job_id = "job_remap";
    let job_dir = store.job_dir(job_id);
    fs::create_dir_all(&job_dir).unwrap();

    let mut manifest = sample_manifest(job_id);
    manifest.current_step = DagStep::Completed;
    for step in DagStep::ORDERED_PIPELINE {
        let rec = StepRecord {
            status: StepStatus::Completed,
            updated_at_utc: "2026-12-28T09:10:00Z".to_string(),
            artifact_paths: vec![format!("/tmp/{}.artifact", step.as_str())],
            error: None,
        };
        manifest.steps.insert(step, rec.clone());
    }
    atomic_write_json(&job_dir.join("dub_job_manifest.json"), &manifest).unwrap();
    store.upsert_job(&manifest).await.unwrap();
    for (step, rec) in &manifest.steps {
        store.record_step(job_id, *step, rec).await.unwrap();
    }

    store
        .invalidate_from_step(job_id, DagStep::Translated)
        .await
        .unwrap();

    // Upstream steps Created..StyleGuideExtracted stay Completed
    for upstream in [
        DagStep::Created,
        DagStep::Attested,
        DagStep::Demuxed,
        DagStep::Separated,
        DagStep::VoiceBanked,
        DagStep::Transcribed,
        DagStep::StyleGuideExtracted,
    ] {
        let rec = store.get_step(job_id, upstream).await.unwrap().unwrap();
        assert_eq!(rec.status, StepStatus::Completed);
        assert!(!rec.artifact_paths.is_empty());
    }

    // Target and downstream steps Translated..Completed reset to Pending
    for downstream in [
        DagStep::Translated,
        DagStep::Synthesized,
        DagStep::MixedAndMuxed,
        DagStep::Completed,
    ] {
        let rec = store.get_step(job_id, downstream).await.unwrap().unwrap();
        assert_eq!(rec.status, StepStatus::Pending);
        assert!(rec.artifact_paths.is_empty());
        assert_eq!(rec.error, None);
    }

    let db_manifest = store.get_job_manifest(job_id).await.unwrap().unwrap();
    assert_eq!(db_manifest.current_step, DagStep::StyleGuideExtracted);
    assert_eq!(
        db_manifest.steps[&DagStep::Translated].status,
        StepStatus::Pending
    );

    let disk_manifest: DubJobManifest =
        read_json_file(&job_dir.join("dub_job_manifest.json")).unwrap();
    assert_eq!(disk_manifest.current_step, DagStep::StyleGuideExtracted);
    assert_eq!(
        disk_manifest.steps[&DagStep::StyleGuideExtracted].status,
        StepStatus::Completed
    );
    assert_eq!(
        disk_manifest.steps[&DagStep::Translated].status,
        StepStatus::Pending
    );
    assert_eq!(
        disk_manifest.steps[&DagStep::Synthesized].status,
        StepStatus::Pending
    );
    assert_eq!(
        disk_manifest.steps[&DagStep::MixedAndMuxed].status,
        StepStatus::Pending
    );
    assert_eq!(
        disk_manifest.steps[&DagStep::Completed].status,
        StepStatus::Pending
    );

    store.close().await;
}
