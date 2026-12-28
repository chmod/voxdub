use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use chrono::Utc;
use clap::{ArgGroup, Args, Parser, Subcommand, ValueEnum};
use voxdub_client::SidecarProcessManager;
use voxdub_core::{
    AttestationMethod, DagStep, DubJobRequest, DubOrchestrator, HealthResponse, JobStore,
    LlmBackend, LlmJobConfig, MAPPING_USER_OVERRIDE_FILE, MapAction, MappingTable,
    PostTranscribeContext, ProgressEvent, ProgressPhase, RightsAttestation,
    SeriesProfileBuildRequest, SidecarApi, SpeakerBank, SpeakerMapEntry, StepStatus,
    TranscriptSegment, VoxdubError, atomic_write_json, compute_series_id, cosine_similarity,
    load_valid_cached_series_profile, rank_source_clusters_by_duration, read_json_file,
    sha256_file,
};
use voxdub_media::FfmpegMediaEngine;

#[derive(Debug, Parser)]
#[command(
    name = "voxdub",
    version,
    about = "Local-first BYO-media cartoon dubbing orchestrator"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Dubbing job commands
    Dub {
        #[command(subcommand)]
        action: DubAction,
    },
    /// Reusable series voice-bank and style-guide profile commands
    Profile {
        #[command(subcommand)]
        action: ProfileAction,
    },
    /// Inspect and override source-to-target character speaker mappings
    Map {
        #[command(subcommand)]
        action: MapCommand,
    },
    /// Purge cached job stems, series profiles, voice banks, manifests, and SQLite records
    Purge(PurgeArgs),
}

#[derive(Debug, Subcommand)]
enum DubAction {
    /// Execute or resume a local cartoon dubbing job
    Run(Box<DubRunArgs>),
}

#[derive(Debug, Subcommand)]
enum ProfileAction {
    /// Build and cache a reusable SeriesProfile (voice bank + editable style_guide.json)
    Build(Box<ProfileBuildArgs>),
    /// List cached SeriesProfiles in the local data directory
    List(ProfileListArgs),
}

#[derive(Debug, Subcommand)]
enum MapCommand {
    /// Show detected source speaker clusters, sample lines, cosine scores, and mapped voices
    Show(MapShowArgs),
    /// Override speaker mappings for a job and invalidate downstream translation/synthesis steps
    Set(MapSetArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SeparateEngineArg {
    #[value(name = "demucs")]
    Demucs,
    #[value(name = "dsp-stub", alias = "dsp_stub")]
    DspStub,
}

impl SeparateEngineArg {
    fn as_str(self) -> &'static str {
        match self {
            SeparateEngineArg::Demucs => "demucs",
            SeparateEngineArg::DspStub => "dsp_stub",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DiarizeEngineArg {
    #[value(name = "pyannote")]
    Pyannote,
    #[value(name = "vad-stub", alias = "vad_stub")]
    VadStub,
}

impl DiarizeEngineArg {
    fn as_str(self) -> &'static str {
        match self {
            DiarizeEngineArg::Pyannote => "pyannote",
            DiarizeEngineArg::VadStub => "vad_stub",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum AsrEngineArg {
    #[value(name = "whisperx")]
    Whisperx,
    #[value(name = "vad-stub", alias = "vad_stub")]
    VadStub,
}

impl AsrEngineArg {
    fn as_str(self) -> &'static str {
        match self {
            AsrEngineArg::Whisperx => "whisperx",
            AsrEngineArg::VadStub => "vad_stub",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TtsEngineArg {
    #[value(name = "chatterbox")]
    Chatterbox,
    #[value(name = "zonos")]
    Zonos,
    #[value(name = "moss_tts", alias = "moss-tts")]
    MossTts,
    #[value(name = "mock")]
    Mock,
}

impl TtsEngineArg {
    fn as_str(self) -> &'static str {
        match self {
            TtsEngineArg::Chatterbox => "chatterbox",
            TtsEngineArg::Zonos => "zonos",
            TtsEngineArg::MossTts => "moss_tts",
            TtsEngineArg::Mock => "mock",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum LlmBackendArg {
    #[value(name = "openai-compat")]
    OpenaiCompat,
    #[value(name = "stub")]
    Stub,
}

impl From<LlmBackendArg> for LlmBackend {
    fn from(value: LlmBackendArg) -> Self {
        match value {
            LlmBackendArg::Stub => LlmBackend::Stub,
            LlmBackendArg::OpenaiCompat => LlmBackend::OpenaiCompat,
        }
    }
}

#[derive(Debug, Args)]
struct DubRunArgs {
    /// Path to source cartoon video
    #[arg(long, required = true)]
    source: PathBuf,

    /// One or more target-language reference cartoon videos from the same series
    #[arg(long, num_args = 1..)]
    refs: Vec<PathBuf>,

    /// Pre-built or explicit reusable series_id from `voxdub profile`
    #[arg(long)]
    series: Option<String>,

    /// Source ISO 639-1 language code
    #[arg(long, default_value = "en")]
    source_lang: String,

    /// Target ISO 639-1 language code
    #[arg(long, default_value = "el")]
    target_lang: String,

    /// Output dubbed media path (.mp4 video, or audio-only .mp3 / .wav preview)
    #[arg(short = 'o', long, required = true)]
    output: PathBuf,

    /// Optional preview duration window in seconds (translates, synthesizes, and mixes only 0..N seconds)
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    preview_seconds: Option<u64>,

    /// Stem separation engine
    #[arg(long, value_enum, default_value = "demucs")]
    separate_engine: SeparateEngineArg,

    /// Speaker diarization and voice-banking engine
    #[arg(long, value_enum, default_value = "pyannote")]
    diarize_engine: DiarizeEngineArg,

    /// Word-aligned speech transcription engine
    #[arg(long, value_enum, default_value = "whisperx")]
    asr_engine: AsrEngineArg,

    /// Zero-shot TTS engine
    #[arg(long, value_enum, default_value = "chatterbox")]
    tts_engine: TtsEngineArg,

    /// LLM adapter backend for style guide extraction and translation
    #[arg(long, value_enum, default_value = "openai-compat")]
    llm_backend: LlmBackendArg,

    /// Base URL for OpenAI-compatible local/remote LLM server
    #[arg(long, default_value = "http://127.0.0.1:11434/v1")]
    llm_base_url: String,

    /// Model identifier for series style guide extraction
    #[arg(long, default_value = "ilsp/llama-krikri-8b-instruct")]
    bible_model: String,

    /// Model identifier for duration-constrained translation
    #[arg(long, default_value = "ilsp/llama-krikri-8b-instruct")]
    translate_model: String,

    /// Pause interactively after transcription to review/override speaker mappings
    #[arg(long, default_value_t = false)]
    interactive_map: bool,

    /// Local data directory for SQLite ledger and content-addressed job artifacts
    #[arg(long, default_value = "./.voxdub-data")]
    data_dir: PathBuf,

    /// Path to Python sidecar directory (auto-detected if omitted)
    #[arg(long)]
    sidecar_dir: Option<PathBuf>,

    /// Attach to an already-running local sidecar URL (http://127.0.0.1:<port>)
    #[arg(long)]
    sidecar_url: Option<String>,

    /// Explicitly attest media usage rights and voice-cloning consent
    #[arg(long, default_value_t = false)]
    attest_rights: bool,
}

#[derive(Debug, Args)]
struct ProfileBuildArgs {
    /// One or more target-language reference cartoon videos from the series
    #[arg(long, required = true, num_args = 1..)]
    refs: Vec<PathBuf>,

    /// Optional explicit series_id override (defaults to content-addressed series hash)
    #[arg(long)]
    series: Option<String>,

    /// Source ISO 639-1 language code
    #[arg(long, default_value = "en")]
    source_lang: String,

    /// Target ISO 639-1 language code
    #[arg(long, default_value = "el")]
    target_lang: String,

    /// Stem separation engine
    #[arg(long, value_enum, default_value = "demucs")]
    separate_engine: SeparateEngineArg,

    /// Speaker diarization and voice-banking engine
    #[arg(long, value_enum, default_value = "pyannote")]
    diarize_engine: DiarizeEngineArg,

    /// Speech transcription engine for reference dialogue sampling
    #[arg(long, value_enum, default_value = "whisperx")]
    asr_engine: AsrEngineArg,

    /// LLM adapter backend for style guide extraction
    #[arg(long, value_enum, default_value = "openai-compat")]
    llm_backend: LlmBackendArg,

    /// Base URL for OpenAI-compatible local/remote LLM server
    #[arg(long, default_value = "http://127.0.0.1:11434/v1")]
    llm_base_url: String,

    /// Model identifier for series style guide extraction
    #[arg(long, default_value = "ilsp/llama-krikri-8b-instruct")]
    bible_model: String,

    /// Local data directory for SQLite ledger and profiles/
    #[arg(long, default_value = "./.voxdub-data")]
    data_dir: PathBuf,

    /// Path to Python sidecar directory (auto-detected if omitted)
    #[arg(long)]
    sidecar_dir: Option<PathBuf>,

    /// Attach to an already-running local sidecar URL (http://127.0.0.1:<port>)
    #[arg(long)]
    sidecar_url: Option<String>,

    /// Explicitly attest media usage rights and voice-cloning consent
    #[arg(long, default_value_t = false)]
    attest_rights: bool,
}

#[derive(Debug, Args)]
struct ProfileListArgs {
    /// Local data directory containing voxdub.db and profiles/
    #[arg(long, default_value = "./.voxdub-data")]
    data_dir: PathBuf,
}

#[derive(Debug, Args)]
struct MapShowArgs {
    /// Target job_id to inspect
    #[arg(long, required = true)]
    job: String,

    /// Local data directory containing voxdub.db and jobs/
    #[arg(long, default_value = "./.voxdub-data")]
    data_dir: PathBuf,
}

#[derive(Debug, Args)]
struct MapSetArgs {
    /// Target job_id to remap
    #[arg(long, required = true)]
    job: String,

    /// Assign source speaker cluster to target SpeakerBank voice (e.g. SRC_SPK_01=EL_CHAR_02)
    #[arg(long, num_args = 1..)]
    assign: Vec<String>,

    /// Skip source speaker cluster as non-dialogue SFX (e.g. SRC_SPK_03)
    #[arg(long, num_args = 1..)]
    skip: Vec<String>,

    /// Local data directory containing voxdub.db and jobs/
    #[arg(long, default_value = "./.voxdub-data")]
    data_dir: PathBuf,
}

#[derive(Debug, Args)]
#[command(group(
    ArgGroup::new("purge_target")
        .required(true)
        .multiple(false)
        .args(["all", "job", "series"])
))]
struct PurgeArgs {
    /// Purge all cached jobs, series profiles, audio stems, voice banks, and SQLite records
    #[arg(long)]
    all: bool,

    /// Purge a specific content-addressed job_id
    #[arg(long)]
    job: Option<String>,

    /// Purge a specific cached series_id profile
    #[arg(long)]
    series: Option<String>,

    /// Local data directory containing voxdub.db, jobs/, and profiles/
    #[arg(long, default_value = "./.voxdub-data")]
    data_dir: PathBuf,
}

fn absolutize_path(path: &Path) -> anyhow::Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()
            .context("failed to determine current working directory")?
            .join(path))
    }
}

fn resolve_existing_media_path(path: &Path, label: &str) -> anyhow::Result<PathBuf> {
    if !path.exists() {
        bail!("{label} file does not exist: {}", path.display());
    }
    path.canonicalize()
        .with_context(|| format!("failed to canonicalize {label} path: {}", path.display()))
}

fn detect_sidecar_dir(explicit: Option<&Path>) -> anyhow::Result<PathBuf> {
    if let Some(dir) = explicit {
        let abs = absolutize_path(dir)?;
        if abs.join("pyproject.toml").exists() || abs.exists() {
            return Ok(abs);
        }
        bail!("specified --sidecar-dir does not exist: {}", abs.display());
    }

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join("sidecar");
            if candidate.join("pyproject.toml").exists() {
                return Ok(candidate);
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join("sidecar");
            if candidate.join("pyproject.toml").exists() {
                return Ok(candidate);
            }
        }
    }

    bail!(
        "could not auto-detect Python sidecar directory; pass --sidecar-dir <DIR> or --sidecar-url http://127.0.0.1:<port>"
    )
}

fn obtain_rights_attestation(cli_flag: bool) -> anyhow::Result<RightsAttestation> {
    if cli_flag {
        return Ok(RightsAttestation {
            attested: true,
            attested_at_utc: Utc::now().to_rfc3339(),
            method: AttestationMethod::CliFlag,
        });
    }

    let stdin = io::stdin();
    if !stdin.is_terminal() {
        bail!(
            "Compliance error: media usage rights and voice-cloning consent attestation is mandatory.\n\
             Non-interactive stdin detected without `--attest-rights`.\n\
             Re-run interactively to confirm consent, or pass `--attest-rights` if you hold the required rights and permissions."
        );
    }

    eprint!(
        "Rights & Voice-Cloning Attestation:\n\
         Do you attest that you hold lawful rights to process these input videos and consent to local synthetic voice localization? Type 'yes' to continue: "
    );
    io::stderr().flush().ok();

    let mut line = String::new();
    stdin
        .read_line(&mut line)
        .context("failed to read attestation response from terminal")?;

    if line.trim().eq_ignore_ascii_case("yes") {
        Ok(RightsAttestation {
            attested: true,
            attested_at_utc: Utc::now().to_rfc3339(),
            method: AttestationMethod::InteractivePrompt,
        })
    } else {
        bail!("Rights attestation declined; aborting without processing media.")
    }
}

async fn connect_or_spawn_sidecar(
    sidecar_url: Option<&str>,
    sidecar_dir: Option<&Path>,
) -> anyhow::Result<SidecarProcessManager> {
    if let Some(url) = sidecar_url {
        eprintln!("[voxdub] Attaching to running sidecar at {url}...");
        SidecarProcessManager::attach(url, Duration::from_secs(10))
            .await
            .with_context(|| format!("failed to attach to sidecar at {url}"))
    } else {
        let dir = detect_sidecar_dir(sidecar_dir)?;
        eprintln!(
            "[voxdub] Starting local Python ML sidecar ({})...",
            dir.display()
        );
        SidecarProcessManager::spawn(&dir, Duration::from_secs(45))
            .await
            .with_context(|| format!("failed to spawn Python sidecar from {}", dir.display()))
    }
}

fn enforce_hf_token_preflight(health: &HealthResponse, needs_hf_token: bool) -> anyhow::Result<()> {
    if !needs_hf_token || health.available_diarize_engines.is_empty() || health.hf_token_configured
    {
        return Ok(());
    }
    bail!(
        "Pre-flight check failed: HuggingFace authentication token (HF_TOKEN) is not configured, \
         which is required for gated pyannote speaker diarization models (failing fast before running Demucs).\n\
         Step 1: Accept the gated model user conditions on HuggingFace:\n\
           - https://huggingface.co/pyannote/speaker-diarization-3.1\n\
           - https://huggingface.co/pyannote/segmentation-3.0\n\
         Step 2: Export your HuggingFace token in your shell (or run `huggingface-cli login`):\n\
           export HF_TOKEN=hf_...\n\
         (Tip: For offline stub testing without HuggingFace models, pass `--diarize-engine vad-stub --asr-engine vad-stub`.)"
    );
}

fn print_progress_event(ev: ProgressEvent) {
    let prefix = format!("[voxdub {:>2}/{}]", ev.step_index, ev.total_steps);
    match ev.phase {
        ProgressPhase::CachedSkip => eprintln!("{prefix} SKIP  {}", ev.message),
        ProgressPhase::Started => eprintln!("{prefix} START {}", ev.message),
        ProgressPhase::Detail => eprintln!("{prefix}   ->  {}", ev.message),
        ProgressPhase::Completed => eprintln!("{prefix} DONE  {}", ev.message),
    }
    let _ = io::stderr().flush();
}

fn format_speaker_mapping_report(
    job_id: &str,
    source_segments: &[TranscriptSegment],
    source_centroids: &BTreeMap<String, Vec<f32>>,
    speaker_bank: &SpeakerBank,
    mapping: &MappingTable,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("Speaker Mapping for job {job_id}:\n"));
    out.push_str(
        "  CLUSTER       LINES   DURATION    MAPPED_TO     COSINE   SAMPLE_SOURCE_LINES\n",
    );

    let ranked = rank_source_clusters_by_duration(source_segments);
    let mut printed = BTreeSet::new();

    let mut ordered_clusters: Vec<(String, u64)> = ranked;
    for entry in &mapping.entries {
        if !ordered_clusters
            .iter()
            .any(|(c, _)| c == &entry.source_speaker_cluster)
        {
            ordered_clusters.push((entry.source_speaker_cluster.clone(), 0));
        }
    }

    for (cluster, dur_ms) in ordered_clusters {
        if !printed.insert(cluster.clone()) {
            continue;
        }
        let segs_for_cluster: Vec<&TranscriptSegment> = source_segments
            .iter()
            .filter(|s| s.source_speaker_cluster == cluster)
            .collect();
        let line_count = segs_for_cluster.len();
        let secs = (dur_ms as f64) / 1000.0;

        let map_entry = mapping
            .entries
            .iter()
            .find(|e| e.source_speaker_cluster == cluster);
        let mapped_str = match map_entry {
            Some(SpeakerMapEntry {
                action: MapAction::SkipSfx,
                ..
            }) => "SKIP_SFX".to_string(),
            Some(SpeakerMapEntry {
                action: MapAction::Map,
                target_speaker_id: Some(tid),
                ..
            }) => tid.clone(),
            _ => "UNMAPPED".to_string(),
        };

        let cos_str = if let Some(src_vec) = source_centroids.get(&cluster) {
            let target_score = map_entry
                .and_then(|e| e.target_speaker_id.as_deref())
                .and_then(|tid| speaker_bank.characters.iter().find(|c| c.speaker_id == tid))
                .and_then(|ch| ch.embedding_centroid.as_deref())
                .and_then(|cvec| cosine_similarity(src_vec, cvec));
            match target_score {
                Some(score) => format!("{score:.3}"),
                None => "n/a".to_string(),
            }
        } else {
            "n/a".to_string()
        };

        let samples: Vec<String> = segs_for_cluster
            .iter()
            .take(2)
            .map(|s| {
                let trimmed = s.source_text.trim();
                let snippet: String = trimmed.chars().take(42).collect();
                format!("\"{snippet}\"")
            })
            .collect();
        let sample_joined = if samples.is_empty() {
            "(no lines)".to_string()
        } else {
            samples.join(" | ")
        };

        out.push_str(&format!(
            "  {:<12}  {:>5}   {:>6.1}s     {:<12}  {:<7}  {}\n",
            cluster, line_count, secs, mapped_str, cos_str, sample_joined
        ));
    }

    out.push_str("\nAvailable SpeakerBank Voices (preview with `afplay <path>`):\n");
    for ch in &speaker_bank.characters {
        let label = match &ch.display_name {
            Some(name) if !name.trim().is_empty() => format!("{} ({})", ch.speaker_id, name),
            _ => ch.speaker_id.clone(),
        };
        out.push_str(&format!("  - {label}:\n"));
        for clip in &ch.clips {
            out.push_str(&format!(
                "      [{:?}, {:.1}s] afplay \"{}\"\n",
                clip.emotion,
                (clip.duration_ms as f64) / 1000.0,
                clip.wav_path
            ));
        }
    }
    out
}

fn apply_mapping_mutations(
    base: &MappingTable,
    bank: &SpeakerBank,
    assign_specs: &[String],
    skip_clusters: &[String],
) -> anyhow::Result<MappingTable> {
    if assign_specs.is_empty() && skip_clusters.is_empty() {
        bail!("provide at least one `--assign SRC_SPK_XX=CHAR_YY` or `--skip SRC_SPK_XX`");
    }

    let valid_targets: BTreeSet<&str> = bank
        .characters
        .iter()
        .map(|c| c.speaker_id.as_str())
        .collect();
    let valid_list: Vec<&str> = valid_targets.iter().copied().collect();

    let mut parsed_assigns: Vec<(String, String)> = Vec::with_capacity(assign_specs.len());
    let mut touched = BTreeSet::new();

    for spec in assign_specs {
        let Some((raw_src, raw_target)) = spec.split_once('=') else {
            bail!(
                "invalid --assign '{spec}': expected SRC_SPK_XX=TARGET_CHAR_YY (e.g. SRC_SPK_01=EL_CHAR_02)"
            );
        };
        let src = raw_src.trim();
        let target = raw_target.trim();
        if src.is_empty() || target.is_empty() {
            bail!("invalid --assign '{spec}': source cluster and target speaker_id must be non-empty");
        }
        if !valid_targets.contains(target) {
            bail!(
                "target speaker_id '{target}' does not exist in SpeakerBank (available: {:?})",
                valid_list
            );
        }
        if !touched.insert(src.to_string()) {
            bail!("duplicate mapping specification for source cluster '{src}'");
        }
        parsed_assigns.push((src.to_string(), target.to_string()));
    }

    let mut parsed_skips: Vec<String> = Vec::with_capacity(skip_clusters.len());
    for raw_skip in skip_clusters {
        let src = raw_skip.trim();
        if src.is_empty() {
            bail!("--skip cluster name cannot be empty");
        }
        if !touched.insert(src.to_string()) {
            bail!("conflicting or duplicate mapping specification for source cluster '{src}'");
        }
        parsed_skips.push(src.to_string());
    }

    let mut updated = base.clone();
    for (src, target) in parsed_assigns {
        if let Some(entry) = updated
            .entries
            .iter_mut()
            .find(|e| e.source_speaker_cluster == src)
        {
            entry.action = MapAction::Map;
            entry.target_speaker_id = Some(target);
        } else {
            updated.entries.push(SpeakerMapEntry {
                source_speaker_cluster: src,
                action: MapAction::Map,
                target_speaker_id: Some(target),
            });
        }
    }

    for src in parsed_skips {
        if let Some(entry) = updated
            .entries
            .iter_mut()
            .find(|e| e.source_speaker_cluster == src)
        {
            entry.action = MapAction::SkipSfx;
            entry.target_speaker_id = None;
        } else {
            updated.entries.push(SpeakerMapEntry {
                source_speaker_cluster: src,
                action: MapAction::SkipSfx,
                target_speaker_id: None,
            });
        }
    }

    Ok(updated)
}

fn parse_interactive_override_line(
    line: &str,
    base: &MappingTable,
    bank: &SpeakerBank,
) -> anyhow::Result<Option<MappingTable>> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let mut assigns = Vec::new();
    let mut skips = Vec::new();
    for token in trimmed.split(|c: char| c.is_whitespace() || c == ',') {
        let tok = token.trim();
        if tok.is_empty() {
            continue;
        }
        let Some((src, rhs)) = tok.split_once('=') else {
            bail!(
                "invalid override token '{tok}': expected SRC_SPK_XX=CHAR_YY or SRC_SPK_XX=skip"
            );
        };
        let src_clean = src.trim();
        let rhs_clean = rhs.trim();
        if rhs_clean.eq_ignore_ascii_case("skip") || rhs_clean.eq_ignore_ascii_case("skip_sfx") {
            skips.push(src_clean.to_string());
        } else {
            assigns.push(format!("{src_clean}={rhs_clean}"));
        }
    }

    if assigns.is_empty() && skips.is_empty() {
        return Ok(None);
    }
    let updated = apply_mapping_mutations(base, bank, &assigns, &skips)?;
    Ok(Some(updated))
}

async fn execute_dub_run(args: DubRunArgs) -> anyhow::Result<()> {
    if args.refs.is_empty() && args.series.is_none() {
        bail!("either `--refs <VIDEO>...` or `--series <SERIES_ID>` must be provided");
    }

    let attestation = obtain_rights_attestation(args.attest_rights)?;

    let source_video_path = resolve_existing_media_path(&args.source, "--source")?;
    let mut reference_video_paths = Vec::with_capacity(args.refs.len());
    for r in &args.refs {
        reference_video_paths.push(resolve_existing_media_path(r, "--refs")?);
    }
    let output_video_path = absolutize_path(&args.output)?;
    let data_dir = absolutize_path(&args.data_dir)?;

    let store = JobStore::open(&data_dir)
        .await
        .with_context(|| format!("failed to open SQLite job ledger in {}", data_dir.display()))?;

    let mut sidecar_mgr =
        connect_or_spawn_sidecar(args.sidecar_url.as_deref(), args.sidecar_dir.as_deref()).await?;

    let health_check: anyhow::Result<()> = async {
        if let Ok(health) = sidecar_mgr.client().health().await {
            eprintln!(
                "[voxdub] Sidecar healthy at {} (device: {}, separate: {}, diarize: {}, asr: {}, tts: {})",
                sidecar_mgr.base_url(),
                health.device,
                args.separate_engine.as_str(),
                args.diarize_engine.as_str(),
                args.asr_engine.as_str(),
                args.tts_engine.as_str()
            );

            let profile_cached = if let Some(sid) = &args.series {
                load_valid_cached_series_profile(&store, sid)
                    .await?
                    .is_some()
            } else if !reference_video_paths.is_empty() {
                let mut ref_shas = Vec::with_capacity(reference_video_paths.len());
                for p in &reference_video_paths {
                    ref_shas.push(sha256_file(p)?);
                }
                let sid = compute_series_id(&args.source_lang, &args.target_lang, &ref_shas);
                load_valid_cached_series_profile(&store, &sid)
                    .await?
                    .is_some()
            } else {
                false
            };

            let transcript_cached = if args.asr_engine.as_str() == "whisperx" {
                let src_sha = sha256_file(&source_video_path)?;
                let mut found = false;
                for jid in store.list_job_ids().await? {
                    if let Some(m) = store.get_job_manifest(&jid).await?
                        && m.source_video_sha256 == src_sha
                        && m.source_lang == args.source_lang
                        && m.separate_engine.as_deref() == Some(args.separate_engine.as_str())
                        && m.asr_engine.as_deref() == Some("whisperx")
                        && let Some(rec) = store.get_step(&jid, DagStep::Transcribed).await?
                        && rec.status == StepStatus::Completed
                        && store.job_dir(&jid).join("source_segments.json").is_file()
                    {
                        found = true;
                        break;
                    }
                }
                found
            } else {
                false
            };

            let needs_hf_token = (args.diarize_engine.as_str() == "pyannote" && !profile_cached)
                || (args.asr_engine.as_str() == "whisperx" && !transcript_cached);
            enforce_hf_token_preflight(&health, needs_hf_token)?;
        }
        Ok(())
    }
    .await;

    if let Err(err) = health_check {
        let _ = sidecar_mgr.shutdown().await;
        store.close().await;
        return Err(err);
    }

    if let Some(secs) = args.preview_seconds {
        eprintln!(
            "[voxdub] Preparing {secs}s preview dubbing job (1 source video, {} reference video(s), series: {}, output: {})...",
            reference_video_paths.len(),
            args.series.as_deref().unwrap_or("auto"),
            output_video_path.display()
        );
    } else {
        eprintln!(
            "[voxdub] Preparing dubbing job (1 source video, {} reference video(s), series: {})...",
            reference_video_paths.len(),
            args.series.as_deref().unwrap_or("auto")
        );
    }

    let media = FfmpegMediaEngine::default();
    let mut orchestrator = DubOrchestrator::new(store.clone(), &media, sidecar_mgr.client())
        .with_progress(print_progress_event);

    if args.interactive_map {
        orchestrator = orchestrator.with_post_transcribe_hook(|ctx: PostTranscribeContext<'_>| {
            let report = format_speaker_mapping_report(
                ctx.job_id,
                ctx.source_segments,
                ctx.source_centroids,
                ctx.speaker_bank,
                &ctx.mapping,
            );
            eprintln!("\n{report}");
            eprint!(
                "Interactive Speaker Map — enter overrides (e.g. `SRC_SPK_01=EL_CHAR_02 SRC_SPK_03=skip`) or press Enter to accept: "
            );
            let _ = io::stderr().flush();

            let stdin = io::stdin();
            let mut line = String::new();
            let bytes_read = stdin
                .lock()
                .read_line(&mut line)
                .map_err(|e| VoxdubError::InvalidInput(format!("failed reading stdin: {e}")))?;
            if bytes_read == 0 {
                eprintln!();
                return Ok(None);
            }
            parse_interactive_override_line(&line, &ctx.mapping, ctx.speaker_bank)
                .map_err(|e| VoxdubError::InvalidInput(e.to_string()))
        });
    }

    let req = DubJobRequest {
        source_video_path,
        reference_video_paths,
        series_id: args.series,
        source_lang: args.source_lang,
        target_lang: args.target_lang,
        separate_engine: args.separate_engine.as_str().to_string(),
        diarize_engine: args.diarize_engine.as_str().to_string(),
        asr_engine: args.asr_engine.as_str().to_string(),
        tts_engine: args.tts_engine.as_str().to_string(),
        llm_config: LlmJobConfig {
            backend: args.llm_backend.into(),
            base_url: args.llm_base_url,
            bible_model: args.bible_model,
            translate_model: args.translate_model,
        },
        attestation,
        preview_seconds: args.preview_seconds,
        output_video_path,
    };

    let run_result = tokio::select! {
        res = orchestrator.run(req) => res,
        _ = tokio::signal::ctrl_c() => {
            eprintln!("\n[voxdub] Interrupted (Ctrl+C) — shutting down Python sidecar cleanly...");
            Err(VoxdubError::InvalidInput("interrupted by Ctrl+C".to_string()))
        }
    };
    drop(orchestrator);
    let _ = sidecar_mgr.shutdown().await;
    store.close().await;

    let manifest = run_result.map_err(|e| anyhow!("{e}"))?;
    println!(
        "Completed dubbing job {} (series: {}) -> {}",
        manifest.job_id,
        manifest.series_id.as_deref().unwrap_or("n/a"),
        manifest.output_video_path
    );
    Ok(())
}

async fn execute_profile_build(args: ProfileBuildArgs) -> anyhow::Result<()> {
    let attestation = obtain_rights_attestation(args.attest_rights)?;

    let mut reference_video_paths = Vec::with_capacity(args.refs.len());
    for r in &args.refs {
        reference_video_paths.push(resolve_existing_media_path(r, "--refs")?);
    }
    let data_dir = absolutize_path(&args.data_dir)?;

    let store = JobStore::open(&data_dir)
        .await
        .with_context(|| format!("failed to open SQLite job ledger in {}", data_dir.display()))?;

    let mut sidecar_mgr =
        connect_or_spawn_sidecar(args.sidecar_url.as_deref(), args.sidecar_dir.as_deref()).await?;

    if let Ok(health) = sidecar_mgr.client().health().await {
        eprintln!(
            "[voxdub] Sidecar healthy at {} (device: {}, separate: {}, diarize: {}, asr: {})",
            sidecar_mgr.base_url(),
            health.device,
            args.separate_engine.as_str(),
            args.diarize_engine.as_str(),
            args.asr_engine.as_str()
        );
        if let Err(err) =
            enforce_hf_token_preflight(&health, args.diarize_engine.as_str() == "pyannote")
        {
            let _ = sidecar_mgr.shutdown().await;
            store.close().await;
            return Err(err);
        }
    }

    let media = FfmpegMediaEngine::default();
    let orchestrator = DubOrchestrator::new(store.clone(), &media, sidecar_mgr.client())
        .with_progress(print_progress_event);

    let req = SeriesProfileBuildRequest {
        series_id: args.series,
        reference_video_paths,
        source_lang: args.source_lang,
        target_lang: args.target_lang,
        separate_engine: args.separate_engine.as_str().to_string(),
        diarize_engine: args.diarize_engine.as_str().to_string(),
        asr_engine: args.asr_engine.as_str().to_string(),
        llm_config: LlmJobConfig {
            backend: args.llm_backend.into(),
            base_url: args.llm_base_url,
            bible_model: args.bible_model.clone(),
            translate_model: args.bible_model,
        },
        attestation,
    };

    let build_res = tokio::select! {
        res = orchestrator.build_series_profile(req) => res,
        _ = tokio::signal::ctrl_c() => {
            eprintln!("\n[voxdub] Interrupted (Ctrl+C) — shutting down Python sidecar cleanly...");
            Err(VoxdubError::InvalidInput("interrupted by Ctrl+C".to_string()))
        }
    };
    drop(orchestrator);
    let _ = sidecar_mgr.shutdown().await;
    store.close().await;

    let profile = build_res.map_err(|e| anyhow!("{e}"))?;
    let bank: SpeakerBank = read_json_file(Path::new(&profile.speaker_bank_path))?;
    let char_count = bank.characters.len();
    let clip_count: usize = bank.characters.iter().map(|c| c.clips.len()).sum();

    println!(
        "Built series profile {} ({} -> {})\n  Characters: {} ({} reference clip(s))\n  Speaker bank: {}\n  Editable style guide: {}",
        profile.series_id,
        profile.source_lang,
        profile.target_lang,
        char_count,
        clip_count,
        profile.speaker_bank_path,
        profile.style_guide_path
    );
    Ok(())
}

async fn execute_profile_list(args: ProfileListArgs) -> anyhow::Result<()> {
    let data_dir = absolutize_path(&args.data_dir)?;
    let store = JobStore::open(&data_dir)
        .await
        .with_context(|| format!("failed to open SQLite job ledger in {}", data_dir.display()))?;
    let profiles = store.list_series_profiles().await?;
    store.close().await;

    if profiles.is_empty() {
        println!("No series profiles cached in {}", data_dir.display());
        return Ok(());
    }

    for p in profiles {
        let char_count = read_json_file::<SpeakerBank>(Path::new(&p.speaker_bank_path))
            .map(|b| b.characters.len())
            .unwrap_or(0);
        println!(
            "{}  {} -> {}  characters={}  style_guide={}",
            p.series_id, p.source_lang, p.target_lang, char_count, p.style_guide_path
        );
    }
    Ok(())
}

async fn execute_map_show(args: MapShowArgs) -> anyhow::Result<()> {
    let data_dir = absolutize_path(&args.data_dir)?;
    let store = JobStore::open(&data_dir)
        .await
        .with_context(|| format!("failed to open SQLite job ledger in {}", data_dir.display()))?;
    let job_dir = store.job_dir(&args.job);
    if store.get_job_manifest(&args.job).await?.is_none() && !job_dir.exists() {
        store.close().await;
        bail!(
            "job '{}' was not found in {}",
            args.job,
            data_dir.display()
        );
    }
    store.close().await;

    let source_segments: Vec<TranscriptSegment> =
        read_json_file(&job_dir.join("source_segments.json")).with_context(|| {
            format!(
                "missing source_segments.json for job '{}' (has transcription completed?)",
                args.job
            )
        })?;
    let speaker_bank: SpeakerBank =
        read_json_file(&job_dir.join("speaker_bank.json")).with_context(|| {
            format!(
                "missing speaker_bank.json for job '{}' (has voice banking completed?)",
                args.job
            )
        })?;
    let mapping: MappingTable =
        read_json_file(&job_dir.join("mapping_table.json")).with_context(|| {
            format!(
                "missing mapping_table.json for job '{}' (has transcription completed?)",
                args.job
            )
        })?;
    let centroids_path = job_dir.join("source_centroids.json");
    let source_centroids: BTreeMap<String, Vec<f32>> = if centroids_path.exists() {
        read_json_file(&centroids_path)?
    } else {
        BTreeMap::new()
    };

    print!(
        "{}",
        format_speaker_mapping_report(
            &args.job,
            &source_segments,
            &source_centroids,
            &speaker_bank,
            &mapping
        )
    );
    Ok(())
}

async fn execute_map_set(args: MapSetArgs) -> anyhow::Result<()> {
    let data_dir = absolutize_path(&args.data_dir)?;
    let store = JobStore::open(&data_dir)
        .await
        .with_context(|| format!("failed to open SQLite job ledger in {}", data_dir.display()))?;

    if store.get_job_manifest(&args.job).await?.is_none() {
        store.close().await;
        bail!(
            "job '{}' was not found in {}",
            args.job,
            data_dir.display()
        );
    }

    let job_dir = store.job_dir(&args.job);
    let speaker_bank: SpeakerBank =
        read_json_file(&job_dir.join("speaker_bank.json")).with_context(|| {
            format!(
                "missing speaker_bank.json for job '{}' in {}",
                args.job,
                job_dir.display()
            )
        })?;
    let current_mapping: MappingTable = read_json_file(&job_dir.join("mapping_table.json"))
        .unwrap_or_else(|_| MappingTable {
            job_id: args.job.clone(),
            entries: Vec::new(),
        });

    let updated = apply_mapping_mutations(&current_mapping, &speaker_bank, &args.assign, &args.skip);
    let updated = match updated {
        Ok(m) => m,
        Err(err) => {
            store.close().await;
            return Err(err);
        }
    };

    atomic_write_json(&job_dir.join("mapping_table.json"), &updated)?;
    atomic_write_json(&job_dir.join(MAPPING_USER_OVERRIDE_FILE), &updated)?;
    store
        .invalidate_from_step(&args.job, DagStep::Translated)
        .await?;
    store.close().await;

    println!(
        "Updated mapping_table.json for job {} ({} entries) and invalidated downstream steps from 'translated' onward.",
        args.job,
        updated.entries.len()
    );
    Ok(())
}

async fn execute_purge(args: PurgeArgs) -> anyhow::Result<()> {
    let data_dir = absolutize_path(&args.data_dir)?;
    let store = JobStore::open(&data_dir)
        .await
        .with_context(|| format!("failed to open SQLite job ledger in {}", data_dir.display()))?;

    if args.all {
        let count = store.purge_all().await?;
        store.close().await;
        println!(
            "Purged {count} job/profile item(s) from {}",
            data_dir.display()
        );
    } else if let Some(job_id) = args.job {
        let existed = store.purge_job(&job_id).await?;
        store.close().await;
        if existed {
            println!("Purged job {job_id} from {}", data_dir.display());
        } else {
            println!("Job {job_id} was not present in {}", data_dir.display());
        }
    } else if let Some(series_id) = args.series {
        let existed = store.purge_series(&series_id).await?;
        store.close().await;
        if existed {
            println!(
                "Purged series profile {series_id} from {}",
                data_dir.display()
            );
        } else {
            println!(
                "Series profile {series_id} was not present in {}",
                data_dir.display()
            );
        }
    }

    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Dub { action } => match action {
            DubAction::Run(args) => execute_dub_run(*args).await,
        },
        Commands::Profile { action } => match action {
            ProfileAction::Build(args) => execute_profile_build(*args).await,
            ProfileAction::List(args) => execute_profile_list(args).await,
        },
        Commands::Map { action } => match action {
            MapCommand::Show(args) => execute_map_show(args).await,
            MapCommand::Set(args) => execute_map_set(args).await,
        },
        Commands::Purge(args) => execute_purge(args).await,
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxdub_core::{CharacterVoiceProfile, EmotionTag, VoiceRefClip};

    fn sample_bank() -> SpeakerBank {
        SpeakerBank {
            series_id: "series_1".to_string(),
            target_lang: "el".to_string(),
            characters: vec![
                CharacterVoiceProfile {
                    speaker_id: "EL_CHAR_01".to_string(),
                    display_name: Some("Σπίθας".to_string()),
                    clips: vec![VoiceRefClip {
                        clip_id: "c1".to_string(),
                        wav_path: "/tmp/c1.wav".to_string(),
                        duration_ms: 4000,
                        emotion: EmotionTag::Neutral,
                        energy_db: -18.0,
                    }],
                    embedding_centroid: Some(vec![1.0, 0.0]),
                },
                CharacterVoiceProfile {
                    speaker_id: "EL_CHAR_02".to_string(),
                    display_name: None,
                    clips: vec![VoiceRefClip {
                        clip_id: "c2".to_string(),
                        wav_path: "/tmp/c2.wav".to_string(),
                        duration_ms: 4000,
                        emotion: EmotionTag::Neutral,
                        energy_db: -18.0,
                    }],
                    embedding_centroid: Some(vec![0.0, 1.0]),
                },
            ],
        }
    }

    #[test]
    fn interactive_override_parser_accepts_blank_assign_and_skip_and_rejects_bad_speaker() {
        let bank = sample_bank();
        let base = MappingTable {
            job_id: "job_1".to_string(),
            entries: vec![
                SpeakerMapEntry {
                    source_speaker_cluster: "SRC_SPK_01".to_string(),
                    action: MapAction::Map,
                    target_speaker_id: Some("EL_CHAR_01".to_string()),
                },
                SpeakerMapEntry {
                    source_speaker_cluster: "SRC_SPK_02".to_string(),
                    action: MapAction::Map,
                    target_speaker_id: Some("EL_CHAR_02".to_string()),
                },
            ],
        };

        assert!(parse_interactive_override_line("   \n", &base, &bank).unwrap().is_none());

        let updated = parse_interactive_override_line(
            "SRC_SPK_01=EL_CHAR_02, SRC_SPK_02=skip",
            &base,
            &bank,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            updated.entries[0].target_speaker_id.as_deref(),
            Some("EL_CHAR_02")
        );
        assert_eq!(updated.entries[1].action, MapAction::SkipSfx);
        assert_eq!(updated.entries[1].target_speaker_id, None);

        assert!(parse_interactive_override_line("SRC_SPK_01=EL_CHAR_99", &base, &bank).is_err());
    }
}
