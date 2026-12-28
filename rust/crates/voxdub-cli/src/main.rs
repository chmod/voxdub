use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use chrono::Utc;
use clap::{ArgGroup, Args, Parser, Subcommand, ValueEnum};
use voxdub_client::SidecarProcessManager;
use voxdub_core::{
    AttestationMethod, DubJobRequest, DubOrchestrator, JobStore, LlmBackend, LlmJobConfig,
    ProgressEvent, ProgressPhase, RightsAttestation, SidecarApi,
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
    /// Purge cached job stems, voice banks, manifests, and SQLite records
    Purge(PurgeArgs),
}

#[derive(Debug, Subcommand)]
enum DubAction {
    /// Execute or resume a local cartoon dubbing job
    Run(Box<DubRunArgs>),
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
    #[value(name = "stub")]
    Stub,
    #[value(name = "openai-compat")]
    OpenaiCompat,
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
    #[arg(long, required = true, num_args = 1..)]
    refs: Vec<PathBuf>,

    /// Source ISO 639-1 language code
    #[arg(long, default_value = "en")]
    source_lang: String,

    /// Target ISO 639-1 language code
    #[arg(long, default_value = "el")]
    target_lang: String,

    /// Output dubbed MP4 path
    #[arg(short = 'o', long, required = true)]
    output: PathBuf,

    /// Zero-shot TTS engine
    #[arg(long, value_enum, default_value = "chatterbox")]
    tts_engine: TtsEngineArg,

    /// LLM adapter backend for style guide extraction and translation
    #[arg(long, value_enum, default_value = "stub")]
    llm_backend: LlmBackendArg,

    /// Base URL for OpenAI-compatible local/remote LLM server
    #[arg(long, default_value = "http://127.0.0.1:11434/v1")]
    llm_base_url: String,

    /// Model identifier for series style guide extraction
    #[arg(long, default_value = "ilsp/llama-krikri-8b-instruct")]
    bible_model: String,

    /// Model identifier for duration-constrained translation
    #[arg(long, default_value = "utter-project/eurollm-9b-instruct")]
    translate_model: String,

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
#[command(group(
    ArgGroup::new("purge_target")
        .required(true)
        .multiple(false)
        .args(["all", "job"])
))]
struct PurgeArgs {
    /// Purge all cached jobs, audio stems, voice banks, and SQLite records
    #[arg(long)]
    all: bool,

    /// Purge a specific content-addressed job_id
    #[arg(long)]
    job: Option<String>,

    /// Local data directory containing voxdub.db and jobs/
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

async fn execute_dub_run(args: DubRunArgs) -> anyhow::Result<()> {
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

    let mut sidecar_mgr = if let Some(url) = &args.sidecar_url {
        eprintln!("[voxdub] Attaching to running sidecar at {url}...");
        SidecarProcessManager::attach(url, Duration::from_secs(10))
            .await
            .with_context(|| format!("failed to attach to sidecar at {url}"))?
    } else {
        let sidecar_dir = detect_sidecar_dir(args.sidecar_dir.as_deref())?;
        eprintln!(
            "[voxdub] Starting local Python ML sidecar ({})...",
            sidecar_dir.display()
        );
        SidecarProcessManager::spawn(&sidecar_dir, Duration::from_secs(45))
            .await
            .with_context(|| {
                format!(
                    "failed to spawn Python sidecar from {}",
                    sidecar_dir.display()
                )
            })?
    };

    if let Ok(health) = sidecar_mgr.client().health().await {
        eprintln!(
            "[voxdub] Sidecar healthy at {} (device: {}, tts: {})",
            sidecar_mgr.base_url(),
            health.device,
            args.tts_engine.as_str()
        );
    }

    eprintln!(
        "[voxdub] Computing content-addressed job ID (hashing 1 source + {} reference video(s))...",
        reference_video_paths.len()
    );

    let media = FfmpegMediaEngine::default();
    let orchestrator = DubOrchestrator::new(store.clone(), &media, sidecar_mgr.client())
        .with_progress(|ev: ProgressEvent| {
            let prefix = format!("[voxdub {:>2}/{}]", ev.step_index, ev.total_steps);
            match ev.phase {
                ProgressPhase::CachedSkip => eprintln!("{prefix} SKIP  {}", ev.message),
                ProgressPhase::Started => eprintln!("{prefix} START {}", ev.message),
                ProgressPhase::Detail => eprintln!("{prefix}   ->  {}", ev.message),
                ProgressPhase::Completed => eprintln!("{prefix} DONE  {}", ev.message),
            }
            let _ = io::stderr().flush();
        });

    let req = DubJobRequest {
        source_video_path,
        reference_video_paths,
        source_lang: args.source_lang,
        target_lang: args.target_lang,
        tts_engine: args.tts_engine.as_str().to_string(),
        llm_config: LlmJobConfig {
            backend: args.llm_backend.into(),
            base_url: args.llm_base_url,
            bible_model: args.bible_model,
            translate_model: args.translate_model,
        },
        attestation,
        output_video_path,
    };

    let run_result = tokio::select! {
        res = orchestrator.run(req) => res,
        _ = tokio::signal::ctrl_c() => {
            eprintln!("\n[voxdub] Interrupted (Ctrl+C) — shutting down Python sidecar cleanly...");
            Err(voxdub_core::VoxdubError::InvalidInput("interrupted by Ctrl+C".to_string()))
        }
    };
    drop(orchestrator);
    let _ = sidecar_mgr.shutdown().await;
    store.close().await;

    let manifest = run_result.map_err(|e| anyhow!("{e}"))?;
    println!(
        "Completed dubbing job {} -> {}",
        manifest.job_id, manifest.output_video_path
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
        println!("Purged {count} job(s) from {}", data_dir.display());
    } else if let Some(job_id) = args.job {
        let existed = store.purge_job(&job_id).await?;
        store.close().await;
        if existed {
            println!("Purged job {job_id} from {}", data_dir.display());
        } else {
            println!("Job {job_id} was not present in {}", data_dir.display());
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
