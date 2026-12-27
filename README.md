# `voxdub`

**`voxdub`** is a local-first, bring-your-own-media (BYO-media) cartoon localization tool built on a strict **hybrid Rust Orchestrator + Python ML Sidecar** architecture.

Given **raw cartoon videos only** (no text scripts, subtitles, or pre-cut voice packs required):
- **1 source cartoon video** (English visuals + SFX/music bed)
- **1 or more reference cartoon videos** from the same series in a target secondary language (defaulting to Greek `el`, language-parameterized across all contracts)

`voxdub` extracts stems and character voice references from the target-language videos, builds a series style guide, translates speech windows within cartoon duration budgets, synthesizes character-cloned target-language audio, ducks the original SFX/music bed, embeds **EU AI Act Article 50** synthetic-audio provenance metadata, and muxes a dubbed `.mp4`.

---

## Monorepo Architecture

```text
voxdub/
├── contract/
│   ├── openapi.json                    # Exported FastAPI OpenAPI 3.1 contract
│   └── schemas/                        # Draft 2020-12 JSON Schemas shared by Rust & Python
│       ├── series_profile.schema.json
│       ├── speaker_bank.schema.json
│       ├── series_style_guide.schema.json
│       ├── transcript_segment.schema.json
│       ├── mapping_table.schema.json
│       └── dub_job_manifest.schema.json
├── rust/                               # Slice A: Deterministic Core, Media & CLI (zero ML deps)
│   └── crates/
│       ├── voxdub-core/                # Schemas, content-addressed DAG, SQLite ledger, atomic FS
│       ├── voxdub-media/               # ffmpeg demux, bounded atempo, ducking, loudnorm, mux, provenance
│       ├── voxdub-client/              # 127.0.0.1 HTTP client & Python sidecar lifecycle manager
│       └── voxdub-cli/                 # clap CLI (`voxdub dub run`, `voxdub purge`)
└── sidecar/                            # Slice B: Local FastAPI ML Sidecar (uv, Python 3.11)
    ├── voxdub_sidecar/
    │   ├── app.py                      # Local REST endpoints (/health, /separate, /diarize-and-bank, ...)
    │   ├── audio_stubs.py              # Phase 1 DSP stem separation & RMS-VAD voice banking/ASR stubs
    │   ├── llm/                        # Swappable LLMAdapter (stub + Ollama / mlx_lm / OpenAI-compat)
    │   └── tts/                        # Swappable TTSAdapter + 24 GB unified-memory single-model manager
    └── benchmarks/
        ├── benchmark_lines_el.json     # 10 original cartoon EN->EL lines across 4 emotion tags
        └── benchmark_greek_tts.py      # Multi-engine Greek TTS benchmark & Markdown/JSON reporter
```

Rust and Python communicate **exclusively** over `http://127.0.0.1:<port>` via JSON payloads referencing local file paths inside `<data_dir>/jobs/<job_id>/`.

---

## Prerequisites

- **macOS (Apple Silicon recommended)** with `ffmpeg` / `ffprobe` (`brew install ffmpeg`)
- **Rust stable** (`rustup`)
- **`uv`** (`brew install uv`, Python 3.11 environment managed automatically via `sidecar/pyproject.toml`)

Sync the base sidecar environment:
```bash
uv sync --directory sidecar
```

### Installing Local Apple Silicon Open-Weight TTS Engines
To keep the base lockfile conflict-free, optional zero-shot TTS back-ends are installed as `uv` extras or isolated workers:

```bash
# Option A: Chatterbox Multilingual via Apple Silicon MLX (recommended on M-series Macs)
uv sync --directory sidecar --extra chatterbox-mlx

# Option B: Chatterbox Multilingual via PyTorch MPS
uv sync --directory sidecar --extra chatterbox-torch
```

For **Zyphra ZONOS3-Mini (`zonos`)** or **OpenMOSS (`moss_tts`)**, either install into the sidecar environment or point `VOXDUB_ZONOS_CMD` / `VOXDUB_MOSS_TTS_CMD` at an isolated `uv` worker command so conflicting transitive ML dependencies never collide. An offline deterministic `mock` engine is always built in for testing.

---

## Quickstart

### 1. Run a Dubbing Job (`voxdub dub run`)
```bash
cargo run --manifest-path rust/Cargo.toml -p voxdub-cli -- \
  dub run \
  --source /path/to/english_episode.mp4 \
  --refs /path/to/greek_ref_ep1.mp4 /path/to/greek_ref_ep2.mp4 \
  --target-lang el \
  --tts-engine chatterbox \
  -o /path/to/dubbed_greek.mp4
```
- When run interactively, `voxdub` prompts for media-rights and voice-cloning consent attestation before creating or advancing a job (pass `--attest-rights` in automated pipelines where you hold full rights).
- Re-running with identical inputs resumes from SQLite checkpoints under `./.voxdub-data/`.

### 2. Attach Job-Specific Local LLMs (`/extract-bible` & `/translate`)
`voxdub` supports separate model routing for **Series Style Guide extraction** (`--bible-model`) and **isochronous/duration-constrained cartoon translation** (`--translate-model`) against any OpenAI-compatible local server (**Ollama**, **`mlx_lm.server`**, **LM Studio**, **`llama.cpp`**):

```bash
cargo run --manifest-path rust/Cargo.toml -p voxdub-cli -- \
  dub run \
  --source /path/to/english_episode.mp4 \
  --refs /path/to/greek_ref_ep1.mp4 /path/to/greek_ref_ep2.mp4 \
  --target-lang el \
  --tts-engine chatterbox \
  --llm-backend openai-compat \
  --llm-base-url http://127.0.0.1:11434/v1 \
  --bible-model utter-project/eurollm-9b-instruct \
  --translate-model ilsp/llama-krikri-8b-instruct \
  -o /path/to/dubbed_greek.mp4
```
Recommended specialized open-weight models on 24 GB Apple Silicon:
- **Greek spoken idiom & cartoon register:** `ILSP/Llama-Krikri-8B-Instruct`, `ILSP/Meltemi-7B-Instruct`
- **Terminology-constrained EU translation:** `utter-project/EuroLLM-9B-Instruct`, `Unbabel/TowerInstruct-7B-v0.2`

### 3. Run the 10-Line Greek Cartoon TTS Benchmark
Pass either a local reference `.wav` or a raw target-language cartoon video (from which `ffmpeg` automatically extracts a 10 s reference clip):

```bash
uv run --directory sidecar python benchmarks/benchmark_greek_tts.py \
  --ref-media /path/to/greek_ref_ep1.mp4 \
  --engines chatterbox zonos \
  --output-dir ./.voxdub-data/benchmarks/el_run_01
```
Outputs per-line `.wav` files plus `benchmark_report.md` and `benchmark_report.json` (load time, synthesis latency, Real-Time Factor, duration-budget delta %, and peak RSS memory).

### 4. Inspect EU AI Act Article 50 Provenance & Purge Local Data
Verify embedded synthetic-audio provenance tags on any output `.mp4`:
```bash
ffprobe -v quiet -print_format json -show_format /path/to/dubbed_greek.mp4
```

Wipe all local stems, extracted voice clips, manifests, and SQLite state in one command:
```bash
cargo run --manifest-path rust/Cargo.toml -p voxdub-cli -- purge --all
```

---

## Running Tests

Zero media or voice fixtures are stored in the repository; test suites synthesize transient audio/video fixtures via `ffmpeg -f lavfi`:

```bash
# Python sidecar contract, endpoint, and benchmark tests
uv run --directory sidecar pytest -v

# Rust workspace unit, ffmpeg media, contract parity, and cross-process CLI E2E tests
cargo test --manifest-path rust/Cargo.toml --workspace
```

---

## Compliance & Safety Guardrails
- **BYO Local Media Only:** No YouTube/web downloaders, scrapers, DRM bypasses, or remote SaaS telemetry. Sidecar binds strictly to `127.0.0.1`.
- **Empty-Shell Repo:** Ships zero cartoon video/audio clips, zero voice embeddings, and zero franchise style guides.
- **EU AI Act Article 50 Readiness:** Explicit rights/consent attestation gate + default machine-readable provenance metadata (`ai_generated_audio=true`, `ai_provenance_standard=EU-AI-Act-Article-50`) + `voxdub purge`.
