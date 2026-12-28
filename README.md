# `voxdub`

**`voxdub`** is a local-first, bring-your-own-media (BYO-media) cartoon localization tool built on a strict **hybrid Rust Orchestrator + Python ML Sidecar** architecture.

Given **raw cartoon videos only** (no text scripts, subtitles, or pre-cut voice packs required):
- **1 source cartoon video** (English visuals + SFX/music bed)
- **1 or more reference cartoon videos** from the same series in a target secondary language (defaulting to Greek `el`, language-parameterized across all contracts)

`voxdub` separates clean dialogue stems from the SFX/music bed via **Hybrid Transformer Demucs (`htdemucs`)**, clusters recurring character voices across multiple reference episodes via **`pyannote.audio`**, transcribes and aligns speech via **`WhisperX`**, builds a series style guide and translates lines within cartoon duration budgets via local **Ollama** (or any OpenAI-compatible LLM), synthesizes voice-cloned character dialogue via **`Chatterbox Multilingual` (`chatterbox-mlx`)**, ducks the original SFX/music bed, embeds **EU AI Act Article 50** provenance metadata, and muxes a dubbed `.mp4`.

---

## Monorepo Architecture

```text
voxdub/
├── contract/
│   ├── openapi.json                    # Exported FastAPI OpenAPI 3.1 contract
│   └── schemas/                        # Draft 2020-12 JSON Schemas shared by Rust & Python
├── rust/                               # Slice A: Deterministic Core, Media & CLI (zero ML deps)
│   └── crates/
│       ├── voxdub-core/                # Schemas, content-addressed DAG, SeriesProfile & SQLite ledger
│       ├── voxdub-media/               # ffmpeg demux, 2-input timeline mix, ducking, loudnorm, provenance
│       ├── voxdub-client/              # 127.0.0.1 HTTP client & Python sidecar lifecycle manager
│       └── voxdub-cli/                 # clap CLI (`dub run`, `profile`, `map`, `purge`)
└── sidecar/                            # Slice B: Local FastAPI ML Sidecar (uv, Python 3.11)
    ├── voxdub_sidecar/
    │   ├── memory.py                   # UnifiedMemoryCoordinator (single resident model on 24 GB Macs)
    │   ├── separation/                 # htdemucs (MPS) + dsp_stub fallback
    │   ├── diarization/                # pyannote.audio cross-episode voice banking + vad_stub fallback
    │   ├── asr/                        # WhisperX word-aligned multi-speaker ASR + vad_stub fallback
    │   ├── llm/                        # Batched Ollama / OpenAI-compatible LLMAdapter + stub fallback
    │   └── tts/                        # Chatterbox-MLX / Zonos / MOSS-TTS + mock adapters
    ├── workers/audio_ml/               # Isolated uv ML environment (demucs + pyannote.audio + whisperx)
    └── benchmarks/                     # 10-line Greek cartoon zero-shot TTS benchmark
```

---

## Setup (macOS Apple Silicon)

### 1. Python Sidecar, Audio ML Worker & Chatterbox-MLX
```bash
# Base FastAPI sidecar + Apple Silicon MLX Chatterbox zero-shot TTS
uv sync --directory sidecar --extra chatterbox-mlx

# Isolated Audio ML worker (htdemucs + pyannote.audio + whisperx)
uv sync --directory sidecar/workers/audio_ml

# Build optimized Rust CLI binary
~/.cargo/bin/cargo build --release --manifest-path rust/Cargo.toml -p voxdub-cli
```

### 2. HuggingFace Token for Gated `pyannote.audio` Diarization
`pyannote/speaker-diarization-3.1` requires accepting two free model licenses on HuggingFace:
1. Accept terms at `https://huggingface.co/pyannote/speaker-diarization-3.1`
2. Accept terms at `https://huggingface.co/pyannote/segmentation-3.0`
3. Export a read-only HuggingFace access token (or save it once to `~/.cache/huggingface/token`):
```bash
export HF_TOKEN="hf_your_token_here"
```

### 3. Local LLM Server (Ollama)
By default, `voxdub` routes `/extract-bible` and `/translate` to local **Ollama** (`http://127.0.0.1:11434/v1`) using Greece's native Greek LLM **`ilsp/llama-krikri-8b-instruct`** (`ollama pull ilsp/llama-krikri-8b-instruct`), or override `--bible-model` / `--translate-model` for other target languages.

---

## Usage (`voxdub`)

### 1. One-Command Full Dubbing Run (`voxdub dub run`)
Automatically builds (or reuses) a cached `SeriesProfile` from `gr1..gr4.mp4`, auto-matches English speakers to Greek character voices by `pyannote` voice-embedding cosine similarity, translates via Ollama in 20-line batches, synthesizes via `chatterbox-mlx`, ducks the Demucs background bed, and muxes `dubbed_gr.mp4`:

```bash
export HF_TOKEN="hf_your_token_here"

./rust/target/release/voxdub dub run \
  --source ~/Downloads/en.mp4 \
  --refs ~/Downloads/gr1.mp4 ~/Downloads/gr2.mp4 ~/Downloads/gr3.mp4 ~/Downloads/gr4.mp4 \
  --target-lang el \
  --tts-engine chatterbox \
  -o ~/Downloads/dubbed_gr.mp4
```
*(Add `--interactive-map` to pause right after English transcription and review/override speaker assignments in the terminal before translation and TTS begin.)*

#### Fast Audio-Only Preview (`--preview-seconds` + `.mp3` / `.wav`)
Audition a 60-second Greek dubbing mix (translating and synthesizing only the lines in the first 60 seconds and skipping video muxing) before running a full 20-minute episode:

```bash
./rust/target/release/voxdub dub run \
  --source ~/Downloads/en.mp4 \
  --refs ~/Downloads/gr1.mp4 ~/Downloads/gr2.mp4 ~/Downloads/gr3.mp4 ~/Downloads/gr4.mp4 \
  --target-lang el \
  --tts-engine chatterbox \
  --preview-seconds 60 \
  -o ~/Downloads/preview_gr.mp3
```

### 2. Reusable Series Profile (`voxdub profile`)
Build the series voice bank + editable `style_guide.json` once, then dub any number of English episodes without re-processing the reference videos:

```bash
./rust/target/release/voxdub profile build \
  --refs ~/Downloads/gr1.mp4 ~/Downloads/gr2.mp4 ~/Downloads/gr3.mp4 ~/Downloads/gr4.mp4 \
  --target-lang el

./rust/target/release/voxdub profile list

# Dub another episode reusing the cached series_id (picks up any edits to style_guide.json!)
./rust/target/release/voxdub dub run \
  --source ~/Downloads/en_ep2.mp4 \
  --series <SERIES_ID> \
  --target-lang el \
  -o ~/Downloads/dubbed_gr_ep2.mp4
```

### 3. Inspect & Remap Speakers (`voxdub map`)
```bash
# View detected English speakers, talk time, sample dialogue, similarity scores & clip paths
./rust/target/release/voxdub map show --job <JOB_ID>

# Remap speakers or skip SFX clusters (re-runs only Translation -> TTS -> Mux!)
./rust/target/release/voxdub map set \
  --job <JOB_ID> \
  --assign SRC_SPK_01=EL_CHAR_02 \
  --skip SRC_SPK_04
```

### 4. Verify Provenance Metadata & Purge Local Data
```bash
ffprobe -v quiet -print_format json -show_format ~/Downloads/dubbed_gr.mp4

# Delete all cached jobs, series profiles, stems, voice clips, and SQLite rows
./rust/target/release/voxdub purge --all
```

---

## Running Tests

```bash
uv run --no-sync --directory sidecar pytest -v
~/.cargo/bin/cargo test --manifest-path rust/Cargo.toml --workspace
```
