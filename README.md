# `voxdub`

**`voxdub`** is a local-first, bring-your-own-media (BYO-media) cartoon localization tool built on a strict **hybrid Rust Orchestrator + Python ML Sidecar** architecture.

Given **raw cartoon videos only** (no text scripts, subtitle files, or pre-cut voice packs required):
- **1 source cartoon video** (e.g. English visuals + SFX/music bed)
- **1 or more reference cartoon videos** from the same series in a target secondary language (defaulting to Greek `el`, language-parameterized across all contracts)

`voxdub` separates clean dialogue stems from the SFX/music bed via **Hybrid Transformer Demucs (`htdemucs`)**, banks pure single-speaker character voices across multiple reference episodes via **`pyannote.audio`**, transcribes and word-aligns dialogue via **`WhisperX`** with per-utterance speaker clustering, extracts a series style guide and translates lines within cartoon lip-timing budgets via local **Ollama** (or any OpenAI-compatible LLM), synthesizes voice-cloned character dialogue via **`Chatterbox Multilingual` (`chatterbox-mlx`)**, ducks the original SFX/music bed, embeds **EU AI Act Article 50** provenance metadata, and exports either a fast `.mp3`/`.wav` preview or a final `.mp4`.

---

## Key Capabilities

- **Strict Rust / Python Boundary (`127.0.0.1` only):**
  - **Rust (`rust/`):** Owns the content-addressed DAG, SQLite job/profile ledger (`sqlx`), cross-job media stem/ASR cache reuse, `ffmpeg` demuxing, pure-Rust 48 kHz timeline assembly with multi-pass correlation-locked WSOLA time-compression (preserving 100% of spoken words without mid-word cuts or voice overlap), `sidechaincompress` background ducking, EBU R128 `loudnorm`, EU AI Act Article 50 provenance tagging, rights attestation, and `voxdub purge`. Zero PyTorch/ML dependencies in Rust.
  - **Python Sidecar (`sidecar/`):** Local-only FastAPI server on `127.0.0.1` wrapping swappable ML stages (`demucs`, `pyannote.audio`, `whisperx`, `openai-compat` LLM, and `chatterbox-mlx` / `zonos` / `moss_tts`).
- **Multi-Character Cartoon Voice Casting:**
  - Slices bounded ($\le 6.5\text{ s}$) reference turns and verifies half-vs-half speaker embedding cosine purity so rapid cartoon turn-taking never contaminates a voice prompt with multiple speakers.
  - Extracts per-segment `pyannote` embeddings on WhisperX utterances (anchor-clustered via cosine agglomerative clustering) and matches source speakers onto recurring main-cast reference voices.
- **Multilingual TTS & 24 GB Apple Silicon Unified-Memory Tuning:**
  - Restores ResembleAI's training-time `NFKD` Unicode normalization on `chatterbox-mlx`'s `MTLTokenizer` (fixing precomposed accented vowel tokenization in Greek and Romance/Germanic languages) and normalizes Greek question marks (`;` / `;` → `?`).
  - `UnifiedMemoryCoordinator` enforces a single resident heavy ML runtime, automatically evicts local Ollama KV caches (`keep_alive: 0`) before loading TTS, and caches speaker conditionals in memory across alternating dialogue turns (~1.2s/line on Apple M4).
- **Resilient GBNF-Constrained LLM Translation:**
  - Enforces strict JSON Schema output, runs automatic brevity shortening on overlong lines, recovers any omitted segment via targeted 1-segment fallback calls, and checkpoints every completed 20-line batch inside `.voxdub-data/jobs/<job_id>/` for instant crash recovery.

---

## Monorepo Layout

```text
voxdub/
├── contract/
│   ├── openapi.json                    # Exported FastAPI OpenAPI 3.1 contract
│   └── schemas/                        # Draft 2020-12 JSON Schemas shared by Rust & Python
├── rust/                               # Slice A: Deterministic Core, Media & CLI (zero ML deps)
│   └── crates/
│       ├── voxdub-core/                # Schemas, content-addressed DAG, SeriesProfile & SQLite ledger
│       ├── voxdub-media/               # ffmpeg demux, WSOLA timeline mix, ducking, loudnorm, mp4/mp3/wav mux
│       ├── voxdub-client/              # 127.0.0.1 HTTP client & Python sidecar lifecycle manager
│       └── voxdub-cli/                 # clap CLI (`dub run`, `profile`, `map`, `purge`)
└── sidecar/                            # Slice B: Local FastAPI ML Sidecar (uv, Python 3.11)
    ├── voxdub_sidecar/
    │   ├── memory.py                   # UnifiedMemoryCoordinator (single resident model on 24 GB Macs)
    │   ├── separation/                 # htdemucs (MPS tiled streaming) + dsp_stub fallback
    │   ├── diarization/                # pyannote.audio pure-clip cross-episode voice banking + vad_stub
    │   ├── asr/                        # WhisperX word-aligned ASR + per-segment speaker clustering
    │   ├── llm/                        # Batched Ollama / OpenAI-compatible LLMAdapter + stub fallback
    │   └── tts/                        # Chatterbox-MLX (NFKD + conds cache) / Zonos / MOSS-TTS + mock
    ├── workers/audio_ml/               # Isolated uv ML environment (demucs + pyannote.audio + whisperx)
    └── benchmarks/                     # 10-line Greek cartoon zero-shot TTS benchmark
```

---

## Setup (macOS Apple Silicon)

### 1. Python Sidecar, Audio ML Worker & Rust CLI
```bash
# Base FastAPI sidecar + Apple Silicon MLX Chatterbox zero-shot TTS
uv sync --directory sidecar --extra chatterbox-mlx

# Isolated Audio ML worker (htdemucs + pyannote.audio + whisperx)
uv sync --directory sidecar/workers/audio_ml

# Build optimized Rust CLI binary
~/.cargo/bin/cargo build --release --manifest-path rust/Cargo.toml -p voxdub-cli
```

### 2. HuggingFace Token for Gated `pyannote.audio` Models
`pyannote/speaker-diarization-3.1` requires accepting two free model licenses on HuggingFace:
1. Accept terms at `https://huggingface.co/pyannote/speaker-diarization-3.1`
2. Accept terms at `https://huggingface.co/pyannote/segmentation-3.0`
3. Export a read-only HuggingFace access token (or save it once to `~/.cache/huggingface/token`):
```bash
export HF_TOKEN="hf_your_token_here"
```
*(Once a series profile and source transcript are cached in `.voxdub-data/`, subsequent previews, speaker remaps, and re-runs do not need `HF_TOKEN`.)*

### 3. Local LLM Server (Ollama)
By default, `voxdub` connects to local **Ollama** (`http://127.0.0.1:11434/v1`) and defaults to **`ilsp/llama-krikri-8b-instruct`** for Greek (`el`):
```bash
ollama pull ilsp/llama-krikri-8b-instruct
```
For other target languages (or custom OpenAI-compatible servers), override `--bible-model`, `--translate-model`, and `--llm-base-url` (plus `VOXDUB_LLM_API_KEY` if required).

---

## Usage (`voxdub`)

### 1. Fast Audio-Only Preview (`--preview-seconds` + `.mp3` / `.wav`)
Audition the first 60 seconds of a dubbed mix as a stereo `.mp3` or `.wav` (translating and synthesizing only the dialogue within `0..60s` and skipping video muxing) before running a full 20-minute episode:

```bash
export HF_TOKEN="hf_your_token_here"

./rust/target/release/voxdub dub run \
  --source ~/Downloads/en.mp4 \
  --refs ~/Downloads/gr1.mp4 ~/Downloads/gr2.mp4 ~/Downloads/gr3.mp4 ~/Downloads/gr4.mp4 \
  --target-lang el \
  --tts-engine chatterbox \
  --preview-seconds 60 \
  --attest-rights \
  -o ~/Downloads/preview_gr.mp3

afplay ~/Downloads/preview_gr.mp3
```

### 2. Full Episode Dubbing (`voxdub dub run`)
Reuses the cached `SeriesProfile`, Demucs stems, and WhisperX transcript automatically, translates all lines in checkpointed 20-line batches, synthesizes character voices via `chatterbox-mlx`, ducks the background SFX/music bed, embeds provenance metadata, and muxes the final `.mp4`:

```bash
./rust/target/release/voxdub dub run \
  --source ~/Downloads/en.mp4 \
  --refs ~/Downloads/gr1.mp4 ~/Downloads/gr2.mp4 ~/Downloads/gr3.mp4 ~/Downloads/gr4.mp4 \
  --target-lang el \
  --tts-engine chatterbox \
  --attest-rights \
  -o ~/Downloads/dubbed_gr.mp4
```
*(Add `--interactive-map` to pause right after source transcription and review/override speaker assignments in the terminal before translation and TTS begin.)*

### 3. Dubbing into Other Languages
All schemas, voice banks (`<LANG>_CHAR_01..K`), clustering, and TTS adapters are language-parameterized. When targeting another language supported by Chatterbox Multilingual (e.g. Spanish `es`, French `fr`, German `de`, Italian `it`, Portuguese `pt`), pass a multilingual LLM:

```bash
./rust/target/release/voxdub dub run \
  --source ~/Downloads/en.mp4 \
  --refs ~/Downloads/es1.mp4 ~/Downloads/es2.mp4 \
  --source-lang en \
  --target-lang es \
  --bible-model qwen2.5:14b \
  --translate-model qwen2.5:14b \
  --tts-engine chatterbox \
  --attest-rights \
  -o ~/Downloads/dubbed_es.mp4
```
*(Note: The optional second-pass syllable tightener currently counts Greek and Latin vowel nuclei; non-Latin/non-Greek scripts still enforce word/duration budgets in the primary translation pass.)*

### 4. Reusable Series Profile (`voxdub profile`)
Build the series voice bank + editable `style_guide.json` once, customize character names or glossary terms on disk if desired, and dub any number of episodes without re-processing reference videos:

```bash
./rust/target/release/voxdub profile build \
  --refs ~/Downloads/gr1.mp4 ~/Downloads/gr2.mp4 ~/Downloads/gr3.mp4 ~/Downloads/gr4.mp4 \
  --target-lang el \
  --attest-rights

./rust/target/release/voxdub profile list

# Dub another episode reusing the cached series_id (automatically picks up edits to style_guide.json)
./rust/target/release/voxdub dub run \
  --source ~/Downloads/en_ep2.mp4 \
  --series <SERIES_ID> \
  --target-lang el \
  --attest-rights \
  -o ~/Downloads/dubbed_gr_ep2.mp4
```

### 5. Inspect & Remap Speakers (`voxdub map`)
```bash
# View detected source speaker clusters, talk time, sample lines, cosine scores & voice clip paths
./rust/target/release/voxdub map show --job <JOB_ID>

# Override character voice assignments or skip non-dialogue SFX clusters
# (selectively invalidates only Translation -> TTS -> Mux, keeping Demucs & WhisperX cached!)
./rust/target/release/voxdub map set \
  --job <JOB_ID> \
  --assign SRC_SPK_01=EL_CHAR_04 SRC_SPK_04=EL_CHAR_03 \
  --skip SRC_SPK_14
```

### 6. Provenance Verification & Local Data Purge (`voxdub purge`)
```bash
# Inspect embedded EU AI Act Article 50 synthetic-audio provenance tags
ffprobe -v quiet -print_format json -show_format ~/Downloads/dubbed_gr.mp4

# Delete a single job, a single series profile, or all local stems, voice banks, caches & SQLite rows
./rust/target/release/voxdub purge --job <JOB_ID>
./rust/target/release/voxdub purge --series <SERIES_ID>
./rust/target/release/voxdub purge --all
```

---

## Security Notes

- The isolated `audio_ml` worker sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for compatibility with `pyannote.audio` / `whisperx` checkpoints under PyTorch 2.6+. Because this disables PyTorch's `weights_only=True` pickle restriction, only run `voxdub` with trusted official model checkpoints (or models from sources you trust).

---

## Running Tests

```bash
# Python sidecar test suite (use --no-sync so uv preserves optional chatterbox-mlx extras)
uv run --no-sync --directory sidecar pytest -v

# Rust workspace unit, contract-parity, media, and CLI E2E tests
~/.cargo/bin/cargo test --manifest-path rust/Cargo.toml --workspace
```
