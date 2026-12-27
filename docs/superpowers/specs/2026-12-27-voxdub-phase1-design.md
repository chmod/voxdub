# `voxdub` Phase 1 (PoC MVP) Architectural Specification

- **Date:** 2026-12-27
- **Status:** Draft for User Review
- **Target Hardware Baseline:** macOS Apple Silicon (Apple M4, 24 GB Unified Memory), `ffmpeg` 9+, `uv`, Rust stable toolchain

---

## 1. Purpose, Scope & Guardrails

### 1.1 Product Goal
`voxdub` is a local-first, bring-your-own-media (BYO-media) cartoon localization tool built on a strict **Rust Orchestrator + Python ML Sidecar** architecture.

Given **raw cartoon videos only** (zero user-provided text scripts, subtitles, or pre-sliced voice banks):
1. **One source cartoon video** (currently English, `source_lang = "en"`), containing the visuals and SFX/music bed.
2. **One or more reference cartoon videos** from the same series in a **target secondary language** (`target_lang`, defaulting to Greek `"el"` for the Phase 1 benchmark, while remaining language-parameterized across all schemas and modules).

`voxdub` extracts audio stems and character voice references from the target-language videos, transcribes and translates the source video under series-style and duration constraints, synthesizes dubbed character speech via zero-shot voice cloning, ducks the original background/SFX bed, embeds machine-readable synthetic-audio provenance metadata, and muxes a dubbed `.mp4`.

### 1.2 Phase 1 PoC Scope Boundary
- **In Scope (Phase 1):**
  1. Monorepo layout (`contract/`, `rust/`, `sidecar/`).
  2. Language-parameterized JSON Schemas and OpenAPI 3.1 contract shared across Rust and FastAPI.
  3. Rust workspace (`voxdub-core`, `voxdub-media`, `voxdub-client`, `voxdub-cli`) with content-addressed job DAG, SQLite state tracking (`sqlx`), atomic writes, `ffmpeg` extract/align/duck/loudnorm/mux/provenance pipeline, sidecar process manager, rights attestation gate, `voxdub dub run`, and `voxdub purge`.
  4. FastAPI sidecar (`127.0.0.1`) with audio-backed DSP stubs for `/separate`, `/diarize-and-bank`, and `/transcribe`; a swappable **`LLMAdapter`** (`stub` + `openai_compatible` for Ollama / `mlx_lm.server` / LM Studio / APIs with separate `bible_model` and `translate_model` routing) for `/extract-bible` and `/translate`; and a swappable **`TTSAdapter`** (`mock`, `chatterbox`, `zonos` / `moss_tts`) for `/synthesize`.
  5. 10-line Greek cartoon TTS benchmark script (`sidecar/benchmarks/benchmark_greek_tts.py`) comparing 2 local open-weight zero-shot TTS engines on Apple Silicon.
- **Deferred to Phase 2 & Phase 3:**
  - Phase 2: Replacing the DSP stubs in `/separate` (Demucs / UVR RoFormer), `/diarize-and-bank` (`pyannote.audio` / WhisperX multi-episode speaker clustering), and `/transcribe` (WhisperX word-level ASR), plus interactive CLI cluster-to-character mapping (`voxdub map`).
  - Phase 3: `voxdub-ui` Tauri desktop review & side-by-side speaker-mapping application.

### 1.3 Compliance & Safety Guardrails
- **Local-Only BYO Media:** No YouTube/web downloader, no scraper, no DRM circumvention, and no hosted SaaS backend. All sidecar traffic binds exclusively to `127.0.0.1`.
- **Empty-Shell Distribution:** The repository ships zero cartoon clips, zero voice embeddings/banks, and zero franchise `SeriesStyleGuide` JSON files. Automated tests generate synthetic color-bar and sine-tone fixtures on the fly via `ffmpeg -f lavfi`.
- **Rights Attestation & Provenance:** Every `voxdub dub run` invocation requires explicit user attestation of media usage rights and voice-cloning consent (recorded with UTC timestamp in `DubJobManifest` and SQLite). Every muxed output embeds machine-readable **EU AI Act Article 50** synthetic-audio provenance metadata via `ffmpeg`.
- **One-Command Data Purge:** `voxdub purge` deterministically deletes cached stems, extracted voice-bank clips, intermediate manifests, and SQLite job rows.

---

## 2. Monorepo Layout

```text
voxdub/
├── contract/
│   ├── openapi.json                         # FastAPI OpenAPI 3.1 specification
│   └── schemas/                             # Draft 2020-12 canonical JSON Schemas
│       ├── series_profile.schema.json
│       ├── speaker_bank.schema.json
│       ├── series_style_guide.schema.json
│       ├── transcript_segment.schema.json
│       ├── mapping_table.schema.json
│       └── dub_job_manifest.schema.json
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-12-27-voxdub-phase1-design.md
├── rust/
│   ├── Cargo.toml                           # Workspace definition (zero ML crates)
│   └── crates/
│       ├── voxdub-core/                     # Schemas, DAG state machine, SQLite store, traits
│       ├── voxdub-media/                    # ffmpeg/ffprobe demux, duck, loudnorm, metadata, mux
│       ├── voxdub-client/                   # 127.0.0.1 HTTP client & sidecar lifecycle manager
│       └── voxdub-cli/                      # clap CLI (`voxdub dub run`, `voxdub purge`)
└── sidecar/
    ├── pyproject.toml                       # uv project targeting Python 3.11
    ├── voxdub_sidecar/
    │   ├── __init__.py
    │   ├── app.py                           # FastAPI routes & structured exception handlers
    │   ├── models.py                        # Pydantic v2 contract DTOs
    │   ├── audio_stubs.py                   # Phase 1 audio-DSP stubs (/separate, /diarize, /transcribe)
    │   ├── llm/
    │   │   ├── __init__.py
    │   │   ├── base.py                      # LLMAdapter protocol & task-specific model config
    │   │   ├── stub.py                      # Offline deterministic cartoon style/translation stub
    │   │   └── openai_compat.py             # Ollama / mlx_lm.server / LM Studio / OpenAI-compatible adapter
    │   └── tts/
    │       ├── __init__.py
    │       ├── base.py                      # TTSAdapter protocol & single-model unified-memory manager
    │       ├── mock.py                      # Offline harmonic speech-envelope WAV synthesizer for tests
    │       ├── chatterbox_adapter.py        # Local Chatterbox Multilingual (Apple Silicon MLX/MPS)
    │       └── zonos_moss_adapter.py        # Local ZONOS3-Mini / OpenMOSS adapter (isolated worker capable)
    ├── benchmarks/
    │   ├── benchmark_lines_el.json          # 10 original generic cartoon EN->EL lines + emotions
    │   └── benchmark_greek_tts.py           # 2-engine zero-shot benchmark runner & Markdown/JSON reporter
    └── tests/
        └── test_contract_and_endpoints.py   # pytest contract parity & endpoint tests
```

---

## 3. Slice C: Shared Contract (`contract/`)

Rust and Python communicate **exclusively** via JSON payloads over `http://127.0.0.1:<port>` referencing absolute local file paths under `<data_dir>/jobs/<job_id>/`. Raw media bytes never cross HTTP.

### 3.1 Canonical Domain Models (`contract/schemas/`)

1. **`EmotionTag` (shared enum):** `"neutral" | "excited" | "angry" | "whisper"`.
2. **`SeriesProfile` (`series_profile.schema.json`):**
   - `series_id: string`
   - `source_lang: string` (ISO 639-1, e.g., `"en"`)
   - `target_lang: string` (ISO 639-1, e.g., `"el"`)
   - `reference_media_hashes: string[]` (SHA-256 hex digests of target-language videos)
   - `speaker_bank_path: string`
   - `style_guide_path: string`
   - `created_at_utc: string` (RFC 3339)
3. **`SpeakerBank` (`speaker_bank.schema.json`):**
   - `series_id: string`
   - `target_lang: string`
   - `characters: CharacterVoiceProfile[]` where each entry contains:
     - `speaker_id: string` (formatted `<TARGET_LANG_UPPER>_CHAR_<NN>`, e.g., `"EL_CHAR_01"`)
     - `display_name: string | null`
     - `clips: VoiceRefClip[]` (`clip_id`, `wav_path`, `duration_ms`, `emotion: EmotionTag`, `energy_db: number`)
4. **`SeriesStyleGuide` (`series_style_guide.schema.json`):**
   - `series_id: string`
   - `source_lang: string`
   - `target_lang: string`
   - `characters: StyleCharacterEntry[]` (`speaker_id`, `canonical_name`, `grammatical_gender`, `register_notes`, `catchphrases: string[]`)
   - `glossary: GlossaryTerm[]` (`source_term`, `target_term`, `notes`)
   - `general_tone_notes: string`
5. **`TranscriptSegment` (`transcript_segment.schema.json`):**
   - `segment_id: string`
   - `start_ms: integer` (`>= 0`)
   - `end_ms: integer` (`> start_ms`)
   - `duration_budget_ms: integer` (`end_ms - start_ms`)
   - `source_speaker_cluster: string` (e.g., `"SRC_SPK_01"`)
   - `emotion: EmotionTag`
   - `source_text: string`
   - `translated_text: string | null`
   - `synthesized_wav_path: string | null`
6. **`MappingTable` (`mapping_table.schema.json`):**
   - `job_id: string`
   - `entries: SpeakerMapEntry[]` (`source_speaker_cluster`, `action: "map" | "skip_sfx"`, `target_speaker_id: string | null`)
7. **`DubJobManifest` (`dub_job_manifest.schema.json`):**
   - `job_id: string` (deterministic SHA-256 content-addressed ID)
   - `source_video_path: string`
   - `source_video_sha256: string`
   - `reference_video_paths: string[]`
   - `reference_video_sha256s: string[]`
   - `source_lang: string`
   - `target_lang: string`
   - `tts_engine: string`
   - `llm_config: LlmJobConfig` (`backend`, `base_url`, `bible_model`, `translate_model`)
   - `attestation: RightsAttestation` (`attested: boolean`, `attested_at_utc: string`, `method: "interactive_prompt" | "cli_flag"`)
   - `current_step: DagStep`
   - `steps: Record<DagStep, StepRecord>` (`status: "pending" | "running" | "completed" | "failed"`, `updated_at_utc`, `artifact_paths: string[]`, `error: string | null`)
   - `output_video_path: string`

### 3.2 Local HTTP Sidecar Endpoints (`127.0.0.1`)

| Method & Path | Request Payload | Response Payload | Phase 1 Behavior |
|---|---|---|---|
| `GET /health` | — | `{ status, loaded_tts, available_tts: string[], device }` | Live health, Apple Silicon device info (`mlx`/`mps`/`cpu`), available engines. |
| `POST /separate` | `{ job_id, input_wav_path, output_dir }` | `{ vocals_wav_path, background_wav_path }` | Audio-DSP vocal band isolation stub producing real `.wav` stems on disk. |
| `POST /diarize-and-bank` | `{ job_id, series_id, target_lang, vocals_wav_paths: string[], output_dir }` | `SpeakerBank` | Energy-VAD slicer extracting clean 6–12 s reference `.wav` clips from target-language tracks into `<LANG>_CHAR_*` profiles. |
| `POST /transcribe` | `{ job_id, lang, vocals_wav_path }` | `{ segments: TranscriptSegment[] }` | Energy-VAD speech window detector emitting timed segments over active cartoon speech windows. |
| `POST /extract-bible` | `{ job_id, series_id, source_lang, target_lang, reference_segments: TranscriptSegment[], speaker_bank: SpeakerBank, llm_config }` | `SeriesStyleGuide` | Routes through **`LLMAdapter`** (`bible_model` via Ollama/MLX/OpenAI-compat, or `stub` offline fallback). |
| `POST /translate` | `{ job_id, source_lang, target_lang, segments: TranscriptSegment[], style_guide: SeriesStyleGuide, mapping: MappingTable, llm_config }` | `{ segments: TranscriptSegment[] }` | Routes through **`LLMAdapter`** (`translate_model` enforcing `duration_budget_ms` & glossary, or `stub` fallback). |
| `POST /synthesize` | `{ job_id, tts_engine, target_lang, text, ref_wav_path, emotion, output_wav_path }` | `{ output_wav_path, duration_ms, sample_rate_hz, rtf }` | **Full Swappable `TTSAdapter`** (`chatterbox`, `zonos`/`moss_tts`, or `mock`). |

All non-2xx responses return a uniform JSON body:
```json
{
  "code": "TTS_ENGINE_ERROR",
  "step": "synthesize",
  "message": "Human-readable detail",
  "retriable": false
}
```

---

## 4. Slice A: Rust Core & Orchestrator (`rust/`)

### 4.1 `voxdub-core`
- **No ML Dependencies:** Pure Rust (`serde`, `serde_json`, `schemars`, `sqlx`, `sha2`, `chrono`, `thiserror`, `async-trait`).
- **Content-Addressed `job_id`:** Computed as the first 16 bytes (32 hex chars) of:
  `SHA256(source_sha256 || sorted(ref_sha256s) || source_lang || target_lang || tts_engine || bible_model || translate_model)`.
- **Idempotent DAG State Machine:**
  Ordered states:
  `Created` → `Attested` → `Demuxed` → `Separated` → `VoiceBanked` → `Transcribed` → `StyleGuideExtracted` → `Translated` → `Synthesized` → `MixedAndMuxed` → `Completed` (plus `Failed`).
  On re-run with identical inputs, `Orchestrator` queries SQLite (`voxdub.db` in `<data_dir>`) and verifies artifact existence on disk, skipping completed steps automatically.
- **Atomic File Writes:** Every JSON manifest or intermediate file write writes to `<path>.tmp.<pid>` and calls `std::fs::rename` so interrupted runs never leave half-written JSON or WAV artifacts.
- **Trait Seams:** Defines `SidecarApi` and `MediaEngine` async traits so full DAG execution, failure recovery, and step skipping are unit-tested in-memory without `ffmpeg` or Python processes.

### 4.2 `voxdub-media`
Wraps `ffmpeg` and `ffprobe` via `tokio::process::Command` with explicit argument arrays (zero shell interpolation):
1. **`probe_media(path)`:** Validates audio/video streams and duration via `ffprobe -print_format json`.
2. **`demux_to_wav(input_video, out_wav)`:** Extracts 48 kHz, 16-bit PCM mono/stereo `.wav` (`-vn -acodec pcm_s16le -ar 48000`).
3. **`assemble_and_mix_dub(background_wav, segments, out_aac_or_wav, total_duration_ms)`:**
   - If a synthesized clip's duration exceeds `segment.duration_budget_ms`, applies bounded `atempo` (`1.0 < factor <= 1.20`) so lines stay tightly aligned to cartoon visual windows without pitch distortion.
   - Positions each line at `segment.start_ms` (`adelay`) and mixes into a single dialogue stem.
   - Ducks `background.wav` by -12 dB during active dialogue windows (`sidechaincompress` or keyframed volume filter) so English vocals/SFX stay tucked behind the dubbed target-language speech while full SFX/music punch returns in non-speech gaps.
   - Normalizes integrated loudness via `loudnorm=I=-16:TP=-1.5:LRA=11`.
4. **`mux_with_provenance(source_video, dubbed_audio, out_mp4, metadata)`:**
   - Copies original video stream losslessly (`-map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -movflags +faststart`).
   - Embeds EU AI Act Article 50 synthetic-audio provenance tags in container metadata:
     - `comment`: `voxdub:ai_generated_audio=true;regulation=EU-AI-Act-Article-50;source_lang=<src>;target_lang=<tgt>;tts_engine=<tts>;job_id=<id>`
     - Custom MP4 tags (`-movflags use_metadata_tags`): `ai_generated_audio=true`, `ai_provenance_standard=EU-AI-Act-Art50`, `voxdub_job_id=<id>`, `voxdub_tts_engine=<tts>`.

### 4.3 `voxdub-client`
- **`SidecarProcessManager`:**
  - Picks a free local port on `127.0.0.1` (or uses `--sidecar-url` if attaching to an external local instance).
  - Spawns `uv run --directory <sidecar_dir> uvicorn voxdub_sidecar.app:app --host 127.0.0.1 --port <port>`.
  - Polls `GET /health` every 250 ms up to a configurable startup timeout (default 30 s).
  - Sends `SIGTERM` (followed by `SIGKILL` grace timeout) on graceful shutdown or `Drop`.
- **`HttpSidecarClient`:** Typed `reqwest::Client` implementing `voxdub_core::SidecarApi`.

### 4.4 `voxdub-cli`
- **`voxdub dub run`:**
  ```text
  voxdub dub run \
    --source <english_cartoon.mp4> \
    --refs <target_ep1.mp4> [<target_ep2.mp4> ...] \
    --target-lang el \
    --output <dubbed_el.mp4> \
    [--tts-engine chatterbox|zonos|moss_tts|mock] \
    [--llm-backend stub|openai-compat] \
    [--llm-base-url http://127.0.0.1:11434/v1] \
    [--bible-model ilsp/llama-krikri-8b-instruct] \
    [--translate-model utter-project/eurollm-9b-instruct] \
    [--data-dir ./.voxdub-data] \
    [--attest-rights]
  ```
  - Note: `-o` is supported as the short alias for `--output`.
  - **Rights & Voice Consent Gate:** Unless `--attest-rights` is explicitly set, prompts interactively on TTY requiring the user to confirm ownership/permission for the input videos and synthetic voice localization before creating or advancing the job. Refuses to run if declined or if stdin is non-interactive without `--attest-rights`.
- **`voxdub purge`:**
  - `voxdub purge --all [--data-dir ...]` or `voxdub purge --job <job_id>`: removes `jobs/<job_id>/` (stems, voice clips, synthesized lines, manifests) and purges matching SQLite records.

---

## 5. Slice B: Python ML Sidecar (`sidecar/`)

### 5.1 Environment & Runtime
- Managed by `uv` (`sidecar/pyproject.toml`), pinned to **Python 3.11** (`requires-python = ">=3.11,<3.13"`) so Apple Silicon MLX and PyTorch MPS audio packages resolve prebuilt macOS `arm64` wheels cleanly.

### 5.2 Swappable Job-Specific `LLMAdapter` (`/extract-bible` & `/translate`)
To let users attach translation-specialized or Greek-specialized LLMs (such as **ILSP `Llama-Krikri-8B-Instruct`**, **`Meltemi-7B-Instruct`**, **Unbabel `TowerInstruct`**, or **`EuroLLM-9B-Instruct`**) via Ollama, `mlx_lm.server`, LM Studio, `llama.cpp`, or opt-in remote APIs:
- **`LLMAdapter` Protocol:**
  - `extract_style_guide(series_id, source_lang, target_lang, segments, speaker_bank, model) -> SeriesStyleGuide`
  - `translate_segments(source_lang, target_lang, segments, style_guide, mapping, model) -> list[TranscriptSegment]`
- **Implementations:**
  1. `StubLLMAdapter` (`backend = "stub"`): Deterministic offline adapter emitting valid `SeriesStyleGuide` and natural sample target-language lines scaled to `duration_budget_ms` (default for zero-setup PoC tests).
  2. `OpenAICompatibleLLMAdapter` (`backend = "openai-compat"`): Uses `httpx` against `{base_url}/chat/completions` (defaulting `base_url` to local Ollama `http://127.0.0.1:11434/v1`, reading optional `VOXDUB_LLM_API_KEY` from env). Prompts explicitly enforce:
     - JSON schema adherence (`SeriesStyleGuide` / translated segment array),
     - `SeriesStyleGuide` character register, gender agreement, and glossary terms,
     - Cartoon dubbing isochrony: target character/syllable budget calibrated to `duration_budget_ms` (~12–14 Greek syllables/sec ceiling).
  - Supports **split-model routing**: `bible_model` and `translate_model` can point to two different specialized models on the same local server.

### 5.3 Swappable Zero-Shot `TTSAdapter` (`/synthesize`)
- **`TTSAdapter` Protocol:**
  - `name: str`
  - `load() -> None` / `unload() -> None`
  - `synthesize(text: str, target_lang: str, ref_wav_path: Path, emotion: EmotionTag, output_wav_path: Path) -> SynthesisMetrics`
- **Unified-Memory Single-Model Guard (`TTSManager`):**
  Maintains at most **one** active model in Apple Silicon unified memory. When a request specifies a different `tts_engine`, `TTSManager` calls `unload()` on the current adapter, runs `gc.collect()` and clears framework Metal caches (`mx.metal.clear_cache()` / `torch.mps.empty_cache()`), then loads the requested engine.
- **Phase 1 Adapters:**
  1. **`mock` (`MockFormantTTSAdapter`):** Always installed; synthesizes deterministic voiced harmonic WAV audio pitched/paced by `emotion` and character count (zero network or weight downloads; powers fast unit & CLI integration tests).
  2. **`chatterbox` (`ChatterboxMultilingualAdapter`):** Wraps Resemble AI's **Chatterbox Multilingual** (`chatterbox-tts` / `chatterbox-mlx` on Apple Silicon) with native Greek (`el`) + 20+ language zero-shot cloning from `ref_wav_path`. Maps `EmotionTag` to exaggeration & CFG pacing (`neutral`: `exaggeration=0.45`, `excited`: `0.80`, `angry`: `0.85`, `whisper`: `0.25`).
  3. **`zonos` / `moss_tts` (`ZonosOrMossAdapter`):** Wraps Zyphra **ZONOS3-Mini** (`zonos3-mlx` / `Zyphra/ZONOS3-Mini`) or OpenMOSS **MOSS-TTS** local zero-shot cloning with emotion conditioning. Supports execution via an isolated `uv` tool/venv subprocess runner (`sidecar/workers/`) if its transitive dependencies conflict with `chatterbox` in `uv.lock`, keeping the HTTP contract and `TTSAdapter` interface identical.

---

## 6. End-to-End Phase 1 Data Flow (`voxdub dub run`)

1. **Attest & Hash:** User invokes `voxdub dub run --source en.mp4 --refs el_1.mp4 el_2.mp4 --target-lang el -o out_el.mp4`. CLI verifies rights attestation, hashes input videos, computes `job_id`, initializes `<data_dir>/jobs/<job_id>/` and SQLite record.
2. **Start Sidecar:** `voxdub-client` boots FastAPI on `127.0.0.1:<port>` (if not attached) and verifies `GET /health`.
3. **Demux (`voxdub-media`):** `ffmpeg` extracts `source_raw.wav` from `en.mp4` and `ref_00.wav`, `ref_01.wav` from `el_*.mp4`.
4. **Separate (`/separate`):** Sidecar splits `source_raw.wav` into `source_vocals.wav` + `source_background.wav`, and reference tracks into `ref_vocals_*.wav`.
5. **Voice Bank (`/diarize-and-bank`):** Sidecar extracts clean speech reference `.wav` clips from `ref_vocals_*.wav` and writes `speaker_bank.json` (`EL_CHAR_01`, etc.).
6. **Transcribe (`/transcribe`) & Auto-Map:** Sidecar segments speech windows on `source_vocals.wav` (and reference tracks for style context), emitting `source_segments.json` and default `mapping_table.json` (`SRC_SPK_*` → `EL_CHAR_*`).
7. **Style Guide (`/extract-bible`) & Translate (`/translate`):** Sidecar invokes `LLMAdapter` (`bible_model` then `translate_model`, or `stub`) producing `style_guide.json` and duration-budgeted `translated_segments.json`.
8. **Synthesize (`/synthesize`):** For each mapped segment, Rust calls `/synthesize` with `translated_text`, `target_lang`, the matched character's `ref_wav_path` (selecting closest `emotion` clip from `SpeakerBank`), and writes `synth_<segment_id>.wav`.
9. **Align, Duck, Normalize & Mux (`voxdub-media`):** `ffmpeg` clamps any slight overruns (`atempo`), aligns synthesized clips on timeline, ducks `source_background.wav`, runs `loudnorm`, muxes onto `en.mp4`'s video stream, and writes EU AI Act Article 50 provenance tags to `out_el.mp4`.
10. **Finalize & Shutdown:** Rust atomically writes final `dub_job_manifest.json`, marks SQLite job `Completed`, and shuts down the sidecar process cleanly.

---

## 7. Error Handling, Testing & Greek TTS Benchmark

### 7.1 Error Handling & Resilience
- **Input & Path Validation:** Both CLI and sidecar canonicalize paths and reject nonexistent media files, unsupported containers, or non-loopback sidecar bind addresses (`!= 127.0.0.1`).
- **Crash-Safe Resume:** Because every DAG step records completion in SQLite only after atomic file renames succeed, any transient sidecar/LLM/TTS failure marks the step `Failed` and exits with a non-zero code; re-running the exact command resumes from the failed step.

### 7.2 Automated Test Matrix (Zero Bundled Media)
- **`contract` Parity Tests:**
  - Rust unit test generates JSON schemas from `voxdub-core` types via `schemars` and asserts structural alignment with `contract/schemas/*.schema.json`.
  - Python `pytest` validates sample payloads and FastAPI OpenAPI responses against `contract/schemas/*.schema.json` using `jsonschema`.
- **Rust Unit & Integration Tests (`cargo test`):**
  - `voxdub-core`: DAG state transitions, SQLite checkpointing, resume-on-failure, atomic write helper.
  - `voxdub-media`: Generates a 3-second synthetic `.mp4` (`testsrc` video + sine audio) via `ffmpeg -f lavfi`, runs demux → duck/mix → loudnorm → mux, and inspects the output `.mp4` with `ffprobe` to verify valid video/audio streams and EU AI Act Article 50 provenance tags.
  - `voxdub-cli` End-to-End: Runs `voxdub dub run --tts-engine mock --llm-backend stub --attest-rights` against synthetic source + reference `.mp4` fixtures, verifies dubbed `.mp4` creation, then runs `voxdub purge --all` and verifies complete removal of `jobs/` and SQLite rows.

### 7.3 10-Line Greek Cartoon TTS Benchmark (`sidecar/benchmarks/benchmark_greek_tts.py`)
- **Dataset (`benchmark_lines_el.json`):** 10 original, non-copyrighted cartoon-style English-to-Greek lines spanning comedic exclamations, fast banter, dramatic anger, and sneaky whispers (`neutral`, `excited`, `angry`, `whisper`), each paired with a realistic cartoon `duration_budget_ms` (1,200 ms – 4,500 ms).
- **Execution:**
  ```bash
  uv run --directory sidecar python benchmarks/benchmark_greek_tts.py \
    --ref-media /path/to/local_greek_reference.mp4 \
    --engines chatterbox zonos \
    --output-dir ./.voxdub-data/benchmarks/run_01
  ```
  (If `--ref-media` is a video, automatically extracts a clean 10 s vocal reference `.wav` via `ffmpeg`.)
- **Outputs:**
  - Synthesized `.wav` files organized by `<engine>/line_<01..10>_<emotion>.wav` for human listening comparison.
  - `benchmark_report.json` & `benchmark_report.md` summarizing per-line and aggregate metrics: model load time (s), synthesis latency (ms), output audio duration (ms), Real-Time Factor (`RTF = latency / audio_duration`), duration-budget delta (`%`), peak RSS memory (MB), and sample rate.
