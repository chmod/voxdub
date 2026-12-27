# `voxdub` Phase 1 (PoC MVP) Implementation Plan

- **Spec Reference:** `docs/superpowers/specs/2026-12-27-voxdub-phase1-design.md`
- **Date:** 2026-12-27
- **Methodology:** Test-Driven Development (Red → Green → Refactor per task), zero bundled media/voice fixtures

---

## Task 0: Toolchain & Repository Hygiene Setup
1. **Verify / Install Local Toolchains:**
   - Confirm `ffmpeg` / `ffprobe` (v9.0.2 installed) and `uv` (v0.13.6 installed).
   - Install Rust stable toolchain (`rustup-init -y` or Homebrew `rust`) so `cargo` and `rustc` are available on `PATH`.
   - Ensure Python 3.11 is available to `uv` (`uv python install 3.11`).
2. **Repository `.gitignore`:**
   - Create root `.gitignore` excluding `rust/target/`, `sidecar/.venv/`, `.voxdub-data/`, `jobs/`, `*.db`, `*.db-shm`, `*.db-wal`, `*.wav`, `*.mp4`, `*.mkv`, `__pycache__/`, `.pytest_cache/` so no media, voice banks, or SQLite artifacts can ever be accidentally committed.
3. **Commit:** `chore: add gitignore for empty-shell media hygiene`.

---

## Task 1: Shared JSON Schema Contract (`contract/schemas/`)
1. **Create Draft 2020-12 JSON Schemas** under `contract/schemas/`:
   - `series_profile.schema.json`
   - `speaker_bank.schema.json`
   - `series_style_guide.schema.json`
   - `transcript_segment.schema.json`
   - `mapping_table.schema.json`
   - `dub_job_manifest.schema.json`
2. **Verify Schema Validity:** Validate all 6 `.schema.json` files as well-formed Draft 2020-12 schemas.
3. **Commit:** `feat(contract): add canonical Draft 2020-12 JSON schemas`.

---

## Task 2: Python FastAPI Sidecar, Swappable LLM & TTS Adapters (`sidecar/`)
1. **Bootstrap `sidecar/pyproject.toml`** (`uv`, Python 3.11):
   - Core dependencies: `fastapi`, `uvicorn`, `pydantic>=2.7`, `httpx`, `numpy`, `soundfile`, `psutil`, `jsonschema`.
   - Dev dependencies: `pytest`, `pytest-asyncio`.
   - Optional dependency groups for local Apple Silicon zero-shot TTS engines (`chatterbox`, `zonos` / `moss_tts`).
2. **RED — Write Failing Sidecar Tests (`sidecar/tests/test_contract_and_endpoints.py`):**
   - Validate serialized `SeriesProfile`, `SpeakerBank`, `SeriesStyleGuide`, `TranscriptSegment`, `MappingTable`, and `DubJobManifest` Pydantic models against `../contract/schemas/*.schema.json`.
   - Test `GET /health` returns status, device (`mlx`/`mps`/`cpu`), and available TTS adapters.
   - Test `POST /separate`, `POST /diarize-and-bank`, and `POST /transcribe` against generated multi-tone/speech-burst `.wav` fixtures, verifying real `.wav` stems, `<LANG>_CHAR_01` reference clips, and timed segments on disk.
   - Test `POST /extract-bible` and `POST /translate` with:
     - `StubLLMAdapter` (`backend="stub"`), and
     - `OpenAICompatibleLLMAdapter` (`backend="openai-compat"`) using a mock `httpx.MockTransport` asserting separate `bible_model` and `translate_model` routing, `SeriesStyleGuide` glossary injection, and `duration_budget_ms` syllable constraints.
   - Test `POST /synthesize` with `MockFormantTTSAdapter` across all 4 `EmotionTag` values (`neutral`, `excited`, `angry`, `whisper`) and test `TTSManager` single-model load/unload unified-memory guard when switching adapters.
3. **GREEN — Implement Sidecar Modules:**
   - `voxdub_sidecar/models.py`: Pydantic v2 contract DTOs and structured `ErrorResponse`.
   - `voxdub_sidecar/audio_stubs.py`: NumPy/FFT vocal-band separator (`vocals.wav` + attenuated `background.wav`) and RMS-energy VAD segmenter/clipper for `/diarize-and-bank` and `/transcribe`.
   - `voxdub_sidecar/llm/`: `LLMAdapter` protocol, `StubLLMAdapter`, and `OpenAICompatibleLLMAdapter` (Ollama / `mlx_lm.server` / LM Studio / OpenAI-compatible JSON mode).
   - `voxdub_sidecar/tts/`: `TTSAdapter` protocol, `TTSManager` (single resident model + `gc.collect()` + Metal cache flush), `MockFormantTTSAdapter`, `ChatterboxMultilingualAdapter` (`chatterbox-mlx` / `chatterbox-tts`), and `ZonosMossAdapter` (`zonos` / `moss_tts` with isolated worker runner support).
   - `voxdub_sidecar/app.py`: FastAPI application binding endpoints + structured error handlers + script to export `../contract/openapi.json`.
4. **Verify & Export OpenAPI:** Run `uv run --directory sidecar pytest -v` and export `contract/openapi.json`.
5. **Commit:** `feat(sidecar): implement FastAPI sidecar with swappable LLM and TTS adapters`.

---

## Task 3: 10-Line Greek Cartoon TTS Benchmark (`sidecar/benchmarks/`)
1. **Create Benchmark Dataset (`sidecar/benchmarks/benchmark_lines_el.json`):**
   - 10 original, non-copyrighted cartoon English-to-Greek dialogue lines spanning `neutral`, `excited`, `angry`, and `whisper` with target `duration_budget_ms` windows.
2. **RED — Write Failing Benchmark Harness Tests (`sidecar/tests/test_benchmark_runner.py`):**
   - Test automatic 10 s reference `.wav` extraction when passed a video file (`ffmpeg`), multi-engine execution, RTF / duration-budget delta / peak RSS metrics calculation, and output of `benchmark_report.json` + `benchmark_report.md`.
3. **GREEN — Implement `sidecar/benchmarks/benchmark_greek_tts.py`:**
   - Supports `--ref-media <video_or_wav>`, `--engines chatterbox zonos` (or `moss_tts` / `mock`), `--lines`, and `--output-dir`.
   - Unloads each engine completely between passes to ensure clean 24 GB unified-memory measurements on Apple M4.
4. **Verify:** Run `uv run --directory sidecar pytest -v`.
5. **Commit:** `feat(sidecar): add 10-line Greek cartoon zero-shot TTS benchmark script`.

---

## Task 4: Rust `voxdub-core` — Schemas, SQLite Store & DAG State Machine (`rust/crates/voxdub-core`)
1. **Initialize Rust Workspace (`rust/Cargo.toml`) & `voxdub-core`:**
   - Dependencies: `serde`, `serde_json`, `schemars`, `sqlx` (`sqlite`, `runtime-tokio-rustls`), `tokio`, `sha2`, `hex`, `chrono`, `thiserror`, `async-trait`, `tempfile` (dev). Zero ML crates.
2. **RED — Write Failing Unit Tests in `voxdub-core`:**
   - Schema parity & JSON serialization round-trips matching `../../contract/schemas/*.schema.json`.
   - Deterministic `job_id` hashing across input digests, `target_lang`, `tts_engine`, and `llm_config`.
   - Atomic file write utility (`write_atomic_bytes` / `write_atomic_json`).
   - SQLite state ledger (`JobStore`): create job, record attestation, advance steps, query resumable steps, and purge single job / all jobs.
   - `DubOrchestrator`: full DAG execution (`Created` → `Completed`) against mock `SidecarApi` + `MediaEngine`, mid-run step failure handling, idempotent resume skipping already-completed steps on retry, and rejection of unattested jobs.
3. **GREEN — Implement `voxdub-core` Modules:**
   - `models.rs`, `atomic.rs`, `store.rs`, `traits.rs`, `orchestrator.rs`, `error.rs`.
4. **Verify:** `cargo test -p voxdub-core`.
5. **Commit:** `feat(core): implement domain schemas, SQLite ledger, and idempotent DAG orchestrator`.

---

## Task 5: Rust `voxdub-media` — `ffmpeg` Demux, Align/Duck/Loudnorm, Mux & EU AI Act Provenance (`rust/crates/voxdub-media`)
1. **RED — Write Failing `ffmpeg` Integration Tests in `voxdub-media`:**
   - Helper generating a 3-second synthetic `.mp4` (`testsrc=size=320x240:rate=24` + `sine=frequency=440`) via `ffmpeg -f lavfi` inside `TempDir`.
   - Test `probe_media` returns accurate duration and audio/video presence.
   - Test `demux_to_wav` produces a valid 48 kHz PCM `.wav`.
   - Test `assemble_and_mix_dub` time-stretches an over-budget clip (`atempo` clamped `<= 1.20`), places lines at `start_ms` (`adelay`), ducks `background.wav` during speech intervals, and runs `loudnorm`.
   - Test `mux_with_provenance` produces a playable `.mp4` whose `ffprobe -show_format -print_format json` tags contain EU AI Act Article 50 synthetic-audio provenance fields (`ai_generated_audio=true`, `EU-AI-Act-Article-50`, `job_id`, `tts_engine`, `target_lang`).
2. **GREEN — Implement `voxdub-media`:**
   - Safe `tokio::process::Command` wrappers with explicit arg vectors, implementing `voxdub_core::MediaEngine`.
3. **Verify:** `cargo test -p voxdub-media`.
4. **Commit:** `feat(media): implement ffmpeg demux, ducking, loudnorm, mux, and EU AI Act provenance`.

---

## Task 6: Rust `voxdub-client` & `voxdub-cli` — Sidecar Lifecycle, `voxdub dub run` & `voxdub purge`
1. **RED — Write Failing Client & End-to-End CLI Tests:**
   - `voxdub-client` integration test spawning the real `sidecar/` via `uv run` on an ephemeral `127.0.0.1` port, verifying `/health` and `/synthesize` (`mock`), and confirming process termination on `Drop`.
   - `voxdub-cli` end-to-end integration test (`assert_cmd` / `tokio::process::Command`):
     - Rejects `voxdub dub run` in non-TTY mode when `--attest-rights` is omitted.
     - Executes `voxdub dub run --source <en.mp4> --refs <el1.mp4> <el2.mp4> --target-lang el --tts-engine mock --llm-backend stub --attest-rights -o <dubbed_el.mp4>` on synthetic `lavfi` cartoon fixtures.
     - Asserts `<dubbed_el.mp4>` exists, has valid video+audio streams, and carries EU AI Act Article 50 metadata via `ffprobe`.
     - Re-runs the identical command and verifies cached DAG step hits.
     - Runs `voxdub purge --all` and asserts all `jobs/` directories and SQLite records are wiped.
2. **GREEN — Implement `voxdub-client` & `voxdub-cli`:**
   - `voxdub-client`: `SidecarProcessManager` + `HttpSidecarClient` (`reqwest`).
   - `voxdub-cli`: `clap` parser (`dub run` with all TTS & job-specific LLM flags + interactive TTY consent prompt; `purge --all | --job <id>`).
3. **Verify:** `cargo test --workspace`.
4. **Commit:** `feat(cli): add sidecar process manager, rights attestation, dub run, and purge commands`.

---

## Task 7: Local Apple Silicon Open-Weight TTS Setup, Benchmark Smoke Run & `README.md`
1. **Verify Local Apple Silicon TTS Engines in `sidecar/`:**
   - Validate local Apple Silicon installation/execution paths for `chatterbox` (`chatterbox-mlx` / `chatterbox-tts`) and `zonos` / `moss_tts` on Apple M4, ensuring clear setup instructions and clean adapter wiring.
   - Run `benchmark_greek_tts.py` into a temporary untracked directory to verify end-to-end benchmark report generation (`benchmark_report.md` & `benchmark_report.json`), then clean up temporary media artifacts so `git status` stays completely clean.
2. **Documentation (`README.md`):**
   - Document architecture, quickstart (`voxdub dub run`, `voxdub purge`), attaching job-specific LLMs (e.g., `ILSP/Llama-Krikri-8B-Instruct`, `EuroLLM-9B-Instruct`, `TowerInstruct` via Ollama or `mlx_lm.server`), running the 10-line Greek TTS benchmark, and compliance guardrails.
3. **Final Verification & Commit:**
   - Run full test suites (`uv run --directory sidecar pytest` and `cargo test --workspace`) and verify `git status` contains zero media/voice artifacts.
   - Commit: `docs: add README with quickstart, job-specific LLM setup, and Greek TTS benchmark guide`.
