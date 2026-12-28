# `voxdub` Phase 2 (Full Series ML Workflow) Implementation Plan

- **Spec Reference:** `docs/superpowers/specs/2026-12-28-voxdub-phase2-design.md`
- **Date:** 2026-12-28
- **Methodology:** Strict TDD (RED → GREEN → REFACTOR), parallel Rust + Python execution over locked `contract/`

---

## Task 1: Additive Contract Schema Updates (`contract/schemas/`)
1. Update `contract/schemas/speaker_bank.schema.json` (`CharacterVoiceProfile.embedding_centroid`: optional `number[] | null`).
2. Update `contract/schemas/dub_job_manifest.schema.json` (`series_id`: optional `string | null`, `separate_engine`, `diarize_engine`, `asr_engine`: optional `string`).
3. Validate all 6 JSON schemas and commit.

---

## Task 2: Python Sidecar Phase 2 ML Pipelines & Unified-Memory Coordinator (`sidecar/`)
1. **Dependencies & Isolation (`sidecar/` & `sidecar/workers/audio_ml/`):**
   - Resolve `demucs`, `pyannote.audio`, `whisperx`, and `scikit-learn` (or `scipy` agglomerative clustering) cleanly for Python 3.11 on Apple Silicon (`aarch64-apple-darwin`) without breaking `chatterbox-mlx 1.3.3` (using an isolated `sidecar/workers/audio_ml` `uv` environment if transitive `torch`/`transformers`/`diffusers` pins conflict with `chatterbox-mlx`).
2. **RED → GREEN TDD Modules:**
   - `voxdub_sidecar/memory.py`: `UnifiedMemoryCoordinator` enforcing at-most-one loaded heavy stage (`demucs`, `pyannote`, `whisperx`, `tts:*`) and `unload_all()` before Ollama LLM calls.
   - `voxdub_sidecar/separation/`: `DemucsSeparator` (`htdemucs` on `mps` with tiled chunking for 2-hour WAVs, summing `drums+bass+other` into `background.wav`) + `dsp_stub` fallback.
   - `voxdub_sidecar/diarization/`: `PyAnnoteVoiceBanker` (`pyannote/speaker-diarization-3.1` on `mps`, `HF_TOKEN` / `~/.cache/huggingface/token` discovery + `503 HF_TOKEN_REQUIRED` diagnostics, overlap-crosstalk filtering, cross-episode cosine agglomerative clustering into `<LANG>_CHAR_01..K`, `embedding_centroid` output) + `vad_stub` fallback.
   - `voxdub_sidecar/asr/`: `WhisperXTranscriber` (`large-v3-turbo` default, Wav2Vec2 word alignment on `mps`, `pyannote` speaker assignment `SRC_SPK_01..M` + `speaker_centroids` output) + `vad_stub` fallback.
   - `voxdub_sidecar/llm/openai_compat.py`: 20-segment sliding-context batch translation with 3-line lookback, 120-utterance representative sampling for `/extract-bible`, and JSON-repair retry.
   - `voxdub_sidecar/tts/chatterbox_adapter.py`: character/syllable-aware `max_new_tokens` (`min(900, max(160, len(text) * 4, words * 28))`) fixing Greek 6–9 word EOS truncation.
   - `voxdub_sidecar/app.py`: Wire `engine` selectors, `/health` (`hf_token_configured`, `loaded_stage`, available engines), and export `contract/openapi.json`.

---

## Task 3: Rust Phase 2 Series Profiles, Cosine Auto-Mapping & CLI (`rust/`)
1. **RED → GREEN TDD in `voxdub-core` & `voxdub-client`:**
   - Update models & wire DTOs (`embedding_centroid`, `speaker_centroids`, `engine` fields, `hf_token_configured`, `series_id`).
   - Add `series_profiles` SQLite table + `<data_dir>/profiles/<series_id>/` storage (`series_profile.json`, `speaker_bank.json`, editable `style_guide.json`, `voice_bank/*.wav`) and `purge_series` / updated `purge_all`.
   - Implement cosine-similarity greedy bipartite speaker matching (`build_auto_mapping_table_with_centroids`) + fallback.
   - Update `DubOrchestrator`:
     - `build_or_load_series_profile(...)` skipping reference Demucs/PyAnnote/WhisperX/Bible when cached in SQLite + disk, and always reading `profiles/<series_id>/style_guide.json` from disk so user edits take effect.
     - Support selective step invalidation (`store.invalidate_from_step(job_id, DagStep::Translated)`) when speaker mappings change.
2. **RED → GREEN TDD in `voxdub-cli`:**
   - `voxdub profile build` & `voxdub profile list`.
   - `voxdub map show --job <id>` & `voxdub map set --job <id> [--assign SRC_SPK_01=EL_CHAR_02 ...] [--skip SRC_SPK_03 ...]`.
   - `voxdub dub run` flags: `--series <id>`, `--separate-engine`, `--diarize-engine`, `--asr-engine`, `--llm-backend` (default `openai-compat`, default models `qwen2.5:14b`), `--interactive-map`, and pre-flight `hf_token_configured` check before Demucs runs.
   - `voxdub purge --series <id>` addition.

---

## Task 4: Cross-Process Integration, Release Binary Build & `README.md` Update
1. Run full `pytest` and `cargo test --workspace` suites (including live cross-process Rust CLI → Python sidecar E2E tests for `profile build`, `dub run --series`, `map show`, `map set`, and `purge --all`).
2. Rebuild optimized `--release` binary (`rust/target/release/voxdub`) and update `README.md` with Phase 2 HuggingFace `HF_TOKEN` setup + `profile` / `map` / `dub run` commands for `~/Downloads/en.mp4` and `~/Downloads/gr1..gr4.mp4`.
