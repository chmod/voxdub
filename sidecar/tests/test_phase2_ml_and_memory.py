"""Phase 2 TDD tests for UnifiedMemoryCoordinator, batched LLM, Chatterbox EOS, and ML stages."""

from __future__ import annotations

import importlib.util as importlib_util
import json
import sys
import types
from pathlib import Path

import httpx
import jsonschema
import numpy as np
import pytest
import soundfile as sf

from voxdub_sidecar.llm import OpenAICompatibleLLMAdapter
from voxdub_sidecar.memory import UnifiedMemoryCoordinator
from voxdub_sidecar.models import (
    CharacterVoiceProfile,
    DagStep,
    DubJobManifest,
    EmotionTag,
    GlossaryTerm,
    LlmJobConfig,
    MappingTable,
    RightsAttestation,
    SeriesStyleGuide,
    SidecarError,
    SpeakerBank,
    SpeakerMapEntry,
    StepRecord,
    StyleCharacterEntry,
    TranscriptSegment,
    VoiceRefClip,
)
from voxdub_sidecar.tts import (
    ChatterboxMultilingualAdapter,
    SynthesisMetrics,
    TTSManager,
)
from voxdub_sidecar.tts.chatterbox_adapter import estimate_multilingual_max_tokens

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contract" / "schemas"


def _validate_schema(payload: dict, schema_filename: str) -> None:
    schema = json.loads((SCHEMAS_DIR / schema_filename).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(payload)


def test_unified_memory_coordinator_switches_stages_and_integrates_with_tts_manager(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    flush_calls: list[str] = []

    coordinator = UnifiedMemoryCoordinator(
        cache_clear_fn=lambda: flush_calls.append("flush"),
    )
    assert coordinator.loaded_stage is None

    # 1. Acquire demucs
    h1 = coordinator.acquire(
        "demucs",
        loader_fn=lambda: (events.append("load:demucs") or {"model": "htdemucs"}),
        unloader_fn=lambda: events.append("unload:demucs"),
    )
    assert h1 == {"model": "htdemucs"}
    assert coordinator.loaded_stage == "demucs"

    # Re-acquiring same stage returns cached handle without reloading
    h1_again = coordinator.acquire(
        "demucs",
        loader_fn=lambda: (events.append("reload:demucs") or {"model": "htdemucs2"}),
        unloader_fn=lambda: events.append("unload:demucs"),
    )
    assert h1_again is h1
    assert events == ["load:demucs"]

    # 2. Switching to pyannote unloads demucs and flushes unified memory caches first
    flushes_before = len(flush_calls)
    h2 = coordinator.acquire(
        "pyannote",
        loader_fn=lambda: (events.append("load:pyannote") or {"model": "pyannote3.1"}),
        unloader_fn=lambda: events.append("unload:pyannote"),
    )
    assert h2 == {"model": "pyannote3.1"}
    assert coordinator.loaded_stage == "pyannote"
    assert events == ["load:demucs", "unload:demucs", "load:pyannote"]
    assert len(flush_calls) > flushes_before

    # 3. TTSManager sharing the same coordinator unloads pyannote when loading tts:mock
    class DummyTTS:
        name = "mock"
        is_loaded = False

        def load(self) -> None:
            events.append("load:tts:mock")
            self.is_loaded = True

        def unload(self) -> None:
            events.append("unload:tts:mock")
            self.is_loaded = False

        def synthesize(
            self,
            text: str,
            target_lang: str,
            ref_wav_path: Path,
            emotion: EmotionTag,
            output_wav_path: Path,
        ) -> SynthesisMetrics:
            _ = (text, target_lang, ref_wav_path, emotion)
            sf.write(output_wav_path, np.zeros(2400, dtype=np.float32), 24000)
            return SynthesisMetrics(str(output_wav_path), 100, 24000, 0.01)

    dummy_tts = DummyTTS()
    tts_mgr = TTSManager(adapters={"mock": dummy_tts}, coordinator=coordinator)
    ref_wav = tmp_path / "ref.wav"
    sf.write(ref_wav, np.zeros(2400, dtype=np.float32), 24000)

    tts_mgr.synthesize(
        tts_engine="mock",
        text="Γεια!",
        target_lang="el",
        ref_wav_path=ref_wav,
        emotion=EmotionTag.NEUTRAL,
        output_wav_path=tmp_path / "out.wav",
    )
    assert coordinator.loaded_stage == "tts:mock"
    assert tts_mgr.loaded_tts == "mock"
    assert dummy_tts.is_loaded is True
    assert events == [
        "load:demucs",
        "unload:demucs",
        "load:pyannote",
        "unload:pyannote",
        "load:tts:mock",
    ]

    # 4. unload_all() (used before local Ollama LLM calls) unloads TTS and resets both states
    coordinator.unload_all()
    assert coordinator.loaded_stage is None
    assert tts_mgr.loaded_tts is None
    assert dummy_tts.is_loaded is False
    assert events[-1] == "unload:tts:mock"


def test_phase2_schema_parity_for_embedding_centroid_and_manifest() -> None:
    bank_with_centroid = SpeakerBank(
        series_id="space_owls_s01",
        target_lang="el",
        characters=[
            CharacterVoiceProfile(
                speaker_id="EL_CHAR_01",
                display_name="Captain Hoot",
                clips=[
                    VoiceRefClip(
                        clip_id="clip_001",
                        wav_path="/tmp/EL_CHAR_01_clip_001.wav",
                        duration_ms=5200,
                        emotion=EmotionTag.EXCITED,
                        energy_db=-16.2,
                    )
                ],
                embedding_centroid=[0.6, 0.8, 0.0],
            ),
            CharacterVoiceProfile(
                speaker_id="EL_CHAR_02",
                display_name="First Mate",
                clips=[],
                embedding_centroid=None,
            ),
        ],
    )
    _validate_schema(bank_with_centroid.model_dump(mode="json"), "speaker_bank.schema.json")

    manifest_cached_series = DubJobManifest(
        job_id="0123456789abcdef0123456789abcdef",
        source_video_path="/tmp/en.mp4",
        source_video_sha256="a" * 64,
        reference_video_paths=[],
        reference_video_sha256s=[],
        series_id="space_owls_s01",
        separate_engine="demucs",
        diarize_engine="pyannote",
        asr_engine="whisperx",
        source_lang="en",
        target_lang="el",
        tts_engine="chatterbox",
        llm_config=LlmJobConfig(
            backend="openai-compat",
            base_url="http://127.0.0.1:11434/v1",
            bible_model="qwen2.5:14b",
            translate_model="qwen2.5:14b",
        ),
        attestation=RightsAttestation(
            attested=True,
            attested_at_utc="2026-12-28T09:00:00Z",
            method="cli_flag",
        ),
        current_step=DagStep.COMPLETED,
        steps={
            DagStep.COMPLETED.value: StepRecord(
                status="completed",
                updated_at_utc="2026-12-28T09:10:00Z",
                artifact_paths=["/tmp/out.mp4"],
                error=None,
            )
        },
        output_video_path="/tmp/out.mp4",
    )
    _validate_schema(manifest_cached_series.model_dump(mode="json"), "dub_job_manifest.schema.json")


def test_chatterbox_greek_max_new_tokens_prevents_premature_eos_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    greek_line = "Κοίτα πόσο γρήγορα ανεβαίνει η ενέργεια!"
    budget = estimate_multilingual_max_tokens(greek_line)
    assert budget >= 160
    assert budget <= 900

    very_long = " ".join(["υπερταχύτατος"] * 50)
    assert estimate_multilingual_max_tokens(very_long) == 900

    gen_calls: list[dict] = []

    class FakeMLXModel:
        sr = 24000

        @classmethod
        def from_pretrained(cls, **kwargs):
            _ = kwargs
            return cls()

        def prepare_conditionals(self, wav_fpath: str, exaggeration: float = 0.5) -> None:
            _ = (wav_fpath, exaggeration)

        def generate(self, text: str, **kwargs):
            gen_calls.append({"text": text, **kwargs})
            return np.full((1, 4800), 0.1, dtype=np.float32)

    fake_pkg = types.ModuleType("chatterbox")
    fake_pkg.__path__ = []
    fake_mlx_mod = types.ModuleType("chatterbox.mtl_tts_mlx")
    fake_mlx_mod.ChatterboxMultilingualTTSMLX = FakeMLXModel

    monkeypatch.setitem(sys.modules, "chatterbox", fake_pkg)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts_mlx", fake_mlx_mod)
    monkeypatch.setattr(
        importlib_util,
        "find_spec",
        lambda name, *a, **kw: types.SimpleNamespace(name=name)
        if name in {"chatterbox", "chatterbox.mtl_tts_mlx"}
        else None,
    )

    ref_wav = tmp_path / "ref.wav"
    sf.write(ref_wav, np.zeros(4800, dtype=np.float32), 24000)

    cb = ChatterboxMultilingualAdapter()
    cb.load()
    cb.synthesize(greek_line, "el", ref_wav, EmotionTag.EXCITED, tmp_path / "greek.wav")
    assert len(gen_calls) == 1
    assert "max_new_tokens" in gen_calls[0]
    assert gen_calls[0]["max_new_tokens"] >= 160


def test_openai_llm_adapter_samples_120_bible_utterances_and_batches_45_segments_with_retry() -> None:
    bible_payloads: list[dict] = []
    translate_payloads: list[dict] = []
    batch2_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal batch2_attempts
        body = json.loads(request.content.decode("utf-8"))
        user_msg = json.loads(body["messages"][-1]["content"])

        if "reference_utterances" in user_msg:
            bible_payloads.append(user_msg)
            reply = {
                "series_id": "owl_squad",
                "source_lang": "en",
                "target_lang": "el",
                "characters": [
                    {
                        "speaker_id": "EL_CHAR_01",
                        "canonical_name": "Χουτ",
                        "grammatical_gender": "masculine",
                        "register_notes": "Ενεργητικός",
                        "catchphrases": [],
                    }
                ],
                "glossary": [],
                "general_tone_notes": "Περιπέτεια",
            }
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": json.dumps(reply)}}]},
            )

        translate_payloads.append(user_msg)
        batch_segs = user_msg["segments"]

        # Inject failures on the 2nd batch (first attempt malformed JSON, second attempt missing 1 ID)
        if batch_segs[0]["segment_id"] == "seg_0021":
            batch2_attempts += 1
            if batch2_attempts == 1:
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": "{not valid json"}}]},
                )
            if batch2_attempts == 2:
                partial = {
                    "translations": [
                        {"segment_id": s["segment_id"], "translated_text": f"ΕΛ_{s['segment_id']}"}
                        for s in batch_segs[:-1]
                    ]
                }
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"role": "assistant", "content": json.dumps(partial)}}
                        ]
                    },
                )

        reply = {
            "translations": [
                {"segment_id": s["segment_id"], "translated_text": f"ΕΛ_{s['segment_id']}"}
                for s in batch_segs
            ]
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": json.dumps(reply)}}]},
        )

    adapter = OpenAICompatibleLLMAdapter(
        "http://127.0.0.1:11434/v1",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    # 1. Test /extract-bible with 300 reference segments (+ empty ones) -> uniformly samples 120
    ref_segs = [
        TranscriptSegment(
            segment_id=f"ref_{i:04d}",
            start_ms=i * 1000,
            end_ms=i * 1000 + 800,
            duration_budget_ms=800,
            source_speaker_cluster=f"SRC_SPK_{(i % 3) + 1:02d}",
            emotion=EmotionTag.NEUTRAL,
            source_text="   " if i % 10 == 0 else f"Utterance number {i}",
        )
        for i in range(1, 301)
    ]
    bank = SpeakerBank(
        series_id="owl_squad",
        target_lang="el",
        characters=[CharacterVoiceProfile(speaker_id="EL_CHAR_01", display_name="C1", clips=[])],
    )
    guide = adapter.extract_style_guide(
        series_id="owl_squad",
        source_lang="en",
        target_lang="el",
        reference_segments=ref_segs,
        speaker_bank=bank,
        model="qwen2.5:14b",
    )
    assert len(bible_payloads) == 1
    sampled = bible_payloads[0]["reference_utterances"]
    assert len(sampled) == 120
    assert all(item["text"].strip() != "" for item in sampled)
    # Must span beginning and end of timeline (not just first 120!)
    assert sampled[0]["segment_id"] == "ref_0001"
    assert int(sampled[-1]["segment_id"].split("_")[1]) >= 295

    # 2. Test /translate with 45 mapped segments + 2 skip_sfx segments
    src_segments: list[TranscriptSegment] = []
    for i in range(1, 46):
        src_segments.append(
            TranscriptSegment(
                segment_id=f"seg_{i:04d}",
                start_ms=i * 1000,
                end_ms=i * 1000 + 900,
                duration_budget_ms=900,
                source_speaker_cluster="SRC_SPK_01",
                emotion=EmotionTag.NEUTRAL,
                source_text=f"Source line {i}",
            )
        )
        if i in {10, 30}:
            src_segments.append(
                TranscriptSegment(
                    segment_id=f"sfx_{i:04d}",
                    start_ms=i * 1000 + 910,
                    end_ms=i * 1000 + 990,
                    duration_budget_ms=80,
                    source_speaker_cluster="SRC_SFX_01",
                    emotion=EmotionTag.EXCITED,
                    source_text="[boom]",
                )
            )

    mapping = MappingTable(
        job_id="job_batch_45",
        entries=[
            SpeakerMapEntry(
                source_speaker_cluster="SRC_SPK_01",
                action="map",
                target_speaker_id="EL_CHAR_01",
            ),
            SpeakerMapEntry(
                source_speaker_cluster="SRC_SFX_01",
                action="skip_sfx",
                target_speaker_id=None,
            ),
        ],
    )

    translated = adapter.translate_segments(
        source_lang="en",
        target_lang="el",
        segments=src_segments,
        style_guide=guide,
        mapping=mapping,
        model="qwen2.5:14b",
    )

    assert len(translated) == 47
    # 3 logical batches: batch 1 (1 attempt, 20 segs), batch 2 (3 attempts, 20 segs), batch 3 (1 attempt, 5 segs)
    assert batch2_attempts == 3
    assert len(translate_payloads) == 5

    first_batch_req = translate_payloads[0]
    second_batch_req = translate_payloads[1]
    third_batch_req = translate_payloads[-1]

    assert len(first_batch_req["segments"]) == 20
    assert first_batch_req["preceding_context"] == []

    assert len(second_batch_req["segments"]) == 20
    assert [c["segment_id"] for c in second_batch_req["preceding_context"]] == [
        "seg_0018",
        "seg_0019",
        "seg_0020",
    ]
    assert second_batch_req["preceding_context"][-1]["translated_text"] == "ΕΛ_seg_0020"

    assert len(third_batch_req["segments"]) == 5
    assert [c["segment_id"] for c in third_batch_req["preceding_context"]] == [
        "seg_0038",
        "seg_0039",
        "seg_0040",
    ]

    for seg in translated:
        if seg.source_speaker_cluster == "SRC_SFX_01":
            assert seg.translated_text is None
        else:
            assert seg.translated_text == f"ΕΛ_{seg.segment_id}"


def test_hf_token_discovery_and_503_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voxdub_sidecar.hf_auth import (
        is_hf_token_configured,
        require_hf_token,
        resolve_hf_token,
    )

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    assert resolve_hf_token(home_dir=fake_home) is None
    assert is_hf_token_configured(home_dir=fake_home) is False

    with pytest.raises(SidecarError) as exc_info:
        require_hf_token(step="diarize-and-bank", home_dir=fake_home)
    err = exc_info.value
    assert err.code == "HF_TOKEN_REQUIRED"
    assert err.step == "diarize-and-bank"
    assert err.status_code == 503
    assert err.retriable is False
    assert "https://huggingface.co/pyannote/speaker-diarization-3.1" in err.message
    assert "https://huggingface.co/pyannote/segmentation-3.0" in err.message
    assert "HF_TOKEN" in err.message

    # Cached token file
    token_file = fake_home / ".cache" / "huggingface" / "token"
    token_file.parent.mkdir(parents=True)
    token_file.write_text("  hf_from_cache_file  \n", encoding="utf-8")
    assert is_hf_token_configured(home_dir=fake_home) is True
    assert require_hf_token(step="transcribe", home_dir=fake_home) == "hf_from_cache_file"

    # HUGGING_FACE_HUB_TOKEN overrides cache file
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_from_hub_env")
    assert resolve_hf_token(home_dir=fake_home) == "hf_from_hub_env"

    # HF_TOKEN has highest priority
    monkeypatch.setenv("HF_TOKEN", "hf_primary_env")
    assert resolve_hf_token(home_dir=fake_home) == "hf_primary_env"


def test_demucs_tiled_stream_crossfade_preserves_exact_frame_count_without_seams(
    tmp_path: Path,
) -> None:
    from voxdub_sidecar.separation.demucs_adapter import tile_separate_wav_file

    sr = 24000
    # Prime sample length spanning 3 overlapping tiles (chunk=0.9s, crossfade=0.15s)
    total_frames = 53_003
    t = np.arange(total_frames, dtype=np.float32) / float(sr)
    stereo = np.stack(
        [
            0.4 * np.sin(2.0 * np.pi * 440.0 * t),
            0.3 * np.cos(2.0 * np.pi * 660.0 * t),
        ],
        axis=1,
    )
    in_wav = tmp_path / "tiled_in.wav"
    sf.write(in_wav, stereo, sr, subtype="PCM_16")

    tile_calls: list[int] = []

    def deterministic_tile_fn(chunk: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
        assert sample_rate == sr
        tile_calls.append(chunk.shape[0])
        return chunk * 0.75, chunk * 0.25

    out_dir = tmp_path / "stems"
    voc_path, bg_path = tile_separate_wav_file(
        input_wav_path=in_wav,
        output_dir=out_dir,
        tile_fn=deterministic_tile_fn,
        chunk_duration_s=0.9,
        crossfade_s=0.15,
        step="separate",
    )

    assert len(tile_calls) == 3
    assert list(out_dir.glob("*tmp*")) + list(out_dir.glob(".*tmp*")) == []
    voc, voc_sr = sf.read(voc_path, dtype="float32", always_2d=True)
    bg, bg_sr = sf.read(bg_path, dtype="float32", always_2d=True)
    orig, _ = sf.read(in_wav, dtype="float32", always_2d=True)

    assert voc_sr == sr and bg_sr == sr
    assert voc.shape == (total_frames, 2)
    assert bg.shape == (total_frames, 2)
    # Sum of crossfaded 0.75*x and 0.25*x equals original signal within PCM_16 quantization tolerance
    np.testing.assert_allclose(voc + bg, orig, atol=2e-4)


def test_pyannote_overlap_stripping_and_multi_episode_cosine_clustering(
    tmp_path: Path,
) -> None:
    from voxdub_sidecar.diarization.pyannote_adapter import (
        EpisodeTurnEmbedding,
        bank_clustered_turns,
        strip_overlapping_turns,
    )

    # 1. Verify overlapping crosstalk interval [1.5, 2.5] is stripped cleanly
    raw_turns = [
        (0.0, 4.6, "SPEAKER_00"),  # solo [0.0, 1.5] (1.5s < 1.8s) and solo [2.5, 4.6] (2.1s >= 1.8s)
        (1.5, 2.5, "SPEAKER_01"),  # completely overlapped by SPEAKER_00 -> stripped!
        (5.0, 7.4, "SPEAKER_01"),  # clean solo 2.4s >= 1.8s
    ]
    clean = strip_overlapping_turns(raw_turns, min_duration_s=1.8)
    assert len(clean) == 2
    assert clean[0][2] == "SPEAKER_00"
    assert clean[0][0] == pytest.approx(2.5)
    assert clean[0][1] == pytest.approx(4.6)
    assert clean[1][2] == "SPEAKER_01"
    assert clean[1][0] == pytest.approx(5.0)
    assert clean[1][1] == pytest.approx(7.4)

    # 2. Create 3 synthetic reference episode WAVs (12s each) and synthetic turn embeddings
    sr = 16000
    ep_paths: list[Path] = []
    for ep_idx in range(3):
        t = np.linspace(0.0, 12.0, 12 * sr, endpoint=False, dtype=np.float32)
        wav = 0.28 * np.sin(2.0 * np.pi * (220.0 + 40.0 * ep_idx) * t)
        p = tmp_path / f"gr{ep_idx + 1}_vocals.wav"
        sf.write(p, wav, sr, subtype="PCM_16")
        ep_paths.append(p)

    def _l2(vec: list[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        return arr / float(np.linalg.norm(arr))

    # Voice A: total 17s across ep0, ep1, ep2 (should rank #1 -> EL_CHAR_01)
    # Voice B: total 10s across ep0, ep2 (should rank #2 -> EL_CHAR_02)
    # Voice C: total 5s in ep1 (should rank #3 -> EL_CHAR_03)
    turns = [
        EpisodeTurnEmbedding(0, 0.0, 5.0, _l2([0.99, 0.05, 0.0, 0.0])),   # Voice B (5s)
        EpisodeTurnEmbedding(0, 5.5, 11.5, _l2([0.04, 0.99, 0.01, 0.0])), # Voice A (6s)
        EpisodeTurnEmbedding(1, 0.0, 5.0, _l2([0.0, 0.02, 0.99, 0.03])),  # Voice C (5s)
        EpisodeTurnEmbedding(1, 5.5, 11.0, _l2([0.01, 0.98, -0.02, 0.0])),# Voice A (5.5s)
        EpisodeTurnEmbedding(2, 0.0, 5.5, _l2([-0.02, 0.99, 0.01, 0.0])), # Voice A (5.5s)
        EpisodeTurnEmbedding(2, 6.0, 11.0, _l2([0.98, -0.03, 0.02, 0.0])),# Voice B (5s)
    ]

    out_dir = tmp_path / "voice_bank"
    bank = bank_clustered_turns(
        series_id="owl_squad",
        target_lang="el",
        vocals_wav_paths=ep_paths,
        turns=turns,
        output_dir=out_dir,
        distance_threshold=0.35,
    )

    _validate_schema(bank.model_dump(mode="json"), "speaker_bank.schema.json")
    assert [c.speaker_id for c in bank.characters] == [
        "EL_CHAR_01",
        "EL_CHAR_02",
        "EL_CHAR_03",
    ]
    # EL_CHAR_01 corresponds to Voice A (dominant Y axis ~ [0, 1, 0, 0])
    c1_vec = np.asarray(bank.characters[0].embedding_centroid, dtype=np.float32)
    c2_vec = np.asarray(bank.characters[1].embedding_centroid, dtype=np.float32)
    c3_vec = np.asarray(bank.characters[2].embedding_centroid, dtype=np.float32)
    assert np.linalg.norm(c1_vec) == pytest.approx(1.0, abs=1e-5)
    assert np.linalg.norm(c2_vec) == pytest.approx(1.0, abs=1e-5)
    assert np.linalg.norm(c3_vec) == pytest.approx(1.0, abs=1e-5)
    assert c1_vec[1] > 0.95
    assert c2_vec[0] > 0.95
    assert c3_vec[2] > 0.95

    for char in bank.characters:
        assert 1 <= len(char.clips) <= 6
        for clip in char.clips:
            assert Path(clip.wav_path).is_file()
            assert clip.duration_ms >= 4000


def test_whisperx_postprocess_normalizes_speakers_by_talk_time_and_computes_centroids(
    tmp_path: Path,
) -> None:
    from voxdub_sidecar.asr.whisperx_adapter import build_transcribe_output_from_raw

    sr = 16000
    t = np.linspace(0.0, 6.0, 6 * sr, endpoint=False, dtype=np.float32)
    wav_path = tmp_path / "en_vocals.wav"
    sf.write(wav_path, 0.3 * np.sin(2.0 * np.pi * 350.0 * t), sr, subtype="PCM_16")

    raw_segments = [
        {"start": 0.2, "end": 1.4, "text": " Quick check! ", "speaker": "SPEAKER_00"},
        {"start": 1.6, "end": 5.2, "text": "Main character speaks much longer here.", "speaker": "SPEAKER_01"},
        {"start": 5.3, "end": 5.3, "text": "Zero-width timestamp guard", "speaker": "SPEAKER_01"},
    ]
    raw_embeddings = {
        "SPEAKER_00": [3.0, 4.0, 0.0],
        "SPEAKER_01": [0.0, 0.0, 5.0],
    }

    segments, centroids = build_transcribe_output_from_raw(
        vocals_wav_path=wav_path,
        raw_segments=raw_segments,
        raw_speaker_embeddings=raw_embeddings,
        diarize=True,
    )
    assert len(segments) == 3
    # SPEAKER_01 spoke 3.6s vs SPEAKER_00 1.2s -> SPEAKER_01 becomes SRC_SPK_01!
    assert segments[0].source_speaker_cluster == "SRC_SPK_02"
    assert segments[1].source_speaker_cluster == "SRC_SPK_01"
    assert segments[2].source_speaker_cluster == "SRC_SPK_01"
    assert segments[2].end_ms > segments[2].start_ms
    assert segments[2].duration_budget_ms >= 1
    for seg in segments:
        _validate_schema(seg.model_dump(mode="json"), "transcript_segment.schema.json")

    assert set(centroids.keys()) == {"SRC_SPK_01", "SRC_SPK_02"}
    assert centroids["SRC_SPK_01"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-5)
    assert centroids["SRC_SPK_02"] == pytest.approx([0.6, 0.8, 0.0], abs=1e-5)


def test_phase2_endpoints_engine_normalization_health_and_hf_token_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from voxdub_sidecar.app import create_app

    fake_home = tmp_path / "empty_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    client = TestClient(create_app())

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["loaded_tts"] is None
    assert health["loaded_stage"] is None
    assert health["available_tts"] == ["mock", "chatterbox", "zonos", "moss_tts"]
    assert health["available_separate_engines"] == ["demucs", "dsp_stub"]
    assert health["available_diarize_engines"] == ["pyannote", "vad_stub"]
    assert health["available_asr_engines"] == ["whisperx", "vad_stub"]
    assert health["hf_token_configured"] is False

    sr = 24000
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, 0.25 * np.sin(2.0 * np.pi * 440.0 * t), sr, subtype="PCM_16")

    # Hyphenated engine aliases ("dsp-stub", "vad-stub") normalize and succeed
    r_sep = client.post(
        "/separate",
        json={
            "job_id": "j1",
            "input_wav_path": str(wav_path),
            "output_dir": str(tmp_path / "stems"),
            "engine": "dsp-stub",
        },
    )
    assert r_sep.status_code == 200

    r_bank_stub = client.post(
        "/diarize-and-bank",
        json={
            "job_id": "j1",
            "series_id": "s1",
            "target_lang": "el",
            "vocals_wav_paths": [str(wav_path)],
            "output_dir": str(tmp_path / "bank"),
            "engine": "vad-stub",
        },
    )
    assert r_bank_stub.status_code == 200
    assert r_bank_stub.json()["characters"][0]["embedding_centroid"] is None

    r_asr_stub = client.post(
        "/transcribe",
        json={
            "job_id": "j1",
            "lang": "en",
            "vocals_wav_path": str(wav_path),
            "engine": "vad-stub",
        },
    )
    assert r_asr_stub.status_code == 200
    assert r_asr_stub.json()["speaker_centroids"] == {}

    # Unknown engine names return 400 INVALID_ENGINE
    for endpoint, payload in [
        (
            "/separate",
            {
                "job_id": "j1",
                "input_wav_path": str(wav_path),
                "output_dir": str(tmp_path / "o"),
                "engine": "spleeter",
            },
        ),
        (
            "/diarize-and-bank",
            {
                "job_id": "j1",
                "series_id": "s1",
                "target_lang": "el",
                "vocals_wav_paths": [str(wav_path)],
                "output_dir": str(tmp_path / "b"),
                "engine": "nemo",
            },
        ),
        (
            "/transcribe",
            {
                "job_id": "j1",
                "lang": "en",
                "vocals_wav_path": str(wav_path),
                "engine": "vosk",
            },
        ),
    ]:
        r_bad = client.post(endpoint, json=payload)
        assert r_bad.status_code == 400
        assert r_bad.json()["code"] == "INVALID_ENGINE"

    # Missing HF_TOKEN returns 503 HF_TOKEN_REQUIRED on pyannote and whisperx(diarize=True)
    r_pyannote = client.post(
        "/diarize-and-bank",
        json={
            "job_id": "j1",
            "series_id": "s1",
            "target_lang": "el",
            "vocals_wav_paths": [str(wav_path)],
            "output_dir": str(tmp_path / "b_py"),
        },
    )
    assert r_pyannote.status_code == 503
    assert r_pyannote.json()["code"] == "HF_TOKEN_REQUIRED"

    r_whisperx = client.post(
        "/transcribe",
        json={
            "job_id": "j1",
            "lang": "en",
            "vocals_wav_path": str(wav_path),
        },
    )
    assert r_whisperx.status_code == 503
    assert r_whisperx.json()["code"] == "HF_TOKEN_REQUIRED"


def test_demucs_real_htdemucs_smoke_on_synthetic_wav_and_ollama_unload(
    tmp_path: Path,
) -> None:
    from fastapi.testclient import TestClient

    from voxdub_sidecar.app import create_app

    sr = 24000
    t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
    mix = 0.25 * np.sin(2.0 * np.pi * 110.0 * t) + 0.30 * np.sin(2.0 * np.pi * 880.0 * t)
    in_wav = tmp_path / "smoke_1p5s.wav"
    sf.write(in_wav, mix, sr, subtype="PCM_16")

    app_instance = create_app()
    client = TestClient(app_instance)

    stems_dir = tmp_path / "demucs_stems"
    resp = client.post(
        "/separate",
        json={
            "job_id": "job_demucs_smoke",
            "input_wav_path": str(in_wav),
            "output_dir": str(stems_dir),
            "engine": "demucs",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    voc_path = Path(body["vocals_wav_path"])
    bg_path = Path(body["background_wav_path"])
    assert voc_path.is_file()
    assert bg_path.is_file()
    assert list(stems_dir.glob("*tmp*")) + list(stems_dir.glob(".*tmp*")) == []

    voc_info = sf.info(str(voc_path))
    bg_info = sf.info(str(bg_path))
    assert voc_info.samplerate == sr
    assert bg_info.samplerate == sr
    assert voc_info.frames == int(1.5 * sr)
    assert bg_info.frames == int(1.5 * sr)

    # /health reports demucs as the active loaded_stage
    assert client.get("/health").json()["loaded_stage"] == "demucs"

    # Calling coordinator.unload_all() terminates/unloads the heavy ML stage cleanly
    app_instance.state.memory_coordinator.unload_all()
    assert client.get("/health").json()["loaded_stage"] is None


def test_extract_bible_and_translate_unload_active_stage_before_openai_compat_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    import voxdub_sidecar.app as app_mod
    from voxdub_sidecar.app import create_app

    app_instance = create_app()
    client = TestClient(app_instance)
    coordinator: UnifiedMemoryCoordinator = app_instance.state.memory_coordinator

    # Load mock TTS so a stage ("tts:mock") is resident
    ref_wav = tmp_path / "ref.wav"
    sf.write(ref_wav, np.zeros(4800, dtype=np.float32), 24000)
    r_synth = client.post(
        "/synthesize",
        json={
            "job_id": "j_mem",
            "tts_engine": "mock",
            "target_lang": "el",
            "text": "Γεια!",
            "ref_wav_path": str(ref_wav),
            "emotion": "neutral",
            "output_wav_path": str(tmp_path / "out.wav"),
        },
    )
    assert r_synth.status_code == 200
    assert coordinator.loaded_stage == "tts:mock"

    observed_stages_during_llm: list[str | None] = []

    class InspectingLLMAdapter:
        def extract_style_guide(
            self,
            series_id: str,
            source_lang: str,
            target_lang: str,
            reference_segments: list[TranscriptSegment],
            speaker_bank: SpeakerBank,
            model: str,
        ) -> SeriesStyleGuide:
            _ = (reference_segments, speaker_bank, model)
            observed_stages_during_llm.append(coordinator.loaded_stage)
            return SeriesStyleGuide(
                series_id=series_id,
                source_lang=source_lang,
                target_lang=target_lang,
                characters=[
                    StyleCharacterEntry(
                        speaker_id="EL_CHAR_01",
                        canonical_name="Χουτ",
                        grammatical_gender="masculine",
                        register_notes="Καρτούν",
                        catchphrases=[],
                    )
                ],
                glossary=[],
                general_tone_notes="Ζωηρό",
            )

        def translate_segments(
            self,
            source_lang: str,
            target_lang: str,
            segments: list[TranscriptSegment],
            style_guide: SeriesStyleGuide,
            mapping: MappingTable,
            model: str,
        ) -> list[TranscriptSegment]:
            _ = (source_lang, target_lang, style_guide, mapping, model)
            observed_stages_during_llm.append(coordinator.loaded_stage)
            return [s.model_copy(update={"translated_text": "Γεια!"}) for s in segments]

    monkeypatch.setattr(app_mod, "build_llm_adapter", lambda cfg: InspectingLLMAdapter())

    # 1. With backend == "stub", resident stage is NOT unnecessarily unloaded
    r_bible_stub = client.post(
        "/extract-bible",
        json={
            "job_id": "j_mem",
            "series_id": "s1",
            "source_lang": "en",
            "target_lang": "el",
            "reference_segments": [],
            "speaker_bank": {"series_id": "s1", "target_lang": "el", "characters": []},
            "llm_config": {
                "backend": "stub",
                "base_url": "http://127.0.0.1:11434/v1",
                "bible_model": "stub",
                "translate_model": "stub",
            },
        },
    )
    assert r_bible_stub.status_code == 200
    assert observed_stages_during_llm == ["tts:mock"]

    # 2. With backend == "openai-compat", active stage is unloaded BEFORE calling Ollama!
    r_bible_oa = client.post(
        "/extract-bible",
        json={
            "job_id": "j_mem",
            "series_id": "s1",
            "source_lang": "en",
            "target_lang": "el",
            "reference_segments": [],
            "speaker_bank": {"series_id": "s1", "target_lang": "el", "characters": []},
            "llm_config": {
                "backend": "openai-compat",
                "base_url": "http://127.0.0.1:11434/v1",
                "bible_model": "qwen2.5:14b",
                "translate_model": "qwen2.5:14b",
            },
        },
    )
    assert r_bible_oa.status_code == 200
    assert observed_stages_during_llm[-1] is None
    assert client.get("/health").json()["loaded_tts"] is None

    # Re-acquire stage and verify /translate also unloads before calling Ollama
    coordinator.acquire("demucs", lambda: "fake_demucs", lambda: None)
    assert coordinator.loaded_stage == "demucs"

    r_trans_oa = client.post(
        "/translate",
        json={
            "job_id": "j_mem",
            "source_lang": "en",
            "target_lang": "el",
            "segments": [
                {
                    "segment_id": "seg_0001",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "duration_budget_ms": 1000,
                    "source_speaker_cluster": "SRC_SPK_01",
                    "emotion": "neutral",
                    "source_text": "Hi!",
                    "translated_text": None,
                    "synthesized_wav_path": None,
                }
            ],
            "style_guide": r_bible_oa.json(),
            "mapping": {"job_id": "j_mem", "entries": []},
            "llm_config": {
                "backend": "openai-compat",
                "base_url": "http://127.0.0.1:11434/v1",
                "bible_model": "qwen2.5:14b",
                "translate_model": "qwen2.5:14b",
            },
        },
    )
    assert r_trans_oa.status_code == 200
    assert observed_stages_during_llm[-1] is None
    assert coordinator.loaded_stage is None


def test_audio_ml_worker_bridge_drains_large_stderr_without_pipe_deadlock(
    tmp_path: Path,
) -> None:
    import sys
    import threading
    from voxdub_sidecar.worker_bridge import AudioMLWorkerBridge

    chatty_worker = tmp_path / "chatty_worker.py"
    chatty_worker.write_text(
        "import json, sys\n"
        "_out = sys.stdout\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req['op'] == 'chatty':\n"
        "        for i in range(4096):\n"
        "            sys.stderr.write(f'[whisperx progress {i:04d}] ' + ('#' * 48) + '\\n')\n"
        "        sys.stderr.flush()\n"
        "        _out.write('__VOXDUB_RPC__:' + json.dumps({'ok': True, 'result': {'done': True}}) + '\\n')\n"
        "        _out.flush()\n"
        "    elif req['op'] == 'crash':\n"
        "        sys.stderr.write('FATAL_TAIL_DIAGNOSTIC_MARKER\\n')\n"
        "        sys.stderr.flush()\n"
        "        sys.exit(2)\n",
        encoding="utf-8",
    )

    bridge = AudioMLWorkerBridge(
        worker_python=Path(sys.executable),
        worker_script=chatty_worker,
    )
    result_box: dict[str, object] = {}

    def _call() -> None:
        try:
            result_box["res"] = bridge.request("chatty", {}, step="transcribe")
        except Exception as exc:
            result_box["err"] = exc

    t = threading.Thread(target=_call, daemon=True)
    t.start()
    t.join(timeout=3.0)
    if t.is_alive():
        bridge.shutdown()
        pytest.fail("AudioMLWorkerBridge deadlocked when worker wrote >64KB to stderr")

    assert "err" not in result_box, f"unexpected error: {result_box.get('err')}"
    assert result_box.get("res") == {"done": True}

    with pytest.raises(SidecarError) as exc_info:
        bridge.request("crash", {}, step="transcribe")
    assert "FATAL_TAIL_DIAGNOSTIC_MARKER" in exc_info.value.message
    bridge.shutdown()


def test_openai_llm_adapter_sends_strict_json_schema_and_handles_extra_keys_or_400_fallback() -> None:
    import httpx
    from voxdub_sidecar.llm.openai_compat import OpenAICompatibleLLMAdapter
    from voxdub_sidecar.models import (
        CharacterVoiceProfile,
        EmotionTag,
        MappingTable,
        SpeakerBank,
        TranscriptSegment,
        VoiceRefClip,
    )

    seen_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        # First call: simulate server returning extra hallucinated keys like qwen2.5 did without GBNF
        if len(seen_requests) == 1:
            noisy = {
                "canonical_name": "Whispering_Wonder",
                "description": "Extra key that extra=forbid would reject",
                "emotions": ["whisper", "neutral"],
                "text_examples": [{"emotion": "whisper", "text": "Γεια"}],
                "characters": [
                    {
                        "speaker_id": "EL_CHAR_01",
                        "canonical_name": "",
                        "grammatical_gender": "feminine",
                        "register_notes": "Warm narrator",
                        "catchphrases": ["Πάμε!"],
                        "extra_char_field": "ignored",
                    }
                ],
                "glossary": [
                    {"source_term": "castle", "target_term": "κάστρο", "notes": "", "extra": 1},
                    {"source_term": "", "target_term": "", "notes": "empty"},
                ],
                "general_tone_notes": "Storybook cartoon",
            }
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(noisy, ensure_ascii=False)}}]},
            )
        # Second call (/translate): simulate an older server rejecting response_format with HTTP 400 once
        if len(seen_requests) == 2 and "response_format" in body:
            return httpx.Response(400, json={"error": "response_format json_schema unsupported"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "translations": [
                                        {
                                            "segment_id": "seg_0001",
                                            "translated_text": "Η σημερινή περιπέτεια ξεκινά στο μικρό κάστρο.",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    adapter = OpenAICompatibleLLMAdapter(
        base_url="http://127.0.0.1:11434/v1",
        client=httpx.Client(transport=transport),
    )

    bank = SpeakerBank(
        series_id="series_test",
        target_lang="el",
        characters=[
            CharacterVoiceProfile(
                speaker_id="EL_CHAR_01",
                display_name="Character 1",
                clips=[
                    VoiceRefClip(
                        clip_id="c1",
                        wav_path="/tmp/c1.wav",
                        duration_ms=4000,
                        emotion=EmotionTag.NEUTRAL,
                        energy_db=-16.0,
                    )
                ],
            )
        ],
    )

    guide = adapter.extract_style_guide(
        series_id="series_test",
        source_lang="en",
        target_lang="el",
        reference_segments=[],
        speaker_bank=bank,
        model="qwen2.5:14b",
    )
    assert seen_requests[0].get("response_format", {}).get("type") == "json_schema"
    assert guide.characters[0].speaker_id == "EL_CHAR_01"
    assert guide.characters[0].canonical_name != ""
    assert len(guide.glossary) == 1
    assert guide.glossary[0].target_term == "κάστρο"

    segs = [
        TranscriptSegment(
            segment_id="seg_0001",
            start_ms=942,
            end_ms=5888,
            duration_budget_ms=4946,
            source_speaker_cluster="SRC_SPK_01",
            emotion=EmotionTag.NEUTRAL,
            source_text="Today's adventure starts at the little castle.",
            translated_text=None,
            synthesized_wav_path=None,
        )
    ]
    out = adapter.translate_segments(
        source_lang="en",
        target_lang="el",
        segments=segs,
        style_guide=guide,
        mapping=MappingTable(job_id="j1", entries=[]),
        model="qwen2.5:14b",
    )
    assert seen_requests[1].get("response_format", {}).get("type") == "json_schema"
    assert "response_format" not in seen_requests[2]
    assert out[0].translated_text == "Η σημερινή περιπέτεια ξεκινά στο μικρό κάστρο."


def test_emotion_calibration_and_chatterbox_rms_normalization_and_word_budget(
    tmp_path: Path,
) -> None:
    import httpx
    from voxdub_sidecar.audio_stubs import _classify_emotion_and_energy
    from voxdub_sidecar.llm.openai_compat import OpenAICompatibleLLMAdapter
    from voxdub_sidecar.models import (
        EmotionTag,
        MappingTable,
        SeriesStyleGuide,
        TranscriptSegment,
    )
    from voxdub_sidecar.tts.chatterbox_adapter import normalize_speech_audio

    # 1. Normal conversational speech (-23 dB RMS, ~14 dB crest factor) MUST classify as NEUTRAL, not EXCITED or WHISPER!
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 1.5, 24000 * 1, endpoint=False)
    envelope = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t) ** 2
    speech_like = (0.09 * envelope * (np.sin(2.0 * np.pi * 180.0 * t) + 0.4 * rng.standard_normal(len(t)))).astype(
        np.float32
    )
    emotion, energy_db = _classify_emotion_and_energy(speech_like)
    assert -28.0 <= energy_db <= -18.0
    assert emotion == EmotionTag.NEUTRAL

    # 2. Quiet synthesized/reference audio (-31 dB RMS) gets normalized to ~ -18 dBFS without clipping (> -1.5 dBFS ceiling)
    quiet = (0.025 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    normed = normalize_speech_audio(quiet, target_rms_db=-18.0, peak_limit_db=-1.5)
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(np.square(normed)))))
    peak_db = 20.0 * np.log10(float(np.max(np.abs(normed))))
    assert -19.5 <= rms_db <= -16.5
    assert peak_db <= -1.4

    # 3. Translation batch items include strict `max_words` budget so short 980ms lines don't expand into 3s sentences
    captured_user_payloads: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        user_msg = json.loads(body["messages"][-1]["content"])
        captured_user_payloads.append(user_msg)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"translations": [{"segment_id": "s1", "translated_text": "Ευχαριστώ πολύ!"}]},
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    adapter = OpenAICompatibleLLMAdapter(
        base_url="http://127.0.0.1:11434/v1",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    guide = SeriesStyleGuide(
        series_id="s",
        source_lang="en",
        target_lang="el",
        characters=[],
        glossary=[],
        general_tone_notes="",
    )
    segs = [
        TranscriptSegment(
            segment_id="s1",
            start_ms=12736,
            end_ms=13717,
            duration_budget_ms=981,
            source_speaker_cluster="SRC_SPK_01",
            emotion=EmotionTag.NEUTRAL,
            source_text="Ah, thank goodness.",
            translated_text=None,
            synthesized_wav_path=None,
        )
    ]
    adapter.translate_segments("en", "el", segs, guide, MappingTable(job_id="j", entries=[]), "ilsp/llama-krikri-8b-instruct")
    sent_seg = captured_user_payloads[0]["segments"][0]
    assert "max_words" in sent_seg
    assert 2 <= sent_seg["max_words"] <= 4


def test_greek_question_mark_norm_internal_pause_compaction_and_overlong_shortening(
    tmp_path: Path,
) -> None:
    import httpx
    from voxdub_sidecar.llm.openai_compat import (
        OpenAICompatibleLLMAdapter,
        count_greek_syllables,
    )
    from voxdub_sidecar.models import (
        EmotionTag,
        MappingTable,
        SeriesStyleGuide,
        TranscriptSegment,
    )
    from voxdub_sidecar.tts.chatterbox_adapter import (
        normalize_speech_audio,
        prepare_text_for_chatterbox,
    )

    # 1. Greek question marks (';' U+003B and ';' U+037E) MUST convert to '?' for target_lang='el'
    # so chatterbox's punc_norm never turns them into trailing commas ','!
    assert prepare_text_for_chatterbox("Αυγό και φασόλια;", "el") == "Αυγό και φασόλια?"
    assert prepare_text_for_chatterbox("Τι έγινε\u037e", "el") == "Τι έγινε?"

    # 2. Long internal dead pauses (e.g. 600ms of silence between two voiced bursts) get compacted
    sr = 24000
    t_burst = np.linspace(0.0, 0.4, int(0.4 * sr), endpoint=False)
    burst = (0.15 * np.sin(2.0 * np.pi * 240.0 * t_burst)).astype(np.float32)
    dead_gap = np.zeros(int(0.7 * sr), dtype=np.float32)
    gappy = np.concatenate([burst, dead_gap, burst])
    compacted = normalize_speech_audio(gappy, sample_rate=sr)
    # 0.4s + 0.7s + 0.4s = 1.5s -> internal 0.7s dead gap must compact to <= 0.10s (total < 1.05s)
    assert len(compacted) < int(1.05 * sr)

    # 3. Overlong Greek translation (19 syllables for a 2.1s slot) triggers automatic brevity shortening call
    assert count_greek_syllables("Ναι, συγνώμη, σήμερα είμαι λίγο καθυστερημένος.") >= 16
    calls: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "translations": [
                                            {
                                                "segment_id": "s_long",
                                                "translated_text": "Ναι, συγνώμη, σήμερα είμαι λίγο καθυστερημένος στη δουλειά μου.",
                                            }
                                        ]
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "translations": [
                                        {
                                            "segment_id": "s_long",
                                            "translated_text": "Συγνώμη, άργησα λίγο.",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    adapter = OpenAICompatibleLLMAdapter(
        base_url="http://127.0.0.1:11434/v1",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    guide = SeriesStyleGuide(
        series_id="s",
        source_lang="en",
        target_lang="el",
        characters=[],
        glossary=[],
        general_tone_notes="",
    )
    segs = [
        TranscriptSegment(
            segment_id="s_long",
            start_ms=15779,
            end_ms=17779,
            duration_budget_ms=2000,
            source_speaker_cluster="SRC_SPK_01",
            emotion=EmotionTag.NEUTRAL,
            source_text="Sorry, I'm a bit late.",
            translated_text=None,
            synthesized_wav_path=None,
        )
    ]
    res = adapter.translate_segments("en", "el", segs, guide, MappingTable(job_id="j", entries=[]), "ilsp/llama-krikri-8b-instruct")
    assert len(calls) == 2
    assert res[0].translated_text == "Συγνώμη, άργησα λίγο."


def test_chatterbox_nfkd_greek_tokenizer_patch_and_per_segment_speaker_clustering() -> None:
    import unicodedata

    from voxdub_sidecar.asr.whisperx_adapter import cluster_segment_embeddings
    from voxdub_sidecar.diarization.pyannote_adapter import _candidate_clip_windows, EpisodeTurnEmbedding
    from voxdub_sidecar.tts.chatterbox_adapter import ensure_nfkd_multilingual_tokenizer

    # 1. chatterbox-mlx overrides MTLTokenizer.preprocess_text with NFC, routing Greek 'ά','έ','ή','ί','ό','ύ','ώ'
    # to untrained token IDs 2395..2401. ensure_nfkd_multilingual_tokenizer must enforce NFKD decomposition!
    class FakeBrokenMlxTokenizer:
        def preprocess_text(
            self,
            raw_text: str,
            language_id: str | None = None,
            lowercase: bool = True,
            normalize_unicode: bool = True,
        ) -> str:
            t = raw_text.lower() if lowercase else raw_text
            return unicodedata.normalize("NFC", t) if normalize_unicode else t

    class FakeModel:
        def __init__(self) -> None:
            self.tokenizer = FakeBrokenMlxTokenizer()

    fake_model = FakeModel()
    assert "\u0301" not in fake_model.tokenizer.preprocess_text("Σήμερα είμαι λίγο αργοπορημένος.", language_id="el")

    ensure_nfkd_multilingual_tokenizer(fake_model)
    out_el = fake_model.tokenizer.preprocess_text("Σήμερα είμαι λίγο αργοπορημένος.", language_id="el")
    # Every Greek accented vowel must decompose into base Greek letter + combining acute U+0301 (zero precomposed tonos chars)!
    assert "\u0301" in out_el
    composed_greek_accents = set("άέήίόύώϊϋΐΰΆΈΉΊΌΎΏΪΫ")
    assert not any(ch in composed_greek_accents for ch in out_el)

    # 2. Candidate voice bank clip windows must stay <= 6.5s so multi-character rapid cartoon dialogue never merges 4 voices into 11s
    long_turn = [EpisodeTurnEmbedding(0, 0.0, 14.0, np.array([1.0, 0.0], dtype=np.float32))]
    windows = _candidate_clip_windows(long_turn, max_clips=6)
    assert windows
    assert all((end_s - start_s) <= 6.51 for (_, start_s, end_s) in windows)

    # 3. Anchor-based per-segment speaker clustering separates 3 distinct cartoon voices and assigns short (<1.1s) exclamations accurately
    raw_segs = [
        {"start": 0.0, "end": 2.2, "text": "Yes sorry I am late"},
        {"start": 2.4, "end": 4.5, "text": "I brought breakfast"},
        {"start": 4.6, "end": 6.2, "text": "Egg and baked beans"},
        {"start": 6.5, "end": 8.0, "text": "But today is Tuesday"},
        {"start": 8.2, "end": 10.0, "text": "We have muffins on Tuesday"},
        {"start": 10.2, "end": 12.5, "text": "You work too hard"},
        {"start": 12.6, "end": 13.0, "text": "Was it?"},  # short 0.4s exclamation by speaker A!
        {"start": 13.2, "end": 14.8, "text": "That was yesterday"},
        {"start": 15.0, "end": 16.5, "text": "No I cannot drive"},
        {"start": 16.7, "end": 18.2, "text": "Not my job at all"},
    ]
    vec_a = np.array([1.0, 0.05, 0.0], dtype=np.float32)
    vec_b = np.array([0.04, 1.0, 0.0], dtype=np.float32)
    vec_c = np.array([0.0, 0.03, 1.0], dtype=np.float32)
    seg_embs = [
        vec_a, vec_a * 0.99, vec_a * 1.01,
        vec_b, vec_b * 0.98, vec_b * 1.02,
        vec_a + np.array([0.0, 0.08, 0.0], dtype=np.float32),  # short exclamation matches speaker A
        vec_c, vec_c * 0.99, vec_c * 1.01,
    ]
    labeled_segs, spk_embs = cluster_segment_embeddings(
        raw_segs,
        seg_embs,
        anchor_min_duration_s=1.1,
        distance_threshold=0.62,
        min_anchor_cluster_size=3,
    )
    assert len(spk_embs) == 3
    assert labeled_segs[0]["speaker"] == labeled_segs[1]["speaker"] == labeled_segs[2]["speaker"]
    assert labeled_segs[6]["speaker"] == labeled_segs[0]["speaker"]  # short exclamation assigned to speaker A!
    assert labeled_segs[3]["speaker"] == labeled_segs[4]["speaker"] == labeled_segs[5]["speaker"]
    assert labeled_segs[7]["speaker"] == labeled_segs[8]["speaker"] == labeled_segs[9]["speaker"]
    assert len({labeled_segs[0]["speaker"], labeled_segs[3]["speaker"], labeled_segs[7]["speaker"]}) == 3


def test_chatterbox_caches_conditionals_across_alternating_speakers_and_ollama_eviction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util as importlib_util
    import sys
    import types

    from voxdub_sidecar.llm.openai_compat import evict_local_ollama_model
    from voxdub_sidecar.tts.chatterbox_adapter import ChatterboxMultilingualAdapter

    sr = 24000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    ref_a = tmp_path / "char_a.wav"
    ref_b = tmp_path / "char_b.wav"
    sf.write(ref_a, 0.2 * np.sin(2.0 * np.pi * 220.0 * t), sr)
    sf.write(ref_b, 0.2 * np.sin(2.0 * np.pi * 330.0 * t), sr)

    prep_calls: list[str] = []
    seen_conds_during_gen: list[str] = []

    class FakeAlternatingMLXModel:
        sr = 24000
        conds = None

        @classmethod
        def from_pretrained(cls, **kwargs):
            return cls()

        def prepare_conditionals(self, wav_fpath: str, exaggeration: float = 0.5) -> None:
            prep_calls.append(wav_fpath)
            self.conds = {"ref": wav_fpath}

        def generate(self, text: str, **kwargs):
            seen_conds_during_gen.append(self.conds["ref"])
            return np.full((1, 4800), 0.12, dtype=np.float32)

    fake_pkg = types.ModuleType("chatterbox")
    fake_pkg.__path__ = []
    fake_mlx_mod = types.ModuleType("chatterbox.mtl_tts_mlx")
    fake_mlx_mod.ChatterboxMultilingualTTSMLX = FakeAlternatingMLXModel

    monkeypatch.setitem(sys.modules, "chatterbox", fake_pkg)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts_mlx", fake_mlx_mod)
    monkeypatch.setattr(
        importlib_util,
        "find_spec",
        lambda name, *a, **kw: types.SimpleNamespace(name=name)
        if name in {"chatterbox", "chatterbox.mtl_tts_mlx"}
        else None,
    )

    cb = ChatterboxMultilingualAdapter()
    cb.load()
    # Alternate A -> B -> A -> B: prepare_conditionals MUST run only ONCE for A and ONCE for B (2 total, NOT 4!)
    cb.synthesize("Γεια!", "el", ref_a, EmotionTag.NEUTRAL, tmp_path / "o1.wav")
    cb.synthesize("Καλημέρα!", "el", ref_b, EmotionTag.NEUTRAL, tmp_path / "o2.wav")
    cb.synthesize("Πάμε!", "el", ref_a, EmotionTag.EXCITED, tmp_path / "o3.wav")
    cb.synthesize("Ναι!", "el", ref_b, EmotionTag.EXCITED, tmp_path / "o4.wav")
    assert len(prep_calls) == 2
    assert seen_conds_during_gen[0] == seen_conds_during_gen[2]
    assert seen_conds_during_gen[1] == seen_conds_during_gen[3]
    assert seen_conds_during_gen[0] != seen_conds_during_gen[1]

    # Non-Ollama ports (e.g. :8000 or remote hosts) must be ignored cleanly by evict_local_ollama_model
    assert evict_local_ollama_model("http://example.com:11434/v1", "krikri") is False
    assert evict_local_ollama_model("http://127.0.0.1:9999/v1", "krikri") is False


def test_translate_recovers_stubbornly_omitted_segment_individually_and_caches_completed_batches(
    tmp_path: Path,
) -> None:
    import httpx
    from voxdub_sidecar.llm.openai_compat import OpenAICompatibleLLMAdapter
    from voxdub_sidecar.models import (
        EmotionTag,
        MappingTable,
        SeriesStyleGuide,
        TranscriptSegment,
    )

    seen_segment_batches: list[list[str]] = []

    def stubborn_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_payload = json.loads(body["messages"][-1]["content"])
        if "overlong_segments" in user_payload:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"translations": []})}}]},
            )
        req_segs = user_payload["segments"]
        req_ids = [s["segment_id"] for s in req_segs]
        seen_segment_batches.append(req_ids)

        # Reproduce exact seg_0341 failure: whenever asked for a multi-item batch (>1 segment),
        # the 8B LLM stubbornly skips seg_0341 on EVERY full-batch retry, only translating it when asked individually!
        if len(req_segs) > 1 and "seg_0341" in req_ids:
            partial = [
                {"segment_id": sid, "translated_text": f"ΕΛ_{sid}"}
                for sid in req_ids
                if sid != "seg_0341"
            ]
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"translations": partial}, ensure_ascii=False)}}]},
            )

        full = [{"segment_id": sid, "translated_text": f"ΕΛ_{sid}"} for sid in req_ids]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"translations": full}, ensure_ascii=False)}}]},
        )

    cache_dir = tmp_path / "llm_batch_cache"
    adapter = OpenAICompatibleLLMAdapter(
        "http://127.0.0.1:11434/v1",
        client=httpx.Client(transport=httpx.MockTransport(stubborn_handler)),
        cache_dir=cache_dir,
    )
    guide = SeriesStyleGuide(
        series_id="s1",
        source_lang="en",
        target_lang="el",
        characters=[],
        glossary=[],
        general_tone_notes="",
    )
    segments = [
        TranscriptSegment(
            segment_id=f"seg_{idx:04d}",
            start_ms=idx * 1000,
            end_ms=idx * 1000 + 800,
            duration_budget_ms=800,
            source_speaker_cluster="SRC_SPK_01",
            emotion=EmotionTag.NEUTRAL,
            source_text=f"Line {idx}",
        )
        for idx in range(341, 345)
    ]

    out = adapter.translate_segments(
        source_lang="en",
        target_lang="el",
        segments=segments,
        style_guide=guide,
        mapping=MappingTable(job_id="j1", entries=[]),
        model="ilsp/llama-krikri-8b-instruct",
    )
    assert [s.translated_text for s in out] == [
        "ΕΛ_seg_0341",
        "ΕΛ_seg_0342",
        "ΕΛ_seg_0343",
        "ΕΛ_seg_0344",
    ]
    assert ["seg_0341"] in seen_segment_batches, "must issue targeted 1-segment recovery call for seg_0341"

    # Second call with same cache_dir must hit persisted translation cache with ZERO extra HTTP requests!
    calls_before = len(seen_segment_batches)
    out_cached = adapter.translate_segments(
        source_lang="en",
        target_lang="el",
        segments=segments,
        style_guide=guide,
        mapping=MappingTable(job_id="j1", entries=[]),
        model="ilsp/llama-krikri-8b-instruct",
    )
    assert len(seen_segment_batches) == calls_before
    assert [s.translated_text for s in out_cached] == [
        "ΕΛ_seg_0341",
        "ΕΛ_seg_0342",
        "ΕΛ_seg_0343",
        "ΕΛ_seg_0344",
    ]









