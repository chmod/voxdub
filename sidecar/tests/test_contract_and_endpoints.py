"""Contract schema parity and FastAPI endpoint tests for voxdub_sidecar."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import jsonschema
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from pydantic import ValidationError

from voxdub_sidecar.app import create_app

from voxdub_sidecar.audio_stubs import (
    diarize_and_bank,
    separate_vocals_and_background,
    transcribe_speech_windows,
)
from voxdub_sidecar.llm import OpenAICompatibleLLMAdapter, StubLLMAdapter, build_llm_adapter
from voxdub_sidecar.models import (
    CharacterVoiceProfile,
    DagStep,
    DubJobManifest,
    EmotionTag,
    GlossaryTerm,
    LlmJobConfig,
    MappingTable,
    RightsAttestation,
    SeriesProfile,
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
    CHATTERBOX_EMOTION_PARAMS,
    ChatterboxMultilingualAdapter,
    MockFormantTTSAdapter,
    MossTTSAdapter,
    SynthesisMetrics,
    TTSManager,
    ZonosAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contract" / "schemas"


def load_schema(schema_filename: str) -> dict:
    return json.loads((SCHEMAS_DIR / schema_filename).read_text(encoding="utf-8"))


def assert_matches_canonical_schema(payload: dict, schema_filename: str) -> None:
    schema = load_schema(schema_filename)
    jsonschema.Draft202012Validator(schema).validate(payload)


def test_canonical_domain_models_validate_against_json_schemas() -> None:
    series_profile = SeriesProfile(
        series_id="space_owls_s01",
        source_lang="en",
        target_lang="el",
        reference_media_hashes=["a" * 64],
        speaker_bank_path="/tmp/voxdub/jobs/job1/speaker_bank.json",
        style_guide_path="/tmp/voxdub/jobs/job1/style_guide.json",
        created_at_utc="2026-12-27T08:00:00Z",
    )
    assert_matches_canonical_schema(
        series_profile.model_dump(mode="json"),
        "series_profile.schema.json",
    )

    speaker_bank = SpeakerBank(
        series_id="space_owls_s01",
        target_lang="el",
        characters=[
            CharacterVoiceProfile(
                speaker_id="EL_CHAR_01",
                display_name="Captain Hoot",
                clips=[
                    VoiceRefClip(
                        clip_id="clip_01",
                        wav_path="/tmp/voxdub/jobs/job1/EL_CHAR_01_01.wav",
                        duration_ms=7500,
                        emotion=EmotionTag.EXCITED,
                        energy_db=-18.4,
                    )
                ],
            )
        ],
    )
    assert_matches_canonical_schema(
        speaker_bank.model_dump(mode="json"),
        "speaker_bank.schema.json",
    )

    style_guide = SeriesStyleGuide(
        series_id="space_owls_s01",
        source_lang="en",
        target_lang="el",
        characters=[
            StyleCharacterEntry(
                speaker_id="EL_CHAR_01",
                canonical_name="Καπετάν Χουτ",
                grammatical_gender="masculine",
                register_notes="Energetic cartoon captain, informal plural to crew",
                catchphrases=["Φτερά στη μέγιστη ώθηση!"],
            )
        ],
        glossary=[
            GlossaryTerm(
                source_term="Feather Drive",
                target_term="Φτεροκινητήρας",
                notes="Ship propulsion gadget",
            )
        ],
        general_tone_notes="Slapstick sci-fi adventure suitable for all ages.",
    )
    assert_matches_canonical_schema(
        style_guide.model_dump(mode="json"),
        "series_style_guide.schema.json",
    )

    segment = TranscriptSegment(
        segment_id="seg_0001",
        start_ms=250,
        end_ms=2450,
        duration_budget_ms=2200,
        source_speaker_cluster="SRC_SPK_01",
        emotion=EmotionTag.EXCITED,
        source_text="Engage the feather drive right now!",
        translated_text="Άναψε τον φτεροκινητήρα αμέσως!",
        synthesized_wav_path="/tmp/voxdub/jobs/job1/synth_seg_0001.wav",
    )
    assert_matches_canonical_schema(
        segment.model_dump(mode="json"),
        "transcript_segment.schema.json",
    )

    mapping = MappingTable(
        job_id="0123456789abcdef0123456789abcdef",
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
    assert_matches_canonical_schema(
        mapping.model_dump(mode="json"),
        "mapping_table.schema.json",
    )

    manifest = DubJobManifest(
        job_id="0123456789abcdef0123456789abcdef",
        source_video_path="/tmp/voxdub/in/en.mp4",
        source_video_sha256="b" * 64,
        reference_video_paths=["/tmp/voxdub/in/el_01.mp4"],
        reference_video_sha256s=["c" * 64],
        source_lang="en",
        target_lang="el",
        tts_engine="mock",
        llm_config=LlmJobConfig(
            backend="stub",
            base_url="http://127.0.0.1:11434/v1",
            bible_model="stub-bible",
            translate_model="stub-translate",
        ),
        attestation=RightsAttestation(
            attested=True,
            attested_at_utc="2026-12-27T08:00:00Z",
            method="cli_flag",
        ),
        current_step=DagStep.COMPLETED,
        steps={
            DagStep.COMPLETED.value: StepRecord(
                status="completed",
                updated_at_utc="2026-12-27T08:01:00Z",
                artifact_paths=["/tmp/voxdub/out/el.mp4"],
                error=None,
            )
        },
        output_video_path="/tmp/voxdub/out/el.mp4",
    )
    assert_matches_canonical_schema(
        manifest.model_dump(mode="json"),
        "dub_job_manifest.schema.json",
    )


def test_domain_models_reject_extra_properties_and_invalid_timings() -> None:
    with pytest.raises(ValidationError):
        MappingTable.model_validate(
            {
                "job_id": "job_1",
                "entries": [],
                "unexpected_field": True,
            }
        )

    with pytest.raises(ValidationError):
        TranscriptSegment(
            segment_id="seg_bad",
            start_ms=1500,
            end_ms=1200,
            duration_budget_ms=300,
            source_speaker_cluster="SRC_SPK_01",
            emotion=EmotionTag.NEUTRAL,
            source_text="Hello",
            translated_text=None,
            synthesized_wav_path=None,
        )


def _write_synthetic_multitone_wav(path: Path, duration_s: float = 3.0, sr: int = 24000) -> None:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    # Out-of-band bass (90 Hz) + vocal band (900 Hz) + high sibilance/SFX (6500 Hz)
    bass = 0.25 * np.sin(2.0 * np.pi * 90.0 * t)
    vocal = 0.35 * np.sin(2.0 * np.pi * 900.0 * t)
    high = 0.20 * np.sin(2.0 * np.pi * 6500.0 * t)
    # Modulate vocal in two active windows so VAD sees speech bursts
    envelope = np.zeros_like(t)
    envelope[int(0.2 * sr) : int(1.3 * sr)] = 1.0
    envelope[int(1.7 * sr) : int(2.8 * sr)] = 0.85
    signal = bass + vocal * envelope + high
    sf.write(path, signal.astype(np.float32), sr, subtype="PCM_16")


def test_separate_vocals_and_background_isolates_vocal_band_atomically(tmp_path: Path) -> None:
    in_wav = tmp_path / "source_raw.wav"
    _write_synthetic_multitone_wav(in_wav, duration_s=2.5, sr=24000)
    out_dir = tmp_path / "stems"

    vocals_path, bg_path = separate_vocals_and_background(in_wav, out_dir)

    assert vocals_path.exists()
    assert bg_path.exists()
    assert vocals_path != bg_path
    # Zero leftover .tmp files (including hidden dotfiles)
    assert list(out_dir.glob("*tmp*")) + list(out_dir.glob(".*tmp*")) == []

    vocals, sr_v = sf.read(vocals_path)
    bg, sr_b = sf.read(bg_path)
    assert sr_v == 24000
    assert sr_b == 24000
    assert len(vocals) == len(bg)

    # Verify FFT energy: vocals track suppresses 90 Hz and 6500 Hz relative to 900 Hz
    freqs = np.fft.rfftfreq(len(vocals), d=1.0 / sr_v)
    v_spec = np.abs(np.fft.rfft(vocals))
    energy_900 = float(np.max(v_spec[(freqs > 850) & (freqs < 950)]))
    energy_90 = float(np.max(v_spec[(freqs > 60) & (freqs < 120)]))
    energy_6500 = float(np.max(v_spec[(freqs > 6300) & (freqs < 6700)]))
    assert energy_900 > 10.0 * energy_90
    assert energy_900 > 10.0 * energy_6500

    # Separating a second track into the same output_dir must not overwrite the first
    second_in = tmp_path / "ref_00.wav"
    _write_synthetic_multitone_wav(second_in, duration_s=2.5, sr=24000)
    vocals_2, bg_2 = separate_vocals_and_background(second_in, out_dir)
    assert vocals_2 != vocals_path
    assert bg_2 != bg_path
    assert vocals_path.exists()
    assert vocals_2.exists()


def test_separate_and_vad_stream_large_prime_length_audio_quickly(tmp_path: Path) -> None:
    import time

    sr = 48000
    # Prime sample count (2,000,003 samples ~ 41.67s) defeats monolithic non-chunked FFTs
    prime_n = 2_000_003
    t = np.arange(prime_n, dtype=np.float32) / float(sr)
    signal = (
        0.25 * np.sin(2.0 * np.pi * 90.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 900.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 6500.0 * t)
    ).astype(np.float32)
    in_wav = tmp_path / "long_prime.wav"
    sf.write(in_wav, signal, sr, subtype="PCM_16")

    t0 = time.perf_counter()
    vocals_path, bg_path = separate_vocals_and_background(
        in_wav, tmp_path / "stems", fft_block_size=65536
    )
    sep_elapsed = time.perf_counter() - t0
    assert sep_elapsed < 1.5, f"chunked overlap-add FFT took too long: {sep_elapsed:.2f}s"

    v_info = sf.info(str(vocals_path))
    b_info = sf.info(str(bg_path))
    assert v_info.frames == prime_n
    assert b_info.frames == prime_n

    # Verify spectral vocal isolation on a middle slice
    mid_slice, _ = sf.read(vocals_path, start=65536, stop=131072)
    freqs = np.fft.rfftfreq(len(mid_slice), d=1.0 / sr)
    spec = np.abs(np.fft.rfft(mid_slice))
    e_900 = float(np.max(spec[(freqs > 850) & (freqs < 950)]))
    e_90 = float(np.max(spec[(freqs > 60) & (freqs < 120)]))
    e_6500 = float(np.max(spec[(freqs > 6300) & (freqs < 6700)]))
    assert e_900 > 10.0 * e_90
    assert e_900 > 10.0 * e_6500

    # Verify vectorized VAD also processes 2M samples rapidly
    t1 = time.perf_counter()
    segs = transcribe_speech_windows(lang="en", vocals_wav_path=vocals_path)
    vad_elapsed = time.perf_counter() - t1
    assert vad_elapsed < 0.8, f"vectorized VAD took too long: {vad_elapsed:.2f}s"
    assert len(segs) >= 5


def test_diarize_and_bank_handles_short_3s_fixture_and_validates_schema(tmp_path: Path) -> None:
    # Continuous 2.5-second sine wave (mirrors `ffmpeg -f lavfi -i sine=frequency=440:duration=2.5`)
    sr = 24000
    t = np.linspace(0.0, 2.5, int(2.5 * sr), endpoint=False)
    short_wav = tmp_path / "ref_short_vocals.wav"
    sf.write(short_wav, (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), sr)

    bank_dir = tmp_path / "voice_bank"
    bank = diarize_and_bank(
        series_id="series_short",
        target_lang="el",
        vocals_wav_paths=[short_wav],
        output_dir=bank_dir,
    )

    assert_matches_canonical_schema(bank.model_dump(mode="json"), "speaker_bank.schema.json")
    assert len(bank.characters) >= 1
    assert bank.characters[0].speaker_id == "EL_CHAR_01"
    assert len(bank.characters[0].clips) >= 1
    first_clip = bank.characters[0].clips[0]
    clip_file = Path(first_clip.wav_path)
    assert clip_file.exists()
    assert first_clip.duration_ms >= 1000
    assert list(bank_dir.glob("*.tmp*")) == []


def test_transcribe_speech_windows_handles_bursts_and_continuous_short_fixture(
    tmp_path: Path,
) -> None:
    burst_wav = tmp_path / "bursts.wav"
    _write_synthetic_multitone_wav(burst_wav, duration_s=3.0, sr=24000)
    vocals_wav, _ = separate_vocals_and_background(burst_wav, tmp_path / "stems")

    segments = transcribe_speech_windows(lang="en", vocals_wav_path=vocals_wav)
    assert len(segments) >= 2
    for seg in segments:
        assert_matches_canonical_schema(
            seg.model_dump(mode="json"),
            "transcript_segment.schema.json",
        )
        assert seg.duration_budget_ms == seg.end_ms - seg.start_ms
        assert seg.source_speaker_cluster.startswith("SRC_SPK_")
        assert seg.source_text.strip() != ""
        assert seg.translated_text is None
        assert seg.synthesized_wav_path is None

    # Also test continuous 2.5s sine tone fixture (no silence gaps) -> still emits >= 1 segment
    sr = 24000
    t = np.linspace(0.0, 2.5, int(2.5 * sr), endpoint=False)
    sine_wav = tmp_path / "sine_2p5s.wav"
    sf.write(sine_wav, (0.25 * np.sin(2.0 * np.pi * 520.0 * t)).astype(np.float32), sr)

    sine_segments = transcribe_speech_windows(lang="en", vocals_wav_path=sine_wav)
    assert len(sine_segments) >= 1
    assert_matches_canonical_schema(
        sine_segments[0].model_dump(mode="json"),
        "transcript_segment.schema.json",
    )


def test_stub_llm_adapter_extracts_greek_bible_and_respects_skip_sfx_mapping() -> None:
    adapter = StubLLMAdapter()
    bank = SpeakerBank(
        series_id="owl_squad",
        target_lang="el",
        characters=[
            CharacterVoiceProfile(
                speaker_id="EL_CHAR_01",
                display_name="Character 1",
                clips=[
                    VoiceRefClip(
                        clip_id="clip_001",
                        wav_path="/tmp/EL_CHAR_01.wav",
                        duration_ms=3000,
                        emotion=EmotionTag.EXCITED,
                        energy_db=-14.0,
                    )
                ],
            )
        ],
    )
    guide = adapter.extract_style_guide(
        series_id="owl_squad",
        source_lang="en",
        target_lang="el",
        reference_segments=[],
        speaker_bank=bank,
        model="stub-bible",
    )
    assert_matches_canonical_schema(guide.model_dump(mode="json"), "series_style_guide.schema.json")
    assert guide.characters[0].speaker_id == "EL_CHAR_01"

    segments = [
        TranscriptSegment(
            segment_id="seg_short",
            start_ms=0,
            end_ms=900,
            duration_budget_ms=900,
            source_speaker_cluster="SRC_SPK_01",
            emotion=EmotionTag.EXCITED,
            source_text="Watch out!",
            translated_text=None,
            synthesized_wav_path=None,
        ),
        TranscriptSegment(
            segment_id="seg_long",
            start_ms=1200,
            end_ms=4200,
            duration_budget_ms=3000,
            source_speaker_cluster="SRC_SPK_01",
            emotion=EmotionTag.NEUTRAL,
            source_text="We need to check the main booster engine before takeoff!",
            translated_text=None,
            synthesized_wav_path=None,
        ),
        TranscriptSegment(
            segment_id="seg_sfx",
            start_ms=4300,
            end_ms=5000,
            duration_budget_ms=700,
            source_speaker_cluster="SRC_SFX_99",
            emotion=EmotionTag.ANGRY,
            source_text="[explosion roar]",
            translated_text=None,
            synthesized_wav_path=None,
        ),
    ]
    mapping = MappingTable(
        job_id="job_stub_1",
        entries=[
            SpeakerMapEntry(
                source_speaker_cluster="SRC_SPK_01",
                action="map",
                target_speaker_id="EL_CHAR_01",
            ),
            SpeakerMapEntry(
                source_speaker_cluster="SRC_SFX_99",
                action="skip_sfx",
                target_speaker_id=None,
            ),
        ],
    )

    translated = adapter.translate_segments(
        source_lang="en",
        target_lang="el",
        segments=segments,
        style_guide=guide,
        mapping=mapping,
        model="stub-translate",
    )
    assert len(translated) == 3
    for seg in translated:
        assert_matches_canonical_schema(
            seg.model_dump(mode="json"),
            "transcript_segment.schema.json",
        )
    assert translated[0].translated_text is not None
    assert translated[1].translated_text is not None
    # Greek characters present in target_lang="el" output
    assert any("\u0370" <= ch <= "\u03ff" for ch in translated[0].translated_text)
    # Longer duration budget gets longer utterance than 900ms exclamation
    assert len(translated[1].translated_text) > len(translated[0].translated_text)
    # skip_sfx segment MUST keep translated_text = None
    assert translated[2].translated_text is None


def test_openai_compatible_llm_adapter_routes_split_models_and_prompts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOXDUB_LLM_API_KEY", "test-local-secret")
    captured_requests: list[tuple[str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), dict(request.headers), body))
        if body["model"] == "ilsp/llama-krikri-8b-instruct":
            reply_json = {
                "series_id": "owl_squad",
                "source_lang": "en",
                "target_lang": "el",
                "characters": [
                    {
                        "speaker_id": "EL_CHAR_01",
                        "canonical_name": "Κάπτεν Χουτ",
                        "grammatical_gender": "masculine",
                        "register_notes": "Ζωηρός τόνος καρτούν",
                        "catchphrases": ["Έτοιμοι για απογείωση!"],
                    }
                ],
                "glossary": [
                    {
                        "source_term": "Star Beacon",
                        "target_term": "Αστροφάρος",
                        "notes": "Βασικός φάρος πλοήγησης",
                    }
                ],
                "general_tone_notes": "Γρήγορη κωμική περιπέτεια",
            }
            content = f"```json\n{json.dumps(reply_json, ensure_ascii=False)}\n```"
        else:
            reply_json = {
                "translations": [
                    {
                        "segment_id": "seg_0001",
                        "translated_text": "Άναψε τον Αστροφάρο τώρα!",
                    }
                ]
            }
            content = json.dumps(reply_json, ensure_ascii=False)

        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": content}}]},
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    llm_cfg = LlmJobConfig(
        backend="openai-compat",
        base_url="http://127.0.0.1:11434/v1",
        bible_model="ilsp/llama-krikri-8b-instruct",
        translate_model="utter-project/eurollm-9b-instruct",
    )
    adapter = build_llm_adapter(llm_cfg, http_client=http_client)
    assert isinstance(adapter, OpenAICompatibleLLMAdapter)

    bank = SpeakerBank(
        series_id="owl_squad",
        target_lang="el",
        characters=[
            CharacterVoiceProfile(speaker_id="EL_CHAR_01", display_name="Char 1", clips=[])
        ],
    )
    guide = adapter.extract_style_guide(
        series_id="owl_squad",
        source_lang="en",
        target_lang="el",
        reference_segments=[],
        speaker_bank=bank,
        model=llm_cfg.bible_model,
    )
    assert_matches_canonical_schema(guide.model_dump(mode="json"), "series_style_guide.schema.json")
    assert guide.glossary[0].target_term == "Αστροφάρος"

    segments = [
        TranscriptSegment(
            segment_id="seg_0001",
            start_ms=100,
            end_ms=2100,
            duration_budget_ms=2000,
            source_speaker_cluster="SRC_SPK_01",
            emotion=EmotionTag.EXCITED,
            source_text="Light the Star Beacon now!",
            translated_text=None,
            synthesized_wav_path=None,
        ),
        TranscriptSegment(
            segment_id="seg_0002",
            start_ms=2200,
            end_ms=2700,
            duration_budget_ms=500,
            source_speaker_cluster="SRC_SFX_01",
            emotion=EmotionTag.NEUTRAL,
            source_text="[beep]",
            translated_text=None,
            synthesized_wav_path=None,
        ),
    ]
    mapping = MappingTable(
        job_id="job_oa_1",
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
        segments=segments,
        style_guide=guide,
        mapping=mapping,
        model=llm_cfg.translate_model,
    )
    assert translated[0].translated_text == "Άναψε τον Αστροφάρο τώρα!"
    assert translated[1].translated_text is None

    assert len(captured_requests) == 2
    bible_url, bible_headers, bible_body = captured_requests[0]
    trans_url, trans_headers, trans_body = captured_requests[1]
    assert bible_url == "http://127.0.0.1:11434/v1/chat/completions"
    assert trans_url == "http://127.0.0.1:11434/v1/chat/completions"
    assert bible_headers["authorization"] == "Bearer test-local-secret"
    assert trans_headers["authorization"] == "Bearer test-local-secret"
    assert bible_body["model"] == "ilsp/llama-krikri-8b-instruct"
    assert trans_body["model"] == "utter-project/eurollm-9b-instruct"
    # Prompt must inject glossary term and duration budget
    joined_trans_prompt = json.dumps(trans_body["messages"], ensure_ascii=False)
    assert "Αστροφάρος" in joined_trans_prompt
    assert "2000" in joined_trans_prompt


def test_mock_formant_tts_adapter_modulates_by_emotion_text_and_ref_pitch(tmp_path: Path) -> None:
    sr = 24000
    t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False)
    low_ref = tmp_path / "ref_low.wav"
    high_ref = tmp_path / "ref_high.wav"
    sf.write(low_ref, (0.3 * np.sin(2.0 * np.pi * 140.0 * t)).astype(np.float32), sr)
    sf.write(high_ref, (0.3 * np.sin(2.0 * np.pi * 290.0 * t)).astype(np.float32), sr)

    adapter = MockFormantTTSAdapter()
    adapter.load()
    assert adapter.is_loaded is True

    out_short_whisper = tmp_path / "whisper_short.wav"
    out_long_excited = tmp_path / "excited_long.wav"

    m1 = adapter.synthesize(
        text="Σσσς!",
        target_lang="el",
        ref_wav_path=low_ref,
        emotion=EmotionTag.WHISPER,
        output_wav_path=out_short_whisper,
    )
    m2 = adapter.synthesize(
        text="Απίστευτο, το διαστημόπλοιο απογειώνεται με μέγιστη ταχύτητα τώρα!",
        target_lang="el",
        ref_wav_path=high_ref,
        emotion=EmotionTag.EXCITED,
        output_wav_path=out_long_excited,
    )

    assert Path(m1.output_wav_path).exists()
    assert Path(m2.output_wav_path).exists()
    assert m1.sample_rate_hz == 24000
    assert m2.duration_ms > m1.duration_ms
    assert m1.rtf >= 0.0

    wav_whisper, _ = sf.read(out_short_whisper)
    wav_excited, _ = sf.read(out_long_excited)
    rms_whisper = float(np.sqrt(np.mean(wav_whisper**2)))
    rms_excited = float(np.sqrt(np.mean(wav_excited**2)))
    assert rms_whisper > 0.005
    assert rms_excited > 1.8 * rms_whisper


def test_tts_manager_enforces_single_loaded_model_in_unified_memory(tmp_path: Path) -> None:
    events: list[str] = []

    class TrackingAdapter:
        def __init__(self, name: str) -> None:
            self.name = name
            self.is_loaded = False

        def load(self) -> None:
            events.append(f"load:{self.name}")
            self.is_loaded = True

        def unload(self) -> None:
            events.append(f"unload:{self.name}")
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
            return SynthesisMetrics(
                output_wav_path=str(output_wav_path),
                duration_ms=100,
                sample_rate_hz=24000,
                rtf=0.05,
            )

    a1 = TrackingAdapter("engine_a")
    a2 = TrackingAdapter("engine_b")
    manager = TTSManager(adapters={"engine_a": a1, "engine_b": a2})

    ref_wav = tmp_path / "ref.wav"
    sf.write(ref_wav, np.zeros(4800, dtype=np.float32), 24000)

    assert manager.loaded_tts is None
    manager.synthesize(
        tts_engine="engine_a",
        text="Γεια!",
        target_lang="el",
        ref_wav_path=ref_wav,
        emotion=EmotionTag.NEUTRAL,
        output_wav_path=tmp_path / "out1.wav",
    )
    assert manager.loaded_tts == "engine_a"
    assert a1.is_loaded is True
    assert a2.is_loaded is False

    # Switching to engine_b MUST unload engine_a BEFORE loading engine_b
    manager.synthesize(
        tts_engine="engine_b",
        text="Πάμε!",
        target_lang="el",
        ref_wav_path=ref_wav,
        emotion=EmotionTag.EXCITED,
        output_wav_path=tmp_path / "out2.wav",
    )
    assert manager.loaded_tts == "engine_b"
    assert a1.is_loaded is False
    assert a2.is_loaded is True
    assert events == ["load:engine_a", "unload:engine_a", "load:engine_b"]


def test_optional_tts_adapters_report_dependency_diagnostics_and_support_worker_cmd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify calibrated multilingual dubbing emotion mapping for Chatterbox (steady articulation, no 0.80+ over-exaggeration warble)
    assert CHATTERBOX_EMOTION_PARAMS[EmotionTag.NEUTRAL]["exaggeration"] == pytest.approx(0.35)
    assert CHATTERBOX_EMOTION_PARAMS[EmotionTag.EXCITED]["exaggeration"] == pytest.approx(0.55)
    assert CHATTERBOX_EMOTION_PARAMS[EmotionTag.ANGRY]["exaggeration"] == pytest.approx(0.60)
    assert CHATTERBOX_EMOTION_PARAMS[EmotionTag.WHISPER]["exaggeration"] == pytest.approx(0.25)

    # Without optional weights or external worker env vars, adapters raise structured 503 TTS_DEPENDENCY_MISSING
    import importlib.util as importlib_util
    import sys
    import types

    monkeypatch.delenv("VOXDUB_CHATTERBOX_CMD", raising=False)
    monkeypatch.delenv("VOXDUB_ZONOS_CMD", raising=False)
    monkeypatch.delenv("VOXDUB_MOSS_TTS_CMD", raising=False)

    real_find_spec = importlib_util.find_spec
    hidden_pkgs = {"chatterbox", "chatterbox_mlx", "zonos", "zonos3_mlx", "moss_tts"}
    monkeypatch.setattr(
        importlib_util,
        "find_spec",
        lambda name, *args, **kwargs: None
        if name.split(".")[0] in hidden_pkgs
        else real_find_spec(name, *args, **kwargs),
    )

    for adapter in (ChatterboxMultilingualAdapter(), ZonosAdapter(), MossTTSAdapter()):
        with pytest.raises(SidecarError) as exc_info:
            adapter.load()
        assert exc_info.value.code == "TTS_DEPENDENCY_MISSING"
        assert exc_info.value.status_code == 503
        assert "uv" in exc_info.value.message

    monkeypatch.setattr(importlib_util, "find_spec", real_find_spec)

    # Verify external isolated worker execution path on ZonosAdapter with a real Python worker script
    worker_script = tmp_path / "fake_zonos_worker.py"
    worker_script.write_text(
        "import json, sys, numpy as np, soundfile as sf\n"
        "req = json.loads(sys.stdin.read())\n"
        "assert req['target_lang'] == 'el'\n"
        "assert req['emotion'] == 'angry'\n"
        "t = np.linspace(0.0, 0.6, int(0.6 * 24000), endpoint=False)\n"
        "sf.write(req['output_wav_path'], (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 24000)\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("VOXDUB_ZONOS_CMD", f"{sys.executable} {worker_script}")
    ref_wav = tmp_path / "ref.wav"
    sf.write(ref_wav, np.zeros(4800, dtype=np.float32), 24000)

    zonos = ZonosAdapter()
    zonos.load()
    assert zonos.is_loaded is True
    out_wav = tmp_path / "zonos_out.wav"
    metrics = zonos.synthesize(
        text="Ποιος πήρε το κλειδί;",
        target_lang="el",
        ref_wav_path=ref_wav,
        emotion=EmotionTag.ANGRY,
        output_wav_path=out_wav,
    )
    assert out_wav.exists()
    assert metrics.duration_ms == pytest.approx(600, abs=15)
    assert metrics.sample_rate_hz == 24000
    zonos.unload()
    assert zonos.is_loaded is False

    # Verify ChatterboxMultilingualAdapter prefers chatterbox.mtl_tts_mlx.ChatterboxMultilingualTTSMLX
    # and reuses cached reference conditioning across segments sharing the same ref_wav_path.
    cond_calls: list[str] = []
    gen_calls: list[dict] = []

    class FakeMLXModel:
        sr = 24000
        conds = None

        @classmethod
        def from_pretrained(cls, **kwargs):
            inst = cls()
            inst.init_kwargs = kwargs
            return inst

        def prepare_conditionals(self, wav_fpath: str, exaggeration: float = 0.5) -> None:
            cond_calls.append(wav_fpath)
            self.conds = {"wav": wav_fpath, "exaggeration": exaggeration}

        def generate(self, text: str, **kwargs):
            gen_calls.append({"text": text, **kwargs})
            return np.full((1, 4800), 0.1, dtype=np.float32)

    fake_pkg = types.ModuleType("chatterbox")
    fake_pkg.__path__ = []  # mark as package
    fake_mlx_mod = types.ModuleType("chatterbox.mtl_tts_mlx")
    fake_mlx_mod.ChatterboxMultilingualTTSMLX = FakeMLXModel

    monkeypatch.setitem(sys.modules, "chatterbox", fake_pkg)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts_mlx", fake_mlx_mod)
    monkeypatch.setattr(
        importlib_util,
        "find_spec",
        lambda name, *args, **kwargs: types.SimpleNamespace(name=name)
        if name in {"chatterbox", "chatterbox.mtl_tts_mlx"}
        else None,
    )

    cb = ChatterboxMultilingualAdapter()
    cb.load()
    assert cb.is_loaded is True
    assert cb._backend == "mlx"

    cb.synthesize("Γεια σου!", "el", ref_wav, EmotionTag.NEUTRAL, tmp_path / "cb1.wav")
    cb.synthesize("Πάμε τώρα!", "el", ref_wav, EmotionTag.EXCITED, tmp_path / "cb2.wav")
    assert len(cond_calls) == 1
    assert gen_calls[0]["audio_prompt_path"] is None
    assert gen_calls[1]["audio_prompt_path"] is None
    assert gen_calls[0]["show_progress"] is False
    cb.unload()


def _assert_structured_error(resp_json: dict) -> None:
    assert set(resp_json.keys()) == {"code", "step", "message", "retriable"}
    assert isinstance(resp_json["code"], str) and len(resp_json["code"]) >= 1
    assert isinstance(resp_json["step"], str) and len(resp_json["step"]) >= 1
    assert isinstance(resp_json["message"], str) and len(resp_json["message"]) >= 1
    assert isinstance(resp_json["retriable"], bool)


def test_fastapi_end_to_end_pipeline_and_contract_validation(tmp_path: Path) -> None:
    client = TestClient(create_app())

    # 1. GET /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["loaded_tts"] is None
    assert health["available_tts"] == ["mock", "chatterbox", "zonos", "moss_tts"]
    assert health["device"] in {"mlx", "mps", "cpu"}

    # Prepare synthetic source & target reference WAVs in tmp_path
    src_raw = tmp_path / "source_raw.wav"
    ref_raw = tmp_path / "ref_el_00.wav"
    _write_synthetic_multitone_wav(src_raw, duration_s=3.0, sr=24000)
    _write_synthetic_multitone_wav(ref_raw, duration_s=3.0, sr=24000)

    # 2. POST /separate (source & reference)
    stems_dir = tmp_path / "stems"
    sep_src = client.post(
        "/separate",
        json={
            "job_id": "job_e2e_01",
            "input_wav_path": str(src_raw),
            "output_dir": str(stems_dir),
            "engine": "dsp_stub",
        },
    )
    assert sep_src.status_code == 200
    src_vocals_path = sep_src.json()["vocals_wav_path"]
    src_bg_path = sep_src.json()["background_wav_path"]
    assert Path(src_vocals_path).is_file()
    assert Path(src_bg_path).is_file()

    sep_ref = client.post(
        "/separate",
        json={
            "job_id": "job_e2e_01",
            "input_wav_path": str(ref_raw),
            "output_dir": str(stems_dir),
            "engine": "dsp_stub",
        },
    )
    assert sep_ref.status_code == 200
    ref_vocals_path = sep_ref.json()["vocals_wav_path"]
    assert Path(ref_vocals_path).is_file()

    # 3. POST /diarize-and-bank
    bank_dir = tmp_path / "bank"
    bank_resp = client.post(
        "/diarize-and-bank",
        json={
            "job_id": "job_e2e_01",
            "series_id": "owl_squad",
            "target_lang": "el",
            "vocals_wav_paths": [ref_vocals_path],
            "output_dir": str(bank_dir),
            "engine": "vad_stub",
        },
    )
    assert bank_resp.status_code == 200
    speaker_bank_json = bank_resp.json()
    assert_matches_canonical_schema(speaker_bank_json, "speaker_bank.schema.json")
    ref_clip_wav = speaker_bank_json["characters"][0]["clips"][0]["wav_path"]
    assert Path(ref_clip_wav).is_file()

    # 4. POST /transcribe
    trans_resp = client.post(
        "/transcribe",
        json={
            "job_id": "job_e2e_01",
            "lang": "en",
            "vocals_wav_path": src_vocals_path,
            "engine": "vad_stub",
        },
    )
    assert trans_resp.status_code == 200
    segments_json = trans_resp.json()["segments"]
    assert len(segments_json) >= 1
    for seg in segments_json:
        assert_matches_canonical_schema(seg, "transcript_segment.schema.json")

    # 5. POST /extract-bible
    llm_config = {
        "backend": "stub",
        "base_url": "http://127.0.0.1:11434/v1",
        "bible_model": "stub-bible",
        "translate_model": "stub-translate",
    }
    bible_resp = client.post(
        "/extract-bible",
        json={
            "job_id": "job_e2e_01",
            "series_id": "owl_squad",
            "source_lang": "en",
            "target_lang": "el",
            "reference_segments": segments_json,
            "speaker_bank": speaker_bank_json,
            "llm_config": llm_config,
        },
    )
    assert bible_resp.status_code == 200
    style_guide_json = bible_resp.json()
    assert_matches_canonical_schema(style_guide_json, "series_style_guide.schema.json")

    # 6. POST /translate (include one mapped segment and one skip_sfx segment)
    sfx_seg = {
        **segments_json[0],
        "segment_id": "seg_sfx_extra",
        "source_speaker_cluster": "SRC_SFX_01",
    }
    mapping_table = {
        "job_id": "job_e2e_01",
        "entries": [
            {
                "source_speaker_cluster": "SRC_SPK_01",
                "action": "map",
                "target_speaker_id": "EL_CHAR_01",
            },
            {
                "source_speaker_cluster": "SRC_SFX_01",
                "action": "skip_sfx",
                "target_speaker_id": None,
            },
        ],
    }
    assert_matches_canonical_schema(mapping_table, "mapping_table.schema.json")

    translate_resp = client.post(
        "/translate",
        json={
            "job_id": "job_e2e_01",
            "source_lang": "en",
            "target_lang": "el",
            "segments": [*segments_json, sfx_seg],
            "style_guide": style_guide_json,
            "mapping": mapping_table,
            "llm_config": llm_config,
        },
    )
    assert translate_resp.status_code == 200
    translated_segments = translate_resp.json()["segments"]
    assert len(translated_segments) == len(segments_json) + 1
    for seg in translated_segments:
        assert_matches_canonical_schema(seg, "transcript_segment.schema.json")
    assert translated_segments[0]["translated_text"] is not None
    assert translated_segments[-1]["translated_text"] is None

    # 7. POST /synthesize with mock TTS
    synth_out_wav = tmp_path / "synth" / "seg_0001.wav"
    synth_resp = client.post(
        "/synthesize",
        json={
            "job_id": "job_e2e_01",
            "tts_engine": "mock",
            "target_lang": "el",
            "text": translated_segments[0]["translated_text"],
            "ref_wav_path": ref_clip_wav,
            "emotion": translated_segments[0]["emotion"],
            "output_wav_path": str(synth_out_wav),
        },
    )
    assert synth_resp.status_code == 200
    synth_body = synth_resp.json()
    assert synth_body["output_wav_path"] == str(synth_out_wav)
    assert synth_out_wav.is_file()
    assert synth_body["duration_ms"] >= 100
    assert synth_body["sample_rate_hz"] == 24000
    assert synth_body["rtf"] >= 0.0

    # /health now reflects loaded_tts == "mock"
    assert client.get("/health").json()["loaded_tts"] == "mock"


def test_fastapi_structured_error_responses_cover_all_error_classes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VOXDUB_CHATTERBOX_CMD", raising=False)
    client = TestClient(create_app())

    # Missing input file -> 404 structured error
    r_missing = client.post(
        "/separate",
        json={
            "job_id": "job_err",
            "input_wav_path": str(tmp_path / "nonexistent.wav"),
            "output_dir": str(tmp_path / "out"),
        },
    )
    assert r_missing.status_code == 404
    _assert_structured_error(r_missing.json())
    assert r_missing.json()["step"] == "separate"

    # Invalid TTS engine -> 400 structured error
    ref_wav = tmp_path / "ref.wav"
    sf.write(ref_wav, np.zeros(4800, dtype=np.float32), 24000)
    r_bad_engine = client.post(
        "/synthesize",
        json={
            "job_id": "job_err",
            "tts_engine": "unknown_engine",
            "target_lang": "el",
            "text": "Γεια!",
            "ref_wav_path": str(ref_wav),
            "emotion": "neutral",
            "output_wav_path": str(tmp_path / "out.wav"),
        },
    )
    assert r_bad_engine.status_code == 400
    _assert_structured_error(r_bad_engine.json())
    assert r_bad_engine.json()["code"] == "INVALID_TTS_ENGINE"

    # Missing optional TTS runtime -> 503 structured TTS_DEPENDENCY_MISSING
    import importlib.util as importlib_util

    real_find_spec = importlib_util.find_spec
    monkeypatch.setattr(
        importlib_util,
        "find_spec",
        lambda name, *a, **kw: None
        if name.split(".")[0] in {"chatterbox", "chatterbox_mlx"}
        else real_find_spec(name, *a, **kw),
    )
    r_uninstalled = client.post(
        "/synthesize",
        json={
            "job_id": "job_err",
            "tts_engine": "chatterbox",
            "target_lang": "el",
            "text": "Γεια!",
            "ref_wav_path": str(ref_wav),
            "emotion": "neutral",
            "output_wav_path": str(tmp_path / "out_cb.wav"),
        },
    )
    monkeypatch.setattr(importlib_util, "find_spec", real_find_spec)
    assert r_uninstalled.status_code == 503
    _assert_structured_error(r_uninstalled.json())
    assert r_uninstalled.json()["code"] == "TTS_DEPENDENCY_MISSING"

    # Request schema validation error -> 400/422 structured error
    r_validation = client.post("/transcribe", json={"job_id": "job_err"})
    assert r_validation.status_code in {400, 422}
    _assert_structured_error(r_validation.json())
    assert r_validation.json()["step"] == "transcribe"

    # Unknown HTTP route -> 404 structured error
    r_not_found = client.get("/no-such-route")
    assert r_not_found.status_code == 404
    _assert_structured_error(r_not_found.json())


def test_exported_openapi_json_matches_live_fastapi_spec() -> None:
    openapi_path = REPO_ROOT / "contract" / "openapi.json"
    assert openapi_path.is_file(), "contract/openapi.json must be exported"
    on_disk = json.loads(openapi_path.read_text(encoding="utf-8"))
    live = create_app().openapi()
    assert on_disk == live
    assert str(on_disk.get("openapi", "")).startswith("3.1.")
    expected_paths = {
        "/health",
        "/separate",
        "/diarize-and-bank",
        "/transcribe",
        "/extract-bible",
        "/translate",
        "/synthesize",
    }
    assert expected_paths.issubset(set(on_disk["paths"].keys()))




