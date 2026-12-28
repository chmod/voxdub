"""Tests for the 10-line Greek cartoon zero-shot TTS benchmark dataset and runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from benchmarks.benchmark_greek_tts import DEFAULT_LINES_PATH, main as benchmark_main
from voxdub_sidecar.models import EmotionTag


def test_benchmark_lines_el_dataset_has_10_valid_greek_cartoon_lines() -> None:
    assert DEFAULT_LINES_PATH.is_file()
    lines = json.loads(DEFAULT_LINES_PATH.read_text(encoding="utf-8"))
    assert isinstance(lines, list)
    assert len(lines) == 10

    seen_ids: set[str] = set()
    seen_emotions: set[str] = set()
    valid_emotions = {e.value for e in EmotionTag}

    for entry in lines:
        assert set(entry.keys()) >= {
            "line_id",
            "source_text",
            "greek_text",
            "emotion",
            "duration_budget_ms",
        }
        line_id = entry["line_id"]
        assert isinstance(line_id, str) and line_id not in seen_ids
        seen_ids.add(line_id)

        assert isinstance(entry["source_text"], str) and len(entry["source_text"].strip()) >= 5
        greek = entry["greek_text"]
        assert isinstance(greek, str) and len(greek.strip()) >= 5
        # Verify real Greek Unicode script characters
        assert any("\u0370" <= ch <= "\u03ff" for ch in greek)

        assert entry["emotion"] in valid_emotions
        seen_emotions.add(entry["emotion"])

        budget = entry["duration_budget_ms"]
        assert isinstance(budget, int)
        assert 1200 <= budget <= 4500

    # All 4 cartoon emotions must be exercised across the 10 lines
    assert seen_emotions == valid_emotions


def test_benchmark_extracts_reference_wav_from_mp4_and_writes_reports(tmp_path: Path) -> None:
    ref_mp4 = tmp_path / "synthetic_greek_ref.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=160x120:d=2.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=240:duration=2.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(ref_mp4),
        ],
        check=True,
        capture_output=True,
    )

    out_dir = tmp_path / "bench_out"
    exit_code = benchmark_main(
        [
            "--ref-media",
            str(ref_mp4),
            "--engines",
            "mock",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    # Extracted reference WAV should be 24 kHz mono
    extracted_wavs = list(out_dir.glob("*ref*.wav"))
    assert len(extracted_wavs) == 1
    ref_info = sf.info(str(extracted_wavs[0]))
    assert ref_info.samplerate == 24000
    assert ref_info.channels == 1

    # 10 synthesized WAVs under mock/line_01_<emotion>.wav .. line_10_<emotion>.wav
    synth_wavs = sorted((out_dir / "mock").glob("line_*.wav"))
    assert len(synth_wavs) == 10

    report_json_path = out_dir / "benchmark_report.json"
    report_md_path = out_dir / "benchmark_report.md"
    assert report_json_path.is_file()
    assert report_md_path.is_file()

    report = json.loads(report_json_path.read_text(encoding="utf-8"))
    mock_report = report["engines"]["mock"]
    assert mock_report["available"] is True
    assert mock_report["error"] is None
    assert mock_report["load_time_s"] >= 0.0
    assert mock_report["peak_rss_mb"] > 1.0
    assert len(mock_report["lines"]) == 10

    first_line = mock_report["lines"][0]
    for required_metric in (
        "latency_ms",
        "audio_duration_ms",
        "rtf",
        "budget_delta_pct",
        "peak_rss_mb",
        "sample_rate_hz",
    ):
        assert required_metric in first_line
    assert first_line["audio_duration_ms"] > 0
    assert first_line["sample_rate_hz"] == 24000

    md_text = report_md_path.read_text(encoding="utf-8")
    assert "mock" in md_text
    assert "RTF" in md_text


def test_benchmark_handles_two_engines_and_records_missing_optional_engine_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util as importlib_util

    monkeypatch.delenv("VOXDUB_CHATTERBOX_CMD", raising=False)
    real_find_spec = importlib_util.find_spec
    monkeypatch.setattr(
        importlib_util,
        "find_spec",
        lambda name, *a, **kw: None
        if name.split(".")[0] in {"chatterbox", "chatterbox_mlx"}
        else real_find_spec(name, *a, **kw),
    )

    # Configure zonos via a fast deterministic worker script so we verify 2 active engines + 1 missing engine
    worker_script = tmp_path / "bench_zonos_worker.py"
    worker_script.write_text(
        "import json, sys, numpy as np, soundfile as sf\n"
        "req = json.loads(sys.stdin.read())\n"
        "dur = max(0.8, len(req['text']) / 15.0)\n"
        "t = np.linspace(0.0, dur, int(dur * 24000), endpoint=False)\n"
        "sf.write(req['output_wav_path'], (0.22 * np.sin(2 * np.pi * 210 * t)).astype(np.float32), 24000)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VOXDUB_ZONOS_CMD", f"{sys.executable} {worker_script}")

    ref_wav = tmp_path / "ref_direct.wav"
    t = np.linspace(0.0, 2.0, 48000, endpoint=False)
    sf.write(ref_wav, (0.25 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32), 24000)

    out_dir = tmp_path / "multi_engine_out"
    exit_code = benchmark_main(
        [
            "--ref-media",
            str(ref_wav),
            "--engines",
            "mock",
            "zonos",
            "chatterbox",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert report["engines"]["mock"]["available"] is True
    assert len(report["engines"]["mock"]["lines"]) == 10

    assert report["engines"]["zonos"]["available"] is True
    assert len(report["engines"]["zonos"]["lines"]) == 10
    assert len(list((out_dir / "zonos").glob("line_*.wav"))) == 10

    assert report["engines"]["chatterbox"]["available"] is False
    assert "uv" in (report["engines"]["chatterbox"]["error"] or "")
    assert report["engines"]["chatterbox"]["lines"] == []
