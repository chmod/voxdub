"""10-line Greek cartoon zero-shot TTS benchmark runner for Apple Silicon (`chatterbox`, `zonos`, `moss_tts`, `mock`)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from voxdub_sidecar.models import EmotionTag, SidecarError
from voxdub_sidecar.tts import TTSManager, create_default_tts_manager

DEFAULT_LINES_PATH = Path(__file__).resolve().parent / "benchmark_lines_el.json"
_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}


def _current_peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(usage) / (1024.0 * 1024.0), 2)
    return round(float(usage) / 1024.0, 2)


def _atomic_write_text(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _resolve_ffmpeg_binary() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    homebrew_fallback = Path("/opt/homebrew/bin/ffmpeg")
    if homebrew_fallback.is_file():
        return str(homebrew_fallback)
    raise RuntimeError("ffmpeg binary not found on PATH or /opt/homebrew/bin/ffmpeg")


def prepare_reference_wav(ref_media: Path, output_dir: Path) -> Path:
    """Return a clean reference `.wav`, extracting a 10s 24kHz mono clip via `ffmpeg` if input is video."""
    if not ref_media.is_file():
        raise FileNotFoundError(f"Reference media file does not exist: {ref_media}")

    suffix = ref_media.suffix.lower()
    if suffix == ".wav" and suffix not in _VIDEO_EXTENSIONS:
        return ref_media

    output_dir.mkdir(parents=True, exist_ok=True)
    extracted_wav = output_dir / "extracted_ref_24k.wav"
    tmp_wav = output_dir / f".extracted_ref_24k.tmp.{os.getpid()}.wav"
    ffmpeg_bin = _resolve_ffmpeg_binary()

    try:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(ref_media),
                "-vn",
                "-t",
                "10",
                "-ac",
                "1",
                "-ar",
                "24000",
                "-acodec",
                "pcm_s16le",
                str(tmp_wav),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        os.replace(tmp_wav, extracted_wav)
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)

    return extracted_wav


def _format_markdown_report(report: dict[str, Any]) -> str:
    md_lines = [
        "# voxdub Phase 1 — 10-Line Greek Cartoon Zero-Shot TTS Benchmark",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Device:** `{report['device']}`",
        f"- **Reference Audio:** `{report['reference_wav_path']}`",
        f"- **Dataset:** `{report['lines_path']}` ({report['line_count']} lines)",
        "",
        "## Engine Summary",
        "",
        "| Engine | Available | Load Time (s) | Mean Latency (ms) | Mean RTF | Mean Abs Budget Delta (%) | Peak RSS (MB) | Sample Rate (Hz) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for engine_name, data in report["engines"].items():
        if data["available"]:
            summary = data["summary"]
            md_lines.append(
                f"| `{engine_name}` | Yes | {data['load_time_s']:.3f} | "
                f"{summary['mean_latency_ms']:.1f} | {summary['mean_rtf']:.3f} | "
                f"{summary['mean_abs_budget_delta_pct']:.1f}% | {data['peak_rss_mb']:.1f} | "
                f"{summary['sample_rate_hz']} |"
            )
        else:
            md_lines.append(
                f"| `{engine_name}` | No | — | — | — | — | {data['peak_rss_mb']:.1f} | — |"
            )

    for engine_name, data in report["engines"].items():
        md_lines.extend(["", f"## Engine Details: `{engine_name}`", ""])
        if not data["available"]:
            md_lines.append(f"> **Unavailable:** {data['error']}")
            continue

        md_lines.extend(
            [
                "| Line | Emotion | Budget (ms) | Audio (ms) | Delta (%) | Latency (ms) | RTF | Peak RSS (MB) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for item in data["lines"]:
            md_lines.append(
                f"| `{item['line_id']}` | `{item['emotion']}` | {item['duration_budget_ms']} | "
                f"{item['audio_duration_ms']} | {item['budget_delta_pct']:+.1f}% | "
                f"{item['latency_ms']:.1f} | {item['rtf']:.3f} | {item['peak_rss_mb']:.1f} |"
            )

    md_lines.append("")
    return "\n".join(md_lines)


def run_benchmark(
    *,
    ref_media: Path,
    engines: list[str],
    lines_path: Path,
    output_dir: Path,
    tts_manager: TTSManager | None = None,
) -> dict[str, Any]:
    """Run all benchmark lines sequentially per engine, unloading the prior model before loading the next."""
    lines_data = json.loads(lines_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    ref_wav_path = prepare_reference_wav(ref_media, output_dir)

    manager = tts_manager if tts_manager is not None else create_default_tts_manager()
    engine_reports: dict[str, Any] = {}

    try:
        for engine_name in engines:
            manager.unload_current()
            engine_dir = output_dir / engine_name

            try:
                adapter, load_time_s = manager.ensure_loaded(engine_name)
            except SidecarError as exc:
                engine_reports[engine_name] = {
                    "available": False,
                    "error": exc.message,
                    "load_time_s": None,
                    "peak_rss_mb": _current_peak_rss_mb(),
                    "lines": [],
                    "summary": None,
                }
                continue

            engine_dir.mkdir(parents=True, exist_ok=True)
            line_results: list[dict[str, Any]] = []
            engine_error: str | None = None

            for idx, entry in enumerate(lines_data, start=1):
                emotion = EmotionTag(entry["emotion"])
                budget_ms = int(entry["duration_budget_ms"])
                out_wav = engine_dir / f"line_{idx:02d}_{emotion.value}.wav"

                t0 = time.perf_counter()
                try:
                    metrics = adapter.synthesize(
                        text=entry["greek_text"],
                        target_lang="el",
                        ref_wav_path=ref_wav_path,
                        emotion=emotion,
                        output_wav_path=out_wav,
                    )
                except SidecarError as exc:
                    engine_error = exc.message
                    break

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                delta_pct = round(((metrics.duration_ms - budget_ms) / float(budget_ms)) * 100.0, 2)
                line_results.append(
                    {
                        "line_id": entry["line_id"],
                        "emotion": emotion.value,
                        "source_text": entry["source_text"],
                        "greek_text": entry["greek_text"],
                        "duration_budget_ms": budget_ms,
                        "output_wav_path": str(out_wav),
                        "latency_ms": latency_ms,
                        "audio_duration_ms": metrics.duration_ms,
                        "rtf": metrics.rtf,
                        "budget_delta_pct": delta_pct,
                        "peak_rss_mb": _current_peak_rss_mb(),
                        "sample_rate_hz": metrics.sample_rate_hz,
                    }
                )

            manager.unload_current()

            if engine_error is not None or not line_results:
                engine_reports[engine_name] = {
                    "available": False,
                    "error": engine_error or "Zero lines synthesized",
                    "load_time_s": round(load_time_s, 4),
                    "peak_rss_mb": _current_peak_rss_mb(),
                    "lines": line_results,
                    "summary": None,
                }
            else:
                n = float(len(line_results))
                summary = {
                    "lines_completed": len(line_results),
                    "mean_latency_ms": round(sum(x["latency_ms"] for x in line_results) / n, 2),
                    "mean_rtf": round(sum(x["rtf"] for x in line_results) / n, 4),
                    "mean_abs_budget_delta_pct": round(
                        sum(abs(x["budget_delta_pct"]) for x in line_results) / n,
                        2,
                    ),
                    "sample_rate_hz": line_results[0]["sample_rate_hz"],
                }
                engine_reports[engine_name] = {
                    "available": True,
                    "error": None,
                    "load_time_s": round(load_time_s, 4),
                    "peak_rss_mb": _current_peak_rss_mb(),
                    "lines": line_results,
                    "summary": summary,
                }
    finally:
        manager.unload_current()

    report: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": manager.device,
        "reference_media_path": str(ref_media),
        "reference_wav_path": str(ref_wav_path),
        "lines_path": str(lines_path),
        "line_count": len(lines_data),
        "engines": engine_reports,
    }

    _atomic_write_text(
        output_dir / "benchmark_report.json",
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    )
    _atomic_write_text(
        output_dir / "benchmark_report.md",
        _format_markdown_report(report),
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 10-line Greek cartoon zero-shot TTS benchmark on Apple Silicon."
    )
    parser.add_argument(
        "--ref-media",
        required=True,
        type=Path,
        help="Path to local target-language reference cartoon video (.mp4/.mkv/.mov) or .wav clip.",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["chatterbox", "zonos"],
        help="Zero-shot TTS engines to benchmark sequentially (default: chatterbox zonos).",
    )
    parser.add_argument(
        "--lines",
        type=Path,
        default=DEFAULT_LINES_PATH,
        help="Path to benchmark lines JSON dataset (default: benchmarks/benchmark_lines_el.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./.voxdub-data/benchmarks/latest"),
        help="Output directory for synthesized WAVs and Markdown/JSON benchmark reports.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_benchmark(
        ref_media=args.ref_media,
        engines=list(args.engines),
        lines_path=args.lines,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
