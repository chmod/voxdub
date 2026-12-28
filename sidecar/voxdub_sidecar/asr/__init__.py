"""Automatic speech recognition adapters (`whisperx` and `vad_stub`)."""

from __future__ import annotations

from voxdub_sidecar.asr.whisperx_adapter import (
    WhisperXTranscriber,
    build_transcribe_output_from_raw,
)

__all__ = ["WhisperXTranscriber", "build_transcribe_output_from_raw"]
