"""Stem separation adapters (`demucs` and `dsp_stub`)."""

from __future__ import annotations

from voxdub_sidecar.separation.demucs_adapter import DemucsSeparator, tile_separate_wav_file

__all__ = ["DemucsSeparator", "tile_separate_wav_file"]
