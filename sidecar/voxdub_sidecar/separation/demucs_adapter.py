"""Hybrid Transformer Demucs (`htdemucs`) stem separation with bounded-memory tiled crossfade."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

from voxdub_sidecar.memory import UnifiedMemoryCoordinator
from voxdub_sidecar.models import SidecarError
from voxdub_sidecar.worker_bridge import AudioMLWorkerBridge

TileSeparatorFn = Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]]


def validate_input_wav_info(input_wav_path: Path, *, step: str = "separate") -> sf. _SoundFileInfo:
    """Validate that `input_wav_path` exists, decodes as WAV, and contains >= 1 sample."""
    if not input_wav_path.is_file():
        raise SidecarError(
            code="INPUT_FILE_NOT_FOUND",
            step=step,
            message=f"Audio file does not exist: {input_wav_path}",
            status_code=404,
            retriable=False,
        )
    try:
        info = sf.info(str(input_wav_path))
    except Exception as exc:
        raise SidecarError(
            code="INVALID_AUDIO_FILE",
            step=step,
            message=f"Failed to decode WAV file {input_wav_path}: {exc}",
            status_code=400,
            retriable=False,
        ) from exc

    if info.frames <= 0 or info.samplerate <= 0:
        raise SidecarError(
            code="EMPTY_AUDIO_FILE",
            step=step,
            message=f"Audio file contains zero samples: {input_wav_path}",
            status_code=400,
            retriable=False,
        )
    return info


def tile_separate_wav_file(
    *,
    input_wav_path: Path,
    output_dir: Path,
    tile_fn: TileSeparatorFn,
    chunk_duration_s: float = 480.0,
    crossfade_s: float = 2.0,
    step: str = "separate",
) -> tuple[Path, Path]:
    """Stream-separate arbitrarily long WAV files in overlapping tiles with smooth linear crossfades."""
    info = validate_input_wav_info(input_wav_path, step=step)
    sr = int(info.samplerate)
    num_channels = int(info.channels)
    total_frames = int(info.frames)

    chunk_frames = max(2048, int(round(chunk_duration_s * sr)))
    overlap_frames = min(chunk_frames // 4, max(0, int(round(crossfade_s * sr))))

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_wav_path.stem
    vocals_path = output_dir / f"{stem}_vocals.wav"
    background_path = output_dir / f"{stem}_background.wav"
    tmp_vocals = vocals_path.with_name(f".{vocals_path.stem}.tmp.{os.getpid()}.wav")
    tmp_bg = background_path.with_name(f".{background_path.stem}.tmp.{os.getpid()}.wav")

    try:
        with (
            sf.SoundFile(str(input_wav_path), mode="r") as src_f,
            sf.SoundFile(
                str(tmp_vocals),
                mode="w",
                samplerate=sr,
                channels=num_channels,
                format="WAV",
                subtype="PCM_16",
            ) as voc_f,
            sf.SoundFile(
                str(tmp_bg),
                mode="w",
                samplerate=sr,
                channels=num_channels,
                format="WAV",
                subtype="PCM_16",
            ) as bg_f,
        ):
            if total_frames <= chunk_frames or overlap_frames == 0:
                chunk = src_f.read(total_frames, dtype="float32", always_2d=True)
                voc, bg = tile_fn(chunk, sr)
                voc_f.write(np.clip(voc[: len(chunk)], -1.0, 1.0))
                bg_f.write(np.clip(bg[: len(chunk)], -1.0, 1.0))
            else:
                step_frames = chunk_frames - overlap_frames
                cursor = 0
                prev_voc_tail: np.ndarray | None = None
                prev_bg_tail: np.ndarray | None = None

                while cursor < total_frames:
                    src_f.seek(cursor)
                    read_len = min(chunk_frames, total_frames - cursor)
                    chunk = src_f.read(read_len, dtype="float32", always_2d=True)
                    actual_len = len(chunk)
                    if actual_len == 0:
                        break

                    voc_tile, bg_tile = tile_fn(chunk, sr)
                    voc_tile = np.clip(voc_tile[:actual_len], -1.0, 1.0)
                    bg_tile = np.clip(bg_tile[:actual_len], -1.0, 1.0)
                    is_last = (cursor + actual_len) >= total_frames

                    if prev_voc_tail is None:
                        if is_last:
                            voc_f.write(voc_tile)
                            bg_f.write(bg_tile)
                        else:
                            voc_f.write(voc_tile[: actual_len - overlap_frames])
                            bg_f.write(bg_tile[: actual_len - overlap_frames])
                            prev_voc_tail = voc_tile[actual_len - overlap_frames :].copy()
                            prev_bg_tail = bg_tile[actual_len - overlap_frames :].copy()
                    else:
                        assert prev_bg_tail is not None
                        ov = min(overlap_frames, len(prev_voc_tail), actual_len)
                        fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)[:, np.newaxis]
                        fade_out = 1.0 - fade_in
                        voc_blend = prev_voc_tail[:ov] * fade_out + voc_tile[:ov] * fade_in
                        bg_blend = prev_bg_tail[:ov] * fade_out + bg_tile[:ov] * fade_in
                        voc_f.write(np.clip(voc_blend, -1.0, 1.0))
                        bg_f.write(np.clip(bg_blend, -1.0, 1.0))

                        if is_last:
                            if actual_len > ov:
                                voc_f.write(voc_tile[ov:])
                                bg_f.write(bg_tile[ov:])
                            prev_voc_tail = None
                            prev_bg_tail = None
                        else:
                            voc_f.write(voc_tile[ov : actual_len - overlap_frames])
                            bg_f.write(bg_tile[ov : actual_len - overlap_frames])
                            prev_voc_tail = voc_tile[actual_len - overlap_frames :].copy()
                            prev_bg_tail = bg_tile[actual_len - overlap_frames :].copy()

                    if is_last:
                        break
                    cursor += step_frames

        os.replace(tmp_vocals, vocals_path)
        os.replace(tmp_bg, background_path)
    finally:
        if tmp_vocals.exists():
            tmp_vocals.unlink(missing_ok=True)
        if tmp_bg.exists():
            tmp_bg.unlink(missing_ok=True)

    return vocals_path, background_path


class DemucsSeparator:
    """Managed `htdemucs` stem separator integrated with `UnifiedMemoryCoordinator`."""

    stage_key = "demucs"

    def __init__(
        self,
        *,
        coordinator: UnifiedMemoryCoordinator,
        worker_bridge: AudioMLWorkerBridge,
    ) -> None:
        self._coordinator = coordinator
        self._bridge = worker_bridge

    def separate(
        self,
        *,
        input_wav_path: Path,
        output_dir: Path,
        step: str = "separate",
    ) -> tuple[Path, Path]:
        validate_input_wav_info(input_wav_path, step=step)

        def _load() -> AudioMLWorkerBridge:
            self._bridge.request(
                "load_stage",
                {"stage": "demucs", "model_name": os.environ.get("VOXDUB_DEMUCS_MODEL", "htdemucs")},
                step=step,
            )
            return self._bridge

        def _unload() -> None:
            self._bridge.shutdown()

        bridge = self._coordinator.acquire(self.stage_key, _load, _unload)
        res = bridge.request(
            "demucs_separate",
            {
                "input_wav_path": str(input_wav_path),
                "output_dir": str(output_dir),
                "chunk_duration_s": 480.0,
                "crossfade_s": 2.0,
            },
            step=step,
        )
        return Path(res["vocals_wav_path"]), Path(res["background_wav_path"])
