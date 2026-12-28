"""HuggingFace token discovery and fail-fast diagnostics for gated `pyannote` models."""

from __future__ import annotations

import os
from pathlib import Path

from voxdub_sidecar.models import SidecarError

PYANNOTE_DIARIZATION_URL = "https://huggingface.co/pyannote/speaker-diarization-3.1"
PYANNOTE_SEGMENTATION_URL = "https://huggingface.co/pyannote/segmentation-3.0"


def _effective_home(home_dir: Path | None = None) -> Path:
    if home_dir is not None:
        return home_dir
    env_home = os.environ.get("HOME", "").strip()
    return Path(env_home) if env_home else Path.home()


def resolve_hf_token(*, home_dir: Path | None = None) -> str | None:
    """Resolve HuggingFace access token from `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or `~/.cache/huggingface/token`."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val

    token_path = _effective_home(home_dir) / ".cache" / "huggingface" / "token"
    try:
        if token_path.is_file():
            cached = token_path.read_text(encoding="utf-8").strip()
            if cached:
                return cached
    except OSError:
        pass

    return None


def is_hf_token_configured(*, home_dir: Path | None = None) -> bool:
    """Return True iff a non-empty HuggingFace token is available in env or local HF cache."""
    return resolve_hf_token(home_dir=home_dir) is not None


def require_hf_token(*, step: str, home_dir: Path | None = None) -> str:
    """Return HuggingFace token or raise structured HTTP 503 `HF_TOKEN_REQUIRED` instructions."""
    token = resolve_hf_token(home_dir=home_dir)
    if token:
        return token

    raise SidecarError(
        code="HF_TOKEN_REQUIRED",
        step=step,
        message=(
            "Speaker diarization with pyannote.audio requires a HuggingFace access token. "
            f"1) Accept the gated model terms at {PYANNOTE_DIARIZATION_URL} and {PYANNOTE_SEGMENTATION_URL}. "
            "2) Export `HF_TOKEN=hf_...` (or write your token to `~/.cache/huggingface/token` via `huggingface-cli login`) "
            "and re-run, or select `--diarize-engine vad-stub` / `--asr-engine vad-stub` for offline DSP fallback."
        ),
        status_code=503,
        retriable=False,
    )
