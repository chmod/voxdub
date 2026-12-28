"""Swappable zero-shot TTS adapters and single-model unified-memory manager."""

from __future__ import annotations

from voxdub_sidecar.tts.base import (
    SynthesisMetrics,
    TTSAdapter,
    TTSManager,
    clear_unified_memory_caches,
    detect_compute_device,
)
from voxdub_sidecar.tts.chatterbox_adapter import (
    CHATTERBOX_EMOTION_PARAMS,
    ChatterboxMultilingualAdapter,
)
from voxdub_sidecar.tts.mock import MockFormantTTSAdapter
from voxdub_sidecar.tts.zonos_moss_adapter import (
    MOSS_EMOTION_STYLE,
    ZONOS_EMOTION_VECTORS,
    MossTTSAdapter,
    ZonosAdapter,
)


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from voxdub_sidecar.memory import UnifiedMemoryCoordinator


def create_default_tts_manager(
    coordinator: UnifiedMemoryCoordinator | None = None,
) -> TTSManager:
    """Create the canonical `TTSManager` with `['mock', 'chatterbox', 'zonos', 'moss_tts']`."""
    return TTSManager(
        adapters={
            "mock": MockFormantTTSAdapter(),
            "chatterbox": ChatterboxMultilingualAdapter(),
            "zonos": ZonosAdapter(),
            "moss_tts": MossTTSAdapter(),
        },
        coordinator=coordinator,
    )


__all__ = [
    "CHATTERBOX_EMOTION_PARAMS",
    "ChatterboxMultilingualAdapter",
    "MOSS_EMOTION_STYLE",
    "MockFormantTTSAdapter",
    "MossTTSAdapter",
    "SynthesisMetrics",
    "TTSAdapter",
    "TTSManager",
    "ZONOS_EMOTION_VECTORS",
    "ZonosAdapter",
    "clear_unified_memory_caches",
    "create_default_tts_manager",
    "detect_compute_device",
]
