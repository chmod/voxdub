"""Apple Silicon 24 GB unified-memory single-heavy-model coordinator."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Any, TypeVar

from voxdub_sidecar.tts.base import clear_unified_memory_caches

# Ensure unsupported PyTorch MPS ops fall back cleanly to CPU on macOS Apple Silicon.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

T = TypeVar("T")


class UnifiedMemoryCoordinator:
    """Ensures at most one heavy ML runtime stays resident in unified memory at a time."""

    def __init__(
        self,
        *,
        cache_clear_fn: Callable[[], None] | None = None,
    ) -> None:
        self._cache_clear_fn = cache_clear_fn or clear_unified_memory_caches
        self._lock = threading.RLock()
        self._active_key: str | None = None
        self._active_handle: Any = None
        self._active_unloader: Callable[[], None] | None = None

    @property
    def loaded_stage(self) -> str | None:
        with self._lock:
            return self._active_key

    def acquire(
        self,
        stage_key: str,
        loader_fn: Callable[[], T],
        unloader_fn: Callable[[], None],
    ) -> T:
        """Return active handle for `stage_key`, unloading any different resident stage first."""
        with self._lock:
            if self._active_key == stage_key:
                return self._active_handle

            if self._active_key is not None:
                self._unload_locked()

            handle = loader_fn()
            self._active_key = stage_key
            self._active_handle = handle
            self._active_unloader = unloader_fn
            return handle

    def unload_all(self) -> None:
        """Unload any active stage and flush unified-memory caches (e.g. before Ollama LLM calls)."""
        with self._lock:
            if self._active_key is not None:
                self._unload_locked()
            else:
                self._cache_clear_fn()

    def _unload_locked(self) -> None:
        unloader = self._active_unloader
        self._active_key = None
        self._active_handle = None
        self._active_unloader = None
        try:
            if unloader is not None:
                unloader()
        finally:
            self._cache_clear_fn()
