"""Swappable LLM adapter package."""

from __future__ import annotations

import httpx

from voxdub_sidecar.llm.base import LLMAdapter
from voxdub_sidecar.llm.openai_compat import OpenAICompatibleLLMAdapter
from voxdub_sidecar.llm.stub import StubLLMAdapter
from voxdub_sidecar.models import LlmJobConfig, SidecarError


def build_llm_adapter(
    llm_config: LlmJobConfig,
    *,
    http_client: httpx.Client | None = None,
) -> LLMAdapter:
    """Instantiate the configured `LLMAdapter` for a job request."""
    if llm_config.backend == "stub":
        return StubLLMAdapter()
    if llm_config.backend == "openai-compat":
        return OpenAICompatibleLLMAdapter(
            base_url=llm_config.base_url,
            client=http_client,
        )
    raise SidecarError(
        code="UNSUPPORTED_LLM_BACKEND",
        step="llm",
        message=f"Unsupported LLM backend: {llm_config.backend}",
        status_code=400,
        retriable=False,
    )


__all__ = [
    "LLMAdapter",
    "OpenAICompatibleLLMAdapter",
    "StubLLMAdapter",
    "build_llm_adapter",
]
