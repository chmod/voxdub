"""FastAPI application and structured exception handlers for the local `127.0.0.1` ML sidecar."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from voxdub_sidecar.asr import WhisperXTranscriber
from voxdub_sidecar.audio_stubs import (
    diarize_and_bank,
    separate_vocals_and_background,
    transcribe_speech_windows,
)
from voxdub_sidecar.diarization import PyAnnoteVoiceBanker
from voxdub_sidecar.hf_auth import is_hf_token_configured
from voxdub_sidecar.llm import build_llm_adapter
from voxdub_sidecar.llm.openai_compat import evict_local_ollama_model
from voxdub_sidecar.memory import UnifiedMemoryCoordinator
from voxdub_sidecar.models import (
    DiarizeAndBankRequest,
    ErrorResponse,
    ExtractBibleRequest,
    HealthResponse,
    SeparateRequest,
    SeparateResponse,
    SeriesStyleGuide,
    SidecarError,
    SpeakerBank,
    SynthesizeRequest,
    SynthesizeResponse,
    TranscribeRequest,
    TranscribeResponse,
    TranslateRequest,
    TranslateResponse,
)
from voxdub_sidecar.separation import DemucsSeparator
from voxdub_sidecar.tts import TTSManager, create_default_tts_manager
from voxdub_sidecar.worker_bridge import AudioMLWorkerBridge

AVAILABLE_SEPARATE_ENGINES = ("demucs", "dsp_stub")
AVAILABLE_DIARIZE_ENGINES = ("pyannote", "vad_stub")
AVAILABLE_ASR_ENGINES = ("whisperx", "vad_stub")

_COMMON_ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Invalid request payload or parameters"},
    404: {"model": ErrorResponse, "description": "Referenced media file or route not found"},
    422: {"model": ErrorResponse, "description": "Contract validation error"},
    500: {"model": ErrorResponse, "description": "Internal sidecar execution error"},
    502: {"model": ErrorResponse, "description": "Upstream LLM server error"},
    503: {"model": ErrorResponse, "description": "Optional ML/TTS runtime, HF token, or weights unavailable"},
}


def normalize_engine(raw_engine: str, *, allowed: tuple[str, ...], step: str) -> str:
    """Normalize hyphenated engine names (e.g. `dsp-stub` -> `dsp_stub`) and reject unknown engines."""
    normalized = raw_engine.strip().lower().replace("-", "_")
    if normalized not in allowed:
        raise SidecarError(
            code="INVALID_ENGINE",
            step=step,
            message=(
                f"Unknown engine '{raw_engine}' for step '{step}'. "
                f"Available engines: {', '.join(allowed)}"
            ),
            status_code=400,
            retriable=False,
        )
    return normalized


def _step_from_request(request: Request) -> str:
    slug = request.url.path.strip("/")
    return slug if slug else "http"


def _error_json_response(
    *,
    status_code: int,
    code: str,
    step: str,
    message: str,
    retriable: bool,
) -> JSONResponse:
    body = ErrorResponse(
        code=code,
        step=step,
        message=message,
        retriable=retriable,
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


def create_app(
    tts_manager: TTSManager | None = None,
    memory_coordinator: UnifiedMemoryCoordinator | None = None,
    worker_bridge: AudioMLWorkerBridge | None = None,
) -> FastAPI:
    """Create a configured `voxdub` FastAPI application instance."""
    if tts_manager is not None:
        coordinator = memory_coordinator or tts_manager.coordinator
        manager = tts_manager
    else:
        coordinator = memory_coordinator or UnifiedMemoryCoordinator()
        manager = create_default_tts_manager(coordinator=coordinator)

    bridge = worker_bridge or AudioMLWorkerBridge()
    demucs_separator = DemucsSeparator(coordinator=coordinator, worker_bridge=bridge)
    pyannote_banker = PyAnnoteVoiceBanker(coordinator=coordinator, worker_bridge=bridge)
    whisperx_transcriber = WhisperXTranscriber(coordinator=coordinator, worker_bridge=bridge)

    application = FastAPI(
        title="voxdub ML Sidecar API",
        version="0.2.0",
        description=(
            "Local-only (127.0.0.1) FastAPI ML sidecar for voxdub cartoon localization: "
            "Demucs stem separation, multi-episode pyannote speaker voice banking, WhisperX word-aligned ASR, "
            "batched LLM style-guide/translation, and zero-shot voice cloning synthesis."
        ),
        servers=[{"url": "http://127.0.0.1:8000", "description": "Local loopback sidecar"}],
    )
    application.state.tts_manager = manager
    application.state.memory_coordinator = coordinator
    application.state.worker_bridge = bridge

    @application.exception_handler(SidecarError)
    async def _handle_sidecar_error(request: Request, exc: SidecarError) -> JSONResponse:
        _ = request
        return _error_json_response(
            status_code=exc.status_code,
            code=exc.code,
            step=exc.step,
            message=exc.message,
            retriable=exc.retriable,
        )

    @application.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return _error_json_response(
            status_code=400,
            code="REQUEST_VALIDATION_ERROR",
            step=_step_from_request(request),
            message=str(exc),
            retriable=False,
        )

    @application.exception_handler(StarletteHTTPException)
    @application.exception_handler(HTTPException)
    async def _handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) and exc.detail else f"HTTP {exc.status_code}"
        code = "NOT_FOUND" if exc.status_code == 404 else f"HTTP_{exc.status_code}"
        return _error_json_response(
            status_code=exc.status_code,
            code=code,
            step=_step_from_request(request),
            message=detail,
            retriable=exc.status_code >= 500,
        )

    @application.exception_handler(Exception)
    async def _handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        return _error_json_response(
            status_code=500,
            code="INTERNAL_SIDECAR_ERROR",
            step=_step_from_request(request),
            message=f"{type(exc).__name__}: {exc}",
            retriable=False,
        )

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses=_COMMON_ERROR_RESPONSES,
    )
    def get_health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            loaded_tts=manager.loaded_tts,
            loaded_stage=coordinator.loaded_stage,
            available_tts=manager.available_tts,
            available_separate_engines=list(AVAILABLE_SEPARATE_ENGINES),
            available_diarize_engines=list(AVAILABLE_DIARIZE_ENGINES),
            available_asr_engines=list(AVAILABLE_ASR_ENGINES),
            hf_token_configured=is_hf_token_configured(),
            device=manager.device,
        )

    @application.post(
        "/separate",
        response_model=SeparateResponse,
        responses=_COMMON_ERROR_RESPONSES,
    )
    def post_separate(req: SeparateRequest) -> SeparateResponse:
        engine = normalize_engine(
            req.engine,
            allowed=AVAILABLE_SEPARATE_ENGINES,
            step="separate",
        )
        if engine == "dsp_stub":
            vocals_path, bg_path = separate_vocals_and_background(
                input_wav_path=Path(req.input_wav_path),
                output_dir=Path(req.output_dir),
                step="separate",
            )
        else:
            vocals_path, bg_path = demucs_separator.separate(
                input_wav_path=Path(req.input_wav_path),
                output_dir=Path(req.output_dir),
                step="separate",
            )
        return SeparateResponse(
            vocals_wav_path=str(vocals_path),
            background_wav_path=str(bg_path),
        )

    @application.post(
        "/diarize-and-bank",
        response_model=SpeakerBank,
        responses=_COMMON_ERROR_RESPONSES,
    )
    def post_diarize_and_bank(req: DiarizeAndBankRequest) -> SpeakerBank:
        engine = normalize_engine(
            req.engine,
            allowed=AVAILABLE_DIARIZE_ENGINES,
            step="diarize-and-bank",
        )
        wav_paths = [Path(p) for p in req.vocals_wav_paths]
        if engine == "vad_stub":
            return diarize_and_bank(
                series_id=req.series_id,
                target_lang=req.target_lang,
                vocals_wav_paths=wav_paths,
                output_dir=Path(req.output_dir),
                step="diarize-and-bank",
            )
        return pyannote_banker.diarize_and_bank(
            series_id=req.series_id,
            target_lang=req.target_lang,
            vocals_wav_paths=wav_paths,
            output_dir=Path(req.output_dir),
            step="diarize-and-bank",
        )

    @application.post(
        "/transcribe",
        response_model=TranscribeResponse,
        responses=_COMMON_ERROR_RESPONSES,
    )
    def post_transcribe(req: TranscribeRequest) -> TranscribeResponse:
        engine = normalize_engine(
            req.engine,
            allowed=AVAILABLE_ASR_ENGINES,
            step="transcribe",
        )
        if engine == "vad_stub":
            segments = transcribe_speech_windows(
                lang=req.lang,
                vocals_wav_path=Path(req.vocals_wav_path),
                step="transcribe",
            )
            return TranscribeResponse(segments=segments, speaker_centroids={})

        segments, centroids = whisperx_transcriber.transcribe(
            lang=req.lang,
            vocals_wav_path=Path(req.vocals_wav_path),
            diarize=req.diarize,
            step="transcribe",
        )
        return TranscribeResponse(segments=segments, speaker_centroids=centroids)

    @application.post(
        "/extract-bible",
        response_model=SeriesStyleGuide,
        responses=_COMMON_ERROR_RESPONSES,
    )
    def post_extract_bible(req: ExtractBibleRequest) -> SeriesStyleGuide:
        if req.llm_config.backend == "openai-compat":
            coordinator.unload_all()
        adapter = build_llm_adapter(req.llm_config)
        try:
            return adapter.extract_style_guide(
                series_id=req.series_id,
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                reference_segments=req.reference_segments,
                speaker_bank=req.speaker_bank,
                model=req.llm_config.bible_model,
            )
        finally:
            if req.llm_config.backend == "openai-compat":
                evict_local_ollama_model(req.llm_config.base_url, req.llm_config.bible_model)

    @application.post(
        "/translate",
        response_model=TranslateResponse,
        responses=_COMMON_ERROR_RESPONSES,
    )
    def post_translate(req: TranslateRequest) -> TranslateResponse:
        if req.llm_config.backend == "openai-compat":
            coordinator.unload_all()
        adapter = build_llm_adapter(req.llm_config)
        try:
            translated = adapter.translate_segments(
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                segments=req.segments,
                style_guide=req.style_guide,
                mapping=req.mapping,
                model=req.llm_config.translate_model,
            )
            return TranslateResponse(segments=translated)
        finally:
            if req.llm_config.backend == "openai-compat":
                evict_local_ollama_model(req.llm_config.base_url, req.llm_config.translate_model)

    @application.post(
        "/synthesize",
        response_model=SynthesizeResponse,
        responses=_COMMON_ERROR_RESPONSES,
    )
    def post_synthesize(req: SynthesizeRequest) -> SynthesizeResponse:
        metrics = manager.synthesize(
            tts_engine=req.tts_engine,
            text=req.text,
            target_lang=req.target_lang,
            ref_wav_path=Path(req.ref_wav_path),
            emotion=req.emotion,
            output_wav_path=Path(req.output_wav_path),
        )
        return SynthesizeResponse(
            output_wav_path=metrics.output_wav_path,
            duration_ms=metrics.duration_ms,
            sample_rate_hz=metrics.sample_rate_hz,
            rtf=metrics.rtf,
        )

    return application


app = create_app()
