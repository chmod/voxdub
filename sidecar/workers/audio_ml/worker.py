"""Isolated Apple Silicon audio ML JSON-RPC worker (Demucs, pyannote.audio 3.4, WhisperX 3.4)."""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

# Reserve real stdout exclusively for framed JSON-RPC replies; route library prints to stderr.
_RPC_OUT = sys.stdout
sys.stdout = sys.stderr
_RPC_PREFIX = "__VOXDUB_RPC__:"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402

from voxdub_sidecar.asr.whisperx_adapter import cluster_segment_embeddings  # noqa: E402
from voxdub_sidecar.diarization.pyannote_adapter import strip_overlapping_turns  # noqa: E402
from voxdub_sidecar.hf_auth import (  # noqa: E402
    PYANNOTE_DIARIZATION_URL,
    PYANNOTE_SEGMENTATION_URL,
)
from voxdub_sidecar.models import SidecarError  # noqa: E402
from voxdub_sidecar.separation.demucs_adapter import tile_separate_wav_file  # noqa: E402


def _preferred_torch_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _flush_memory() -> None:
    gc.collect()
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _load_mono_resampled(wav_path: Path, target_sr: int) -> np.ndarray:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1).astype(np.float32)
    if int(sr) == target_sr:
        return mono
    wav_t = torch.from_numpy(mono).unsqueeze(0)
    resampled = torchaudio.functional.resample(wav_t, int(sr), target_sr)
    return resampled.squeeze(0).numpy().astype(np.float32)


def _load_pyannote_pipeline(hf_token: str, *, step: str) -> Any:
    from pyannote.audio import Pipeline

    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        )
    except Exception as exc:
        msg = str(exc)
        if any(tok in msg.lower() for tok in ("401", "403", "gated", "authorized", "token")):
            raise SidecarError(
                code="HF_TOKEN_REQUIRED",
                step=step,
                message=(
                    f"HuggingFace rejected access to gated pyannote models ({exc}). "
                    f"Accept the model terms at {PYANNOTE_DIARIZATION_URL} and {PYANNOTE_SEGMENTATION_URL} "
                    "and verify your HF_TOKEN."
                ),
                status_code=503,
                retriable=False,
            ) from exc
        raise

    if pipeline is None:
        raise SidecarError(
            code="HF_TOKEN_REQUIRED",
            step=step,
            message=(
                "Unable to download gated pyannote/speaker-diarization-3.1 pipeline. "
                f"Accept the gated license terms at {PYANNOTE_DIARIZATION_URL} and {PYANNOTE_SEGMENTATION_URL} "
                "and verify your HF_TOKEN."
            ),
            status_code=503,
            retriable=False,
        )

    pipeline.to(_preferred_torch_device())
    return pipeline


class _WorkerRuntime:
    def __init__(self) -> None:
        self.stage: str | None = None
        self.model: Any = None
        self.model_meta: dict[str, Any] = {}

    def unload(self) -> None:
        self.stage = None
        self.model = None
        self.model_meta = {}
        _flush_memory()

    def load_stage(self, payload: dict[str, Any]) -> dict[str, Any]:
        target_stage = str(payload["stage"])
        if self.stage == target_stage and self.model is not None:
            return {"loaded_stage": self.stage}

        self.unload()

        if target_stage == "demucs":
            from demucs.pretrained import get_model

            model_name = str(payload.get("model_name") or "htdemucs")
            device = _preferred_torch_device()
            demucs_model = get_model(model_name)
            demucs_model.eval()
            demucs_model.to(device)
            self.stage = "demucs"
            self.model = demucs_model
            self.model_meta = {"device": str(device), "model_name": model_name}
            return {"loaded_stage": self.stage, "device": str(device)}

        if target_stage == "pyannote":
            hf_token = str(payload.get("hf_token") or "")
            pipeline = _load_pyannote_pipeline(hf_token, step="diarize-and-bank")
            self.stage = "pyannote"
            self.model = pipeline
            self.model_meta = {"hf_token": hf_token}
            return {"loaded_stage": self.stage}

        if target_stage == "whisperx":
            import whisperx

            whisper_model = str(payload.get("whisper_model") or "large-v3-turbo")
            try:
                asr = whisperx.load_model(whisper_model, device="cpu", compute_type="int8")
            except Exception:
                asr = whisperx.load_model(whisper_model, device="cpu", compute_type="float32")
            self.stage = "whisperx"
            self.model = asr
            self.model_meta = {"whisper_model": whisper_model}
            return {"loaded_stage": self.stage}

        raise SidecarError(
            code="INVALID_ENGINE",
            step="worker",
            message=f"Unsupported worker stage: {target_stage}",
            status_code=400,
            retriable=False,
        )

    def demucs_separate(self, payload: dict[str, Any]) -> dict[str, Any]:
        from demucs.apply import apply_model
        from demucs.audio import convert_audio

        if self.stage != "demucs" or self.model is None:
            self.load_stage({"stage": "demucs"})

        model = self.model
        device = torch.device(self.model_meta.get("device", str(_preferred_torch_device())))
        sources_names = list(model.sources)
        vocals_idx = sources_names.index("vocals")

        def _separate_tile(chunk_np: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
            orig_frames, orig_channels = chunk_np.shape
            wav_t = torch.from_numpy(chunk_np.T.copy())
            mix_44k = convert_audio(wav_t, sample_rate, model.samplerate, model.audio_channels)

            with torch.no_grad():
                try:
                    est = apply_model(
                        model,
                        mix_44k.unsqueeze(0),
                        shifts=0,
                        split=True,
                        overlap=0.25,
                        progress=False,
                        device=device,
                    )[0].cpu()
                except RuntimeError:
                    cpu_dev = torch.device("cpu")
                    model.to(cpu_dev)
                    self.model_meta["device"] = "cpu"
                    est = apply_model(
                        model,
                        mix_44k.unsqueeze(0),
                        shifts=0,
                        split=True,
                        overlap=0.25,
                        progress=False,
                        device=cpu_dev,
                    )[0].cpu()

            voc_44k = est[vocals_idx]
            bg_44k = sum(est[i] for i in range(len(sources_names)) if i != vocals_idx)

            voc_orig = convert_audio(voc_44k, model.samplerate, sample_rate, orig_channels)
            bg_orig = convert_audio(bg_44k, model.samplerate, sample_rate, orig_channels)

            voc_arr = voc_orig.T.contiguous().numpy().astype(np.float32)
            bg_arr = bg_orig.T.contiguous().numpy().astype(np.float32)

            def _fit_length(arr: np.ndarray) -> np.ndarray:
                if len(arr) >= orig_frames:
                    return arr[:orig_frames]
                pad = np.zeros((orig_frames - len(arr), orig_channels), dtype=np.float32)
                return np.vstack((arr, pad))

            return _fit_length(voc_arr), _fit_length(bg_arr)

        voc_path, bg_path = tile_separate_wav_file(
            input_wav_path=Path(payload["input_wav_path"]),
            output_dir=Path(payload["output_dir"]),
            tile_fn=_separate_tile,
            chunk_duration_s=float(payload.get("chunk_duration_s", 480.0)),
            crossfade_s=float(payload.get("crossfade_s", 2.0)),
            step="separate",
        )
        _flush_memory()
        return {
            "vocals_wav_path": str(voc_path),
            "background_wav_path": str(bg_path),
        }

    def pyannote_extract_turns(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.stage != "pyannote" or self.model is None:
            raise SidecarError(
                code="ML_STAGE_NOT_LOADED",
                step="diarize-and-bank",
                message="pyannote stage was not loaded prior to extraction.",
                status_code=500,
                retriable=False,
            )

        pipeline = self.model
        min_turn_s = float(payload.get("min_turn_duration_s", 1.8))
        wav_paths = [Path(p) for p in payload["vocals_wav_paths"]]
        emb_helper = getattr(pipeline, "_embedding", None)
        emb_sr = int(getattr(emb_helper, "sample_rate", 16000))
        min_samples = max(int(0.5 * emb_sr), int(getattr(emb_helper, "min_num_samples", 8000)))

        extracted_turns: list[dict[str, Any]] = []

        for ep_idx, wav_path in enumerate(wav_paths):
            data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            waveform = torch.from_numpy(data.T.copy())
            diar_out = pipeline({"waveform": waveform, "sample_rate": int(sr)}, return_embeddings=True)

            if isinstance(diar_out, tuple):
                diarization, spk_embs = diar_out
            elif hasattr(diar_out, "speaker_diarization"):
                diarization = diar_out.speaker_diarization
                spk_embs = getattr(diar_out, "speaker_embeddings", None)
            else:
                diarization = diar_out
                spk_embs = None

            ep_centroids: dict[str, np.ndarray] = {}
            if spk_embs is not None:
                for idx, spk_label in enumerate(diarization.labels()):
                    if idx < len(spk_embs):
                        ep_centroids[str(spk_label)] = np.asarray(
                            spk_embs[idx], dtype=np.float32
                        ).reshape(-1)

            raw_turns = [
                (float(seg.start), float(seg.end), str(spk))
                for seg, _, spk in diarization.itertracks(yield_label=True)
            ]
            clean_turns = strip_overlapping_turns(raw_turns, min_duration_s=min_turn_s)
            # Split turns > 6.5s into <= 5.5s windows so rapid cartoon turn-taking cannot glue 2+ voices into 11s
            bounded_turns: list[tuple[float, float, str]] = []
            for ts, te, tspk in clean_turns:
                cur = ts
                while (te - cur) > 6.5:
                    bounded_turns.append((cur, cur + 5.5, tspk))
                    cur += 5.5
                if (te - cur) >= min(min_turn_s, 1.5):
                    bounded_turns.append((cur, te, tspk))
            if not bounded_turns:
                bounded_turns = clean_turns

            mono_emb = _load_mono_resampled(wav_path, emb_sr)
            ep_candidates: list[tuple[float, dict[str, Any]]] = []

            for start_s, end_s, spk in bounded_turns:
                s_idx = max(0, int(round(start_s * emb_sr)))
                e_idx = min(len(mono_emb), max(s_idx + 1, int(round(end_s * emb_sr))))
                crop = mono_emb[s_idx:e_idx]
                vec: np.ndarray | None = None
                half_cos = 1.0

                if emb_helper is not None and len(crop) > 0:
                    raw_crop = crop
                    if len(crop) < min_samples:
                        reps = (min_samples + len(crop) - 1) // len(crop)
                        crop = np.tile(crop, reps)[:min_samples]
                    crop_t = torch.from_numpy(crop[None, None, :].copy())
                    try:
                        raw_vec = emb_helper(crop_t)[0]
                        cand = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
                        if np.all(np.isfinite(cand)) and float(np.linalg.norm(cand)) > 1e-8:
                            vec = cand
                            # Half-vs-half speaker purity check on >= 3.6s clips
                            if len(raw_crop) >= max(2 * min_samples, int(3.6 * emb_sr)):
                                mid = len(raw_crop) // 2
                                h1 = np.asarray(
                                    emb_helper(torch.from_numpy(raw_crop[:mid][None, None, :].copy()))[0],
                                    dtype=np.float64,
                                ).reshape(-1)
                                h2 = np.asarray(
                                    emb_helper(torch.from_numpy(raw_crop[mid:][None, None, :].copy()))[0],
                                    dtype=np.float64,
                                ).reshape(-1)
                                n1 = float(np.linalg.norm(h1))
                                n2 = float(np.linalg.norm(h2))
                                if n1 > 1e-8 and n2 > 1e-8:
                                    half_cos = float(np.dot(h1 / n1, h2 / n2))
                    except Exception:
                        vec = None

                if vec is None and spk in ep_centroids:
                    vec = ep_centroids[spk]

                if vec is not None and np.all(np.isfinite(vec)):
                    ep_candidates.append(
                        (
                            half_cos,
                            {
                                "episode_idx": ep_idx,
                                "start_s": start_s,
                                "end_s": end_s,
                                "embedding": vec.tolist(),
                            },
                        )
                    )

            pure_ep = [item for cos_score, item in ep_candidates if cos_score >= 0.54]
            extracted_turns.extend(pure_ep if pure_ep else [item for _, item in ep_candidates])

            _flush_memory()

        return {"turns": extracted_turns}

    def whisperx_transcribe(self, payload: dict[str, Any]) -> dict[str, Any]:
        import whisperx

        whisper_model = str(payload.get("whisper_model") or "large-v3-turbo")
        if self.stage != "whisperx" or self.model is None:
            self.load_stage({"stage": "whisperx", "whisper_model": whisper_model})

        lang = str(payload["lang"])
        wav_path = Path(payload["vocals_wav_path"])
        diarize = bool(payload.get("diarize", True))
        hf_token = payload.get("hf_token")

        audio_16k = _load_mono_resampled(wav_path, 16000)
        dur_min = len(audio_16k) / 16000.0 / 60.0
        print(
            f"[audio_ml] WhisperX ({whisper_model}) transcribing {wav_path.name} ({dur_min:.1f} min, lang={lang})...",
            file=sys.stderr,
            flush=True,
        )
        result = self.model.transcribe(
            audio_16k,
            batch_size=8,
            language=lang,
            print_progress=True,
        )
        raw_seg_count = len(result.get("segments") or [])
        print(
            f"[audio_ml] WhisperX ASR emitted {raw_seg_count} raw segment(s); aligning word timestamps...",
            file=sys.stderr,
            flush=True,
        )

        # Forced word-level alignment via Wav2Vec2 (graceful fallback if unavailable for `lang`)
        if result.get("segments"):
            for align_dev in (str(_preferred_torch_device()), "cpu"):
                align_model = None
                try:
                    align_model, metadata = whisperx.load_align_model(
                        language_code=lang,
                        device=align_dev,
                    )
                    result = whisperx.align(
                        result["segments"],
                        align_model,
                        metadata,
                        audio_16k,
                        align_dev,
                        return_char_alignments=False,
                    )
                    break
                except Exception:
                    if align_dev == "cpu":
                        break
                finally:
                    del align_model
                    _flush_memory()

        speaker_embeddings: dict[str, list[float]] = {}
        raw_segs = list(result.get("segments") or [])
        if diarize and hf_token and raw_segs:
            print(
                f"[audio_ml] Extracting per-segment pyannote speaker embeddings on {wav_path.name} ({len(raw_segs)} segment(s))...",
                file=sys.stderr,
                flush=True,
            )
            # Free WhisperX CTranslate2 model before loading pyannote on MPS so peak RAM stays <= 1 heavy model
            self.model = None
            _flush_memory()

            pyannote_pipeline = _load_pyannote_pipeline(str(hf_token), step="transcribe")
            try:
                emb_helper = getattr(pyannote_pipeline, "_embedding", None)
                if emb_helper is not None and len(raw_segs) >= 2:
                    emb_sr = int(getattr(emb_helper, "sample_rate", 16000))
                    min_samples = max(int(0.6 * emb_sr), int(getattr(emb_helper, "min_num_samples", 8000)))
                    mono_emb = audio_16k if emb_sr == 16000 else _load_mono_resampled(wav_path, emb_sr)

                    seg_embs: list[np.ndarray | None] = []
                    for seg in raw_segs:
                        s_sec = max(0.0, float(seg.get("start") or 0.0))
                        e_sec = max(s_sec + 0.05, float(seg.get("end") or s_sec))
                        s_idx = max(0, int(round(s_sec * emb_sr)))
                        e_idx = min(len(mono_emb), max(s_idx + 1, int(round(e_sec * emb_sr))))
                        crop = mono_emb[s_idx:e_idx]
                        if len(crop) == 0:
                            seg_embs.append(None)
                            continue
                        if len(crop) < min_samples:
                            reps = (min_samples + len(crop) - 1) // len(crop)
                            crop = np.tile(crop, reps)[:min_samples]
                        try:
                            raw_vec = emb_helper(torch.from_numpy(crop[None, None, :].copy()))[0]
                            cand = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
                            if np.all(np.isfinite(cand)) and float(np.linalg.norm(cand)) > 1e-8:
                                seg_embs.append(cand)
                            else:
                                seg_embs.append(None)
                        except Exception:
                            seg_embs.append(None)

                    clustered_segs, speaker_embeddings = cluster_segment_embeddings(
                        raw_segs,
                        seg_embs,
                        anchor_min_duration_s=1.1,
                        distance_threshold=0.62,
                        min_anchor_cluster_size=3,
                    )
                    result["segments"] = clustered_segs
                else:
                    diar_out = pyannote_pipeline(
                        {"waveform": torch.from_numpy(audio_16k[None, :].copy()), "sample_rate": 16000},
                        return_embeddings=True,
                    )
                    if isinstance(diar_out, tuple):
                        diarization, spk_embs = diar_out
                    elif hasattr(diar_out, "speaker_diarization"):
                        diarization = diar_out.speaker_diarization
                        spk_embs = getattr(diar_out, "speaker_embeddings", None)
                    else:
                        diarization = diar_out
                        spk_embs = None

                    rows = list(diarization.itertracks(yield_label=True))
                    if rows:
                        diarize_df = pd.DataFrame(rows, columns=["segment", "label", "speaker"])
                        diarize_df["start"] = diarize_df["segment"].apply(lambda s: float(s.start))
                        diarize_df["end"] = diarize_df["segment"].apply(lambda s: float(s.end))
                        if spk_embs is not None:
                            for idx, spk_label in enumerate(diarization.labels()):
                                if idx < len(spk_embs):
                                    vec = np.asarray(spk_embs[idx], dtype=np.float32).reshape(-1)
                                    if np.all(np.isfinite(vec)):
                                        speaker_embeddings[str(spk_label)] = vec.tolist()

                        result = whisperx.assign_word_speakers(
                            diarize_df,
                            result,
                            speaker_embeddings=speaker_embeddings or None,
                            fill_nearest=True,
                        )
            finally:
                del pyannote_pipeline
                _flush_memory()

        return {
            "segments": result.get("segments", []),
            "speaker_embeddings": speaker_embeddings,
        }


def _send_reply(obj: dict[str, Any]) -> None:
    _RPC_OUT.write(_RPC_PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
    _RPC_OUT.flush()


def main() -> None:
    runtime = _WorkerRuntime()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = str(req.get("op") or "")
            payload = req.get("payload") or {}

            if op == "load_stage":
                res = runtime.load_stage(payload)
            elif op == "unload":
                runtime.unload()
                res = {"loaded_stage": None}
            elif op == "demucs_separate":
                res = runtime.demucs_separate(payload)
            elif op == "pyannote_extract_turns":
                res = runtime.pyannote_extract_turns(payload)
            elif op == "whisperx_transcribe":
                res = runtime.whisperx_transcribe(payload)
            else:
                raise SidecarError(
                    code="UNKNOWN_WORKER_OP",
                    step="worker",
                    message=f"Unknown worker operation: {op}",
                    status_code=400,
                    retriable=False,
                )
            _send_reply({"ok": True, "result": res})
        except SidecarError as exc:
            _send_reply(
                {
                    "ok": False,
                    "error": {
                        "code": exc.code,
                        "step": exc.step,
                        "message": exc.message,
                        "status_code": exc.status_code,
                        "retriable": exc.retriable,
                    },
                }
            )
        except Exception as exc:
            _send_reply(
                {
                    "ok": False,
                    "error": {
                        "code": "ML_WORKER_EXCEPTION",
                        "step": "worker",
                        "message": f"{type(exc).__name__}: {exc}",
                        "status_code": 500,
                        "retriable": False,
                    },
                }
            )


if __name__ == "__main__":
    main()
