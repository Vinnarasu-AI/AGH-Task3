"""FastAPI + WebSocket server for the Real-Time English STT Lab (Dual-Speed + Ollama Polish)."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from backend.adapters.base import DeviceType
from backend.adapters.faster_whisper_adapter import FasterWhisperAdapter
from backend.audio_utils import (
    TARGET_SAMPLE_RATE,
    StreamAudioPreprocessor,
    compute_audio_diagnostics,
    decode_audio_bytes,
    encode_wav_bytes,
    save_wav_file,
)
from backend.benchmark_engine import LabManager
from backend.llm_polisher import detect_ollama_model, polish_english_transcript
from backend.metrics import ResourceSampler, compute_accuracy_metrics
from backend.registry import MODEL_MAP

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_CACHE_DIR = ROOT_DIR / "models"
DEBUG_MIC_WAV = ROOT_DIR / "tests" / "debug_live_mic.wav"
REFINER_MODEL_ID = "faster-whisper-large-v3-turbo"

app = FastAPI(title="Open-Source Real-Time English STT Benchmark Lab", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

lab = LabManager(cache_dir=MODELS_CACHE_DIR)


@app.on_event("shutdown")
def _shutdown_cleanup() -> None:
    lab.unload_all()


class LoadModelRequest(BaseModel):
    model_id: str
    device: DeviceType = "auto"


class AccuracyEvalRequest(BaseModel):
    reference_text: str
    hypothesis_text: str


class CompareRunRequest(BaseModel):
    clip_id: str
    targets: list[dict[str, str]]
    reference_text: str = ""


class LiveSaveResultRequest(BaseModel):
    model_id: str
    device: DeviceType
    transcript: str
    reference_text: str = ""
    audio_duration_sec: float
    ttft_ms: float | None = None
    avg_partial_latency_ms: float | None = None
    final_latency_ms: float | None = None
    rtf: float | None = None
    avg_cpu_percent: float = 0.0
    avg_gpu_percent: float | None = None
    peak_ram_mb: float = 0.0
    peak_vram_mb: float | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "hardware": lab.hardware.get_capabilities(),
        "snapshot": lab.hardware.snapshot(),
        "ollama": detect_ollama_model(),
    }


@app.get("/api/ollama/status")
def ollama_status() -> dict[str, Any]:
    return detect_ollama_model()


@app.get("/api/hardware")
def get_hardware() -> dict[str, Any]:
    return {
        "capabilities": lab.hardware.get_capabilities(),
        "snapshot": lab.hardware.snapshot(),
    }


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    return {"models": lab.list_models()}


@app.post("/api/models/{model_id}/download")
def download_model(model_id: str) -> dict[str, Any]:
    try:
        status = lab.start_download(model_id)
        return {"model_id": model_id, "download_state": status}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/load")
def load_model(req: LoadModelRequest) -> dict[str, Any]:
    try:
        handle = lab.load_model(req.model_id, req.device)
        return {
            "status": "loaded",
            "model_id": handle.spec.id,
            "device": handle.device,
            "actual_device": handle.actual_device,
            "load_time_ms": handle.load_time_ms,
            "model_size_mb": handle.model_size_mb,
            "ram_delta_mb": handle.ram_delta_mb,
            "vram_delta_mb": handle.vram_delta_mb,
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MemoryError as exc:
        raise HTTPException(status_code=507, detail=f"Out of memory loading model: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/models/unload")
def unload_model(req: LoadModelRequest) -> dict[str, Any]:
    unloaded = lab.unload_model(req.model_id, req.device)
    return {"status": "unloaded" if unloaded else "not_loaded"}


@app.post("/api/audio/upload")
async def upload_audio(file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        raw = await file.read()
        samples, sr = decode_audio_bytes(raw, filename=file.filename or "upload.wav")
        clip_id = lab.store_audio_clip(samples, name=file.filename or "upload.wav", source="upload")
        clip = lab.stored_audio[clip_id]
        return {
            "clip_id": clip_id,
            "name": clip["name"],
            "source": clip["source"],
            "sample_rate": sr,
            "duration_sec": clip["duration_sec"],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/audio/record")
async def save_recorded_pcm(
    file: UploadFile = File(...),
    name: str = Form("mic-recording.wav"),
) -> dict[str, Any]:
    try:
        raw = await file.read()
        samples, sr = decode_audio_bytes(raw, filename=name)
        clip_id = lab.store_audio_clip(samples, name=name, source="mic")
        clip = lab.stored_audio[clip_id]
        return {
            "clip_id": clip_id,
            "name": clip["name"],
            "source": clip["source"],
            "sample_rate": sr,
            "duration_sec": clip["duration_sec"],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/audio/{clip_id}/wav")
def get_audio_wav(clip_id: str) -> Response:
    clip = lab.stored_audio.get(clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Audio clip not found")
    wav_bytes = encode_wav_bytes(clip["samples"], TARGET_SAMPLE_RATE)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.get("/api/audio")
def list_audio_clips() -> dict[str, Any]:
    return {
        "clips": [
            {
                "clip_id": c["clip_id"],
                "name": c["name"],
                "source": c["source"],
                "duration_sec": c["duration_sec"],
                "created_at": c["created_at"],
            }
            for c in reversed(list(lab.stored_audio.values()))
        ]
    }


@app.post("/api/accuracy/evaluate")
def evaluate_accuracy(req: AccuracyEvalRequest) -> dict[str, Any]:
    return compute_accuracy_metrics(req.reference_text, req.hypothesis_text)


@app.post("/api/benchmark/compare")
async def compare_models(req: CompareRunRequest) -> dict[str, Any]:
    clip = lab.stored_audio.get(req.clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail=f"Audio clip '{req.clip_id}' not found")
    if not req.targets:
        raise HTTPException(status_code=400, detail="Select at least one model target")

    samples: np.ndarray = clip["samples"]
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for target in req.targets:
        model_id = target.get("model_id", "")
        raw_dev = target.get("device", "auto")
        device: DeviceType = raw_dev if raw_dev in ("auto", "cpu", "cuda") else "auto"
        try:
            res = await asyncio.to_thread(
                lab.run_stream_benchmark,
                model_id,
                device,
                samples,
                clip["name"],
                req.reference_text,
            )
            results.append(res)
        except Exception as exc:
            errors.append({"model_id": model_id, "device": device, "error": str(exc)})

    return {"clip_id": req.clip_id, "results": results, "errors": errors}


@app.post("/api/benchmark/record-live")
def record_live_result(req: LiveSaveResultRequest) -> dict[str, Any]:
    spec = MODEL_MAP.get(req.model_id)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {req.model_id}")
    handle = lab.get_loaded_handle(req.model_id, req.device)
    accuracy = (
        compute_accuracy_metrics(req.reference_text, req.transcript)
        if req.reference_text.strip()
        else None
    )
    word_count = len(req.transcript.split()) if req.transcript.strip() else 0
    proc_sec = (req.rtf * req.audio_duration_sec) if (req.rtf and req.audio_duration_sec) else None
    record = {
        "run_id": str(uuid.uuid4())[:8],
        "timestamp": time.time(),
        "mode": "live_mic",
        "model_id": spec.id,
        "model_name": spec.name,
        "family": spec.family,
        "engine": spec.engine,
        "license": spec.license,
        "streaming_type": spec.streaming_type,
        "requested_device": req.device,
        "actual_device": handle.actual_device if handle else req.device,
        "auto_loaded": False,
        "audio_name": "Live Microphone",
        "audio_duration_sec": round(req.audio_duration_sec, 3),
        "transcript": req.transcript,
        "reference_text": req.reference_text.strip() or None,
        "accuracy": accuracy,
        "metrics": {
            "wer": accuracy["wer"] if accuracy else None,
            "cer": accuracy["cer"] if accuracy else None,
            "time_to_first_text_ms": req.ttft_ms,
            "avg_partial_latency_ms": req.avg_partial_latency_ms,
            "p95_partial_latency_ms": None,
            "final_latency_ms": req.final_latency_ms,
            "total_processing_ms": round(proc_sec * 1000.0, 2) if proc_sec else None,
            "rtf": req.rtf,
            "throughput_x": round(1.0 / req.rtf, 2) if req.rtf and req.rtf > 0 else None,
            "words_per_sec": round(word_count / req.audio_duration_sec, 2)
            if req.audio_duration_sec > 0
            else 0.0,
            "avg_cpu_percent": req.avg_cpu_percent,
            "avg_gpu_percent": req.avg_gpu_percent,
            "peak_ram_mb": req.peak_ram_mb,
            "peak_vram_mb": req.peak_vram_mb,
            "model_size_mb": handle.model_size_mb if handle else spec.size_mb_approx,
            "load_time_ms": handle.load_time_ms if handle else None,
        },
    }
    lab.benchmark_history.append(record)
    return record


@app.get("/api/benchmark/history")
def get_benchmark_history() -> dict[str, Any]:
    return {"runs": list(reversed(lab.benchmark_history))}


@app.delete("/api/benchmark/history")
def clear_benchmark_history() -> dict[str, str]:
    lab.benchmark_history.clear()
    return {"status": "cleared"}


@app.get("/api/benchmark/export")
def export_benchmarks(format: str = "json") -> Response:
    runs = lab.benchmark_history
    if format.lower() == "csv":
        buf = io.StringIO()
        fields = [
            "run_id", "mode", "model_id", "model_name", "family", "engine", "license",
            "streaming_type", "requested_device", "actual_device", "audio_name",
            "audio_duration_sec", "wer", "cer", "time_to_first_text_ms",
            "avg_partial_latency_ms", "p95_partial_latency_ms", "final_latency_ms",
            "total_processing_ms", "rtf", "throughput_x", "words_per_sec",
            "avg_cpu_percent", "avg_gpu_percent", "peak_ram_mb", "peak_vram_mb",
            "model_size_mb", "load_time_ms", "transcript", "reference_text",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for r in runs:
            m = r.get("metrics", {})
            writer.writerow(
                {
                    "run_id": r.get("run_id"),
                    "mode": r.get("mode"),
                    "model_id": r.get("model_id"),
                    "model_name": r.get("model_name"),
                    "family": r.get("family"),
                    "engine": r.get("engine"),
                    "license": r.get("license"),
                    "streaming_type": r.get("streaming_type"),
                    "requested_device": r.get("requested_device"),
                    "actual_device": r.get("actual_device"),
                    "audio_name": r.get("audio_name"),
                    "audio_duration_sec": r.get("audio_duration_sec"),
                    "wer": m.get("wer"),
                    "cer": m.get("cer"),
                    "time_to_first_text_ms": m.get("time_to_first_text_ms"),
                    "avg_partial_latency_ms": m.get("avg_partial_latency_ms"),
                    "p95_partial_latency_ms": m.get("p95_partial_latency_ms"),
                    "final_latency_ms": m.get("final_latency_ms"),
                    "total_processing_ms": m.get("total_processing_ms"),
                    "rtf": m.get("rtf"),
                    "throughput_x": m.get("throughput_x"),
                    "words_per_sec": m.get("words_per_sec"),
                    "avg_cpu_percent": m.get("avg_cpu_percent"),
                    "avg_gpu_percent": m.get("avg_gpu_percent"),
                    "peak_ram_mb": m.get("peak_ram_mb"),
                    "peak_vram_mb": m.get("peak_vram_mb"),
                    "model_size_mb": m.get("model_size_mb"),
                    "load_time_ms": m.get("load_time_ms"),
                    "transcript": r.get("transcript"),
                    "reference_text": r.get("reference_text"),
                }
            )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="stt_benchmark_results.csv"'},
        )

    return Response(
        content=json.dumps(runs, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="stt_benchmark_results.json"'},
    )


@app.websocket("/ws/live")
async def live_transcription_ws(
    websocket: WebSocket,
    model_id: str,
    device: DeviceType = "auto",
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = 1,
    pcm_format: str = "s16le",
    dual_refine: bool = True,
    llm_polish: bool = False,
) -> None:
    """Real-time WebSocket endpoint with ChatGPT-style Dual-Speed Refinement & optional Ollama polish."""
    await websocket.accept()

    spec = MODEL_MAP.get(model_id)
    if spec is None:
        await websocket.send_json({"type": "error", "message": f"Unknown model '{model_id}'"})
        await websocket.close()
        return

    try:
        handle = lab.get_loaded_handle(model_id, device)
        if handle is None:
            await websocket.send_json({"type": "status", "message": f"Loading {spec.name} ({device})..."})
            handle = await asyncio.to_thread(lab.load_model, model_id, device)

        adapter = lab.get_adapter(spec)
        session = adapter.create_stream(handle)
    except Exception as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        await websocket.close()
        return

    # Optional Dual-Speed refiner: faster-whisper large-v3-turbo (float16 CUDA / int8 CPU)
    refiner_handle = None
    if dual_refine and model_id != REFINER_MODEL_ID and REFINER_MODEL_ID in MODEL_MAP:
        ref_spec = MODEL_MAP[REFINER_MODEL_ID]
        ref_adapter = lab.get_adapter(ref_spec)
        if ref_adapter.is_downloaded(ref_spec, lab.cache_dir):
            refiner_handle = lab.get_loaded_handle(REFINER_MODEL_ID, "auto")
            if refiner_handle is None:
                await websocket.send_json(
                    {"type": "status", "message": "Preparing ChatGPT-style turn refiner (large-v3-turbo)..."}
                )
                try:
                    refiner_handle = await asyncio.to_thread(lab.load_model, REFINER_MODEL_ID, "auto")
                except Exception:
                    refiner_handle = None

    ollama_info = detect_ollama_model() if llm_polish else {"available": False, "model": None}
    ollama_model = ollama_info.get("model") if ollama_info.get("available") else None

    preprocessor = StreamAudioPreprocessor(
        src_sample_rate=sample_rate,
        channels=channels,
        vad_threshold=0.45,
        preroll_ms=250,
        hangover_ms=500,
        enable_vad=True,
    )
    sampler = ResourceSampler(lab.hardware, interval_sec=0.15)
    sampler.start()

    recorded_chunks_16k: list[np.ndarray] = []
    debug_chunks_16k: list[np.ndarray] = []
    debug_samples_collected = 0
    debug_saved = False
    turn_audio_chunks: list[np.ndarray] = []
    committed_turns: dict[int, str] = {}
    turn_order: list[int] = []
    next_turn_id = 1
    current_turn_provisional = ""
    last_refined_audio_len = 0

    partial_latencies: list[float] = []
    total_infer_ms = 0.0
    total_samples_16k = 0
    stream_start_wall = time.perf_counter()
    speech_onset_wall: float | None = None
    first_text_wall: float | None = None

    def _joined_finals() -> str:
        return " ".join(committed_turns[tid] for tid in turn_order if committed_turns.get(tid)).strip()

    await websocket.send_json(
        {
            "type": "ready",
            "model_id": spec.id,
            "model_name": spec.name,
            "streaming_type": spec.streaming_type,
            "actual_device": handle.actual_device,
            "load_time_ms": handle.load_time_ms,
            "dual_refine_active": refiner_handle is not None,
            "refiner_device": refiner_handle.actual_device if refiner_handle else None,
            "ollama_model": ollama_model,
        }
    )

    pending_audio: list[np.ndarray] = []
    data_ready = asyncio.Event()
    stop_requested = False
    ws_closed = False
    send_lock = asyncio.Lock()
    background_tasks: list[asyncio.Task[Any]] = []

    async def _safe_send(payload_obj: dict[str, Any]) -> None:
        if ws_closed:
            return
        async with send_lock:
            if not ws_closed:
                await websocket.send_json(payload_obj)

    async def _polish_turn_bg(tid: int, raw_turn_text: str) -> None:
        if not ollama_model:
            return
        polished = await asyncio.to_thread(polish_english_transcript, raw_turn_text, ollama_model)
        if polished and polished != committed_turns.get(tid):
            committed_turns[tid] = polished
            await _safe_send(
                {
                    "type": "turn_polished",
                    "turn_id": tid,
                    "text": polished,
                    "full_final_text": _joined_finals(),
                    "polished_by": ollama_model,
                }
            )

    async def _finalize_and_refine_turn(turn_audio: np.ndarray, provisional_text: str) -> None:
        nonlocal next_turn_id
        clean_prov = provisional_text.strip()
        if not clean_prov and len(turn_audio) < int(TARGET_SAMPLE_RATE * 0.35):
            return

        tid = next_turn_id
        next_turn_id += 1
        turn_order.append(tid)
        committed_turns[tid] = clean_prov

        if refiner_handle is not None and len(turn_audio) >= int(TARGET_SAMPLE_RATE * 0.35):
            if clean_prov:
                await _safe_send(
                    {
                        "type": "final",
                        "turn_id": tid,
                        "text": clean_prov,
                        "full_final_text": _joined_finals(),
                        "refining": True,
                        "is_endpoint": True,
                    }
                )
            t_ref0 = time.perf_counter()
            refined_text = await asyncio.to_thread(
                FasterWhisperAdapter.transcribe_utterance, refiner_handle, turn_audio
            )
            refine_ms = round((time.perf_counter() - t_ref0) * 1000.0, 1)
            final_text = refined_text.strip() or clean_prov
            if final_text:
                committed_turns[tid] = final_text
                await _safe_send(
                    {
                        "type": "turn_refined",
                        "turn_id": tid,
                        "text": final_text,
                        "full_final_text": _joined_finals(),
                        "refine_ms": refine_ms,
                        "refined_by": f"large-v3-turbo ({refiner_handle.actual_device})",
                        "is_endpoint": True,
                    }
                )
        elif clean_prov:
            await _safe_send(
                {
                    "type": "final",
                    "turn_id": tid,
                    "text": clean_prov,
                    "full_final_text": _joined_finals(),
                    "refining": False,
                    "is_endpoint": True,
                }
            )

        if ollama_model and committed_turns.get(tid):
            background_tasks.append(asyncio.create_task(_polish_turn_bg(tid, committed_turns[tid])))

    def _preprocess_and_feed(batch_raw: np.ndarray) -> tuple[list[Any], bool, bool, float, np.ndarray | None]:
        nonlocal total_samples_16k, speech_onset_wall, debug_samples_collected, debug_saved, current_turn_provisional
        prep_res = preprocessor.process_chunk(batch_raw)
        if len(prep_res.rec_16k) > 0:
            recorded_chunks_16k.append(prep_res.rec_16k)
            total_samples_16k += len(prep_res.rec_16k)
        if len(prep_res.model_16k) > 0:
            if debug_samples_collected < TARGET_SAMPLE_RATE * 5:
                debug_chunks_16k.append(prep_res.model_16k)
                debug_samples_collected += len(prep_res.model_16k)
            elif not debug_saved:
                debug_saved = True
                try:
                    save_wav_file(np.concatenate(debug_chunks_16k), DEBUG_MIC_WAV, TARGET_SAMPLE_RATE)
                except Exception:
                    pass

        if prep_res.is_speech:
            if speech_onset_wall is None:
                speech_onset_wall = time.perf_counter()
            if len(prep_res.model_16k) > 0:
                turn_audio_chunks.append(prep_res.model_16k)

        events: list[Any] = []
        if len(prep_res.model_16k) > 0:
            events = session.feed_audio(prep_res.model_16k, TARGET_SAMPLE_RATE)
            for ev in events:
                if ev.text.strip():
                    current_turn_provisional = ev.text.strip()

        turn_audio_snapshot: np.ndarray | None = None
        if prep_res.speech_just_ended and turn_audio_chunks:
            turn_audio_snapshot = np.concatenate(turn_audio_chunks)
            turn_audio_chunks.clear()

        return events, prep_res.is_speech, prep_res.speech_just_ended, prep_res.vad_prob, turn_audio_snapshot

    async def _inference_worker() -> None:
        nonlocal total_infer_ms, total_samples_16k, first_text_wall, current_turn_provisional, last_refined_audio_len
        while not ws_closed:
            await data_ready.wait()
            data_ready.clear()

            while pending_audio and not ws_closed:
                batch = pending_audio.pop(0)
                t0 = time.perf_counter()
                events, is_speech, speech_just_ended, vad_prob, turn_snap = await asyncio.to_thread(
                    _preprocess_and_feed, batch
                )
                total_infer_ms += (time.perf_counter() - t0) * 1000.0

                endpoint_text = ""
                for ev in events:
                    if ev.text.strip():
                        if first_text_wall is None:
                            first_text_wall = time.perf_counter()
                        if ev.type == "partial":
                            if ev.inference_ms > 0:
                                partial_latencies.append(ev.inference_ms)
                            onset_ref = speech_onset_wall if speech_onset_wall is not None else stream_start_wall
                            ttft_ms = round(max(0.0, (first_text_wall - onset_ref) * 1000.0), 1)
                            await _safe_send(
                                {
                                    "type": "partial",
                                    "text": ev.text,
                                    "words": ev.words,
                                    "full_final_text": _joined_finals(),
                                    "audio_elapsed_ms": ev.audio_elapsed_ms,
                                    "wall_elapsed_ms": ev.wall_elapsed_ms,
                                    "inference_ms": ev.inference_ms,
                                    "ttft_ms": ttft_ms,
                                    "is_endpoint": False,
                                    "vad_active": is_speech,
                                    "vad_prob": round(vad_prob, 2),
                                }
                            )
                        elif ev.type == "final":
                            endpoint_text = ev.text.strip()

                # Commit & refine turn on VAD pause or model endpoint
                if speech_just_ended and turn_snap is not None:
                    prov = endpoint_text or current_turn_provisional
                    current_turn_provisional = ""
                    if not endpoint_text:
                        session.reset_turn()
                    await _finalize_and_refine_turn(turn_snap, prov)
                elif endpoint_text:
                    snap = np.concatenate(turn_audio_chunks) if turn_audio_chunks else np.zeros(0, dtype=np.float32)
                    turn_audio_chunks.clear()
                    current_turn_provisional = ""
                    await _finalize_and_refine_turn(snap, endpoint_text)

            if stop_requested and not pending_audio:
                tail_model, tail_rec = await asyncio.to_thread(preprocessor.flush)
                if len(tail_rec) > 0:
                    recorded_chunks_16k.append(tail_rec)
                    total_samples_16k += len(tail_rec)
                if len(tail_model) > 0:
                    turn_audio_chunks.append(tail_model)
                    t_tail = time.perf_counter()
                    tail_events = await asyncio.to_thread(session.feed_audio, tail_model, TARGET_SAMPLE_RATE)
                    total_infer_ms += (time.perf_counter() - t_tail) * 1000.0
                    for ev in tail_events:
                        if ev.text.strip():
                            current_turn_provisional = ev.text.strip()

                t_fin0 = time.perf_counter()
                fin_events = await asyncio.to_thread(session.finish)
                final_latency_ms = round((time.perf_counter() - t_fin0) * 1000.0, 2)
                total_infer_ms += final_latency_ms

                fin_text = ""
                for ev in fin_events:
                    if ev.text.strip():
                        if first_text_wall is None:
                            first_text_wall = time.perf_counter()
                        fin_text = ev.text.strip()

                rem_audio = (
                    np.concatenate(turn_audio_chunks)
                    if turn_audio_chunks
                    else np.zeros(0, dtype=np.float32)
                )
                turn_audio_chunks.clear()
                rem_prov = fin_text or current_turn_provisional
                current_turn_provisional = ""
                if len(rem_audio) >= int(TARGET_SAMPLE_RATE * 0.15) or (not turn_order and rem_prov):
                    await _finalize_and_refine_turn(rem_audio, rem_prov)

                if background_tasks:
                    await asyncio.gather(*background_tasks, return_exceptions=True)

                clip_id = None
                diag = {"rms": 0.0, "peak": 0.0, "zcr_hz": 0.0, "duration_sec": 0.0}
                if recorded_chunks_16k:
                    full_audio_16k = np.concatenate(recorded_chunks_16k)
                    diag = compute_audio_diagnostics(full_audio_16k, TARGET_SAMPLE_RATE)
                    clip_id = lab.store_audio_clip(
                        full_audio_16k,
                        name=f"Live Mic ({spec.id})",
                        source="mic",
                    )
                    if debug_chunks_16k and not debug_saved:
                        try:
                            save_wav_file(np.concatenate(debug_chunks_16k), DEBUG_MIC_WAV, TARGET_SAMPLE_RATE)
                        except Exception:
                            pass

                audio_duration_sec = total_samples_16k / float(TARGET_SAMPLE_RATE)
                audio_duration_ms = audio_duration_sec * 1000.0
                hw_stats = sampler.stop()
                onset_ref = speech_onset_wall if speech_onset_wall is not None else stream_start_wall
                ttft_ms = (
                    round(max(0.0, (first_text_wall - onset_ref) * 1000.0), 1)
                    if first_text_wall is not None
                    else None
                )
                avg_partial = (
                    round(sum(partial_latencies) / len(partial_latencies), 2)
                    if partial_latencies
                    else None
                )
                rtf = round(total_infer_ms / audio_duration_ms, 4) if audio_duration_ms > 0 else None

                await _safe_send(
                    {
                        "type": "session_complete",
                        "full_final_text": _joined_finals(),
                        "clip_id": clip_id,
                        "sample_rate": TARGET_SAMPLE_RATE,
                        "audio_duration_sec": round(audio_duration_sec, 3),
                        "audio_diagnostics": diag,
                        "ttft_ms": ttft_ms,
                        "avg_partial_latency_ms": avg_partial,
                        "final_latency_ms": final_latency_ms,
                        "rtf": rtf,
                        "avg_cpu_percent": hw_stats["avg_cpu_percent"],
                        "avg_gpu_percent": hw_stats["avg_gpu_percent"],
                        "peak_ram_mb": hw_stats["peak_ram_mb"],
                        "peak_vram_mb": hw_stats["peak_vram_mb"],
                    }
                )
                break

    worker_task = asyncio.create_task(_inference_worker())

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                ws_closed = True
                data_ready.set()
                break

            if "bytes" in msg and msg["bytes"] is not None:
                raw_bytes = msg["bytes"]
                if pcm_format == "s16le":
                    if len(raw_bytes) < 2 or len(raw_bytes) % 2 != 0:
                        continue
                    pcm16 = np.frombuffer(raw_bytes, dtype="<i2")
                    samples = (pcm16.astype(np.float32) / 32768.0).copy()
                else:
                    if len(raw_bytes) < 4 or len(raw_bytes) % 4 != 0:
                        continue
                    samples = np.frombuffer(raw_bytes, dtype="<f4").copy()
                if len(samples) == 0:
                    continue
                pending_audio.append(samples)
                data_ready.set()

            elif "text" in msg and msg["text"] is not None:
                payload = json.loads(msg["text"])
                action = payload.get("action")
                if action == "config":
                    sr_val = int(payload.get("sample_rate") or preprocessor.src_sample_rate)
                    ch_val = int(payload.get("channels") or 1)
                    preprocessor.configure(sr_val, ch_val)
                    if "enable_vad" in payload:
                        preprocessor.enable_vad = bool(payload["enable_vad"])
                elif action == "stop":
                    stop_requested = True
                    data_ready.set()
                    await worker_task
                    break
    except WebSocketDisconnect:
        ws_closed = True
        data_ready.set()
    except Exception as exc:
        ws_closed = True
        data_ready.set()
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        ws_closed = True
        data_ready.set()
        for t in background_tasks:
            if not t.done():
                t.cancel()
        if not worker_task.done():
            worker_task.cancel()
        try:
            sampler.stop()
        except Exception:
            pass
        session.close()
