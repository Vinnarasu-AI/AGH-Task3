"""Unified native English streaming STT lab manager and benchmark runner."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from backend.adapters.base import DeviceType, LoadedModelHandle, ModelSpec, STTAdapter
# Import SherpaOnnxAdapter before MoonshineAdapter on Windows so sherpa-onnx's newer
# onnxruntime.dll (API 28) is loaded prior to moonshine_voice's bundled ORT 1.17.1 DLL.
from backend.adapters.sherpa_onnx_adapter import SherpaOnnxAdapter
from backend.adapters.moonshine_adapter import MoonshineAdapter
from backend.adapters.faster_whisper_adapter import FasterWhisperAdapter
from backend.audio_utils import TARGET_SAMPLE_RATE, StreamAudioPreprocessor
from backend.metrics import HardwareMonitor, ResourceSampler, compute_accuracy_metrics
from backend.registry import MODEL_CATALOG, MODEL_MAP


class LabManager:
    """Coordinates native streaming adapters, downloads, loaded instances, and benchmarks."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hardware = HardwareMonitor()

        self.adapters: dict[str, STTAdapter] = {
            "sherpa-onnx": SherpaOnnxAdapter(),
            "moonshine-voice": MoonshineAdapter(),
            "faster-whisper": FasterWhisperAdapter(),
        }

        self._lock = threading.Lock()
        self.loaded_models: dict[str, LoadedModelHandle] = {}  # key: f"{model_id}:{device}"
        self.download_status: dict[str, dict[str, Any]] = {}
        self.stored_audio: dict[str, dict[str, Any]] = {}
        self.benchmark_history: list[dict[str, Any]] = []

    @staticmethod
    def _handle_key(model_id: str, device: str) -> str:
        return f"{model_id}:{device}"

    def get_adapter(self, spec: ModelSpec) -> STTAdapter:
        adapter = self.adapters.get(spec.engine)
        if adapter is None:
            raise ValueError(f"No adapter registered for engine '{spec.engine}'")
        return adapter

    def list_models(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for spec in MODEL_CATALOG:
            adapter = self.get_adapter(spec)
            dep_ok, dep_msg = adapter.check_dependency()
            downloaded = adapter.is_downloaded(spec, self.cache_dir)
            disk_mb = adapter.get_disk_size_mb(spec, self.cache_dir) if downloaded else None

            loaded_devices: list[dict[str, Any]] = []
            for dev in ("auto", "cpu", "cuda"):
                key = self._handle_key(spec.id, dev)
                if key in self.loaded_models:
                    h = self.loaded_models[key]
                    loaded_devices.append(
                        {
                            "device": dev,
                            "actual_device": h.actual_device,
                            "load_time_ms": h.load_time_ms,
                            "model_size_mb": h.model_size_mb,
                            "ram_delta_mb": h.ram_delta_mb,
                            "vram_delta_mb": h.vram_delta_mb,
                        }
                    )

            dl = self.download_status.get(spec.id)
            item = spec.to_dict()
            item.update(
                {
                    "dependency_available": dep_ok,
                    "dependency_info": dep_msg,
                    "downloaded": downloaded,
                    "disk_size_mb": disk_mb,
                    "loaded_instances": loaded_devices,
                    "download_state": dl,
                }
            )
            items.append(item)
        return items

    def start_download(self, model_id: str) -> dict[str, Any]:
        spec = MODEL_MAP.get(model_id)
        if spec is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        adapter = self.get_adapter(spec)
        dep_ok, dep_msg = adapter.check_dependency()
        if not dep_ok:
            raise RuntimeError(f"Engine '{spec.engine}' not available: {dep_msg}")

        with self._lock:
            cur = self.download_status.get(model_id)
            if cur and cur.get("status") == "downloading":
                return cur
            self.download_status[model_id] = {
                "status": "downloading",
                "progress": 0.0,
                "message": "Starting download...",
                "error": None,
            }

        def _worker() -> None:
            def _progress(pct: float, msg: str) -> None:
                self.download_status[model_id] = {
                    "status": "downloading",
                    "progress": round(float(pct), 3),
                    "message": msg,
                    "error": None,
                }

            try:
                adapter.download(spec, self.cache_dir, progress_cb=_progress)
                self.download_status[model_id] = {
                    "status": "completed",
                    "progress": 1.0,
                    "message": "Downloaded and ready",
                    "error": None,
                }
            except Exception as exc:
                self.download_status[model_id] = {
                    "status": "failed",
                    "progress": 0.0,
                    "message": "Download failed",
                    "error": str(exc),
                }

        threading.Thread(target=_worker, daemon=True).start()
        return self.download_status[model_id]

    def load_model(self, model_id: str, device: DeviceType = "auto") -> LoadedModelHandle:
        spec = MODEL_MAP.get(model_id)
        if spec is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        key = self._handle_key(model_id, device)
        if key in self.loaded_models:
            return self.loaded_models[key]

        adapter = self.get_adapter(spec)
        dep_ok, dep_msg = adapter.check_dependency()
        if not dep_ok:
            raise RuntimeError(f"Engine '{spec.engine}' not available: {dep_msg}")
        if not adapter.is_downloaded(spec, self.cache_dir):
            raise FileNotFoundError(f"Model '{spec.name}' is not downloaded yet.")

        handle = adapter.load(spec, self.cache_dir, device=device)
        self.loaded_models[key] = handle
        return handle

    def unload_model(self, model_id: str, device: DeviceType = "auto") -> bool:
        key = self._handle_key(model_id, device)
        handle = self.loaded_models.pop(key, None)
        if handle is None:
            return False
        adapter = self.get_adapter(handle.spec)
        adapter.unload(handle)
        return True

    def get_loaded_handle(self, model_id: str, device: DeviceType = "auto") -> LoadedModelHandle | None:
        return self.loaded_models.get(self._handle_key(model_id, device))

    def unload_all(self) -> None:
        for key in list(self.loaded_models.keys()):
            handle = self.loaded_models.pop(key, None)
            if handle is not None:
                try:
                    self.get_adapter(handle.spec).unload(handle)
                except Exception:
                    pass

    def store_audio_clip(self, samples: np.ndarray, name: str, source: str) -> str:
        clip_id = str(uuid.uuid4())[:8]
        arr = np.asarray(samples, dtype=np.float32)
        duration_sec = round(len(arr) / float(TARGET_SAMPLE_RATE), 3)
        self.stored_audio[clip_id] = {
            "clip_id": clip_id,
            "name": name,
            "source": source,
            "sample_rate": TARGET_SAMPLE_RATE,
            "duration_sec": duration_sec,
            "samples": arr,
            "created_at": time.time(),
        }
        if len(self.stored_audio) > 12:
            oldest_key = next(iter(self.stored_audio))
            if oldest_key != clip_id:
                self.stored_audio.pop(oldest_key, None)
        return clip_id

    def run_stream_benchmark(
        self,
        model_id: str,
        device: DeviceType,
        samples: np.ndarray,
        audio_name: str,
        reference_text: str = "",
        feed_chunk_ms: int = 100,
    ) -> dict[str, Any]:
        """Run identical 16kHz audio through a native StreamingSession and record all metrics."""
        spec = MODEL_MAP.get(model_id)
        if spec is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        adapter = self.get_adapter(spec)
        handle = self.get_loaded_handle(model_id, device)
        auto_loaded = False
        if handle is None:
            handle = self.load_model(model_id, device)
            auto_loaded = True

        audio_duration_sec = len(samples) / float(TARGET_SAMPLE_RATE)
        audio_duration_ms = audio_duration_sec * 1000.0
        chunk_samples = max(512, int(TARGET_SAMPLE_RATE * (feed_chunk_ms / 1000.0)))

        preprocessor = StreamAudioPreprocessor(
            src_sample_rate=TARGET_SAMPLE_RATE,
            channels=1,
            vad_threshold=0.25,
            preroll_ms=320,
            hangover_ms=640,
            enable_vad=True,
        )
        sampler = ResourceSampler(self.hardware, interval_sec=0.05)
        session = adapter.create_stream(handle)

        partial_latencies: list[float] = []
        all_finals: list[str] = []
        last_partial = ""
        speech_onset_wall: float | None = None
        first_text_wall: float | None = None
        final_latency_ms: float | None = None

        sampler.start()
        t_start = time.perf_counter()

        try:
            idx = 0
            n = len(samples)
            while idx < n:
                chunk = samples[idx : idx + chunk_samples]
                idx += len(chunk)

                prep_res = preprocessor.process_chunk(chunk, TARGET_SAMPLE_RATE)
                model_chunk = prep_res.model_16k
                is_speech = prep_res.is_speech
                if is_speech and speech_onset_wall is None:
                    speech_onset_wall = time.perf_counter()
                if len(model_chunk) == 0:
                    continue

                events = session.feed_audio(model_chunk, TARGET_SAMPLE_RATE)
                for ev in events:
                    if ev.text.strip():
                        if first_text_wall is None:
                            first_text_wall = time.perf_counter()
                        if ev.type == "partial":
                            last_partial = ev.text
                            if ev.inference_ms > 0:
                                partial_latencies.append(ev.inference_ms)
                        elif ev.type == "final":
                            all_finals = [ev.full_final_text] if ev.full_final_text else all_finals

            tail_model, _ = preprocessor.flush()
            if len(tail_model) > 0:
                tail_events = session.feed_audio(tail_model, TARGET_SAMPLE_RATE)
                for ev in tail_events:
                    if ev.text.strip() and first_text_wall is None:
                        first_text_wall = time.perf_counter()
                    if ev.type == "final" and ev.full_final_text:
                        all_finals = [ev.full_final_text]

            t_finish_start = time.perf_counter()
            finish_events = session.finish()
            t_finish_end = time.perf_counter()
            final_latency_ms = round((t_finish_end - t_finish_start) * 1000.0, 2)

            for ev in finish_events:
                if ev.text.strip() and first_text_wall is None:
                    first_text_wall = t_finish_end
                if ev.type == "final" and ev.full_final_text:
                    all_finals = [ev.full_final_text]
        finally:
            session.close()
            total_wall_ms = (time.perf_counter() - t_start) * 1000.0
            hw_stats = sampler.stop()

        final_transcript = all_finals[-1] if all_finals else last_partial
        onset_ref = speech_onset_wall if speech_onset_wall is not None else t_start
        ttft_ms = (
            round(max(0.0, (first_text_wall - onset_ref) * 1000.0), 2)
            if first_text_wall is not None
            else None
        )

        avg_partial_ms = (
            round(sum(partial_latencies) / len(partial_latencies), 2)
            if partial_latencies
            else None
        )
        p95_partial_ms = (
            round(float(np.percentile(partial_latencies, 95)), 2)
            if partial_latencies
            else None
        )

        rtf = round(total_wall_ms / audio_duration_ms, 4) if audio_duration_ms > 0 else 0.0
        throughput_x = round(audio_duration_ms / total_wall_ms, 2) if total_wall_ms > 0 else 0.0
        word_count = len(final_transcript.split()) if final_transcript.strip() else 0
        words_per_sec = round(word_count / (total_wall_ms / 1000.0), 2) if total_wall_ms > 0 else 0.0

        accuracy = (
            compute_accuracy_metrics(reference_text, final_transcript)
            if reference_text.strip()
            else None
        )

        record = {
            "run_id": str(uuid.uuid4())[:8],
            "timestamp": time.time(),
            "mode": "benchmark",
            "model_id": spec.id,
            "model_name": spec.name,
            "family": spec.family,
            "engine": spec.engine,
            "license": spec.license,
            "streaming_type": spec.streaming_type,
            "requested_device": device,
            "actual_device": handle.actual_device,
            "auto_loaded": auto_loaded,
            "audio_name": audio_name,
            "audio_duration_sec": round(audio_duration_sec, 3),
            "transcript": final_transcript,
            "reference_text": reference_text.strip() or None,
            "accuracy": accuracy,
            "metrics": {
                "wer": accuracy["wer"] if accuracy else None,
                "cer": accuracy["cer"] if accuracy else None,
                "time_to_first_text_ms": ttft_ms,
                "avg_partial_latency_ms": avg_partial_ms,
                "p95_partial_latency_ms": p95_partial_ms,
                "final_latency_ms": final_latency_ms,
                "total_processing_ms": round(total_wall_ms, 2),
                "rtf": rtf,
                "throughput_x": throughput_x,
                "words_per_sec": words_per_sec,
                "avg_cpu_percent": hw_stats["avg_cpu_percent"],
                "avg_gpu_percent": hw_stats["avg_gpu_percent"],
                "peak_ram_mb": hw_stats["peak_ram_mb"],
                "peak_vram_mb": hw_stats["peak_vram_mb"],
                "model_size_mb": handle.model_size_mb,
                "load_time_ms": handle.load_time_ms,
            },
        }
        self.benchmark_history.append(record)
        return record
