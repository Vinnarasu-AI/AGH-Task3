"""faster-whisper (CTranslate2) chunk-based simulated streaming adapter for English accuracy benchmarking."""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil

from backend.adapters.base import (
    DeviceType,
    LoadedModelHandle,
    ModelSpec,
    STTAdapter,
    StreamingSession,
    TranscriptEvent,
)
from backend.audio_utils import TARGET_SAMPLE_RATE
from backend.downloader import dir_size_mb

try:
    import ctranslate2
    import faster_whisper
    from faster_whisper import WhisperModel
    _HAS_FASTER_WHISPER = True
except Exception as exc:
    ctranslate2 = None
    faster_whisper = None
    WhisperModel = None
    _FW_ERR = str(exc)
    _HAS_FASTER_WHISPER = False

try:
    import torch
except Exception:
    torch = None


class _FasterWhisperChunkedSession(StreamingSession):
    """Rolling-window chunked streaming over CTranslate2 Whisper (locked to language='en')."""

    def __init__(
        self,
        model: Any,
        chunk_interval_ms: int = 650,
        silence_commit_ms: int = 850,
        max_window_sec: float = 14.0,
    ) -> None:
        self._model = model
        self._chunk_samples = int(TARGET_SAMPLE_RATE * (chunk_interval_ms / 1000.0))
        self._silence_commit_samples = int(TARGET_SAMPLE_RATE * (silence_commit_ms / 1000.0))
        self._max_window_samples = int(TARGET_SAMPLE_RATE * max_window_sec)

        self._start_wall = time.perf_counter()
        self._total_samples = 0
        self._window_buf: list[np.ndarray] = []
        self._window_samples = 0
        self._samples_since_infer = 0
        self._trailing_silence_samples = 0
        self._has_speech = False
        self._final_segments: list[str] = []
        self._last_partial = ""

    def _full_final(self) -> str:
        return " ".join(s for s in self._final_segments if s).strip()

    def _transcribe_window(self, audio: np.ndarray) -> str:
        segments, _ = self._model.transcribe(
            audio,
            language="en",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=0.65,
            vad_filter=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()

    def _reset_window(self) -> None:
        self._window_buf = []
        self._window_samples = 0
        self._samples_since_infer = 0
        self._trailing_silence_samples = 0
        self._has_speech = False
        self._last_partial = ""

    def feed_audio(self, samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> list[TranscriptEvent]:
        if len(samples) == 0:
            return []

        events: list[TranscriptEvent] = []
        arr = samples.astype(np.float32, copy=False)
        self._total_samples += len(arr)
        audio_elapsed_ms = (self._total_samples / TARGET_SAMPLE_RATE) * 1000.0

        rms = float(np.sqrt(np.mean(np.square(arr))))
        is_speech = rms >= 0.004

        if is_speech:
            self._has_speech = True
            self._trailing_silence_samples = 0
        elif self._has_speech:
            self._trailing_silence_samples += len(arr)

        if not self._has_speech:
            return events

        self._window_buf.append(arr)
        self._window_samples += len(arr)
        self._samples_since_infer += len(arr)

        should_commit = (
            self._trailing_silence_samples >= self._silence_commit_samples
            or self._window_samples >= self._max_window_samples
        )
        if should_commit:
            audio = np.concatenate(self._window_buf)
            t0 = time.perf_counter()
            text = self._transcribe_window(audio)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            wall_ms = (time.perf_counter() - self._start_wall) * 1000.0
            if text:
                self._final_segments.append(text)
                events.append(
                    TranscriptEvent(
                        type="final",
                        text=text,
                        full_final_text=self._full_final(),
                        audio_elapsed_ms=round(audio_elapsed_ms, 1),
                        wall_elapsed_ms=round(wall_ms, 1),
                        inference_ms=round(infer_ms, 2),
                        is_endpoint=True,
                    )
                )
            self._reset_window()
            return events

        if self._samples_since_infer >= self._chunk_samples and self._window_samples >= int(TARGET_SAMPLE_RATE * 0.25):
            self._samples_since_infer = 0
            audio = np.concatenate(self._window_buf)
            t0 = time.perf_counter()
            text = self._transcribe_window(audio)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            wall_ms = (time.perf_counter() - self._start_wall) * 1000.0
            if text and text != self._last_partial:
                self._last_partial = text
                events.append(
                    TranscriptEvent(
                        type="partial",
                        text=text,
                        full_final_text=self._full_final(),
                        audio_elapsed_ms=round(audio_elapsed_ms, 1),
                        wall_elapsed_ms=round(wall_ms, 1),
                        inference_ms=round(infer_ms, 2),
                        is_endpoint=False,
                    )
                )
        return events

    def finish(self) -> list[TranscriptEvent]:
        events: list[TranscriptEvent] = []
        audio_elapsed_ms = (self._total_samples / TARGET_SAMPLE_RATE) * 1000.0
        # Avoid hallucinating on tiny <300ms trailing bursts after a silence commit
        if self._has_speech and self._window_samples > int(TARGET_SAMPLE_RATE * 0.30):
            audio = np.concatenate(self._window_buf)
            t0 = time.perf_counter()
            text = self._transcribe_window(audio)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            wall_ms = (time.perf_counter() - self._start_wall) * 1000.0
            if text:
                self._final_segments.append(text)
                events.append(
                    TranscriptEvent(
                        type="final",
                        text=text,
                        full_final_text=self._full_final(),
                        audio_elapsed_ms=round(audio_elapsed_ms, 1),
                        wall_elapsed_ms=round(wall_ms, 1),
                        inference_ms=round(infer_ms, 2),
                        is_endpoint=True,
                    )
                )
        self._reset_window()
        return events


class FasterWhisperAdapter(STTAdapter):
    engine_name = "faster-whisper"

    def check_dependency(self) -> tuple[bool, str]:
        if _HAS_FASTER_WHISPER:
            return True, f"faster-whisper {getattr(faster_whisper, '__version__', 'installed')}"
        return False, f"Install with: pip install faster-whisper ({_FW_ERR})"

    def _model_dir(self, spec: ModelSpec, cache_dir: Path) -> Path:
        return cache_dir / "faster-whisper" / spec.id

    def is_downloaded(self, spec: ModelSpec, cache_dir: Path) -> bool:
        mdir = self._model_dir(spec, cache_dir)
        return (mdir / "model.bin").exists()

    def get_disk_size_mb(self, spec: ModelSpec, cache_dir: Path) -> float | None:
        mdir = self._model_dir(spec, cache_dir)
        if not self.is_downloaded(spec, cache_dir):
            return None
        return dir_size_mb(mdir)

    def download(
        self,
        spec: ModelSpec,
        cache_dir: Path,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> Path:
        if not _HAS_FASTER_WHISPER:
            raise RuntimeError("faster-whisper is not installed.")
        mdir = self._model_dir(spec, cache_dir)
        if self.is_downloaded(spec, cache_dir):
            if progress_cb:
                progress_cb(1.0, "Already cached")
            return mdir
        mdir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(0.1, f"Downloading CTranslate2 '{spec.download_ref}'...")
        faster_whisper.download_model(spec.download_ref, output_dir=str(mdir))
        if progress_cb:
            progress_cb(1.0, "Ready")
        return mdir

    def load(
        self,
        spec: ModelSpec,
        cache_dir: Path,
        device: DeviceType = "auto",
    ) -> LoadedModelHandle:
        if not _HAS_FASTER_WHISPER:
            raise RuntimeError("faster-whisper is not installed.")
        mdir = self._model_dir(spec, cache_dir)
        if not self.is_downloaded(spec, cache_dir):
            raise FileNotFoundError(f"Model {spec.id} is not downloaded yet.")

        proc = psutil.Process()
        ram_before = proc.memory_info().rss / (1024 * 1024)
        vram_before = (
            torch.cuda.memory_allocated(0) / (1024 * 1024)
            if torch is not None and torch.cuda.is_available()
            else 0.0
        )

        t0 = time.perf_counter()
        cpu_threads = max(2, min(8, os.cpu_count() or 4))
        has_cuda = ctranslate2.get_cuda_device_count() > 0
        want_cuda = device == "cuda" or (device == "auto" and has_cuda)

        if want_cuda and has_cuda:
            try:
                model = WhisperModel(
                    str(mdir),
                    device="cuda",
                    compute_type="float16",
                    local_files_only=True,
                )
                actual_device = "cuda (float16)"
            except Exception:
                try:
                    model = WhisperModel(
                        str(mdir),
                        device="cuda",
                        compute_type="int8_float16",
                        local_files_only=True,
                    )
                    actual_device = "cuda (int8_float16)"
                except Exception:
                    model = WhisperModel(
                        str(mdir),
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=cpu_threads,
                        local_files_only=True,
                    )
                    actual_device = "cpu (int8 auto-fallback)"
        else:
            model = WhisperModel(
                str(mdir),
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
                local_files_only=True,
            )
            actual_device = "cpu (int8)" if device == "cpu" else "cpu (int8 fallback: no CUDA)"

        load_ms = (time.perf_counter() - t0) * 1000.0
        ram_after = proc.memory_info().rss / (1024 * 1024)
        vram_after = (
            torch.cuda.memory_allocated(0) / (1024 * 1024)
            if torch is not None and torch.cuda.is_available()
            else 0.0
        )

        return LoadedModelHandle(
            spec=spec,
            device=device,
            actual_device=actual_device,
            backend_obj=model,
            load_time_ms=round(load_ms, 1),
            model_size_mb=dir_size_mb(mdir),
            ram_delta_mb=round(max(0.0, ram_after - ram_before), 1),
            vram_delta_mb=round(max(0.0, vram_after - vram_before), 1),
        )

    def unload(self, handle: LoadedModelHandle) -> None:
        handle.backend_obj = None
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def create_stream(self, handle: LoadedModelHandle) -> StreamingSession:
        return _FasterWhisperChunkedSession(
            handle.backend_obj,
            chunk_interval_ms=handle.spec.default_chunk_ms,
        )

    @staticmethod
    def transcribe_utterance(handle: LoadedModelHandle, audio_16k: np.ndarray) -> str:
        """High-accuracy single-turn English transcription for ChatGPT-style pause refinement."""
        if len(audio_16k) < int(TARGET_SAMPLE_RATE * 0.2):
            return ""
        segments, _ = handle.backend_obj.transcribe(
            audio_16k.astype(np.float32, copy=False),
            language="en",
            beam_size=2,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=0.65,
            vad_filter=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()
