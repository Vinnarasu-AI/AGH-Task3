"""Moonshine Voice native streaming adapter (MIT license, on-device CPU)."""

from __future__ import annotations

import gc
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
    import moonshine_voice
    from moonshine_voice import ModelArch, Transcriber
    from moonshine_voice.transcriber import LineCompleted, LineStarted, LineTextChanged, LineUpdated
    _HAS_MOONSHINE = True
except Exception as exc:
    moonshine_voice = None
    _MOONSHINE_ERR = str(exc)
    _HAS_MOONSHINE = False


class MoonshineStreamingSession(StreamingSession):
    """Native incremental streaming session backed by moonshine_voice.Stream."""

    def __init__(self, transcriber: Any, update_interval_sec: float = 0.15) -> None:
        self._transcriber = transcriber
        self._stream = transcriber.create_stream(update_interval=update_interval_sec)
        self._start_wall = time.perf_counter()
        self._total_samples = 0
        self._final_lines: dict[int, str] = {}
        self._final_order: list[int] = []
        self._pending_events: list[TranscriptEvent] = []
        self._last_infer_start: float = time.perf_counter()
        self._stream.add_listener(self._on_event)
        self._stream.start()

    def _full_final(self) -> str:
        return " ".join(self._final_lines[lid] for lid in self._final_order if self._final_lines.get(lid)).strip()

    def _on_event(self, ev: Any) -> None:
        line = getattr(ev, "line", None)
        if line is None:
            return
        text = (line.text or "").strip()
        if not text:
            return

        audio_elapsed_ms = (self._total_samples / TARGET_SAMPLE_RATE) * 1000.0
        wall_ms = (time.perf_counter() - self._start_wall) * 1000.0
        infer_ms = float(getattr(line, "last_transcription_latency_ms", 0) or 0)

        if isinstance(ev, LineCompleted):
            if line.line_id not in self._final_lines:
                self._final_order.append(line.line_id)
            self._final_lines[line.line_id] = text
            self._pending_events.append(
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
        elif isinstance(ev, (LineStarted, LineTextChanged, LineUpdated)):
            if not line.is_complete:
                self._pending_events.append(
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

    def feed_audio(self, samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> list[TranscriptEvent]:
        if len(samples) == 0:
            return []
        self._total_samples += len(samples)
        self._pending_events.clear()
        self._stream.add_audio(samples.astype(np.float32, copy=False).tolist(), TARGET_SAMPLE_RATE)
        # Deduplicate repeated partial text within the same chunk call
        out = list(self._pending_events)
        self._pending_events.clear()
        return out

    def finish(self) -> list[TranscriptEvent]:
        self._pending_events.clear()
        self._stream.stop()
        out = list(self._pending_events)
        self._pending_events.clear()
        return out

    def close(self) -> None:
        try:
            self._stream.close()
        except Exception:
            pass


class MoonshineAdapter(STTAdapter):
    engine_name = "moonshine-voice"

    def check_dependency(self) -> tuple[bool, str]:
        if _HAS_MOONSHINE:
            return True, "moonshine-voice installed"
        return False, f"Install with: pip install moonshine-voice ({_MOONSHINE_ERR})"

    def _cache_root(self, cache_dir: Path) -> Path:
        return cache_dir / "moonshine"

    def _resolve_arch(self, spec: ModelSpec) -> Any:
        arch_name = spec.extra.get("arch", "BASE_STREAMING")
        return getattr(ModelArch, arch_name)

    def _model_marker_dir(self, spec: ModelSpec, cache_dir: Path) -> Path:
        return self._cache_root(cache_dir) / spec.id

    def is_downloaded(self, spec: ModelSpec, cache_dir: Path) -> bool:
        if not _HAS_MOONSHINE:
            return False
        marker = self._model_marker_dir(spec, cache_dir) / "model_path.txt"
        if marker.exists():
            p = Path(marker.read_text(encoding="utf-8").strip())
            return p.exists()
        return False

    def get_disk_size_mb(self, spec: ModelSpec, cache_dir: Path) -> float | None:
        if not self.is_downloaded(spec, cache_dir):
            return None
        marker = self._model_marker_dir(spec, cache_dir) / "model_path.txt"
        p = Path(marker.read_text(encoding="utf-8").strip())
        return dir_size_mb(p)

    def download(
        self,
        spec: ModelSpec,
        cache_dir: Path,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> Path:
        if not _HAS_MOONSHINE:
            raise RuntimeError("moonshine-voice is not installed. Run: pip install moonshine-voice")

        arch = self._resolve_arch(spec)
        root = self._cache_root(cache_dir)
        root.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb(0.05, f"Downloading Moonshine {spec.id}...")

        def _on_prog(pct: float, msg: str) -> None:
            if progress_cb:
                progress_cb(min(0.99, max(0.05, float(pct))), str(msg or "Downloading..."))

        model_path, _ = moonshine_voice.get_model_for_language(
            wanted_language="en",
            wanted_model_arch=arch,
            cache_root=root,
            on_progress=_on_prog,
        )
        marker_dir = self._model_marker_dir(spec, cache_dir)
        marker_dir.mkdir(parents=True, exist_ok=True)
        (marker_dir / "model_path.txt").write_text(str(model_path), encoding="utf-8")
        if progress_cb:
            progress_cb(1.0, "Ready")
        return Path(model_path)

    def load(
        self,
        spec: ModelSpec,
        cache_dir: Path,
        device: DeviceType = "auto",
    ) -> LoadedModelHandle:
        if not _HAS_MOONSHINE:
            raise RuntimeError("moonshine-voice is not installed.")
        if not self.is_downloaded(spec, cache_dir):
            raise FileNotFoundError(f"Model {spec.id} is not downloaded yet.")

        marker = self._model_marker_dir(spec, cache_dir) / "model_path.txt"
        model_path = Path(marker.read_text(encoding="utf-8").strip())
        arch = self._resolve_arch(spec)

        proc = psutil.Process()
        ram_before = proc.memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()
        transcriber = Transcriber(
            model_path=str(model_path),
            model_arch=arch,
            update_interval=spec.default_chunk_ms / 1000.0,
        )
        load_ms = (time.perf_counter() - t0) * 1000.0
        ram_after = proc.memory_info().rss / (1024 * 1024)

        actual_dev = "cpu (CPU-only native streaming)" if device != "cpu" else "cpu"
        return LoadedModelHandle(
            spec=spec,
            device=device,
            actual_device=actual_dev,
            backend_obj=transcriber,
            load_time_ms=round(load_ms, 1),
            model_size_mb=dir_size_mb(model_path),
            ram_delta_mb=round(max(0.0, ram_after - ram_before), 1),
            vram_delta_mb=0.0,
        )

    def unload(self, handle: LoadedModelHandle) -> None:
        if handle.backend_obj is not None:
            try:
                handle.backend_obj.close()
            except Exception:
                pass
            handle.backend_obj = None
        gc.collect()

    def create_stream(self, handle: LoadedModelHandle) -> StreamingSession:
        return MoonshineStreamingSession(
            handle.backend_obj,
            update_interval_sec=handle.spec.default_chunk_ms / 1000.0,
        )
