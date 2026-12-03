"""Sherpa-ONNX native streaming adapter for Parakeet Unified, Nemotron, and Zipformer EN."""

from __future__ import annotations

import gc
import os
import sys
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
from backend.downloader import dir_size_mb, download_and_extract_tar_bz2

try:
    import torch
    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False

_DLL_DIR_HANDLES: list[Any] = []


def _preload_windows_cuda_dlls() -> None:
    """Register PyTorch/NVIDIA CUDA & cuDNN DLL folders on Windows before loading sherpa_onnx."""
    if sys.platform != "win32" or not (_HAS_TORCH and torch.cuda.is_available()):
        return

    candidate_dirs: list[Path] = []
    torch_lib = Path(torch.__file__).parent / "lib"
    if torch_lib.is_dir():
        candidate_dirs.append(torch_lib)

    for sp in sys.path:
        nvidia_root = Path(sp) / "nvidia"
        if nvidia_root.is_dir():
            for bin_dir in nvidia_root.glob("*/bin"):
                if bin_dir.is_dir():
                    candidate_dirs.append(bin_dir)

    existing_path = os.environ.get("PATH", "")
    path_parts = existing_path.split(os.pathsep) if existing_path else []
    for d in candidate_dirs:
        d_str = str(d)
        if d_str not in path_parts:
            path_parts.insert(0, d_str)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(d_str))
            except Exception:
                pass
    os.environ["PATH"] = os.pathsep.join(path_parts)


_preload_windows_cuda_dlls()

try:
    import sherpa_onnx
    _HAS_SHERPA = True
except Exception as exc:
    sherpa_onnx = None
    _SHERPA_ERR = str(exc)
    _HAS_SHERPA = False


def _find_onnx(model_dir: Path, prefix: str, prefer_int8: bool = True) -> Path:
    """Locate an ONNX file inside model_dir matching prefix, preferring int8 if requested."""
    all_matches = sorted(model_dir.rglob(f"{prefix}*.onnx"))
    if not all_matches:
        raise FileNotFoundError(f"Could not find {prefix}*.onnx in {model_dir}")
    int8_matches = [p for p in all_matches if ".int8." in p.name]
    fp32_matches = [p for p in all_matches if ".int8." not in p.name]
    if prefer_int8 and int8_matches:
        return int8_matches[0]
    if fp32_matches:
        return fp32_matches[0]
    return all_matches[0]


def _find_file(model_dir: Path, filename: str) -> Path:
    matches = sorted(model_dir.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} in {model_dir}")
    return matches[0]


class SherpaOnlineSession(StreamingSession):
    """Native incremental streaming session using sherpa-onnx OnlineRecognizer."""

    def __init__(self, recognizer: Any) -> None:
        self._recognizer = recognizer
        self._stream = recognizer.create_stream()
        self._start_wall = time.perf_counter()
        self._total_samples = 0
        self._final_segments: list[str] = []
        self._last_partial = ""

    def _full_final(self) -> str:
        return " ".join(s for s in self._final_segments if s).strip()

    def _extract_words(self) -> list[dict[str, Any]]:
        """Group BPE subword tokens and timestamps into word-level {word, start_ms, end_ms}."""
        try:
            tokens = self._recognizer.tokens(self._stream)
            timestamps = self._recognizer.timestamps(self._stream)
        except Exception:
            return []
        if not tokens or not timestamps:
            return []
        words: list[dict[str, Any]] = []
        cur_word = ""
        cur_start_ms = 0
        cur_end_ms = 0
        for tok, ts in zip(tokens, timestamps):
            t_ms = int(round(float(ts) * 1000.0))
            if tok.startswith(" ") or not cur_word:
                if cur_word:
                    words.append({"word": cur_word, "start_ms": cur_start_ms, "end_ms": max(cur_start_ms, cur_end_ms)})
                cur_word = tok.strip()
                cur_start_ms = t_ms
                cur_end_ms = t_ms + 80
            else:
                cur_word += tok
                cur_end_ms = t_ms + 80
        if cur_word:
            words.append({"word": cur_word, "start_ms": cur_start_ms, "end_ms": max(cur_start_ms, cur_end_ms)})
        return words

    def feed_audio(self, samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> list[TranscriptEvent]:
        if len(samples) == 0:
            return []

        events: list[TranscriptEvent] = []
        arr = samples.astype(np.float32, copy=False)
        self._total_samples += len(arr)
        audio_elapsed_ms = (self._total_samples / TARGET_SAMPLE_RATE) * 1000.0

        t0 = time.perf_counter()
        self._stream.accept_waveform(TARGET_SAMPLE_RATE, arr)
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        text = self._recognizer.get_result(self._stream).strip()
        words = self._extract_words() if text else []
        is_ep = self._recognizer.is_endpoint(self._stream)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        wall_ms = (time.perf_counter() - self._start_wall) * 1000.0

        if is_ep:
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
                        words=words,
                    )
                )
            self._recognizer.reset(self._stream)
            self._last_partial = ""
        elif text and text != self._last_partial:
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
                    words=words,
                )
            )

        return events

    def finish(self) -> list[TranscriptEvent]:
        events: list[TranscriptEvent] = []
        audio_elapsed_ms = (self._total_samples / TARGET_SAMPLE_RATE) * 1000.0
        t0 = time.perf_counter()
        # Flush remaining lookahead frames (560ms+ models need ~0.8s tail padding)
        tail = np.zeros(int(TARGET_SAMPLE_RATE * 0.8), dtype=np.float32)
        self._stream.accept_waveform(TARGET_SAMPLE_RATE, tail)
        self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        text = self._recognizer.get_result(self._stream).strip()
        words = self._extract_words() if text else []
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
                    words=words,
                )
            )
        return events

    def reset_turn(self) -> None:
        try:
            self._recognizer.reset(self._stream)
        except Exception:
            pass
        self._last_partial = ""


class SherpaOnnxAdapter(STTAdapter):
    engine_name = "sherpa-onnx"

    def check_dependency(self) -> tuple[bool, str]:
        if _HAS_SHERPA:
            return True, f"sherpa-onnx {getattr(sherpa_onnx, '__version__', 'installed')}"
        return False, f"Install with: pip install sherpa-onnx ({_SHERPA_ERR})"

    def _model_dir(self, spec: ModelSpec, cache_dir: Path) -> Path:
        return cache_dir / "sherpa-onnx" / spec.id

    def is_downloaded(self, spec: ModelSpec, cache_dir: Path) -> bool:
        mdir = self._model_dir(spec, cache_dir)
        return mdir.exists() and any(mdir.rglob("tokens.txt")) and any(mdir.rglob("*.onnx"))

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
        mdir = self._model_dir(spec, cache_dir)
        if self.is_downloaded(spec, cache_dir):
            if progress_cb:
                progress_cb(1.0, "Already cached")
            return mdir
        return download_and_extract_tar_bz2(spec.download_ref, mdir, progress_cb=progress_cb)

    def load(
        self,
        spec: ModelSpec,
        cache_dir: Path,
        device: DeviceType = "auto",
    ) -> LoadedModelHandle:
        if not _HAS_SHERPA:
            raise RuntimeError("sherpa-onnx is not installed. Run: pip install sherpa-onnx")

        mdir = self._model_dir(spec, cache_dir)
        if not self.is_downloaded(spec, cache_dir):
            raise FileNotFoundError(f"Model {spec.id} is not downloaded yet.")

        proc = psutil.Process()
        ram_before = proc.memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()

        num_threads = max(2, min(6, (os.cpu_count() or 4) // 2))
        prefer_int8 = bool(spec.extra.get("prefer_int8", True))
        model_type = spec.extra.get("model_type", "")
        tokens = str(_find_file(mdir, "tokens.txt"))
        encoder = str(_find_onnx(mdir, "encoder", prefer_int8=prefer_int8))
        decoder = str(_find_onnx(mdir, "decoder", prefer_int8=prefer_int8))
        joiner = str(_find_onnx(mdir, "joiner", prefer_int8=prefer_int8))

        def _sherpa_supports_cuda() -> bool:
            if not (_HAS_TORCH and torch.cuda.is_available()):
                return False
            ver = str(getattr(sherpa_onnx, "__version__", ""))
            if "+cuda" in ver:
                return True
            lib_dir = Path(sherpa_onnx.__file__).parent / "lib"
            return any(lib_dir.glob("*cuda*"))

        is_int8_model = ".int8." in Path(encoder).name
        # INT8 quantized ONNX graphs bounce Host<->Device on CUDAExecutionProvider (2-3x slower than CPU);
        # in "auto" mode, reserve CUDAExecutionProvider for non-INT8 graphs while honoring explicit device="cuda".
        want_cuda = device == "cuda" or (
            device == "auto" and not is_int8_model and _sherpa_supports_cuda()
        )

        def _build(provider: str) -> Any:
            kwargs: dict[str, Any] = {
                "tokens": tokens,
                "encoder": encoder,
                "decoder": decoder,
                "joiner": joiner,
                "num_threads": num_threads,
                "sample_rate": TARGET_SAMPLE_RATE,
                "feature_dim": 80,
                "enable_endpoint_detection": True,
                "rule1_min_trailing_silence": 2.4,
                "rule2_min_trailing_silence": 1.4,
                "rule3_min_utterance_length": 25.0,
                "decoding_method": "greedy_search",
                "provider": provider,
            }
            if model_type:
                kwargs["model_type"] = model_type
            return sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)

        if want_cuda and _sherpa_supports_cuda():
            try:
                recognizer = _build("cuda")
                actual_device = "cuda (CUDAExecutionProvider)"
            except Exception:
                recognizer = _build("cpu")
                actual_device = "cpu (auto-fallback: CUDA init failed)"
        else:
            recognizer = _build("cpu")
            if device == "auto" and is_int8_model and _sherpa_supports_cuda():
                actual_device = "cpu (auto: CPUExecutionProvider for INT8)"
            elif device == "cuda" or (device == "auto" and _HAS_TORCH and torch.cuda.is_available()):
                actual_device = "cpu (auto-fallback: sherpa-onnx CPUExecutionProvider)"
            else:
                actual_device = "cpu"

        load_ms = (time.perf_counter() - t0) * 1000.0
        ram_after = proc.memory_info().rss / (1024 * 1024)

        return LoadedModelHandle(
            spec=spec,
            device=device,
            actual_device=actual_device,
            backend_obj=recognizer,
            load_time_ms=round(load_ms, 1),
            model_size_mb=dir_size_mb(mdir),
            ram_delta_mb=round(max(0.0, ram_after - ram_before), 1),
            vram_delta_mb=0.0,
        )

    def unload(self, handle: LoadedModelHandle) -> None:
        handle.backend_obj = None
        gc.collect()

    def create_stream(self, handle: LoadedModelHandle) -> StreamingSession:
        return SherpaOnlineSession(handle.backend_obj)
