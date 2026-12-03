"""Hardware telemetry, resource sampling, and WER/CER accuracy evaluation."""

from __future__ import annotations

import platform
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import jiwer
import psutil

try:
    import pynvml  # provided by nvidia-ml-py
    _HAS_NVML = True
except Exception:
    pynvml = None
    _HAS_NVML = False

try:
    import torch
    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False


class HardwareMonitor:
    """Cross-platform CPU, RAM, and optional NVIDIA GPU/VRAM telemetry."""

    def __init__(self) -> None:
        self._nvml_initialized = False
        self._gpu_handle = None
        self._gpu_name: str | None = None
        self._vram_total_mb: float | None = None
        self._process = psutil.Process()
        # Prime cpu_percent
        psutil.cpu_percent(interval=None)
        self._init_gpu()

    def _init_gpu(self) -> None:
        if _HAS_NVML:
            try:
                pynvml.nvmlInit()
                count = pynvml.nvmlDeviceGetCount()
                if count > 0:
                    self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                    name = pynvml.nvmlDeviceGetName(self._gpu_handle)
                    self._gpu_name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
                    self._vram_total_mb = round(mem.total / (1024 * 1024), 1)
                    self._nvml_initialized = True
                    return
            except Exception:
                self._nvml_initialized = False

        if _HAS_TORCH and torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(0)
                self._gpu_name = props.name
                self._vram_total_mb = round(props.total_memory / (1024 * 1024), 1)
            except Exception:
                pass

    def get_capabilities(self) -> dict[str, Any]:
        vm = psutil.virtual_memory()
        cuda_available = bool(_HAS_TORCH and torch.cuda.is_available())
        return {
            "platform": platform.system(),
            "platform_release": platform.release(),
            "architecture": platform.machine(),
            "cpu_model": platform.processor() or "Unknown CPU",
            "cpu_cores_physical": psutil.cpu_count(logical=False) or 1,
            "cpu_cores_logical": psutil.cpu_count(logical=True) or 1,
            "ram_total_mb": round(vm.total / (1024 * 1024), 1),
            "gpu_available": self._nvml_initialized or cuda_available,
            "cuda_available": cuda_available,
            "gpu_name": self._gpu_name,
            "vram_total_mb": self._vram_total_mb,
        }

    def snapshot(self) -> dict[str, Any]:
        vm = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=None)
        try:
            proc_ram_mb = round(self._process.memory_info().rss / (1024 * 1024), 1)
        except Exception:
            proc_ram_mb = 0.0

        gpu_util: float | None = None
        vram_used_mb: float | None = None

        if self._nvml_initialized and self._gpu_handle is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._gpu_handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
                gpu_util = float(util.gpu)
                vram_used_mb = round(mem.used / (1024 * 1024), 1)
            except Exception:
                pass
        elif _HAS_TORCH and torch.cuda.is_available():
            try:
                vram_used_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
            except Exception:
                pass

        return {
            "timestamp": time.time(),
            "cpu_percent": round(float(cpu_pct), 1),
            "ram_used_mb": round(vm.used / (1024 * 1024), 1),
            "ram_total_mb": round(vm.total / (1024 * 1024), 1),
            "ram_percent": round(float(vm.percent), 1),
            "process_ram_mb": proc_ram_mb,
            "gpu_available": self._nvml_initialized or bool(_HAS_TORCH and torch.cuda.is_available()),
            "gpu_name": self._gpu_name,
            "gpu_util_percent": gpu_util,
            "vram_used_mb": vram_used_mb,
            "vram_total_mb": self._vram_total_mb,
        }


class ResourceSampler:
    """Background resource sampler for measuring average CPU/GPU and peak RAM/VRAM during a run."""

    def __init__(self, monitor: HardwareMonitor, interval_sec: float = 0.1) -> None:
        self._monitor = monitor
        self._interval = interval_sec
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cpu_samples: list[float] = []
        self._gpu_samples: list[float] = []
        self._peak_ram_mb: float = 0.0
        self._peak_vram_mb: float | None = None
        self._baseline_ram_mb: float = 0.0
        self._baseline_vram_mb: float | None = None

    def start(self) -> None:
        snap = self._monitor.snapshot()
        self._baseline_ram_mb = snap["process_ram_mb"]
        self._peak_ram_mb = snap["process_ram_mb"]
        self._baseline_vram_mb = snap["vram_used_mb"]
        self._peak_vram_mb = snap["vram_used_mb"]
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.wait(self._interval):
            self._record()

    def _record(self) -> None:
        snap = self._monitor.snapshot()
        self._cpu_samples.append(snap["cpu_percent"])
        if snap["process_ram_mb"] > self._peak_ram_mb:
            self._peak_ram_mb = snap["process_ram_mb"]
        if snap["gpu_util_percent"] is not None:
            self._gpu_samples.append(snap["gpu_util_percent"])
        if snap["vram_used_mb"] is not None:
            if self._peak_vram_mb is None or snap["vram_used_mb"] > self._peak_vram_mb:
                self._peak_vram_mb = snap["vram_used_mb"]

    def stop(self) -> dict[str, float | None]:
        self._record()
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        avg_cpu = round(sum(self._cpu_samples) / len(self._cpu_samples), 1) if self._cpu_samples else 0.0
        avg_gpu = (
            round(sum(self._gpu_samples) / len(self._gpu_samples), 1)
            if self._gpu_samples
            else None
        )
        return {
            "avg_cpu_percent": avg_cpu,
            "avg_gpu_percent": avg_gpu,
            "peak_ram_mb": round(self._peak_ram_mb, 1),
            "peak_vram_mb": round(self._peak_vram_mb, 1) if self._peak_vram_mb is not None else None,
        }


_PUNCT_RE = re.compile(r"[^\w\s']")
_SPACE_RE = re.compile(r"\s+")


def normalize_english_asr(text: str) -> str:
    """Standard ASR normalization (lowercase, strip punctuation, collapse whitespace)."""
    cleaned = text.lower().replace("-", " ")
    cleaned = _PUNCT_RE.sub("", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


@dataclass
class AlignmentToken:
    op: str  # "equal" | "substitute" | "delete" | "insert"
    ref_word: str
    hyp_word: str


def compute_accuracy_metrics(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute WER, CER, edit counts, and word-level alignment using jiwer."""
    ref_norm = normalize_english_asr(reference)
    hyp_norm = normalize_english_asr(hypothesis)

    if not ref_norm:
        return {
            "wer": None,
            "cer": None,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
            "hits": 0,
            "ref_words": 0,
            "hyp_words": len(hyp_norm.split()) if hyp_norm else 0,
            "ref_normalized": ref_norm,
            "hyp_normalized": hyp_norm,
            "alignment": [],
        }

    word_out = jiwer.process_words(ref_norm, hyp_norm)
    char_out = jiwer.process_characters(ref_norm, hyp_norm)

    ref_tokens = word_out.references[0]
    hyp_tokens = word_out.hypotheses[0]
    alignment_ops: list[dict[str, str]] = []

    for chunk in word_out.alignments[0]:
        if chunk.type == "equal":
            for r_i, h_i in zip(
                range(chunk.ref_start_idx, chunk.ref_end_idx),
                range(chunk.hyp_start_idx, chunk.hyp_end_idx),
            ):
                alignment_ops.append({"op": "equal", "ref": ref_tokens[r_i], "hyp": hyp_tokens[h_i]})
        elif chunk.type == "substitute":
            for r_i, h_i in zip(
                range(chunk.ref_start_idx, chunk.ref_end_idx),
                range(chunk.hyp_start_idx, chunk.hyp_end_idx),
            ):
                alignment_ops.append({"op": "substitute", "ref": ref_tokens[r_i], "hyp": hyp_tokens[h_i]})
        elif chunk.type == "delete":
            for r_i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                alignment_ops.append({"op": "delete", "ref": ref_tokens[r_i], "hyp": ""})
        elif chunk.type == "insert":
            for h_i in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                alignment_ops.append({"op": "insert", "ref": "", "hyp": hyp_tokens[h_i]})

    return {
        "wer": round(float(word_out.wer), 4),
        "cer": round(float(char_out.cer), 4),
        "substitutions": int(word_out.substitutions),
        "deletions": int(word_out.deletions),
        "insertions": int(word_out.insertions),
        "hits": int(word_out.hits),
        "ref_words": len(ref_tokens),
        "hyp_words": len(hyp_tokens),
        "ref_normalized": ref_norm,
        "hyp_normalized": hyp_norm,
        "alignment": alignment_ops,
    }
