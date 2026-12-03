"""Base interfaces and data structures for modular native streaming STT adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

StreamingType = Literal["native", "chunked"]
DeviceType = Literal["auto", "cpu", "cuda"]


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification for an English-only open-source STT model."""

    id: str
    name: str
    family: str
    engine: str
    streaming_type: StreamingType
    streaming_description: str
    license: str
    license_url: str
    source_repo: str
    size_mb_approx: float
    supported_devices: tuple[Literal["cpu", "cuda"], ...]
    default_chunk_ms: int
    download_type: str  # "sherpa_tar_bz2" | "moonshine"
    download_ref: str   # URL or arch identifier
    role: str = "Native Streaming"
    language: str = "en"
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "family": self.family,
            "engine": self.engine,
            "streaming_type": self.streaming_type,
            "streaming_description": self.streaming_description,
            "license": self.license,
            "license_url": self.license_url,
            "source_repo": self.source_repo,
            "size_mb_approx": self.size_mb_approx,
            "supported_devices": list(self.supported_devices),
            "default_chunk_ms": self.default_chunk_ms,
            "role": self.role,
            "language": self.language,
            "notes": self.notes,
        }


@dataclass
class TranscriptEvent:
    """Standardized real-time streaming transcript event emitted by a StreamingSession."""

    type: Literal["partial", "final", "error"]
    text: str
    full_final_text: str
    audio_elapsed_ms: float
    wall_elapsed_ms: float
    inference_ms: float = 0.0
    is_endpoint: bool = False
    words: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LoadedModelHandle:
    """Container representing an in-memory loaded native streaming model instance."""

    spec: ModelSpec
    device: DeviceType
    actual_device: str
    backend_obj: Any
    load_time_ms: float
    model_size_mb: float
    ram_delta_mb: float
    vram_delta_mb: float


class StreamingSession(ABC):
    """Per-stream state machine for live English audio transcription."""

    @abstractmethod
    def feed_audio(self, samples: np.ndarray, sample_rate: int = 16000) -> list[TranscriptEvent]:
        """Accept 16 kHz mono float32 samples in [-1, 1] and return partial/final events."""

    @abstractmethod
    def finish(self) -> list[TranscriptEvent]:
        """Flush lookahead frames at end-of-stream and emit final stabilized text."""

    def reset_turn(self) -> None:
        """Optional hook called on VAD pause endpoint so fast streaming partials start fresh next turn."""

    def close(self) -> None:
        """Release stream resources if needed."""


class STTAdapter(ABC):
    """Abstract adapter for a native streaming STT inference engine."""

    engine_name: str = "base"

    @abstractmethod
    def check_dependency(self) -> tuple[bool, str]:
        """Return (is_available, install_hint_or_version)."""

    @abstractmethod
    def is_downloaded(self, spec: ModelSpec, cache_dir: Path) -> bool:
        """Return True if the model weights are already cached locally."""

    @abstractmethod
    def get_disk_size_mb(self, spec: ModelSpec, cache_dir: Path) -> float | None:
        """Return actual on-disk size in MB if downloaded, else None."""

    @abstractmethod
    def download(
        self,
        spec: ModelSpec,
        cache_dir: Path,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> Path:
        """Download and prepare model weights under cache_dir."""

    @abstractmethod
    def load(
        self,
        spec: ModelSpec,
        cache_dir: Path,
        device: DeviceType = "auto",
    ) -> LoadedModelHandle:
        """Load the model into memory, using CUDA when available in 'auto' mode or falling back to CPU."""

    @abstractmethod
    def unload(self, handle: LoadedModelHandle) -> None:
        """Release model memory and GPU allocations."""

    @abstractmethod
    def create_stream(self, handle: LoadedModelHandle) -> StreamingSession:
        """Create a fresh native streaming session for live or benchmark audio."""
