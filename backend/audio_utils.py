"""Audio decoding, stateful anti-aliased resampling, 80Hz HPF, Silero VAD gating, and 16kHz PCM16 WAV encoding."""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy import signal

TARGET_SAMPLE_RATE = 16000
HPF_CUTOFF_HZ = 80.0
SILERO_FRAME_SAMPLES = 512  # 32 ms @ 16 kHz


def create_silero_vad_model() -> Any | None:
    """Create a fresh offline Silero VAD PyTorch JIT model instance (avoids dual onnxruntime.dll conflict)."""
    try:
        from silero_vad import load_silero_vad

        return load_silero_vad(onnx=False)
    except Exception:
        return None


def resample_mono(samples: np.ndarray, src_sr: int, dst_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """High-quality anti-aliased polyphase resampling for complete offline 1D audio clips."""
    arr = np.asarray(samples, dtype=np.float32)
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Invalid sample rate: src_sr={src_sr}, dst_sr={dst_sr}")
    if src_sr == dst_sr or len(arr) == 0:
        return arr

    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    resampled = signal.resample_poly(arr.astype(np.float64), up, down, padtype="line")
    return np.clip(resampled, -1.0, 1.0).astype(np.float32)


class StatefulResampler:
    """Stateful streaming anti-aliased resampler with zero boundary clicks across chunks."""

    def __init__(self, src_sr: int, dst_sr: int = TARGET_SAMPLE_RATE) -> None:
        self.src_sr = max(8000, int(src_sr))
        self.dst_sr = int(dst_sr)
        self._step = self.src_sr / float(self.dst_sr)
        self._phase = 0.0
        self._prev_tail = np.zeros(0, dtype=np.float64)

        if self.src_sr > self.dst_sr:
            # 4th-order Butterworth anti-aliasing low-pass below Nyquist of dst_sr
            cutoff = 0.44 * self.dst_sr
            self._aa_sos = signal.butter(4, cutoff, btype="lowpass", fs=self.src_sr, output="sos")
            self._aa_zi = np.zeros((self._aa_sos.shape[0], 2), dtype=np.float64)
        else:
            self._aa_sos = None
            self._aa_zi = None

    def set_sample_rate(self, src_sr: int) -> None:
        src_sr = max(8000, int(src_sr))
        if src_sr != self.src_sr:
            self.__init__(src_sr, self.dst_sr)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if len(chunk) == 0:
            return np.zeros(0, dtype=np.float32)
        x = np.asarray(chunk, dtype=np.float64)
        if self.src_sr == self.dst_sr:
            return np.clip(x, -1.0, 1.0).astype(np.float32)

        if self._aa_sos is not None and self._aa_zi is not None:
            x, self._aa_zi = signal.sosfilt(self._aa_sos, x, zi=self._aa_zi)

        # Prepend previous tail sample so interpolation across chunk boundaries is exact
        if len(self._prev_tail) > 0:
            buf = np.concatenate([self._prev_tail, x])
            offset = len(self._prev_tail)
        else:
            buf = x
            offset = 0

        # Sample positions relative to `buf`
        pos = self._phase + offset
        limit = len(buf) - 1.0
        if pos > limit:
            self._phase = pos - len(buf)
            self._prev_tail = buf[-1:].copy()
            return np.zeros(0, dtype=np.float32)

        count = int(math.floor((limit - pos) / self._step)) + 1
        positions = pos + np.arange(count, dtype=np.float64) * self._step
        i0 = np.floor(positions).astype(np.int64)
        frac = positions - i0
        out = buf[i0] * (1.0 - frac) + buf[i0 + 1] * frac

        next_pos = pos + count * self._step
        self._phase = next_pos - len(buf)
        self._prev_tail = buf[-1:].copy()
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def mix_to_mono_float32(samples: np.ndarray, channels: int = 1) -> np.ndarray:
    """Convert interleaved or 2D multi-channel audio of any PCM/float dtype to 1D float32 in [-1.0, 1.0]."""
    arr = np.asarray(samples)
    if arr.ndim == 1 and channels > 1 and len(arr) >= channels:
        usable = (len(arr) // channels) * channels
        arr = arr[:usable].reshape(-1, channels)

    if arr.ndim > 1:
        if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 8:
            arr = np.mean(arr.astype(np.float64), axis=0)
        else:
            arr = np.mean(arr.astype(np.float64), axis=1)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32, copy=False)

    return np.clip(arr, -1.0, 1.0)


def apply_dc_highpass(samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Stateless 80 Hz 2nd-order Butterworth high-pass filter for full clips."""
    if len(samples) < 12:
        return samples.astype(np.float32, copy=False)
    sos = signal.butter(2, HPF_CUTOFF_HZ, btype="highpass", fs=sample_rate, output="sos")
    filtered = signal.sosfiltfilt(sos, samples.astype(np.float64))
    return np.clip(filtered, -1.0, 1.0).astype(np.float32)


def to_mono_float32(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert any audio array to 16 kHz mono float32 with DC/80Hz HPF cleanup."""
    mono = mix_to_mono_float32(samples)
    resampled = resample_mono(mono, int(sample_rate), TARGET_SAMPLE_RATE)
    return apply_dc_highpass(resampled, TARGET_SAMPLE_RATE)


@dataclass
class PreprocessResult:
    model_16k: np.ndarray
    rec_16k: np.ndarray
    is_speech: bool
    speech_just_ended: bool
    vad_prob: float


class StreamAudioPreprocessor:
    """Stateful real-time preprocessor: mono -> stateful 16kHz -> 80Hz HPF -> Silero VAD gate."""

    def __init__(
        self,
        src_sample_rate: int = TARGET_SAMPLE_RATE,
        channels: int = 1,
        vad_threshold: float = 0.45,
        preroll_ms: int = 250,
        hangover_ms: int = 500,
        enable_vad: bool = True,
    ) -> None:
        self.src_sample_rate = max(8000, int(src_sample_rate))
        self.channels = max(1, int(channels))
        self.vad_threshold = float(vad_threshold)
        self.enable_vad = enable_vad

        self._resampler = StatefulResampler(self.src_sample_rate, TARGET_SAMPLE_RATE)
        self._hpf_sos = signal.butter(
            2, HPF_CUTOFF_HZ, btype="highpass", fs=TARGET_SAMPLE_RATE, output="sos"
        )
        self._hpf_zi = np.zeros((self._hpf_sos.shape[0], 2), dtype=np.float64)

        self._vad_model = create_silero_vad_model() if enable_vad else None
        self._vad_buf = np.zeros(0, dtype=np.float32)
        self._preroll_frames: list[np.ndarray] = []
        self._preroll_max = max(1, int(round(preroll_ms / 32.0)))  # 250ms -> 8 frames
        self._hangover_left = 0
        self._hangover_frames = max(1, int(round(hangover_ms / 32.0)))  # 500ms -> 16 frames
        self._in_speech_turn = False
        self._last_vad_prob = 0.0

    def configure(self, src_sample_rate: int, channels: int = 1) -> None:
        self.src_sample_rate = max(8000, int(src_sample_rate))
        self.channels = max(1, int(channels))
        self._resampler.set_sample_rate(self.src_sample_rate)

    def _vad_prob(self, frame512: np.ndarray) -> float:
        if self._vad_model is None:
            rms = float(np.sqrt(np.mean(np.square(frame512))))
            return 1.0 if rms >= 0.01 else 0.0
        try:
            t = torch.from_numpy(frame512).float()
            return float(self._vad_model(t, TARGET_SAMPLE_RATE).item())
        except Exception:
            rms = float(np.sqrt(np.mean(np.square(frame512))))
            return 1.0 if rms >= 0.01 else 0.0

    def process_chunk(
        self, raw_samples: np.ndarray, src_sample_rate: int | None = None
    ) -> PreprocessResult:
        if src_sample_rate and int(src_sample_rate) != self.src_sample_rate:
            self.configure(int(src_sample_rate), self.channels)

        mono = mix_to_mono_float32(raw_samples, channels=self.channels)
        audio_16k = self._resampler.process(mono)
        if len(audio_16k) == 0:
            empty = np.zeros(0, dtype=np.float32)
            return PreprocessResult(empty, empty, self._in_speech_turn, False, self._last_vad_prob)

        filtered, self._hpf_zi = signal.sosfilt(
            self._hpf_sos, audio_16k.astype(np.float64), zi=self._hpf_zi
        )
        clean_16k = np.clip(filtered, -1.0, 1.0).astype(np.float32)

        if not self.enable_vad:
            return PreprocessResult(clean_16k, clean_16k, True, False, 1.0)

        self._vad_buf = np.concatenate([self._vad_buf, clean_16k])
        model_parts: list[np.ndarray] = []
        rec_parts: list[np.ndarray] = []
        any_speech = False
        speech_just_ended = False

        while len(self._vad_buf) >= SILERO_FRAME_SAMPLES:
            frame = self._vad_buf[:SILERO_FRAME_SAMPLES]
            self._vad_buf = self._vad_buf[SILERO_FRAME_SAMPLES:]

            prob = self._vad_prob(frame)
            self._last_vad_prob = prob
            is_speech_now = prob >= self.vad_threshold

            if is_speech_now:
                any_speech = True
                if not self._in_speech_turn and self._preroll_frames:
                    for pre in self._preroll_frames:
                        model_parts.append(pre)
                        rec_parts.append(pre)
                    self._preroll_frames.clear()
                self._in_speech_turn = True
                self._hangover_left = self._hangover_frames
                model_parts.append(frame)
                rec_parts.append(frame)
            elif self._hangover_left > 0:
                any_speech = True
                self._hangover_left -= 1
                model_parts.append(frame)
                rec_parts.append(frame)
                if self._hangover_left == 0 and self._in_speech_turn:
                    self._in_speech_turn = False
                    speech_just_ended = True
            else:
                self._preroll_frames.append(frame)
                if len(self._preroll_frames) > self._preroll_max:
                    dropped = self._preroll_frames.pop(0)
                    model_parts.append(np.zeros_like(dropped))
                    rec_parts.append((dropped * 0.12).astype(np.float32))

        model_out = np.concatenate(model_parts) if model_parts else np.zeros(0, dtype=np.float32)
        rec_out = np.concatenate(rec_parts) if rec_parts else np.zeros(0, dtype=np.float32)
        return PreprocessResult(
            model_16k=model_out,
            rec_16k=rec_out,
            is_speech=any_speech or self._in_speech_turn,
            speech_just_ended=speech_just_ended,
            vad_prob=self._last_vad_prob,
        )

    def flush(self) -> tuple[np.ndarray, np.ndarray]:
        """Flush buffered pre-roll and partial tail frame at end of stream."""
        model_parts: list[np.ndarray] = []
        rec_parts: list[np.ndarray] = []

        for pre in self._preroll_frames:
            if self._hangover_left > 0 or self._in_speech_turn:
                model_parts.append(pre)
                rec_parts.append(pre)
            else:
                model_parts.append(np.zeros_like(pre))
                rec_parts.append((pre * 0.12).astype(np.float32))
        self._preroll_frames.clear()

        if len(self._vad_buf) > 0:
            if self._hangover_left > 0 or self._in_speech_turn:
                model_parts.append(self._vad_buf)
                rec_parts.append(self._vad_buf)
            else:
                model_parts.append(np.zeros_like(self._vad_buf))
                rec_parts.append((self._vad_buf * 0.12).astype(np.float32))
            self._vad_buf = np.zeros(0, dtype=np.float32)

        model_out = np.concatenate(model_parts) if model_parts else np.zeros(0, dtype=np.float32)
        rec_out = np.concatenate(rec_parts) if rec_parts else np.zeros(0, dtype=np.float32)
        return model_out, rec_out


def compute_audio_diagnostics(samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> dict[str, float]:
    """Compute RMS, peak amplitude, zero-crossing rate (Hz), and duration for mic sanity checks."""
    arr = np.asarray(samples, dtype=np.float32)
    if len(arr) == 0:
        return {"rms": 0.0, "peak": 0.0, "zcr_hz": 0.0, "duration_sec": 0.0}
    rms = float(np.sqrt(np.mean(np.square(arr))))
    peak = float(np.max(np.abs(arr)))
    signs = np.signbit(arr)
    crossings = int(np.sum(signs[1:] != signs[:-1])) if len(arr) > 1 else 0
    dur = len(arr) / float(sample_rate)
    zcr_hz = (crossings / (2.0 * dur)) if dur > 0 else 0.0
    return {
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "zcr_hz": round(zcr_hz, 1),
        "duration_sec": round(dur, 3),
    }


def decode_audio_bytes(data: bytes, filename: str = "audio.wav") -> tuple[np.ndarray, int]:
    """Decode uploaded audio bytes to 16 kHz mono float32 with anti-aliased resampling and 80Hz HPF."""
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        mono = to_mono_float32(audio, int(sr))
        return mono, TARGET_SAMPLE_RATE
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Could not decode '{filename}' with soundfile and ffmpeg is not available on PATH."
        )

    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode '{filename}': {err or 'empty output'}")

    mono = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return apply_dc_highpass(np.clip(mono, -1.0, 1.0), TARGET_SAMPLE_RATE), TARGET_SAMPLE_RATE


def float32_to_pcm16(samples: np.ndarray) -> np.ndarray:
    """Safely convert float32 [-1.0, 1.0] mono audio to little-endian int16 PCM without clipping."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return np.rint(clipped * 32767.0).astype("<i2")


def encode_wav_bytes(samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Encode 16 kHz mono float32 audio to exact 16-bit PCM RIFF/WAVE bytes."""
    mono = mix_to_mono_float32(samples)
    pcm16 = float32_to_pcm16(mono)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def save_wav_file(samples: np.ndarray, path: Path, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
    """Save 16 kHz mono float32 audio to a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_wav_bytes(samples, sample_rate))
