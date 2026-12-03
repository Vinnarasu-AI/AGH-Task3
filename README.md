# Open-Source Real-Time English STT Benchmark Lab

A 100% local, cross-platform **English-only native streaming Speech-to-Text** benchmark lab with zero paid APIs or cloud dependencies.

---

## Standardized English Models (100% Local, Free, English-Only)

| Role | Model | Streaming | License | Hardware |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Accuracy + Streaming** | NVIDIA Parakeet Unified EN 0.6B (240ms) | `[Native]` | NVIDIA Open Model License Agreement | Auto (CUDA / CPU) |
| **Primary Ultra-Low Latency** | NVIDIA Nemotron Speech Streaming 0.6B (160ms) | `[Native]` | NVIDIA Open Model License Agreement | Auto (CUDA / CPU) |
| **CPU-Only Fallback** | Moonshine Medium Streaming (EN) | `[Native]` | MIT | CPU |
| **CUDA Accuracy Benchmark** | faster-whisper large-v3-turbo (EN) | `[Chunked]` | MIT | Auto (CUDA `float16` / CPU `int8`) |
| **Additional Native Variants** | Parakeet Unified 560ms, Nemotron 560ms / 3.5, Moonshine Small/Base/Tiny, Zipformer EN | `[Native]` | NVIDIA / MIT / Apache-2.0 | Auto / CPU |

All models use **true native streaming** (`OnlineRecognizer` / `moonshine_voice.Stream`) locked to English (`"en"`). In `auto` hardware mode, CUDA acceleration is used when supported and seamlessly falls back to CPU without crashing.

---

## Audio Capture & Preprocessing Pipeline

1. **Hardware-Rate Mono Capture ([micCapture.ts](file:///c:/Users/rvinn/Downloads/Task3/frontend/src/audio/micCapture.ts)):**
   - Captures audio via `AudioWorklet` at the device's true hardware sample rate (e.g. 48 kHz or 44.1 kHz) and downmixes multi-channel inputs cleanly to mono Float32.
   - Connects through a zero-gain node so mic audio never loops back into earbuds.
2. **Polyphase Resampling, 80 Hz HPF & Silero VAD ([audio_utils.py](file:///c:/Users/rvinn/Downloads/Task3/backend/audio_utils.py)):**
   - Resamples cleanly to **exact 16,000 Hz** via `scipy.signal.resample_poly`.
   - Removes DC offset & low-frequency rumble via stateful 2nd-order **80 Hz Butterworth high-pass filter**.
   - Gates silence with **Silero VAD** (`silero-vad` ONNX, 160 ms pre-roll + 352 ms hangover) before STT inference.
3. **Synchronized Post-Session WAV Review:**
   - Converts normalized Float32 `[-1.0, 1.0]` to little-endian `int16` PCM and writes a RIFF/WAVE header matching `16000 Hz, 1 channel, 16-bit`, guaranteeing normal-speed playback synchronized with the final transcript.

---

## Quick Start

**Windows (PowerShell):**
```powershell
.\start.ps1
```

**Optional NVIDIA GPU Acceleration for `sherpa-onnx`:**
PyPI `sherpa-onnx` (`2.0.3`) runs on CPU (`CPUExecutionProvider`). Note that INT8-quantized NeMo ONNX exports (`parakeet-unified-0.6b-240ms`, `nemotron-en-0.6b-160ms`) run faster on CPU (`RTF 0.52` for Nemotron) than on ONNX Runtime `CUDAExecutionProvider` (which lacks native INT8 CUDA kernels), and the older `2.0.1+cuda12.cudnn9` wheel has a decoding regression on `parakeet-unified`. Meanwhile, `faster-whisper large-v3-turbo` uses CTranslate2 `float16` on CUDA natively (`RTF ~0.34`).

**Manual (two terminals):**
```powershell
# Terminal 1
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2
cd frontend
npm run dev
```

Open **http://localhost:5173** in your browser.
