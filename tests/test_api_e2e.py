"""End-to-end API, WebSocket, sample-rate/WAV verification, and native streaming test."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from scipy import signal

from backend.audio_utils import TARGET_SAMPLE_RATE, decode_audio_bytes
from backend.main import app


def run_e2e() -> None:
    client = TestClient(app)

    # 1. Health & native-only catalog
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "ok"

    r = client.get("/api/models")
    assert r.status_code == 200
    models = r.json()["models"]
    assert len(models) >= 10
    model_types = {m["id"]: m["streaming_type"] for m in models}
    assert model_types["parakeet-unified-0.6b-240ms"] == "native"
    assert model_types["nemotron-en-0.6b-160ms"] == "native"
    assert model_types["moonshine-medium-streaming"] == "native"
    assert model_types["faster-whisper-large-v3-turbo"] == "chunked"
    for m in models:
        assert m["language"] == "en"

    # 2. Upload real speech WAV
    wav_bytes = Path("tests/sample_speech.wav").read_bytes()
    r = client.post("/api/audio/upload", files={"file": ("sample_speech.wav", wav_bytes, "audio/wav")})
    assert r.status_code == 200, r.text
    clip = r.json()
    clip_id = clip["clip_id"]
    orig_dur = clip["duration_sec"]
    assert orig_dur > 5.0

    # 3. Verify 48kHz stereo input via /ws/live resamples cleanly to 16kHz mono PCM16 WAV (NO slow motion!)
    samples_16k, _ = decode_audio_bytes(wav_bytes, "sample_speech.wav")
    samples_48k = signal.resample_poly(samples_16k.astype(np.float64), 3, 1).astype(np.float32)
    chunk_48k = 4800  # 100 ms @ 48 kHz

    events = []
    with client.websocket_connect(
        "/ws/live?model_id=nemotron-en-0.6b-160ms&device=auto&sample_rate=48000&channels=1&pcm_format=f32le"
    ) as ws:
        ready = ws.receive_json()
        while ready.get("type") == "status":
            ready = ws.receive_json()
        assert ready["type"] == "ready", ready
        ws.send_json({"action": "config", "sample_rate": 48000, "channels": 1, "pcm_format": "f32le", "enable_vad": True})

        for i in range(0, len(samples_48k), chunk_48k):
            ws.send_bytes(samples_48k[i : i + chunk_48k].astype(np.float32).tobytes())
        ws.send_json({"action": "stop"})

        while True:
            msg = ws.receive_json()
            events.append(msg)
            if msg["type"] == "session_complete":
                break

    summary = events[-1]
    assert summary["type"] == "session_complete"
    assert summary["sample_rate"] == TARGET_SAMPLE_RATE
    assert "quick brown fox" in summary["full_final_text"].lower(), summary

    # Inspect the Post-Session Review WAV returned by /api/audio/{clip_id}/wav
    wav_resp = client.get(f"/api/audio/{summary['clip_id']}/wav")
    assert wav_resp.status_code == 200
    with wave.open(io.BytesIO(wav_resp.content), "rb") as wf:
        assert wf.getnchannels() == 1, f"Expected mono, got {wf.getnchannels()}"
        assert wf.getsampwidth() == 2, f"Expected 16-bit, got {wf.getsampwidth()}"
        assert wf.getframerate() == 16000, f"Expected 16000 Hz, got {wf.getframerate()}"
        wav_dur = wf.getnframes() / float(wf.getframerate())
        assert abs(wav_dur - orig_dur) < 0.25, f"Duration mismatch (slow-motion bug!): {wav_dur} vs {orig_dur}"

    partials = [e for e in events if e["type"] == "partial"]
    print(
        f"WS 48kHz->16kHz Live ok: {len(partials)} partials, "
        f"wav={wf.getframerate()}Hz/{wf.getnchannels()}ch/16bit ({wav_dur:.2f}s vs {orig_dur:.2f}s), "
        f"ttft={summary['ttft_ms']}ms, final_lat={summary['final_latency_ms']}ms"
    )

    # 4. Same Audio Comparison across native models in auto device mode
    ref = "The quick brown fox jumps over the lazy dog while testing real time speech recognition latency and accuracy."
    r = client.post(
        "/api/benchmark/compare",
        json={
            "clip_id": clip_id,
            "targets": [
                {"model_id": "nemotron-en-0.6b-160ms", "device": "auto"},
                {"model_id": "zipformer-en-kroko", "device": "auto"},
                {"model_id": "moonshine-tiny-streaming", "device": "auto"},
            ],
            "reference_text": ref,
        },
    )
    assert r.status_code == 200, r.text
    cmp_data = r.json()
    assert len(cmp_data["results"]) == 3, cmp_data
    for res in cmp_data["results"]:
        assert res["streaming_type"] == "native"
        assert res["metrics"]["wer"] is not None

    # 5. CSV & JSON Export
    csv_resp = client.get("/api/benchmark/export?format=csv")
    assert csv_resp.status_code == 200
    assert "model_id,model_name" in csv_resp.text
    json_resp = client.get("/api/benchmark/export?format=json")
    assert json_resp.status_code == 200
    assert len(json_resp.json()) >= 3
    print("All native streaming + sample-rate integrity E2E checks passed!")


if __name__ == "__main__":
    run_e2e()
