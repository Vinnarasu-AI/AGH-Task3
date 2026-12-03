"""Verification suite for stateful 48kHz->16kHz resampling, live s16le WebSocket stream, Dual-Speed ASR, VAD, and debug WAV."""

from __future__ import annotations

import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adapters.faster_whisper_adapter import FasterWhisperAdapter
from backend.audio_utils import (
    TARGET_SAMPLE_RATE,
    StatefulResampler,
    compute_audio_diagnostics,
    decode_audio_bytes,
)
from backend.main import REFINER_MODEL_ID, app, lab
from backend.metrics import compute_accuracy_metrics


def verify_stateful_resampler() -> None:
    print("\n=== 1. StatefulResampler Continuity Check (48 kHz -> 16 kHz) ===")
    sr_in = 48000
    t = np.arange(sr_in * 2, dtype=np.float64) / sr_in
    # Smooth two-tone wave so any chunk-boundary click creates an obvious derivative spike
    clean_48k = (0.35 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)

    # Simulate realistic browser AudioWorklet Float32 -> Int16 -> Float32 pipeline
    pcm16 = np.clip(np.round(clean_48k * 32767.0), -32768, 32767).astype("<i2")
    float_48k = pcm16.astype(np.float32) / 32768.0

    for chunk_ms in (20, 160):
        chunk_len = int(sr_in * (chunk_ms / 1000.0))
        resampler = StatefulResampler(sr_in, TARGET_SAMPLE_RATE)
        outs: list[np.ndarray] = []
        boundary_indices: list[int] = []
        total_out = 0
        for i in range(0, len(float_48k), chunk_len):
            y = resampler.process(float_48k[i : i + chunk_len])
            if len(y) > 0:
                if total_out > 0:
                    boundary_indices.append(total_out)
                outs.append(y)
                total_out += len(y)

        streamed = np.concatenate(outs)
        diff = np.abs(np.diff(streamed))
        non_boundary_mask = np.ones(len(diff), dtype=bool)
        for b in boundary_indices:
            if 0 <= b - 1 < len(diff):
                non_boundary_mask[b - 1] = False

        interior_max_diff = float(np.max(diff[non_boundary_mask]))
        boundary_max_diff = float(np.max(diff[~non_boundary_mask])) if boundary_indices else 0.0
        ratio = boundary_max_diff / max(interior_max_diff, 1e-6)
        assert len(streamed) == 32000, f"Expected 32000 samples, got {len(streamed)}"
        assert ratio < 1.15, f"Boundary click detected at {chunk_ms}ms chunks! ratio={ratio:.3f}"
        print(
            f"  chunk={chunk_ms:>3}ms ({chunk_len:>4} samples): out_len={len(streamed)}, "
            f"interior_max_step={interior_max_diff:.5f}, boundary_max_step={boundary_max_diff:.5f}, "
            f"ratio={ratio:.3f} -> PASS (zero boundary clicks)"
        )


def verify_live_ws_and_dual_speed() -> None:
    print("\n=== 2. Simulated 48 kHz Int16 Live Mic WebSocket + Dual-Speed Turn Refinement ===")
    rng = np.random.default_rng(42)

    bench_wav = (ROOT / "tests" / "benchmark_sample.wav").read_bytes()
    bench_truth = (ROOT / "tests" / "benchmark_truth.txt").read_text(encoding="utf-8").strip()
    s1_16k, _ = decode_audio_bytes(bench_wav, "benchmark_sample.wav")

    ind_manifest = json.loads((ROOT / "tests" / "indian_english" / "manifest.json").read_text(encoding="utf-8"))
    ind_item = ind_manifest[0]
    ind_wav = (ROOT / ind_item["wav"]).read_bytes()
    ind_truth = ind_item["truth"].strip()
    s2_16k, _ = decode_audio_bytes(ind_wav, ind_item["wav"])

    # Build a 2-turn conversation with:
    # - 1.0s initial low-level fan/room hum (0.002 RMS -> must NOT trigger speech VAD @ 0.45)
    # - Turn 1: LibriSpeech clean English clip
    # - 0.9s silence pause (must trigger pause endpoint + Dual-Speed Whisper turn refinement)
    # - Turn 2: Indian English NPTEL clip
    # - 0.9s trailing pause
    hum_1s = (rng.normal(0.0, 0.002, size=TARGET_SAMPLE_RATE)).astype(np.float32)
    pause_09s = (rng.normal(0.0, 0.0008, size=int(TARGET_SAMPLE_RATE * 0.9))).astype(np.float32)
    composite_16k = np.concatenate([hum_1s, s1_16k, pause_09s, s2_16k, pause_09s]).astype(np.float32)
    expected_dur = len(composite_16k) / float(TARGET_SAMPLE_RATE)
    combined_truth = f"{bench_truth} {ind_truth}"

    # Upsample 16 kHz -> 48 kHz to simulate Chrome browser AudioWorklet mic rate, quantize to little-endian Int16
    composite_48k = signal.resample_poly(composite_16k.astype(np.float64), 3, 1).astype(np.float32)
    pcm16_48k = np.clip(np.round(composite_48k * 32767.0), -32768, 32767).astype("<i2")
    chunk_48k = int(48000 * 0.160)  # 160 ms chunks

    client = TestClient(app)
    ollama_status = client.get("/api/ollama/status").json()
    print(f"  Ollama status: {ollama_status}")

    events: list[dict] = []
    ws_url = (
        "/ws/live?model_id=nemotron-en-0.6b-160ms&device=auto"
        "&sample_rate=48000&channels=1&pcm_format=s16le&dual_refine=true&llm_polish=true"
    )
    with client.websocket_connect(ws_url) as ws:
        msg = ws.receive_json()
        while msg.get("type") == "status":
            msg = ws.receive_json()
        assert msg["type"] == "ready", msg
        print(f"  WS ready: {msg}")
        ws.send_json(
            {
                "action": "config",
                "sample_rate": 48000,
                "channels": 1,
                "pcm_format": "s16le",
                "enable_vad": True,
                "dual_refine": True,
                "llm_polish": True,
            }
        )

        for i in range(0, len(pcm16_48k), chunk_48k):
            ws.send_bytes(pcm16_48k[i : i + chunk_48k].tobytes())
        ws.send_json({"action": "stop"})

        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "session_complete":
                break

    partials = [e for e in events if e["type"] == "partial"]
    vad_events = [e for e in events if e["type"] == "vad"]
    refined = [e for e in events if e["type"] == "turn_refined"]
    polished = [e for e in events if e["type"] == "turn_polished"]
    summary = events[-1]

    # Check initial room noise did not falsely trigger VAD speech within the first 0.8s
    early_speech = [v for v in vad_events if v.get("is_speech") and v.get("audio_ms", 0) < 800.0]
    assert not early_speech, f"False VAD speech trigger during room hum: {early_speech}"

    # Check partial events carry word timestamps
    words_seen = [w for p in partials for w in p.get("words", [])]
    assert words_seen, "Expected word-level timestamps in partial events!"
    assert all("start_ms" in w and "end_ms" in w for w in words_seen), f"Malformed words: {words_seen[:3]}"

    # Check Dual-Speed turn refinement fired (at least 2 turns separated by pauses)
    assert len(partials) >= 5, f"Expected real-time streaming partials, got {len(partials)}"
    assert len(refined) >= 2, f"Expected >= 2 Dual-Speed turn_refined events, got {len(refined)}: {refined}"

    metrics = compute_accuracy_metrics(combined_truth, summary["full_final_text"])
    wer_pct = (metrics["wer"] or 0.0) * 100.0
    print(f"  Partials: {len(partials)} | Words w/ timestamps: {len(words_seen)} | First word: {words_seen[0]}")
    print(f"  Turn refined events: {len(refined)} | Turn polished events: {len(polished)}")
    for idx, rf in enumerate(refined, start=1):
        print(f"    Turn {idx} refined: by={rf.get('refined_by')} lat={rf.get('refine_ms')}ms text={rf.get('text')!r}")
    if polished:
        print(f"    Sample turn_polished: by={polished[0].get('polished_by')} text={polished[0].get('text')!r}")
    print(f"  Ground Truth: {combined_truth}")
    print(f"  Final Output: {summary['full_final_text']}")
    print(f"  Accuracy: WER={wer_pct:.2f}% (Word Acc={100.0 - wer_pct:.2f}%), TTFT={summary['ttft_ms']}ms, FinalLat={summary['final_latency_ms']}ms")
    assert wer_pct < 15.0, f"WER {wer_pct:.2f}% exceeded 15% threshold!"

    # Check Post-Session Review WAV matches exact 16kHz mono 16-bit normal speed
    wav_resp = client.get(f"/api/audio/{summary['clip_id']}/wav")
    assert wav_resp.status_code == 200
    with wave.open(io.BytesIO(wav_resp.content), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        wav_dur = wf.getnframes() / 16000.0
        assert abs(wav_dur - expected_dur) < 0.25, f"Duration mismatch: {wav_dur:.2f}s vs {expected_dur:.2f}s"
    print(f"  Post-Session Review WAV: 16000 Hz, 1 ch, 16-bit, dur={wav_dur:.2f}s (expected {expected_dur:.2f}s) -> PASS")

    # 3. Inspect tests/debug_live_mic.wav
    print("\n=== 3. Inspect tests/debug_live_mic.wav ===")
    debug_path = ROOT / "tests" / "debug_live_mic.wav"
    assert debug_path.exists(), f"Missing {debug_path}"
    debug_bytes = debug_path.read_bytes()
    with wave.open(io.BytesIO(debug_bytes), "rb") as dwf:
        assert dwf.getframerate() == 16000
        assert dwf.getnchannels() == 1
        assert dwf.getsampwidth() == 2
    dbg_samples, dbg_sr = decode_audio_bytes(debug_bytes, "debug_live_mic.wav")
    diag = compute_audio_diagnostics(dbg_samples, dbg_sr)
    handle = lab.get_loaded_handle(REFINER_MODEL_ID, "auto") or lab.load_model(REFINER_MODEL_ID, "auto")
    dbg_text = FasterWhisperAdapter.transcribe_utterance(handle, dbg_samples)
    print(
        f"  {debug_path.name}: format=16000Hz/1ch/16bit, dur={diag['duration_sec']}s, "
        f"rms={diag['rms']}, peak={diag['peak']}, zcr_hz={diag['zcr_hz']}"
    )
    print(f"  faster-whisper large-v3-turbo ({handle.actual_device}) on debug_live_mic.wav: {dbg_text!r}")
    assert len(dbg_text.split()) >= 5, f"Unexpectedly short debug wav transcription: {dbg_text!r}"
    print("\nALL LIVE PIPELINE CHECKS PASSED!")


if __name__ == "__main__":
    try:
        verify_stateful_resampler()
        verify_live_ws_and_dual_speed()
    finally:
        lab.unload_all()
