"""Automated Ground-Truth Speech-to-Text Verification Suite for all 4 standardized models."""

from __future__ import annotations

import io
import sys
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio_utils import TARGET_SAMPLE_RATE, decode_audio_bytes
from backend.benchmark_engine import LabManager
from backend.main import app
from backend.registry import MODEL_MAP

MODELS_TO_VERIFY = [
    "parakeet-unified-0.6b-240ms",
    "nemotron-en-0.6b-160ms",
    "moonshine-medium-streaming",
    "faster-whisper-large-v3-turbo",
]

MAX_WER_THRESHOLD = 0.10  # PASS if WER <= 10%


def main() -> int:
    wav_path = Path("tests/benchmark_sample.wav")
    truth_path = Path("tests/benchmark_truth.txt")
    if not wav_path.exists() or not truth_path.exists():
        print("Missing tests/benchmark_sample.wav or tests/benchmark_truth.txt", file=sys.stderr)
        return 1

    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == 16000, f"Expected 16000 Hz, got {wf.getframerate()}"
        assert wf.getnchannels() == 1, f"Expected mono, got {wf.getnchannels()}"
        assert wf.getsampwidth() == 2, f"Expected 16-bit PCM, got {wf.getsampwidth()}"
        wav_duration = wf.getnframes() / float(wf.getframerate())

    truth_text = truth_path.read_text(encoding="utf-8").strip()
    samples, sr = decode_audio_bytes(wav_path.read_bytes(), wav_path.name)
    assert sr == TARGET_SAMPLE_RATE

    lab = LabManager(Path("models"))

    # Ensure all 4 models are downloaded
    for mid in MODELS_TO_VERIFY:
        spec = MODEL_MAP[mid]
        adapter = lab.get_adapter(spec)
        if not adapter.is_downloaded(spec, lab.cache_dir):
            print(f"[Download] Fetching {spec.name} ({mid})...", flush=True)
            adapter.download(spec, lab.cache_dir)

    print(f"\nGround-Truth Audio: {wav_path} ({wav_duration:.2f}s @ {sr} Hz mono PCM16)", flush=True)
    print(f"Ground Truth Text : {truth_text}\n", flush=True)

    rows = []
    all_pass = True

    for mid in MODELS_TO_VERIFY:
        res = lab.run_stream_benchmark(
            model_id=mid,
            device="auto",
            samples=samples,
            audio_name=wav_path.name,
            reference_text=truth_text,
            feed_chunk_ms=160,
        )
        m = res["metrics"]
        wer = m["wer"] if m["wer"] is not None else 1.0
        wer_pct = wer * 100.0
        acc_pct = max(0.0, (1.0 - wer) * 100.0)
        passed = wer <= MAX_WER_THRESHOLD and bool(res["transcript"].strip())
        if not passed:
            all_pass = False

        rows.append(
            {
                "id": mid,
                "name": f"{res['model_name']} [{'Native' if res['streaming_type']=='native' else 'Chunked'}]",
                "device": res["actual_device"],
                "transcript": res["transcript"],
                "wer_pct": wer_pct,
                "acc_pct": acc_pct,
                "ttft_ms": m["time_to_first_text_ms"],
                "final_ms": m["final_latency_ms"],
                "rtf": m["rtf"],
                "status": "PASS" if passed else "FAIL",
                "acc_detail": res["accuracy"],
            }
        )
        lab.unload_model(mid, "auto")

    # Print comparison table
    header = f"{'Model Name':52s} | {'Device':28s} | {'WER %':7s} | {'Acc %':7s} | {'TTFT':8s} | {'Final':8s} | {'RTF':6s} | {'Status'}"
    print(header)
    print("-" * len(header))
    for r in rows:
        ttft_s = f"{r['ttft_ms']:.0f}ms" if r["ttft_ms"] is not None else "-"
        fin_s = f"{r['final_ms']:.0f}ms" if r["final_ms"] is not None else "-"
        print(
            f"{r['name'][:52]:52s} | {r['device'][:28]:28s} | {r['wer_pct']:6.2f}% | {r['acc_pct']:6.2f}% | {ttft_s:8s} | {fin_s:8s} | {r['rtf']:6.3f} | {r['status']}"
        )

    print("\n--- Transcript Details ---")
    print(f"GROUND TRUTH : {truth_text}")
    for r in rows:
        d = r["acc_detail"] or {}
        print(f"{r['id']:30s} [{r['status']}]: {r['transcript']}")
        print(
            f"   -> sub={d.get('substitutions')} del={d.get('deletions')} ins={d.get('insertions')} (ref_words={d.get('ref_words')})"
        )

    # Verify Post-Session Review & Accuracy Check WAV endpoint via WebSocket pipeline
    print("\n--- Verifying /ws/live -> Post-Session Review WAV Playback ---")
    client = TestClient(app)
    chunk_samples = int(TARGET_SAMPLE_RATE * 0.16)
    with client.websocket_connect("/ws/live?model_id=nemotron-en-0.6b-160ms&device=auto") as ws:
        msg = ws.receive_json()
        while msg.get("type") == "status":
            msg = ws.receive_json()
        assert msg["type"] == "ready"
        ws.send_json({"action": "config", "sample_rate": 16000, "channels": 1, "enable_vad": True})
        for i in range(0, len(samples), chunk_samples):
            ws.send_bytes(samples[i : i + chunk_samples].astype(np.float32).tobytes())
        ws.send_json({"action": "stop"})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "session_complete":
                summary = ev
                break

    wav_resp = client.get(f"/api/audio/{summary['clip_id']}/wav")
    assert wav_resp.status_code == 200
    with wave.open(io.BytesIO(wav_resp.content), "rb") as wf:
        rev_sr = wf.getframerate()
        rev_ch = wf.getnchannels()
        rev_bits = wf.getsampwidth() * 8
        rev_dur = wf.getnframes() / float(rev_sr)
    assert rev_sr == 16000 and rev_ch == 1 and rev_bits == 16
    assert abs(rev_dur - wav_duration) < 0.25, f"Duration mismatch: {rev_dur} vs {wav_duration}"
    print(
        f"Post-Session WAV ok: {rev_sr} Hz, {rev_ch} ch, {rev_bits}-bit, duration={rev_dur:.2f}s (input={wav_duration:.2f}s, 1.0x normal speed)"
    )

    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
