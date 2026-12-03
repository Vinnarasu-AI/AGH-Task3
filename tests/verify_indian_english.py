"""Automated 10-Sample Indian English Ground-Truth Verification Suite across all 4 models."""

from __future__ import annotations

import io
import json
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


def main() -> int:
    manifest_path = Path("tests/indian_english/manifest.json")
    if not manifest_path.exists():
        print("Missing tests/indian_english/manifest.json", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))[:10]
    print(f"Loaded {len(manifest)} Indian English samples:\n", flush=True)

    # Pre-decode and validate every WAV is 16kHz mono PCM16
    preloaded_samples = []
    for item in manifest:
        wav_path = Path(item["wav"])
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        samples, sr = decode_audio_bytes(wav_path.read_bytes(), wav_path.name)
        assert sr == TARGET_SAMPLE_RATE
        preloaded_samples.append((item, samples))
        print(f"  {item['id']} ({item['duration_sec']:4.2f}s) | {item['speaker'][:28]:28s} | {item['truth']}", flush=True)

    lab = LabManager(Path("models"))

    for mid in MODELS_TO_VERIFY:
        spec = MODEL_MAP[mid]
        adapter = lab.get_adapter(spec)
        if not adapter.is_downloaded(spec, lab.cache_dir):
            print(f"\n[Download] Fetching {spec.name} ({mid})...", flush=True)
            adapter.download(spec, lab.cache_dir)

    print("\nRunning 4 models x 10 Indian English samples (160ms streaming chunks)...\n", flush=True)

    summary_rows = []
    per_sample_outputs: dict[str, list[dict]] = {item["id"]: [] for item in manifest}

    for mid in MODELS_TO_VERIFY:
        spec = MODEL_MAP[mid]
        handle = lab.load_model(mid, "auto")
        actual_dev = handle.actual_device

        total_sub = 0
        total_del = 0
        total_ins = 0
        total_ref_words = 0
        sample_wers = []
        ttfts = []
        finals = []
        rtfs = []

        for item, samples in preloaded_samples:
            res = lab.run_stream_benchmark(
                model_id=mid,
                device="auto",
                samples=samples,
                audio_name=f"{item['id']}.wav",
                reference_text=item["truth"],
                feed_chunk_ms=160,
            )
            m = res["metrics"]
            acc = res["accuracy"] or {}
            wer = m["wer"] if m["wer"] is not None else 1.0
            sample_wers.append(wer)
            total_sub += acc.get("substitutions", 0)
            total_del += acc.get("deletions", 0)
            total_ins += acc.get("insertions", 0)
            total_ref_words += acc.get("ref_words", 0)
            if m["time_to_first_text_ms"] is not None:
                ttfts.append(m["time_to_first_text_ms"])
            if m["final_latency_ms"] is not None:
                finals.append(m["final_latency_ms"])
            if m["rtf"] is not None:
                rtfs.append(m["rtf"])

            per_sample_outputs[item["id"]].append({
                "model_id": mid,
                "wer_pct": wer * 100.0,
                "transcript": res["transcript"],
                "sub": acc.get("substitutions", 0),
                "del": acc.get("deletions", 0),
                "ins": acc.get("insertions", 0),
            })

        lab.unload_model(mid, "auto")

        corpus_wer = ((total_sub + total_del + total_ins) / total_ref_words) if total_ref_words else 1.0
        mean_wer = sum(sample_wers) / len(sample_wers)
        avg_ttft = sum(ttfts) / len(ttfts) if ttfts else 0.0
        avg_fin = sum(finals) / len(finals) if finals else 0.0
        avg_rtf = sum(rtfs) / len(rtfs) if rtfs else 0.0

        summary_rows.append({
            "id": mid,
            "name": f"{spec.name} [{'Native' if spec.streaming_type == 'native' else 'Chunked'}]",
            "device": actual_dev,
            "corpus_wer_pct": corpus_wer * 100.0,
            "corpus_acc_pct": max(0.0, (1.0 - corpus_wer) * 100.0),
            "mean_wer_pct": mean_wer * 100.0,
            "sub": total_sub,
            "del": total_del,
            "ins": total_ins,
            "ref_words": total_ref_words,
            "avg_ttft_ms": avg_ttft,
            "avg_fin_ms": avg_fin,
            "avg_rtf": avg_rtf,
        })

    # Print aggregate comparison table
    header = f"{'Model Name':52s} | {'Device':26s} | {'Corpus WER':10s} | {'Mean WER':8s} | {'Acc %':7s} | {'Avg TTFT':8s} | {'Avg Fin':8s} | {'Avg RTF':7s}"
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        print(
            f"{r['name'][:52]:52s} | {r['device'][:26]:26s} | {r['corpus_wer_pct']:9.2f}% | {r['mean_wer_pct']:7.2f}% | {r['corpus_acc_pct']:6.2f}% | {r['avg_ttft_ms']:6.0f}ms | {r['avg_fin_ms']:6.0f}ms | {r['avg_rtf']:7.3f}"
        )

    print("\n--- Per-Sample Indian English Breakdown ---")
    for item in manifest:
        sid = item["id"]
        print(f"\n[{sid} | {item['speaker']} | {item['duration_sec']}s]")
        print(f"  TRUTH: {item['truth']}")
        for out in per_sample_outputs[sid]:
            print(
                f"  {out['model_id']:30s} (WER {out['wer_pct']:5.1f}% | S={out['sub']} D={out['del']} I={out['ins']}): {out['transcript']}"
            )

    # Verify Post-Session Review WAV playback on sample_01
    client = TestClient(app)
    s1_item, s1_audio = preloaded_samples[0]
    chunk = int(TARGET_SAMPLE_RATE * 0.16)
    with client.websocket_connect("/ws/live?model_id=nemotron-en-0.6b-160ms&device=auto") as ws:
        msg = ws.receive_json()
        while msg.get("type") == "status":
            msg = ws.receive_json()
        ws.send_json({"action": "config", "sample_rate": 16000, "channels": 1, "enable_vad": True})
        for i in range(0, len(s1_audio), chunk):
            ws.send_bytes(s1_audio[i : i + chunk].astype(np.float32).tobytes())
        ws.send_json({"action": "stop"})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "session_complete":
                summary = ev
                break
    wav_resp = client.get(f"/api/audio/{summary['clip_id']}/wav")
    assert wav_resp.status_code == 200
    with wave.open(io.BytesIO(wav_resp.content), "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        assert abs(dur - s1_item["duration_sec"]) < 0.25
    print(f"\nPost-Session WAV Check (Indian English {s1_item['id']}): 16000 Hz, 1 ch, 16-bit, {dur:.2f}s (1.0x normal speed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
