import { useEffect, useRef, useState } from "react";
import { Calculator, Mic, MicOff, Play, Upload } from "lucide-react";
import {
  encodeFloat32ToWavBlob,
  listAudioInputDevices,
  MicCapture,
  type MicDeviceOption,
} from "../audio/micCapture";
import type {
  AccuracyMetrics,
  AudioClipMeta,
  BenchmarkRun,
  DeviceType,
  HardwareCapabilities,
  ModelInfo,
} from "../types";

interface Props {
  models: ModelInfo[];
  caps: HardwareCapabilities | null;
  activeClipId: string | null;
  initialReference: string;
  onClipCreated: (clipId: string) => void;
  onBenchmarkComplete: () => void;
}

interface TargetSpec {
  model_id: string;
  device: DeviceType;
}

export function CompareTab({
  models,
  caps,
  activeClipId,
  initialReference,
  onClipCreated,
  onBenchmarkComplete,
}: Props) {
  const [clips, setClips] = useState<AudioClipMeta[]>([]);
  const [selectedClipId, setSelectedClipId] = useState<string>(activeClipId || "");
  const [referenceText, setReferenceText] = useState<string>(initialReference);
  const [selectedTargets, setSelectedTargets] = useState<TargetSpec[]>([]);
  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<BenchmarkRun[]>([]);
  const [errors, setErrors] = useState<{ model_id: string; device: string; error: string }[]>([]);

  // Direct mic recorder inside Compare tab
  const [recordingClip, setRecordingClip] = useState(false);
  const [micDevices, setMicDevices] = useState<MicDeviceOption[]>([]);
  const [selectedMicId, setSelectedMicId] = useState<string>("default");
  const micRef = useRef<MicCapture | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const capturedSrRef = useRef<number>(48000);

  // Standalone Accuracy / WER calculator
  const [calcRef, setCalcRef] = useState("");
  const [calcHyp, setCalcHyp] = useState("");
  const [calcResult, setCalcResult] = useState<AccuracyMetrics | null>(null);

  const fetchClips = async () => {
    const r = await fetch("/api/audio");
    if (r.ok) {
      const data = await r.json();
      setClips(data.clips || []);
      if (!selectedClipId && data.clips?.length > 0) {
        setSelectedClipId(data.clips[0].clip_id);
      }
    }
  };

  useEffect(() => {
    fetchClips();
    listAudioInputDevices().then(setMicDevices).catch(() => {});
  }, []);

  useEffect(() => {
    if (activeClipId) {
      setSelectedClipId(activeClipId);
      fetchClips();
    }
  }, [activeClipId]);

  useEffect(() => {
    if (initialReference) setReferenceText(initialReference);
  }, [initialReference]);

  const handleUpload = async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    const resp = await fetch("/api/audio/upload", { method: "POST", body: form });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: "Upload failed" }));
      alert(err.detail || "Upload failed");
      return;
    }
    const clip = await resp.json();
    await fetchClips();
    setSelectedClipId(clip.clip_id);
    onClipCreated(clip.clip_id);
  };

  const toggleClipRecord = async () => {
    if (!recordingClip) {
      chunksRef.current = [];
      const mic = new MicCapture();
      micRef.current = mic;
      const info = await mic.start(
        {
          onChunk: (pcm16Bytes) => {
            const i16 = new Int16Array(pcm16Bytes);
            const f32 = new Float32Array(i16.length);
            for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768.0;
            chunksRef.current.push(f32);
          },
        },
        { chunkMs: 100, deviceId: selectedMicId }
      );
      capturedSrRef.current = info.sampleRate;
      listAudioInputDevices().then(setMicDevices).catch(() => {});
      setRecordingClip(true);
    } else {
      setRecordingClip(false);
      await micRef.current?.stop();
      micRef.current = null;
      const total = chunksRef.current.reduce((s, c) => s + c.length, 0);
      if (total === 0) return;
      const merged = new Float32Array(total);
      let off = 0;
      for (const c of chunksRef.current) {
        merged.set(c, off);
        off += c.length;
      }
      const wavBlob = encodeFloat32ToWavBlob(merged, capturedSrRef.current);
      const form = new FormData();
      form.append("file", wavBlob, "recorded-compare.wav");
      form.append("name", `Mic Clip ${new Date().toLocaleTimeString()}`);
      const resp = await fetch("/api/audio/record", { method: "POST", body: form });
      if (resp.ok) {
        const clip = await resp.json();
        await fetchClips();
        setSelectedClipId(clip.clip_id);
        onClipCreated(clip.clip_id);
      }
    }
  };

  const isTargetSelected = (modelId: string, device: DeviceType) =>
    selectedTargets.some((t) => t.model_id === modelId && t.device === device);

  const toggleTarget = (modelId: string, device: DeviceType) => {
    setSelectedTargets((prev) =>
      prev.some((t) => t.model_id === modelId && t.device === device)
        ? prev.filter((t) => !(t.model_id === modelId && t.device === device))
        : [...prev, { model_id: modelId, device }]
    );
  };

  const runComparison = async () => {
    if (!selectedClipId || selectedTargets.length === 0) return;
    setRunning(true);
    setErrors([]);
    setResults([]);
    try {
      const resp = await fetch("/api/benchmark/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clip_id: selectedClipId,
          targets: selectedTargets,
          reference_text: referenceText,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        setErrors([{ model_id: "compare", device: "-", error: data.detail || "Comparison failed" }]);
      } else {
        setResults(data.results || []);
        setErrors(data.errors || []);
        onBenchmarkComplete();
      }
    } finally {
      setRunning(false);
    }
  };

  const runStandaloneAccuracy = async () => {
    const resp = await fetch("/api/accuracy/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reference_text: calcRef, hypothesis_text: calcHyp }),
    });
    if (resp.ok) setCalcResult(await resp.json());
  };

  const downloadedModels = models.filter((m) => m.downloaded);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Audio Source & Reference Transcript */}
      <div className="grid-2">
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="card-title">
            <span>1. Select or Capture Identical Audio</span>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            <label className="btn btn-sm" style={{ cursor: "pointer" }}>
              <Upload size={14} /> Import Audio File (WAV/MP3/OGG/WebM)
              <input
                type="file"
                accept="audio/*"
                style={{ display: "none" }}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleUpload(f);
                }}
              />
            </label>
            <button
              className={`btn btn-sm ${recordingClip ? "btn-danger" : "btn-primary"}`}
              onClick={toggleClipRecord}
            >
              {recordingClip ? <MicOff size={14} /> : <Mic size={14} />}
              {recordingClip ? "Stop & Save Clip" : "Record New Clip"}
            </button>
          </div>

          <select
            className="select"
            disabled={recordingClip}
            value={selectedMicId}
            onChange={(e) => setSelectedMicId(e.target.value)}
          >
            <option value="default">Mic: System Default</option>
            {micDevices.map((d) => (
              <option key={d.deviceId} value={d.deviceId}>
                Mic: {d.label}
              </option>
            ))}
          </select>

          <select
            className="select"
            value={selectedClipId}
            onChange={(e) => setSelectedClipId(e.target.value)}
          >
            <option value="">-- Choose an audio clip --</option>
            {clips.map((c) => (
              <option key={c.clip_id} value={c.clip_id}>
                {c.name} ({c.duration_sec.toFixed(2)}s · {c.source})
              </option>
            ))}
          </select>

          {selectedClipId && (
            <audio controls src={`/api/audio/${selectedClipId}/wav`} style={{ width: "100%", height: 36 }} />
          )}
        </div>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="card-title">
            <span>2. Reference Transcript (for WER / CER)</span>
          </div>
          <textarea
            className="textarea"
            rows={4}
            placeholder="Paste the exact reference transcript for the selected audio to measure WER, CER, substitutions, deletions, and insertions..."
            value={referenceText}
            onChange={(e) => setReferenceText(e.target.value)}
          />
          <div style={{ fontSize: "0.76rem", color: "var(--muted)" }}>
            Leave blank if you only want latency, RTF, throughput, and side-by-side text comparison. WER is never fabricated without a reference.
          </div>
        </div>
      </div>

      {/* Model Multi-Selection */}
      <div className="card">
        <div className="card-title">
          <span>3. Select Downloaded Models to Compare ({selectedTargets.length} selected)</span>
          <button
            className="btn btn-primary"
            disabled={running || !selectedClipId || selectedTargets.length === 0}
            onClick={runComparison}
          >
            <Play size={15} />
            {running ? "Running Benchmark..." : "Run Side-by-Side Comparison"}
          </button>
        </div>

        {downloadedModels.length === 0 ? (
          <div className="alert-info">
            No models are downloaded yet. Go to the <strong>Model Catalog</strong> tab to download at least two models.
          </div>
        ) : (
          <div className="grid-3">
            {downloadedModels.map((m) => {
              const canCuda = m.supported_devices.includes("cuda") && Boolean(caps?.cuda_available);
              return (
                <div
                  key={m.id}
                  style={{
                    background: "var(--surface-2)",
                    border: "1px solid var(--border)",
                    borderRadius: 10,
                    padding: 10,
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                  }}
                >
                  <div>
                    <div style={{ fontWeight: 600, fontSize: "0.86rem" }}>{m.name}</div>
                    <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
                      <span className={`badge ${m.streaming_type === "native" ? "badge-native" : "badge-chunked"}`}>
                        {m.streaming_type === "native" ? "Native" : "Chunked"}
                      </span>
                      <span className="badge badge-license">{m.license}</span>
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button
                      className={`btn btn-sm ${isTargetSelected(m.id, "auto") ? "btn-primary" : ""}`}
                      onClick={() => toggleTarget(m.id, "auto")}
                    >
                      Auto
                    </button>
                    <button
                      className={`btn btn-sm ${isTargetSelected(m.id, "cpu") ? "btn-primary" : ""}`}
                      onClick={() => toggleTarget(m.id, "cpu")}
                    >
                      CPU
                    </button>
                    {canCuda && (
                      <button
                        className={`btn btn-sm ${isTargetSelected(m.id, "cuda") ? "btn-primary" : ""}`}
                        onClick={() => toggleTarget(m.id, "cuda")}
                      >
                        GPU
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {errors.length > 0 && (
        <div className="alert-error">
          {errors.map((e, idx) => (
            <div key={idx}>
              <strong>
                {e.model_id} ({e.device}):
              </strong>{" "}
              {e.error}
            </div>
          ))}
        </div>
      )}

      {/* Side-by-Side Comparison Results */}
      {results.length > 0 && (
        <div className="grid-2">
          {results.map((r) => (
            <div key={r.run_id} className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                <div>
                  <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>{r.model_name}</div>
                  <div style={{ fontSize: "0.76rem", color: "var(--muted)" }}>
                    Device: {r.actual_device} · License: {r.license}
                  </div>
                </div>
                <span className={`badge ${r.streaming_type === "native" ? "badge-native" : "badge-chunked"}`}>
                  {r.streaming_type === "native" ? "Native Streaming" : "Chunk-Based"}
                </span>
              </div>

              <div
                style={{
                  background: "#0a0e16",
                  border: "1px solid var(--border)",
                  borderRadius: 8,
                  padding: 12,
                  fontSize: "0.94rem",
                }}
              >
                {r.transcript || <span style={{ color: "var(--muted)" }}>(empty transcript)</span>}
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                <span className="badge badge-ready">
                  WER: {r.metrics.wer !== null ? `${(r.metrics.wer * 100).toFixed(2)}%` : "N/A"}
                </span>
                <span className="badge badge-ready">
                  CER: {r.metrics.cer !== null ? `${(r.metrics.cer * 100).toFixed(2)}%` : "N/A"}
                </span>
                <span className="badge badge-muted">
                  TTFT: {r.metrics.time_to_first_text_ms !== null ? `${r.metrics.time_to_first_text_ms} ms` : "—"}
                </span>
                <span className="badge badge-muted">
                  Final Lat: {r.metrics.final_latency_ms !== null ? `${r.metrics.final_latency_ms} ms` : "—"}
                </span>
                <span className="badge badge-muted">RTF: {r.metrics.rtf}x</span>
                <span className="badge badge-muted">Speed: {r.metrics.throughput_x}x RT</span>
                <span className="badge badge-muted">RAM: {r.metrics.peak_ram_mb} MB</span>
                {r.metrics.peak_vram_mb !== null && (
                  <span className="badge badge-muted">VRAM: {r.metrics.peak_vram_mb} MB</span>
                )}
              </div>

              {r.accuracy && r.accuracy.alignment.length > 0 && (
                <div>
                  <div style={{ fontSize: "0.75rem", color: "var(--muted)", marginBottom: 4 }}>
                    Word Diff (Sub: {r.accuracy.substitutions}, Del: {r.accuracy.deletions}, Ins: {r.accuracy.insertions})
                  </div>
                  <div>
                    {r.accuracy.alignment.map((tok, i) => (
                      <span key={i} className={`diff-token diff-${tok.op}`}>
                        {tok.op === "equal" && tok.ref}
                        {tok.op === "substitute" && `${tok.ref} → ${tok.hyp}`}
                        {tok.op === "delete" && `[-${tok.ref}]`}
                        {tok.op === "insert" && `[+${tok.hyp}]`}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {/* Standalone Accuracy Calculator */}
      <div className="card">
        <div className="card-title">
          <span>
            <Calculator size={16} style={{ verticalAlign: "middle", marginRight: 6 }} />
            Standalone Accuracy Calculator (WER / CER / Edit Operations)
          </span>
        </div>
        <div className="grid-2">
          <textarea
            className="textarea"
            rows={2}
            placeholder="Reference transcript..."
            value={calcRef}
            onChange={(e) => setCalcRef(e.target.value)}
          />
          <textarea
            className="textarea"
            rows={2}
            placeholder="Model hypothesis transcript..."
            value={calcHyp}
            onChange={(e) => setCalcHyp(e.target.value)}
          />
        </div>
        <div style={{ marginTop: 10, display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <button
            className="btn btn-sm btn-primary"
            disabled={!calcRef.trim()}
            onClick={runStandaloneAccuracy}
          >
            Calculate WER & CER
          </button>
          {calcResult && calcResult.wer !== null && (
            <>
              <span className="badge badge-ready">WER: {(calcResult.wer * 100).toFixed(2)}%</span>
              <span className="badge badge-ready">
                CER: {calcResult.cer !== null ? `${(calcResult.cer * 100).toFixed(2)}%` : "—"}
              </span>
              <span className="badge badge-chunked">Sub: {calcResult.substitutions}</span>
              <span className="badge badge-error">Del: {calcResult.deletions}</span>
              <span className="badge badge-license">Ins: {calcResult.insertions}</span>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
