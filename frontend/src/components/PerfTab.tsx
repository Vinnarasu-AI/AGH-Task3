import { useEffect, useState } from "react";
import { Download, FileJson, Play, Trash2 } from "lucide-react";
import type { AudioClipMeta, BenchmarkRun, HardwareCapabilities, ModelInfo } from "../types";

interface Props {
  models: ModelInfo[];
  caps: HardwareCapabilities | null;
  history: BenchmarkRun[];
  onRefreshHistory: () => Promise<void>;
}

export function PerfTab({ models, caps, history, onRefreshHistory }: Props) {
  const [clips, setClips] = useState<AudioClipMeta[]>([]);
  const [selectedClipId, setSelectedClipId] = useState<string>("");
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [runningPerf, setRunningPerf] = useState(false);
  const [perfResults, setPerfResults] = useState<BenchmarkRun[]>([]);
  const [perfError, setPerfError] = useState<string | null>(null);

  const downloadedModels = models.filter((m) => m.downloaded);

  useEffect(() => {
    fetch("/api/audio")
      .then((r) => r.json())
      .then((data) => {
        const list = data.clips || [];
        setClips(list);
        if (list.length > 0 && !selectedClipId) setSelectedClipId(list[0].clip_id);
      })
      .catch(() => {});
  }, [history.length]);

  useEffect(() => {
    if (!selectedModelId && downloadedModels.length > 0) {
      setSelectedModelId(downloadedModels[0].id);
    }
  }, [downloadedModels.length]);

  const runCpuVsGpu = async () => {
    if (!selectedClipId || !selectedModelId) return;
    const model = models.find((m) => m.id === selectedModelId);
    if (!model) return;

    const targets: { model_id: string; device: string }[] = [{ model_id: model.id, device: "cpu" }];
    if (model.supported_devices.includes("cuda") && caps?.cuda_available) {
      targets.push({ model_id: model.id, device: "cuda" });
    }

    setRunningPerf(true);
    setPerfError(null);
    setPerfResults([]);
    try {
      const resp = await fetch("/api/benchmark/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clip_id: selectedClipId,
          targets,
          reference_text: "",
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        setPerfError(data.detail || "Performance test failed");
      } else {
        setPerfResults(data.results || []);
        if (data.errors?.length) {
          setPerfError(data.errors.map((e: any) => `${e.device}: ${e.error}`).join("; "));
        }
        await onRefreshHistory();
      }
    } finally {
      setRunningPerf(false);
    }
  };

  const clearHistory = async () => {
    await fetch("/api/benchmark/history", { method: "DELETE" });
    await onRefreshHistory();
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Mode 4: CPU vs GPU Performance Runner */}
      <div className="card">
        <div className="card-title">
          <span>Performance Test: CPU vs GPU Resource & Speed Benchmark</span>
        </div>

        <div className="grid-3" style={{ alignItems: "end" }}>
          <div>
            <label style={{ display: "block", fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>
              Downloaded Model
            </label>
            <select
              className="select"
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
            >
              {downloadedModels.length === 0 && <option value="">No downloaded models</option>}
              {downloadedModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.supported_devices.join(" / ").toUpperCase()})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ display: "block", fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>
              Test Audio Clip
            </label>
            <select
              className="select"
              value={selectedClipId}
              onChange={(e) => setSelectedClipId(e.target.value)}
            >
              {clips.length === 0 && <option value="">Upload or record audio in Compare/Live tab</option>}
              {clips.map((c) => (
                <option key={c.clip_id} value={c.clip_id}>
                  {c.name} ({c.duration_sec.toFixed(2)}s)
                </option>
              ))}
            </select>
          </div>

          <div>
            <button
              className="btn btn-primary"
              disabled={runningPerf || !selectedClipId || !selectedModelId}
              onClick={runCpuVsGpu}
            >
              <Play size={15} />
              {runningPerf ? "Benchmarking..." : "Run CPU & GPU Test"}
            </button>
          </div>
        </div>

        {perfError && <div className="alert-error" style={{ marginTop: 12 }}>{perfError}</div>}

        {perfResults.length > 0 && (
          <div className="grid-2" style={{ marginTop: 14 }}>
            {perfResults.map((r) => (
              <div key={r.run_id} className="metric-box">
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                  <strong>{r.actual_device}</strong>
                  <span className="badge badge-ready">RTF {r.metrics.rtf}x ({r.metrics.throughput_x}x RT)</span>
                </div>
                <div style={{ fontSize: "0.82rem", color: "var(--muted)", display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
                  <span>Load Time: <strong style={{ color: "var(--text)" }}>{r.metrics.load_time_ms} ms</strong></span>
                  <span>TTFT: <strong style={{ color: "var(--text)" }}>{r.metrics.time_to_first_text_ms ?? "—"} ms</strong></span>
                  <span>Avg Partial: <strong style={{ color: "var(--text)" }}>{r.metrics.avg_partial_latency_ms ?? "—"} ms</strong></span>
                  <span>Final Lat: <strong style={{ color: "var(--text)" }}>{r.metrics.final_latency_ms ?? "—"} ms</strong></span>
                  <span>CPU Usage: <strong style={{ color: "var(--text)" }}>{r.metrics.avg_cpu_percent}%</strong></span>
                  <span>GPU Usage: <strong style={{ color: "var(--text)" }}>{r.metrics.avg_gpu_percent !== null ? `${r.metrics.avg_gpu_percent}%` : "N/A"}</strong></span>
                  <span>Peak RAM: <strong style={{ color: "var(--text)" }}>{r.metrics.peak_ram_mb} MB</strong></span>
                  <span>Peak VRAM: <strong style={{ color: "var(--text)" }}>{r.metrics.peak_vram_mb !== null ? `${r.metrics.peak_vram_mb} MB` : "N/A"}</strong></span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Full Comparison Table + Export */}
      <div className="card">
        <div className="card-title">
          <span>Benchmark Comparison Matrix ({history.length} runs)</span>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <a className="btn btn-sm" href="/api/benchmark/export?format=csv" download>
              <Download size={14} /> Export CSV
            </a>
            <a className="btn btn-sm" href="/api/benchmark/export?format=json" download>
              <FileJson size={14} /> Export JSON
            </a>
            {history.length > 0 && (
              <button className="btn btn-sm btn-danger" onClick={clearHistory}>
                <Trash2 size={14} /> Clear
              </button>
            )}
          </div>
        </div>

        {history.length === 0 ? (
          <div className="alert-info">
            No recorded benchmark runs yet. Run a Live Microphone session (click Save Live Run), a Same Audio Comparison, or a CPU vs GPU Performance Test.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="bench-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Streaming</th>
                  <th>License</th>
                  <th>Device</th>
                  <th>Audio</th>
                  <th>WER</th>
                  <th>CER</th>
                  <th>TTFT (ms)</th>
                  <th>Partial (ms)</th>
                  <th>Final (ms)</th>
                  <th>RTF</th>
                  <th>Speed</th>
                  <th>CPU %</th>
                  <th>GPU %</th>
                  <th>Peak RAM</th>
                  <th>Peak VRAM</th>
                  <th>Size / Load</th>
                </tr>
              </thead>
              <tbody>
                {history.map((r) => {
                  const m = r.metrics;
                  return (
                    <tr key={r.run_id}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{r.model_name}</div>
                        <div style={{ fontSize: "0.72rem", color: "var(--muted)" }}>{r.mode}</div>
                      </td>
                      <td>
                        <span className={`badge ${r.streaming_type === "native" ? "badge-native" : "badge-chunked"}`}>
                          {r.streaming_type === "native" ? "Native" : "Chunked"}
                        </span>
                      </td>
                      <td style={{ maxWidth: 160, overflow: "hidden", textOverflow: "ellipsis" }} title={r.license}>
                        {r.license}
                      </td>
                      <td>{r.actual_device}</td>
                      <td>{r.audio_duration_sec.toFixed(2)}s</td>
                      <td>{m.wer !== null ? `${(m.wer * 100).toFixed(2)}%` : "N/A"}</td>
                      <td>{m.cer !== null ? `${(m.cer * 100).toFixed(2)}%` : "N/A"}</td>
                      <td>{m.time_to_first_text_ms !== null ? m.time_to_first_text_ms : "—"}</td>
                      <td>{m.avg_partial_latency_ms !== null ? m.avg_partial_latency_ms : "—"}</td>
                      <td>{m.final_latency_ms !== null ? m.final_latency_ms : "—"}</td>
                      <td>{m.rtf !== null ? m.rtf.toFixed(3) : "—"}</td>
                      <td>{m.throughput_x !== null ? `${m.throughput_x}x` : "—"}</td>
                      <td>{m.avg_cpu_percent.toFixed(1)}%</td>
                      <td>{m.avg_gpu_percent !== null ? `${m.avg_gpu_percent.toFixed(1)}%` : "N/A"}</td>
                      <td>{m.peak_ram_mb.toFixed(0)} MB</td>
                      <td>{m.peak_vram_mb !== null ? `${m.peak_vram_mb.toFixed(0)} MB` : "N/A"}</td>
                      <td>
                        {m.model_size_mb} MB / {m.load_time_ms !== null ? `${m.load_time_ms} ms` : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
