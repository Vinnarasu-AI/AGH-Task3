import { useState } from "react";
import { CheckCircle2, Cpu, Download, Loader2, Sparkles, Trash2, Zap } from "lucide-react";
import type { DeviceType, HardwareCapabilities, ModelInfo } from "../types";

interface Props {
  models: ModelInfo[];
  caps: HardwareCapabilities | null;
  selectedModelId: string;
  onSelectForLive: (modelId: string, device: DeviceType) => void;
  onDownload: (modelId: string) => Promise<void>;
  onLoad: (modelId: string, device: DeviceType) => Promise<void>;
  onUnload: (modelId: string, device: DeviceType) => Promise<void>;
}

export function ModelPanel({
  models,
  caps,
  selectedModelId,
  onSelectForLive,
  onDownload,
  onLoad,
  onUnload,
}: Props) {
  const [filterFamily, setFilterFamily] = useState<string>("all");
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const families = Array.from(new Set(models.map((m) => m.family)));
  const filtered = models.filter((m) => filterFamily === "all" || m.family === filterFamily);

  const handleLoad = async (modelId: string, device: DeviceType) => {
    setActionError(null);
    setBusyKey(`${modelId}:${device}`);
    try {
      await onLoad(modelId, device);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyKey(null);
    }
  };

  const handleUnload = async (modelId: string, device: DeviceType) => {
    setActionError(null);
    setBusyKey(`${modelId}:${device}`);
    try {
      await onUnload(modelId, device);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyKey(null);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="card" style={{ display: "flex", flexWrap: "wrap", gap: 12, alignItems: "center", justifyContent: "space-between" }}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
          <span className="badge badge-native">Native English Streaming</span>
          <span className="badge badge-chunked">+ RTX 4060 Chunked Accuracy Benchmark</span>
          <span style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
            Auto hardware mode uses CUDA when available and falls back seamlessly to CPU.
          </span>
        </div>

        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span style={{ fontSize: "0.85rem", color: "var(--muted)", fontWeight: 600 }}>Family:</span>
          <select
            className="select"
            style={{ width: 210 }}
            value={filterFamily}
            onChange={(e) => setFilterFamily(e.target.value)}
          >
            <option value="all">All Families</option>
            {families.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        </div>
      </div>

      {actionError && <div className="alert-error">{actionError}</div>}

      <div className="grid-3">
        {filtered.map((m) => {
          const isDownloading = m.download_state?.status === "downloading";
          const dlFailed = m.download_state?.status === "failed";
          const autoLoaded = m.loaded_instances.find((x) => x.device === "auto");
          const cpuLoaded = m.loaded_instances.find((x) => x.device === "cpu");
          const cudaLoaded = m.loaded_instances.find((x) => x.device === "cuda");
          const supportsCuda = m.supported_devices.includes("cuda") && Boolean(caps?.cuda_available);

          return (
            <div
              key={m.id}
              className={`model-card ${selectedModelId === m.id ? "selected" : ""}`}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                <div>
                  <div style={{ fontWeight: 700, fontSize: "0.94rem" }}>{m.name}</div>
                  <div style={{ fontSize: "0.76rem", color: "var(--muted)" }}>
                    {m.family} · engine: <code>{m.engine}</code>
                  </div>
                </div>
                <span className={`badge ${m.streaming_type === "native" ? "badge-native" : "badge-chunked"}`}>
                  {m.streaming_type === "native" ? "Native" : "Chunked"}
                </span>
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                <span className="badge badge-ready">{m.role}</span>
                <span className="badge badge-license" title={m.license_url}>
                  {m.license}
                </span>
                <span className="badge badge-muted">
                  {m.disk_size_mb ? `${m.disk_size_mb.toFixed(1)} MB on disk` : `~${m.size_mb_approx} MB`}
                </span>
                {m.downloaded && (
                  <span className="badge badge-ready">
                    <CheckCircle2 size={11} /> Cached
                  </span>
                )}
              </div>

              <div style={{ fontSize: "0.79rem", color: "var(--muted)" }}>
                <div>{m.streaming_description}</div>
                {m.notes && <div style={{ marginTop: 4 }}>{m.notes}</div>}
              </div>

              {!m.dependency_available && (
                <div className="badge badge-error" style={{ borderRadius: 6, padding: "5px 8px", whiteSpace: "normal" }}>
                  Missing engine: {m.dependency_info}
                </div>
              )}

              {isDownloading && m.download_state && (
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div style={{ fontSize: "0.75rem", color: "var(--accent)" }}>
                    {m.download_state.message} ({Math.round(m.download_state.progress * 100)}%)
                  </div>
                  <div className="progress-bar">
                    <div
                      className="progress-bar-fill"
                      style={{ width: `${Math.round(m.download_state.progress * 100)}%` }}
                    />
                  </div>
                </div>
              )}

              {dlFailed && m.download_state?.error && (
                <div className="alert-error" style={{ padding: "6px 8px", fontSize: "0.76rem" }}>
                  {m.download_state.error}
                </div>
              )}

              {(autoLoaded || cpuLoaded || cudaLoaded) && (
                <div style={{ fontSize: "0.75rem", color: "var(--green)", display: "flex", flexDirection: "column", gap: 2 }}>
                  {autoLoaded && (
                    <div>
                      Loaded [Auto]: {autoLoaded.actual_device} · {autoLoaded.load_time_ms} ms
                    </div>
                  )}
                  {cpuLoaded && (
                    <div>
                      Loaded [CPU]: {cpuLoaded.actual_device} · {cpuLoaded.load_time_ms} ms
                    </div>
                  )}
                  {cudaLoaded && (
                    <div>
                      Loaded [CUDA]: {cudaLoaded.actual_device} · {cudaLoaded.load_time_ms} ms
                    </div>
                  )}
                </div>
              )}

              <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: "auto", paddingTop: 6 }}>
                {!m.downloaded && (
                  <button
                    className="btn btn-sm btn-primary"
                    disabled={!m.dependency_available || isDownloading}
                    onClick={() => onDownload(m.id)}
                  >
                    {isDownloading ? <Loader2 size={13} className="spin" /> : <Download size={13} />}
                    {isDownloading ? "Downloading..." : "Download"}
                  </button>
                )}

                {m.downloaded && !autoLoaded && (
                  <button
                    className="btn btn-sm btn-primary"
                    disabled={busyKey === `${m.id}:auto`}
                    onClick={() => handleLoad(m.id, "auto")}
                  >
                    <Sparkles size={13} />
                    {busyKey === `${m.id}:auto` ? "Loading..." : "Load Auto"}
                  </button>
                )}

                {m.downloaded && autoLoaded && (
                  <>
                    <button
                      className="btn btn-sm btn-success"
                      onClick={() => onSelectForLive(m.id, "auto")}
                    >
                      Use Live (Auto)
                    </button>
                    <button
                      className="btn btn-sm btn-danger"
                      disabled={busyKey === `${m.id}:auto`}
                      onClick={() => handleUnload(m.id, "auto")}
                      title="Unload Auto model"
                    >
                      <Trash2 size={13} />
                    </button>
                  </>
                )}

                {m.downloaded && !cpuLoaded && (
                  <button
                    className="btn btn-sm"
                    disabled={busyKey === `${m.id}:cpu`}
                    onClick={() => handleLoad(m.id, "cpu")}
                  >
                    <Cpu size={13} />
                    {busyKey === `${m.id}:cpu` ? "Loading..." : "CPU"}
                  </button>
                )}

                {m.downloaded && cpuLoaded && (
                  <>
                    <button
                      className="btn btn-sm btn-success"
                      onClick={() => onSelectForLive(m.id, "cpu")}
                    >
                      Live CPU
                    </button>
                    <button
                      className="btn btn-sm btn-danger"
                      disabled={busyKey === `${m.id}:cpu`}
                      onClick={() => handleUnload(m.id, "cpu")}
                      title="Unload CPU model"
                    >
                      <Trash2 size={13} />
                    </button>
                  </>
                )}

                {m.downloaded && supportsCuda && !cudaLoaded && (
                  <button
                    className="btn btn-sm"
                    disabled={busyKey === `${m.id}:cuda`}
                    onClick={() => handleLoad(m.id, "cuda")}
                  >
                    <Zap size={13} />
                    {busyKey === `${m.id}:cuda` ? "Loading..." : "GPU"}
                  </button>
                )}

                {m.downloaded && cudaLoaded && (
                  <>
                    <button
                      className="btn btn-sm btn-success"
                      onClick={() => onSelectForLive(m.id, "cuda")}
                    >
                      Live GPU
                    </button>
                    <button
                      className="btn btn-sm btn-danger"
                      disabled={busyKey === `${m.id}:cuda`}
                      onClick={() => handleUnload(m.id, "cuda")}
                      title="Unload GPU model"
                    >
                      <Trash2 size={13} />
                    </button>
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
