import { useCallback, useEffect, useState } from "react";
import { Activity, BarChart3, Boxes, GitCompare, Mic } from "lucide-react";
import { CompareTab } from "./components/CompareTab";
import { HardwareMonitor } from "./components/HardwareMonitor";
import { LiveTestTab } from "./components/LiveTestTab";
import { ModelPanel } from "./components/ModelPanel";
import { PerfTab } from "./components/PerfTab";
import type {
  BenchmarkRun,
  DeviceType,
  HardwareCapabilities,
  HardwareSnapshot,
  ModelInfo,
} from "./types";

type TabKey = "live" | "models" | "compare" | "perf";

export function App() {
  const [activeTab, setActiveTab] = useState<TabKey>("live");
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [caps, setCaps] = useState<HardwareCapabilities | null>(null);
  const [snap, setSnap] = useState<HardwareSnapshot | null>(null);
  const [history, setHistory] = useState<BenchmarkRun[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>("nemotron-en-0.6b-160ms");
  const [selectedDevice, setSelectedDevice] = useState<DeviceType>("auto");
  const [compareClipId, setCompareClipId] = useState<string | null>(null);
  const [compareRefText, setCompareRefText] = useState<string>("");
  const [backendError, setBackendError] = useState<string | null>(null);

  const fetchModels = useCallback(async () => {
    try {
      const r = await fetch("/api/models");
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      setModels(data.models || []);
      setBackendError(null);
    } catch {
      setBackendError("Cannot reach Python backend on /api. Make sure uvicorn is running on port 8000.");
    }
  }, []);

  const fetchHardware = useCallback(async () => {
    try {
      const r = await fetch("/api/hardware");
      if (!r.ok) return;
      const data = await r.json();
      setCaps(data.capabilities);
      setSnap(data.snapshot);
    } catch {
      // ignore transient poll errors
    }
  }, []);

  const fetchHistory = useCallback(async () => {
    try {
      const r = await fetch("/api/benchmark/history");
      if (!r.ok) return;
      const data = await r.json();
      setHistory(data.runs || []);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    fetchModels();
    fetchHardware();
    fetchHistory();
    const hwTimer = window.setInterval(fetchHardware, 1500);
    return () => window.clearInterval(hwTimer);
  }, [fetchModels, fetchHardware, fetchHistory]);

  // Poll model status faster while any model is downloading
  useEffect(() => {
    const anyDownloading = models.some((m) => m.download_state?.status === "downloading");
    if (!anyDownloading) return;
    const t = window.setInterval(fetchModels, 900);
    return () => window.clearInterval(t);
  }, [models, fetchModels]);

  const handleDownload = async (modelId: string) => {
    const r = await fetch(`/api/models/${encodeURIComponent(modelId)}/download`, {
      method: "POST",
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({ detail: "Download failed" }));
      alert(err.detail || "Download failed");
    }
    await fetchModels();
  };

  const handleLoad = async (modelId: string, device: DeviceType) => {
    const r = await fetch("/api/models/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, device }),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({ detail: "Load failed" }));
      throw new Error(err.detail || "Failed to load model");
    }
    await fetchModels();
  };

  const handleUnload = async (modelId: string, device: DeviceType) => {
    await fetch("/api/models/unload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, device }),
    });
    await fetchModels();
  };

  const handleSelectForLive = (modelId: string, device: DeviceType) => {
    setSelectedModelId(modelId);
    setSelectedDevice(device);
    setActiveTab("live");
  };

  const handleSendClipToCompare = (clipId: string, referenceText: string) => {
    setCompareClipId(clipId);
    setCompareRefText(referenceText);
    setActiveTab("compare");
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>
            <Activity size={22} color="#38bdf8" />
            Open-Source Real-Time STT Benchmark Lab
          </h1>
          <p>
            100% Local Native English Streaming STT · Auto GPU/CPU · Polyphase 16 kHz + Silero VAD
          </p>
        </div>
        <HardwareMonitor caps={caps} snap={snap} />
      </header>

      {backendError && (
        <div className="alert-error" style={{ marginBottom: 16 }}>
          {backendError}
        </div>
      )}

      <nav className="tabs">
        <button
          className={`tab-btn ${activeTab === "live" ? "active" : ""}`}
          onClick={() => setActiveTab("live")}
        >
          <Mic size={16} /> Live Microphone Test
        </button>
        <button
          className={`tab-btn ${activeTab === "compare" ? "active" : ""}`}
          onClick={() => setActiveTab("compare")}
        >
          <GitCompare size={16} /> Same Audio & Accuracy (WER)
        </button>
        <button
          className={`tab-btn ${activeTab === "perf" ? "active" : ""}`}
          onClick={() => setActiveTab("perf")}
        >
          <BarChart3 size={16} /> Performance & Comparison Table ({history.length})
        </button>
        <button
          className={`tab-btn ${activeTab === "models" ? "active" : ""}`}
          onClick={() => setActiveTab("models")}
        >
          <Boxes size={16} /> Model Catalog ({models.filter((m) => m.downloaded).length}/{models.length})
        </button>
      </nav>

      {activeTab === "live" && (
        <LiveTestTab
          models={models}
          caps={caps}
          selectedModelId={selectedModelId}
          selectedDevice={selectedDevice}
          onChangeModel={setSelectedModelId}
          onChangeDevice={setSelectedDevice}
          onDownload={handleDownload}
          onRefreshModels={fetchModels}
          onSendClipToCompare={handleSendClipToCompare}
          onSavedBenchmark={fetchHistory}
        />
      )}

      {activeTab === "compare" && (
        <CompareTab
          models={models}
          caps={caps}
          activeClipId={compareClipId}
          initialReference={compareRefText}
          onClipCreated={(cid) => setCompareClipId(cid)}
          onBenchmarkComplete={fetchHistory}
        />
      )}

      {activeTab === "perf" && (
        <PerfTab
          models={models}
          caps={caps}
          history={history}
          onRefreshHistory={fetchHistory}
        />
      )}

      {activeTab === "models" && (
        <ModelPanel
          models={models}
          caps={caps}
          selectedModelId={selectedModelId}
          onSelectForLive={handleSelectForLive}
          onDownload={handleDownload}
          onLoad={handleLoad}
          onUnload={handleUnload}
        />
      )}
    </div>
  );
}

export default App;
