import { useEffect, useRef, useState } from "react";
import { ArrowRight, Check, Mic, MicOff, RefreshCw, Save, Sparkles, Volume2 } from "lucide-react";
import {
  listAudioInputDevices,
  MicCapture,
  type MicDeviceOption,
} from "../audio/micCapture";
import type {
  AccuracyMetrics,
  DeviceType,
  HardwareCapabilities,
  ModelInfo,
} from "../types";

interface Props {
  models: ModelInfo[];
  caps: HardwareCapabilities | null;
  selectedModelId: string;
  selectedDevice: DeviceType;
  onChangeModel: (modelId: string) => void;
  onChangeDevice: (device: DeviceType) => void;
  onDownload: (modelId: string) => Promise<void>;
  onRefreshModels: () => Promise<void>;
  onSendClipToCompare: (clipId: string, referenceText: string) => void;
  onSavedBenchmark: () => void;
}

interface WordToken {
  word: string;
  start_ms: number;
  end_ms: number;
}

interface LiveStats {
  ttftMs: number | null;
  lastPartialInferMs: number | null;
  avgPartialInferMs: number | null;
  finalLatencyMs: number | null;
  rtf: number | null;
  audioElapsedSec: number;
  avgCpuPercent: number | null;
  avgGpuPercent: number | null;
  peakRamMb: number | null;
  peakVramMb: number | null;
}

interface AudioDiag {
  rms: number;
  peak: number;
  zcr_hz: number;
  duration_sec: number;
}

export function LiveTestTab({
  models,
  caps,
  selectedModelId,
  selectedDevice,
  onChangeModel,
  onChangeDevice,
  onDownload,
  onRefreshModels,
  onSendClipToCompare,
  onSavedBenchmark,
}: Props) {
  const [recording, setRecording] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string>(
    "Select a native English streaming model and click Start Live Microphone."
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [finalText, setFinalText] = useState<string>("");
  const [partialText, setPartialText] = useState<string>("");
  const [partialWords, setPartialWords] = useState<WordToken[]>([]);
  const [rmsLevel, setRmsLevel] = useState<number>(0);
  const [vadActive, setVadActive] = useState<boolean>(false);
  const [actualDevice, setActualDevice] = useState<string>("");
  const [lastClipId, setLastClipId] = useState<string | null>(null);
  const [referenceText, setReferenceText] = useState<string>("");
  const [accuracy, setAccuracy] = useState<AccuracyMetrics | null>(null);
  const [savedNotice, setSavedNotice] = useState<boolean>(false);
  const [micDevices, setMicDevices] = useState<MicDeviceOption[]>([]);
  const [selectedMicId, setSelectedMicId] = useState<string>("default");
  const [activeMicLabel, setActiveMicLabel] = useState<string>("");
  const [disableProcessing, setDisableProcessing] = useState<boolean>(false);
  const [dualRefine, setDualRefine] = useState<boolean>(true);
  const [llmPolish, setLlmPolish] = useState<boolean>(false);
  const [ollamaInfo, setOllamaInfo] = useState<{ available: boolean; model: string | null }>({
    available: false,
    model: null,
  });
  const [refineBadge, setRefineBadge] = useState<string>("");
  const [audioDiag, setAudioDiag] = useState<AudioDiag | null>(null);

  const [stats, setStats] = useState<LiveStats>({
    ttftMs: null,
    lastPartialInferMs: null,
    avgPartialInferMs: null,
    finalLatencyMs: null,
    rtf: null,
    audioElapsedSec: 0,
    avgCpuPercent: null,
    avgGpuPercent: null,
    peakRamMb: null,
    peakVramMb: null,
  });

  const wsRef = useRef<WebSocket | null>(null);
  const micRef = useRef<MicCapture | null>(null);
  const wsReadyRef = useRef<boolean>(false);
  const partialLatenciesRef = useRef<number[]>([]);
  const timerRef = useRef<number | null>(null);
  const startTimeRef = useRef<number>(0);

  const selectedModel = models.find((m) => m.id === selectedModelId) || models[0];
  const supportsCuda =
    Boolean(selectedModel?.supported_devices.includes("cuda")) && Boolean(caps?.cuda_available);
  const refinerDownloaded = Boolean(
    models.find((m) => m.id === "faster-whisper-large-v3-turbo")?.downloaded
  );

  const refreshMicDevices = async () => {
    try {
      const list = await listAudioInputDevices();
      setMicDevices(list);
    } catch {
      // ignore if browser restricts enumerateDevices before permission
    }
  };

  useEffect(() => {
    if (!supportsCuda && selectedDevice === "cuda") {
      onChangeDevice("auto");
    }
  }, [supportsCuda, selectedDevice, onChangeDevice]);

  useEffect(() => {
    refreshMicDevices();
    fetch("/api/ollama/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setOllamaInfo({ available: Boolean(d.available), model: d.model || null });
      })
      .catch(() => {});

    navigator.mediaDevices?.addEventListener?.("devicechange", refreshMicDevices);
    return () => {
      navigator.mediaDevices?.removeEventListener?.("devicechange", refreshMicDevices);
      if (timerRef.current) window.clearInterval(timerRef.current);
      micRef.current?.stop();
      wsRef.current?.close();
    };
  }, []);

  const startRecording = async () => {
    if (!selectedModel) return;
    setErrorMsg(null);
    setSavedNotice(false);
    setAccuracy(null);
    setFinalText("");
    setPartialText("");
    setPartialWords([]);
    setRefineBadge("");
    setAudioDiag(null);
    setVadActive(false);
    setLastClipId(null);
    wsReadyRef.current = false;
    partialLatenciesRef.current = [];
    setStats({
      ttftMs: null,
      lastPartialInferMs: null,
      avgPartialInferMs: null,
      finalLatencyMs: null,
      rtf: null,
      audioElapsedSec: 0,
      avgCpuPercent: null,
      avgGpuPercent: null,
      peakRamMb: null,
      peakVramMb: null,
    });

    if (!selectedModel.downloaded) {
      setErrorMsg("Please download the selected model first before starting live transcription.");
      return;
    }

    // 1. Open microphone first so we know exact hardware sampleRate before opening WS
    const mic = new MicCapture();
    micRef.current = mic;
    let info: { trackLabel: string; sampleRate: number; channelCount: number; inputChannels: number };
    try {
      info = await mic.start(
        {
          onChunk: (pcm16Bytes, rms) => {
            setRmsLevel(Math.min(1, rms * 5));
            const wsCur = wsRef.current;
            if (wsReadyRef.current && wsCur && wsCur.readyState === WebSocket.OPEN) {
              wsCur.send(pcm16Bytes);
            }
          },
          onError: (err) => setErrorMsg(err.message),
        },
        {
          chunkMs: 100,
          deviceId: selectedMicId,
          disableProcessing,
        }
      );
      setActiveMicLabel(
        `${info.trackLabel} (${info.sampleRate} Hz, ${info.inputChannels}ch → 16 kHz Int16 mono)`
      );
      await refreshMicDevices();
    } catch (err) {
      setErrorMsg(`Microphone access failed: ${err instanceof Error ? err.message : String(err)}`);
      return;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl =
      `${proto}//${window.location.host}/ws/live` +
      `?model_id=${encodeURIComponent(selectedModel.id)}` +
      `&device=${encodeURIComponent(selectedDevice)}` +
      `&sample_rate=${info.sampleRate}` +
      `&channels=1` +
      `&pcm_format=s16le` +
      `&dual_refine=${dualRefine ? "true" : "false"}` +
      `&llm_polish=${llmPolish ? "true" : "false"}`;

    setStatusMsg(`Connecting & loading ${selectedModel.name}...`);
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onmessage = async (event) => {
      const data = JSON.parse(event.data);
      if (data.type === "status") {
        setStatusMsg(data.message);
      } else if (data.type === "ready") {
        wsReadyRef.current = true;
        setActualDevice(data.actual_device || selectedDevice);
        const modeDesc = data.dual_refine_active
          ? `Dual-Speed ChatGPT Mode (Live + ${data.refiner_device || "turbo"})`
          : "Native English Streaming";
        setStatusMsg(`Listening live (${modeDesc}, Silero VAD 0.45)...`);
        await onRefreshModels();
        startTimeRef.current = performance.now();
        setRecording(true);
        timerRef.current = window.setInterval(() => {
          setStats((prev) => ({
            ...prev,
            audioElapsedSec: (performance.now() - startTimeRef.current) / 1000,
          }));
        }, 100);
      } else if (data.type === "partial") {
        setPartialText(data.text || "");
        setPartialWords(Array.isArray(data.words) ? data.words : []);
        if (data.full_final_text) setFinalText(data.full_final_text);
        if (typeof data.vad_active === "boolean") setVadActive(data.vad_active);
        if (typeof data.inference_ms === "number" && data.inference_ms > 0) {
          partialLatenciesRef.current.push(data.inference_ms);
        }
        const avgP =
          partialLatenciesRef.current.length > 0
            ? partialLatenciesRef.current.reduce((a, b) => a + b, 0) /
              partialLatenciesRef.current.length
            : null;
        setStats((prev) => ({
          ...prev,
          ttftMs: data.ttft_ms ?? prev.ttftMs,
          lastPartialInferMs: data.inference_ms ?? prev.lastPartialInferMs,
          avgPartialInferMs: avgP !== null ? Number(avgP.toFixed(1)) : prev.avgPartialInferMs,
        }));
      } else if (data.type === "final") {
        setFinalText(data.full_final_text || data.text || "");
        setPartialText("");
        setPartialWords([]);
        if (data.refining) setRefineBadge("Refining turn with large-v3-turbo...");
      } else if (data.type === "turn_refined") {
        setFinalText(data.full_final_text || data.text || "");
        setPartialText("");
        setPartialWords([]);
        setRefineBadge(`Refined by ${data.refined_by} in ${data.refine_ms} ms`);
      } else if (data.type === "turn_polished") {
        setFinalText(data.full_final_text || data.text || "");
        setRefineBadge(`Polished by Ollama (${data.polished_by})`);
      } else if (data.type === "session_complete") {
        setFinalText(data.full_final_text || "");
        setPartialText("");
        setPartialWords([]);
        setVadActive(false);
        setLastClipId(data.clip_id || null);
        if (data.audio_diagnostics) setAudioDiag(data.audio_diagnostics);
        setStatusMsg("Session finished. 16 kHz mono PCM16 WAV ready for review.");
        setStats({
          ttftMs: data.ttft_ms ?? null,
          lastPartialInferMs: null,
          avgPartialInferMs: data.avg_partial_latency_ms ?? null,
          finalLatencyMs: data.final_latency_ms ?? null,
          rtf: data.rtf ?? null,
          audioElapsedSec: data.audio_duration_sec ?? 0,
          avgCpuPercent: data.avg_cpu_percent ?? null,
          avgGpuPercent: data.avg_gpu_percent ?? null,
          peakRamMb: data.peak_ram_mb ?? null,
          peakVramMb: data.peak_vram_mb ?? null,
        });
        ws.close();
      } else if (data.type === "error") {
        setErrorMsg(data.message || "WebSocket streaming error");
        setRecording(false);
        wsReadyRef.current = false;
        await micRef.current?.stop();
        micRef.current = null;
        ws.close();
      }
    };

    ws.onerror = async () => {
      setErrorMsg("WebSocket connection error. Is the Python backend running on port 8000?");
      setRecording(false);
      wsReadyRef.current = false;
      await micRef.current?.stop();
      micRef.current = null;
    };
  };

  const stopRecording = async () => {
    setRecording(false);
    setRmsLevel(0);
    setVadActive(false);
    wsReadyRef.current = false;
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    await micRef.current?.stop();
    micRef.current = null;

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      setStatusMsg("Flushing Silero VAD tail & finalizing refined transcript...");
      wsRef.current.send(JSON.stringify({ action: "stop" }));
    }
  };

  const evaluateReference = async () => {
    const combined = `${finalText} ${partialText}`.trim();
    if (!referenceText.trim()) return;
    const resp = await fetch("/api/accuracy/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reference_text: referenceText, hypothesis_text: combined }),
    });
    if (resp.ok) {
      setAccuracy(await resp.json());
    }
  };

  const saveLiveRun = async () => {
    if (!selectedModel) return;
    const combined = `${finalText} ${partialText}`.trim();
    const resp = await fetch("/api/benchmark/record-live", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: selectedModel.id,
        device: selectedDevice,
        transcript: combined,
        reference_text: referenceText,
        audio_duration_sec: stats.audioElapsedSec,
        ttft_ms: stats.ttftMs,
        avg_partial_latency_ms: stats.avgPartialInferMs,
        final_latency_ms: stats.finalLatencyMs,
        rtf: stats.rtf,
        avg_cpu_percent: stats.avgCpuPercent ?? 0,
        avg_gpu_percent: stats.avgGpuPercent,
        peak_ram_mb: stats.peakRamMb ?? 0,
        peak_vram_mb: stats.peakVramMb,
      }),
    });
    if (resp.ok) {
      setSavedNotice(true);
      onSavedBenchmark();
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div className="card">
        <div className="grid-3" style={{ alignItems: "end" }}>
          <div>
            <label style={{ display: "block", fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>
              English Streaming Model
            </label>
            <select
              className="select"
              disabled={recording}
              value={selectedModelId}
              onChange={(e) => onChangeModel(e.target.value)}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} [{m.streaming_type === "native" ? "Native" : "Chunked"}] ({m.role}){" "}
                  {m.downloaded ? "✓" : "(Download Required)"}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ display: "block", fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>
              Execution Hardware
            </label>
            <select
              className="select"
              disabled={recording}
              value={selectedDevice}
              onChange={(e) => onChangeDevice(e.target.value as DeviceType)}
            >
              <option value="auto">Auto (GPU if available, else CPU)</option>
              <option value="cpu">Force CPU</option>
              {supportsCuda && <option value="cuda">Force NVIDIA GPU (CUDA)</option>}
            </select>
          </div>

          <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
            {selectedModel && !selectedModel.downloaded ? (
              <button
                className="btn btn-primary"
                disabled={selectedModel.download_state?.status === "downloading" || !selectedModel.dependency_available}
                onClick={() => onDownload(selectedModel.id)}
              >
                {selectedModel.download_state?.status === "downloading"
                  ? `Downloading ${Math.round((selectedModel.download_state.progress || 0) * 100)}%`
                  : "Download Model First"}
              </button>
            ) : !recording ? (
              <button className="btn btn-primary" onClick={startRecording} disabled={!selectedModel?.dependency_available}>
                <Mic size={16} /> Start Live Microphone
              </button>
            ) : (
              <button className="btn btn-danger" onClick={stopRecording}>
                <MicOff size={16} /> Stop Microphone
              </button>
            )}
          </div>
        </div>

        <div className="grid-2" style={{ marginTop: 12, alignItems: "end" }}>
          <div>
            <label style={{ display: "block", fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>
              Microphone Input Device (System Mic or Bluetooth Earbuds)
            </label>
            <div style={{ display: "flex", gap: 8 }}>
              <select
                className="select"
                disabled={recording}
                value={selectedMicId}
                onChange={(e) => setSelectedMicId(e.target.value)}
              >
                <option value="default">System Default Microphone</option>
                {micDevices.map((d) => (
                  <option key={d.deviceId} value={d.deviceId}>
                    {d.label}
                  </option>
                ))}
              </select>
              <button
                className="btn btn-sm"
                type="button"
                disabled={recording}
                onClick={refreshMicDevices}
                title="Refresh microphone list"
              >
                <RefreshCw size={14} />
              </button>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6, paddingBottom: 2 }}>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 7, fontSize: "0.81rem", cursor: "pointer" }}>
              <input
                type="checkbox"
                disabled={recording || !refinerDownloaded}
                checked={dualRefine && refinerDownloaded}
                onChange={(e) => setDualRefine(e.target.checked)}
              />
              <span>
                <strong>ChatGPT-Style Dual-Speed Refinement</strong> (auto-refine each pause via{" "}
                <code>large-v3-turbo</code>)
              </span>
            </label>

            <div style={{ display: "flex", flexWrap: "wrap", gap: 12, alignItems: "center" }}>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 7, fontSize: "0.81rem", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  disabled={recording || !ollamaInfo.available}
                  checked={llmPolish && ollamaInfo.available}
                  onChange={(e) => setLlmPolish(e.target.checked)}
                />
                <span>
                  Ollama Post-Turn Polish{" "}
                  {ollamaInfo.available ? `(${ollamaInfo.model})` : "(offline)"}
                </span>
              </label>

              <label style={{ display: "inline-flex", alignItems: "center", gap: 7, fontSize: "0.81rem", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  disabled={recording}
                  checked={disableProcessing}
                  onChange={(e) => setDisableProcessing(e.target.checked)}
                />
                Raw mic (disable WebRTC DSP)
              </label>
            </div>
          </div>
        </div>

        {selectedModel && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 12, alignItems: "center" }}>
            <span className={`badge ${selectedModel.streaming_type === "native" ? "badge-native" : "badge-chunked"}`}>
              {selectedModel.streaming_type === "native"
                ? "Native Streaming (EN)"
                : "Chunk-Based Simulated (EN)"}
            </span>
            <span className="badge badge-license">{selectedModel.license}</span>
            {actualDevice && <span className="badge badge-ready">Device: {actualDevice}</span>}
            {activeMicLabel && (
              <span className="badge badge-muted" title={activeMicLabel}>
                {activeMicLabel}
              </span>
            )}
            {recording && (
              <span className={`badge ${vadActive ? "badge-native" : "badge-muted"}`}>
                Silero VAD (0.45): {vadActive ? "Speech" : "Silence"}
              </span>
            )}
            <span style={{ fontSize: "0.8rem", color: "var(--muted)" }}>{statusMsg}</span>
          </div>
        )}

        <div style={{ marginTop: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.76rem", color: "var(--muted)", marginBottom: 4 }}>
            <span>Microphone Input Level (Stateful 16 kHz + 80 Hz HPF + Silero VAD 0.45)</span>
            <span>Elapsed: {stats.audioElapsedSec.toFixed(1)}s</span>
          </div>
          <div className="vu-track">
            <div className="vu-fill" style={{ width: `${Math.round(rmsLevel * 100)}%` }} />
          </div>
        </div>

        {errorMsg && <div className="alert-error" style={{ marginTop: 12 }}>{errorMsg}</div>}
      </div>

      {/* Live Transcript Panel */}
      <div className="card">
        <div className="card-title">
          <span>Live Transcription Output</span>
          <div style={{ display: "flex", gap: 8, fontSize: "0.75rem", flexWrap: "wrap" }}>
            {refineBadge && (
              <span className="badge badge-native">
                <Sparkles size={11} /> {refineBadge}
              </span>
            )}
            <span className="badge badge-ready">Refined Final</span>
            <span className="badge badge-muted" style={{ color: "var(--accent)", borderColor: "rgba(56,189,248,0.4)" }}>
              Live Partial (in-progress)
            </span>
          </div>
        </div>

        <div className="transcript-box">
          {!finalText && !partialText ? (
            <span style={{ color: "var(--muted)", fontSize: "0.92rem" }}>
              {recording
                ? "Speak clearly into your microphone — partial words appear live and each pause auto-refines in place..."
                : "Transcribed speech will appear here with partial hypotheses in blue italic and stabilized/refined final turns in white."}
            </span>
          ) : (
            <>
              <span className="transcript-final">{finalText}</span>
              {finalText && partialText ? " " : ""}
              {partialText && <span className="transcript-partial">{partialText}</span>}
            </>
          )}
        </div>

        {partialWords.length > 0 && (
          <div style={{ marginTop: 10, display: "flex", flexWrap: "wrap", gap: 6 }}>
            {partialWords.slice(-12).map((w, idx) => (
              <span key={idx} className="badge badge-muted" style={{ fontSize: "0.71rem" }}>
                {w.word} ({w.start_ms}–{w.end_ms}ms)
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Latency & Resource Metrics */}
      <div className="grid-4">
        <div className="metric-box">
          <div className="metric-label">Time to First Text</div>
          <div className="metric-value">
            {stats.ttftMs !== null ? `${stats.ttftMs.toFixed(0)} ms` : "—"}
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Partial Update Latency</div>
          <div className="metric-value">
            {stats.lastPartialInferMs !== null
              ? `${stats.lastPartialInferMs.toFixed(1)} ms`
              : stats.avgPartialInferMs !== null
              ? `${stats.avgPartialInferMs.toFixed(1)} ms avg`
              : "—"}
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Final Flush Latency</div>
          <div className="metric-value">
            {stats.finalLatencyMs !== null ? `${stats.finalLatencyMs.toFixed(1)} ms` : "—"}
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Real-Time Factor (RTF)</div>
          <div className="metric-value">
            {stats.rtf !== null ? `${stats.rtf.toFixed(3)}x` : "—"}
          </div>
        </div>
      </div>

      {/* Post-Session Review & Accuracy Check */}
      {(finalText || lastClipId) && !recording && (
        <div className="card">
          <div className="card-title">
            <span>Post-Session Review & Accuracy Check (16 kHz Mono PCM)</span>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button className="btn btn-sm btn-success" onClick={saveLiveRun}>
                {savedNotice ? <Check size={14} /> : <Save size={14} />}
                {savedNotice ? "Saved to Table" : "Save Live Run"}
              </button>
              {lastClipId && (
                <button
                  className="btn btn-sm btn-primary"
                  onClick={() => onSendClipToCompare(lastClipId, referenceText)}
                >
                  Compare Same Audio Across Models <ArrowRight size={14} />
                </button>
              )}
            </div>
          </div>

          {audioDiag && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
              <span className="badge badge-muted">RMS: {audioDiag.rms}</span>
              <span className="badge badge-muted">Peak: {audioDiag.peak}</span>
              <span className="badge badge-muted">ZCR: {audioDiag.zcr_hz} Hz</span>
              <span className="badge badge-muted">Duration: {audioDiag.duration_sec}s</span>
            </div>
          )}

          {lastClipId && (
            <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
              <Volume2 size={16} color="#38bdf8" />
              <audio controls src={`/api/audio/${lastClipId}/wav`} style={{ height: 34, flex: 1 }} />
            </div>
          )}

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <label style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
              Reference Transcript (optional — paste exact spoken text to compute WER & CER)
            </label>
            <div style={{ display: "flex", gap: 10 }}>
              <textarea
                className="textarea"
                rows={2}
                placeholder="Type or paste what you actually said..."
                value={referenceText}
                onChange={(e) => setReferenceText(e.target.value)}
              />
              <button
                className="btn btn-primary"
                disabled={!referenceText.trim()}
                onClick={evaluateReference}
              >
                Compute WER
              </button>
            </div>
          </div>

          {accuracy && accuracy.wer !== null && (
            <div style={{ marginTop: 12, display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
                <span className="badge badge-ready">WER: {(accuracy.wer * 100).toFixed(2)}%</span>
                <span className="badge badge-ready">
                  CER: {accuracy.cer !== null ? `${(accuracy.cer * 100).toFixed(2)}%` : "—"}
                </span>
                <span className="badge badge-muted">Hits: {accuracy.hits}</span>
                <span className="badge badge-chunked">Substitutions: {accuracy.substitutions}</span>
                <span className="badge badge-error">Deletions: {accuracy.deletions}</span>
                <span className="badge badge-license">Insertions: {accuracy.insertions}</span>
              </div>
              <div>
                {accuracy.alignment.map((tok, i) => (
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
      )}
    </div>
  );
}
