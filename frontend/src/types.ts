export type StreamingType = "native" | "chunked";
export type DeviceType = "auto" | "cpu" | "cuda";

export interface LoadedInstance {
  device: DeviceType;
  actual_device: string;
  load_time_ms: number;
  model_size_mb: number;
  ram_delta_mb: number;
  vram_delta_mb: number;
}

export interface DownloadState {
  status: "downloading" | "completed" | "failed";
  progress: number;
  message: string;
  error: string | null;
}

export interface ModelInfo {
  id: string;
  name: string;
  family: string;
  engine: string;
  streaming_type: StreamingType;
  role: string;
  language: string;
  streaming_description: string;
  license: string;
  license_url: string;
  source_repo: string;
  size_mb_approx: number;
  supported_devices: ("cpu" | "cuda")[];
  default_chunk_ms: number;
  notes: string;
  dependency_available: boolean;
  dependency_info: string;
  downloaded: boolean;
  disk_size_mb: number | null;
  loaded_instances: LoadedInstance[];
  download_state: DownloadState | null;
}

export interface HardwareCapabilities {
  platform: string;
  platform_release: string;
  architecture: string;
  cpu_model: string;
  cpu_cores_physical: number;
  cpu_cores_logical: number;
  ram_total_mb: number;
  gpu_available: boolean;
  cuda_available: boolean;
  gpu_name: string | null;
  vram_total_mb: number | null;
}

export interface HardwareSnapshot {
  timestamp: number;
  cpu_percent: number;
  ram_used_mb: number;
  ram_total_mb: number;
  ram_percent: number;
  process_ram_mb: number;
  gpu_available: boolean;
  gpu_name: string | null;
  gpu_util_percent: number | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
}

export interface AlignmentOp {
  op: "equal" | "substitute" | "delete" | "insert";
  ref: string;
  hyp: string;
}

export interface AccuracyMetrics {
  wer: number | null;
  cer: number | null;
  substitutions: number;
  deletions: number;
  insertions: number;
  hits: number;
  ref_words: number;
  hyp_words: number;
  ref_normalized: string;
  hyp_normalized: string;
  alignment: AlignmentOp[];
}

export interface BenchmarkMetrics {
  wer: number | null;
  cer: number | null;
  time_to_first_text_ms: number | null;
  avg_partial_latency_ms: number | null;
  p95_partial_latency_ms: number | null;
  final_latency_ms: number | null;
  total_processing_ms: number | null;
  rtf: number | null;
  throughput_x: number | null;
  words_per_sec: number | null;
  avg_cpu_percent: number;
  avg_gpu_percent: number | null;
  peak_ram_mb: number;
  peak_vram_mb: number | null;
  model_size_mb: number;
  load_time_ms: number | null;
}

export interface BenchmarkRun {
  run_id: string;
  timestamp: number;
  mode: "benchmark" | "live_mic";
  model_id: string;
  model_name: string;
  family: string;
  engine: string;
  license: string;
  streaming_type: StreamingType;
  requested_device: DeviceType;
  actual_device: string;
  auto_loaded: boolean;
  audio_name: string;
  audio_duration_sec: number;
  transcript: string;
  reference_text: string | null;
  accuracy: AccuracyMetrics | null;
  metrics: BenchmarkMetrics;
}

export interface AudioClipMeta {
  clip_id: string;
  name: string;
  source: string;
  duration_sec: number;
  created_at?: number;
}
