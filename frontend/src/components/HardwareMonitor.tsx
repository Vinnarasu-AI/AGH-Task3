import { Cpu, HardDrive, Monitor } from "lucide-react";
import type { HardwareCapabilities, HardwareSnapshot } from "../types";

interface Props {
  caps: HardwareCapabilities | null;
  snap: HardwareSnapshot | null;
}

export function HardwareMonitor({ caps, snap }: Props) {
  return (
    <div className="hw-strip">
      <div className="hw-pill" title={caps?.cpu_model || "CPU"}>
        <Cpu size={15} color="#38bdf8" />
        <span className="label">CPU</span>
        <strong>{snap ? `${snap.cpu_percent.toFixed(1)}%` : "—"}</strong>
        {caps && (
          <span className="label">
            ({caps.cpu_cores_physical}C/{caps.cpu_cores_logical}T)
          </span>
        )}
      </div>

      <div className="hw-pill">
        <HardDrive size={15} color="#34d399" />
        <span className="label">RAM</span>
        <strong>
          {snap
            ? `${(snap.ram_used_mb / 1024).toFixed(1)} / ${(snap.ram_total_mb / 1024).toFixed(1)} GB`
            : "—"}
        </strong>
        {snap && <span className="label">(Proc {snap.process_ram_mb.toFixed(0)} MB)</span>}
      </div>

      <div className="hw-pill">
        <Monitor size={15} color={caps?.gpu_available ? "#a78bfa" : "#93a1ba"} />
        <span className="label">GPU</span>
        {caps?.gpu_available ? (
          <>
            <strong>
              {snap?.gpu_util_percent !== null && snap?.gpu_util_percent !== undefined
                ? `${snap.gpu_util_percent.toFixed(0)}%`
                : "Ready"}
            </strong>
            <span className="label">
              VRAM{" "}
              {snap?.vram_used_mb !== null && snap?.vram_used_mb !== undefined
                ? `${snap.vram_used_mb.toFixed(0)} / ${(snap.vram_total_mb || 0).toFixed(0)} MB`
                : `${(caps.vram_total_mb || 0).toFixed(0)} MB`}
            </span>
          </>
        ) : (
          <span className="label">CPU-only mode</span>
        )}
      </div>
    </div>
  );
}
