/**
 * Hardware-native Mono Int16 little-endian PCM microphone capture via Web Audio AudioWorklet.
 * Enables WebRTC hardware DSP (echoCancellation, noiseSuppression, autoGainControl) by default,
 * downmixes multi-channel input cleanly to 1 mono channel, and transfers Int16 PCM frames with
 * exact stride alignment to the backend's stateful polyphase 16 kHz resampler.
 */

const WORKLET_CODE = `
class Pcm16MonoProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.chunkSamples = (options.processorOptions && options.processorOptions.chunkSamples) || 4800;
    this.buffer = [];
    this.channelsSeen = 1;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) return true;

    const numChannels = input.length;
    const frameLen = input[0].length;
    this.channelsSeen = numChannels;

    for (let i = 0; i < frameLen; i++) {
      let sum = 0;
      for (let ch = 0; ch < numChannels; ch++) {
        sum += input[ch][i] || 0;
      }
      const mono = Math.max(-1, Math.min(1, sum / numChannels));
      this.buffer.push(mono);
    }

    while (this.buffer.length >= this.chunkSamples) {
      const pcm16 = new Int16Array(this.chunkSamples);
      let sumSq = 0;
      for (let i = 0; i < this.chunkSamples; i++) {
        const s = Math.max(-1, Math.min(1, this.buffer[i]));
        sumSq += s * s;
        pcm16[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
      }
      this.buffer.splice(0, this.chunkSamples);
      const rms = Math.sqrt(sumSq / this.chunkSamples);
      this.port.postMessage(
        { pcm16Buffer: pcm16.buffer, rms, inputChannels: this.channelsSeen },
        [pcm16.buffer]
      );
    }
    return true;
  }
}
registerProcessor("pcm16-mono-processor", Pcm16MonoProcessor);
`;

export interface MicDeviceOption {
  deviceId: string;
  label: string;
}

export async function listAudioInputDevices(): Promise<MicDeviceOption[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((d) => d.kind === "audioinput")
    .map((d, idx) => ({
      deviceId: d.deviceId,
      label: d.label || `Microphone ${idx + 1} (${d.deviceId.slice(0, 6)})`,
    }));
}

export interface MicCaptureOptions {
  chunkMs?: number;
  deviceId?: string;
  disableProcessing?: boolean;
}

export interface MicCaptureCallbacks {
  onChunk: (pcm16Bytes: ArrayBuffer, rms: number, inputChannels: number) => void;
  onError?: (err: Error) => void;
}

export class MicCapture {
  private audioCtx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private muteGain: GainNode | null = null;
  private workletUrl: string | null = null;

  async start(
    callbacks: MicCaptureCallbacks,
    chunkMsOrOptions: number | MicCaptureOptions = 100
  ): Promise<{ trackLabel: string; sampleRate: number; channelCount: number; inputChannels: number }> {
    const opts: MicCaptureOptions =
      typeof chunkMsOrOptions === "number" ? { chunkMs: chunkMsOrOptions } : chunkMsOrOptions;
    const chunkMs = opts.chunkMs ?? 100;

    const processing = !opts.disableProcessing;
    const baseAudioConstraints: MediaTrackConstraints = {
      echoCancellation: processing,
      noiseSuppression: processing,
      autoGainControl: processing,
    };
    if (opts.deviceId && opts.deviceId !== "default") {
      baseAudioConstraints.deviceId = { exact: opts.deviceId };
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: baseAudioConstraints,
        video: false,
      });
    } catch {
      const fallbackConstraints: MediaTrackConstraints | boolean =
        opts.deviceId && opts.deviceId !== "default"
          ? { deviceId: { exact: opts.deviceId } }
          : true;
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: fallbackConstraints,
        video: false,
      });
    }

    const track = this.stream.getAudioTracks()[0];
    const trackLabel = track?.label || "Default Microphone";
    const settings = track?.getSettings ? track.getSettings() : {};

    this.audioCtx = new AudioContext();
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }

    if (!this.audioCtx.audioWorklet) {
      await this.stop();
      throw new Error("AudioWorklet is not supported in this browser context.");
    }

    const actualSampleRate = this.audioCtx.sampleRate;
    const inputChannels = settings.channelCount || 1;
    const chunkSamples = Math.max(256, Math.round((actualSampleRate * chunkMs) / 1000));

    this.sourceNode = this.audioCtx.createMediaStreamSource(this.stream);
    this.muteGain = this.audioCtx.createGain();
    this.muteGain.gain.value = 0;
    this.muteGain.connect(this.audioCtx.destination);

    const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
    this.workletUrl = URL.createObjectURL(blob);
    await this.audioCtx.audioWorklet.addModule(this.workletUrl);
    this.workletNode = new AudioWorkletNode(this.audioCtx, "pcm16-mono-processor", {
      processorOptions: { chunkSamples },
    });
    this.workletNode.port.onmessage = (ev) => {
      const { pcm16Buffer, rms, inputChannels: chCount } = ev.data as {
        pcm16Buffer: ArrayBuffer;
        rms: number;
        inputChannels: number;
      };
      callbacks.onChunk(pcm16Buffer, rms, chCount);
    };
    this.sourceNode.connect(this.workletNode);
    this.workletNode.connect(this.muteGain);

    // Output stream is ALWAYS downmixed to 1 mono channel inside the AudioWorklet
    return { trackLabel, sampleRate: actualSampleRate, channelCount: 1, inputChannels };
  }

  async stop(): Promise<void> {
    if (this.workletNode) {
      this.workletNode.disconnect();
      this.workletNode = null;
    }
    if (this.muteGain) {
      this.muteGain.disconnect();
      this.muteGain = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.audioCtx) {
      await this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    if (this.workletUrl) {
      URL.revokeObjectURL(this.workletUrl);
      this.workletUrl = null;
    }
  }
}

/** Encode mono Float32Array PCM samples to a 16-bit WAV Blob using the exact captured sampleRate. */
export function encodeFloat32ToWavBlob(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}
