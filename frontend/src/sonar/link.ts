import { MAX_MICS } from "./live";

/**
 * Audio-source and backend-link adapters.
 * WebSocket is the communication link to the Python SNN backend; real audio sources
 * (browser laptop/USB mic and future Pico USB array) feed that same
 * Python backend inference pipeline.
 */
export type LinkPhase = "connecting" | "open" | "retrying" | "closed";

export interface LinkHandlers {
  onMessage: (raw: unknown) => void;
  onPhase: (phase: LinkPhase, detail?: string) => void;
}

export interface DataSource {
  start(handlers: LinkHandlers): void;
  stop(): void;
}

export interface Transport {
  id: string;
  label: string;
  addressHint: string;
  available?: boolean;
  create(address: string, backendUrl?: string): DataSource;
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function parseBaudRate(raw: string): number {
  const n = Number.parseInt(raw.trim(), 10);
  return Number.isFinite(n) && n >= 300 && n <= 4_000_000 ? n : 115200;
}

export const PICO_STATUS_TEXT = "Hardware assembled; Pico integration/testing pending";

function wsToHttpOrigin(wsUrl: string): string | null {
  try {
    const u = new URL(wsUrl);
    const proto = u.protocol === "wss:" ? "https:" : "http:";
    return `${proto}//${u.host}`;
  } catch {
    return null;
  }
}

/**
 * Pico 2 W + 4 x INMP441 USB CDC serial array adapter.
 * Validates port/baud selection against the Python backend serial endpoints and reports
 * real port/connection errors or implementation status without simulating hardware.
 */
class PicoUsbSource implements DataSource {
  private port: string;
  private baudRate: number;
  private backendUrl: string;
  private stopped = false;
  private ws: WebSocket | null = null;

  constructor(target: string, backendUrl: string = "ws://localhost:8765") {
    const parts = target.split("|");
    if (parts.length >= 2) {
      this.port = (parts[0] ?? "").trim();
      this.baudRate = parseBaudRate(parts[1] ?? "115200");
    } else {
      this.port = "";
      this.baudRate = parseBaudRate(target);
    }
    this.backendUrl = backendUrl;
  }

  start(h: LinkHandlers): void {
    this.stopped = false;
    if (!this.port) {
      const msg = "NO SERIAL PORT SELECTED. SELECT A PORT OR CLICK SCAN.";
      h.onMessage({ type: "log", text: `PICO USB ARRAY: ${msg}` });
      h.onPhase("closed", msg);
      return;
    }
    const origin = wsToHttpOrigin(this.backendUrl);
    if (!origin) {
      const msg = "INVALID BACKEND ADDRESS FOR SERIAL PORT CONTROL.";
      h.onMessage({ type: "log", text: `PICO USB ARRAY: ${msg}` });
      h.onPhase("closed", msg);
      return;
    }
    h.onPhase("connecting", `${this.port} @ ${this.baudRate}`);
    void this.connectPort(origin, h);
  }

  private openStreamSocket(h: LinkHandlers): void {
    if (this.stopped) return;
    let ws: WebSocket;
    try {
      ws = new WebSocket(this.backendUrl);
    } catch {
      const errText = `BACKEND OFFLINE — CANNOT OPEN WEBSOCKET (${this.backendUrl})`;
      h.onMessage({ type: "log", text: `PICO USB ARRAY: ${errText}` });
      h.onPhase("closed", errText);
      return;
    }
    this.ws = ws;
    let opened = false;
    ws.onopen = () => {
      if (this.stopped) {
        ws.close();
        return;
      }
      opened = true;
      h.onPhase("open");
      h.onMessage({
        type: "status",
        audio_source: "pico_usb_cdc",
        device: `Pico 2 W USB Array (${this.port} @ ${this.baudRate})`,
        channels: 4,
        sample_rate: 16000,
        hardware_connected: true,
      });
    };
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") return;
      try {
        h.onMessage(JSON.parse(e.data));
      } catch {
        /* ignore malformed backend frames */
      }
    };
    ws.onerror = () => {
      if (!opened && !this.stopped) {
        h.onPhase("closed", "BACKEND WEBSOCKET ERROR FOR PICO STREAM");
      }
    };
    ws.onclose = () => {
      if (this.ws === ws) this.ws = null;
      if (this.stopped) return;
      h.onPhase("closed", opened ? "PICO BACKEND STREAM CLOSED" : "BACKEND WEBSOCKET OFFLINE");
    };
  }

  private async connectPort(origin: string, h: LinkHandlers): Promise<void> {
    try {
      const res = await fetch(`${origin}/api/serial/connect`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ port: this.port, baudrate: this.baudRate }),
      });
      if (this.stopped) return;
      const body = (await res.json().catch(() => ({}))) as {
        connected?: boolean;
        error?: string;
        code?: string;
        status_text?: string;
      };
      if (res.ok && body.connected) {
        this.openStreamSocket(h);
        return;
      }
      const errText = body.error || body.status_text || PICO_STATUS_TEXT;
      h.onMessage({ type: "log", text: `PICO USB ARRAY: ${errText}` });
      h.onPhase("closed", errText.toUpperCase());
    } catch {
      if (this.stopped) return;
      const errText = `SERIAL CONNECTION FAILED (${this.port} @ ${this.baudRate}) — BACKEND OFFLINE`;
      h.onMessage({ type: "log", text: `PICO USB ARRAY: ${errText}` });
      h.onPhase("closed", errText);
    }
  }

  stop(): void {
    this.stopped = true;
    try {
      this.ws?.close();
    } catch {
      /* ignore close errors */
    }
    this.ws = null;
    const origin = wsToHttpOrigin(this.backendUrl);
    if (origin) {
      void fetch(`${origin}/api/serial/disconnect`, { method: "POST" }).catch(() => undefined);
    }
  }
}

/**
 * Real laptop / USB microphone capture via Web Audio getUserMedia, streaming raw float32
 * PCM audio chunks over WebSocket into the Python backend SNN + machinery pipeline.
 */
class MicAudioSource implements DataSource {
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private srcNode: MediaStreamAudioSourceNode | null = null;
  private procNode: ScriptProcessorNode | null = null;
  private muteNode: GainNode | null = null;
  private ws: WebSocket | null = null;
  private stopped = false;

  constructor(
    private deviceId: string,
    private backendUrl: string = "ws://localhost:8765",
  ) {}

  start(h: LinkHandlers): void {
    this.stopped = false;
    if (!navigator.mediaDevices?.getUserMedia) {
      h.onPhase("closed", "MICROPHONE API UNSUPPORTED");
      return;
    }
    h.onPhase("connecting");
    void this.connect(h);
  }

  private async openStream(): Promise<MediaStream> {
    const rawPrefs: MediaTrackConstraints = {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      ...(this.deviceId ? { deviceId: { exact: this.deviceId } } : {}),
    };
    try {
      return await navigator.mediaDevices.getUserMedia({ audio: rawPrefs });
    } catch (err) {
      const name = err instanceof Error ? err.name : "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "NotFoundError") throw err;
      return navigator.mediaDevices.getUserMedia({
        audio: this.deviceId ? { deviceId: { exact: this.deviceId } } : true,
      });
    }
  }

  private openBackendSocket(h: LinkHandlers): Promise<WebSocket> {
    return new Promise((resolve, reject) => {
      let ws: WebSocket;
      try {
        ws = new WebSocket(this.backendUrl);
      } catch {
        reject(new Error("INVALID BACKEND WEBSOCKET ADDRESS"));
        return;
      }
      let settled = false;
      ws.onopen = () => {
        settled = true;
        resolve(ws);
      };
      ws.onerror = () => {
        if (!settled) {
          settled = true;
          reject(new Error("BACKEND OFFLINE — START PYTHON BACKEND FOR SNN CLASSIFICATION"));
        }
      };
      ws.onclose = () => {
        if (!settled) {
          settled = true;
          reject(new Error("BACKEND OFFLINE — START PYTHON BACKEND FOR SNN CLASSIFICATION"));
          return;
        }
        if (this.stopped) return;
        this.cleanup();
        h.onPhase("closed", "BACKEND WEBSOCKET CLOSED");
      };
      ws.onmessage = (e) => {
        if (typeof e.data !== "string") return;
        try {
          h.onMessage(JSON.parse(e.data));
        } catch {
          /* malformed frame ignored */
        }
      };
    });
  }

  private async connect(h: LinkHandlers): Promise<void> {
    try {
      const [stream, ws] = await Promise.all([this.openStream(), this.openBackendSocket(h)]);
      if (this.stopped) {
        stream.getTracks().forEach((t) => t.stop());
        ws.close();
        return;
      }
      this.stream = stream;
      this.ws = ws;

      const AudioCtx = window.AudioContext || (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) {
        this.cleanup();
        h.onPhase("closed", "WEB AUDIO UNSUPPORTED");
        return;
      }
      const ctx = new AudioCtx();
      this.ctx = ctx;
      if (ctx.state === "suspended") await ctx.resume();

      const src = ctx.createMediaStreamSource(stream);
      this.srcNode = src;
      const track = stream.getAudioTracks()[0];
      const channels = clamp(track?.getSettings().channelCount ?? src.channelCount ?? 1, 1, MAX_MICS);

      // Zero-gain sink keeps ScriptProcessor active across browsers without speaker feedback
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      const mute = ctx.createGain();
      mute.gain.value = 0;
      this.procNode = proc;
      this.muteNode = mute;

      if (track) {
        track.addEventListener("ended", () => {
          if (this.stopped) return;
          try {
            if (ws.readyState === WebSocket.OPEN) {
              ws.send(JSON.stringify({ type: "audio_source_error", reason: "MICROPHONE DISCONNECTED" }));
            }
          } catch {
            /* ignore */
          }
          this.cleanup();
          h.onPhase("closed", "MICROPHONE DISCONNECTED");
        });
      }

      ws.send(
        JSON.stringify({
          type: "audio_source_start",
          source: "browser_mic",
          device: track?.label || "Laptop / USB Mic",
          sample_rate: ctx.sampleRate,
          channels,
        }),
      );

      proc.onaudioprocess = (evt) => {
        if (this.stopped || ws.readyState !== WebSocket.OPEN) return;
        const ch0 = evt.inputBuffer.getChannelData(0);
        const pcmCopy = new Float32Array(ch0);
        ws.send(pcmCopy.buffer);
      };

      src.connect(proc);
      proc.connect(mute);
      mute.connect(ctx.destination);

      h.onPhase("open");
    } catch (err) {
      if (this.stopped) return;
      this.cleanup();
      const name = err instanceof Error ? err.name : "";
      const detail =
        name === "NotAllowedError" || name === "PermissionDeniedError"
          ? "MICROPHONE PERMISSION DENIED"
          : name === "NotFoundError"
            ? "MICROPHONE NOT FOUND"
            : err instanceof Error && err.message
              ? err.message
              : "MICROPHONE ERROR";
      h.onPhase("closed", detail);
    }
  }

  private cleanup(): void {
    if (this.procNode) {
      this.procNode.onaudioprocess = null;
      this.procNode.disconnect();
      this.procNode = null;
    }
    if (this.srcNode) {
      this.srcNode.disconnect();
      this.srcNode = null;
    }
    if (this.muteNode) {
      this.muteNode.disconnect();
      this.muteNode = null;
    }
    if (this.ws) {
      this.ws.onclose = null;
      try {
        if (this.ws.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({ type: "audio_source_stop" }));
        }
      } catch {
        /* ignore */
      }
      this.ws.close();
      this.ws = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.ctx) {
      void this.ctx.close().catch(() => undefined);
      this.ctx = null;
    }
  }

  stop(): void {
    this.stopped = true;
    this.cleanup();
  }
}

export const TRANSPORTS: Transport[] = [
  {
    id: "mic",
    label: "LAPTOP / USB MIC",
    addressHint: "ws://localhost:8765",
    available: true,
    create: (deviceId, backendUrl) => new MicAudioSource(deviceId, backendUrl || "ws://localhost:8765"),
  },
  {
    id: "serial",
    label: "PICO USB ARRAY",
    addressHint: "115200",
    available: true,
    create: (target, backendUrl) => new PicoUsbSource(target, backendUrl || "ws://localhost:8765"),
  },
];
