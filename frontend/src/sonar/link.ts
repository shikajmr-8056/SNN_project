import { MAX_MICS } from "./live";

/**
 * Transport-agnostic data link. The app only needs parsed JSON messages (see types.ts), so the
 * physical route (WebSocket, Web Serial, Web Audio mic, ...) is an adapter chosen at runtime.
 * To add one: implement DataSource and register it in TRANSPORTS.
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
  create(address: string): DataSource;
}

interface WebSerialPortInfo {
  usbVendorId?: number;
  usbProductId?: number;
}

interface WebSerialPort {
  readable: ReadableStream<Uint8Array> | null;
  open(options: { baudRate: number }): Promise<void>;
  close(): Promise<void>;
  getInfo?(): WebSerialPortInfo;
}

interface WebSerial {
  requestPort(): Promise<WebSerialPort>;
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function parseBaudRate(raw: string): number {
  const n = Number.parseInt(raw.trim(), 10);
  return Number.isFinite(n) && n >= 300 && n <= 4_000_000 ? n : 115200;
}

/** Newline-free JSON text frames over a WebSocket, with automatic reconnect. */
class WebSocketSource implements DataSource {
  private ws: WebSocket | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private stopped = false;
  constructor(private url: string) {}

  start(h: LinkHandlers): void {
    this.stopped = false;
    const open = () => {
      if (this.stopped) return;
      h.onPhase("connecting");
      let ws: WebSocket;
      try {
        ws = new WebSocket(this.url);
      } catch {
        h.onPhase("closed", "INVALID ADDRESS");
        return;
      }
      this.ws = ws;
      ws.onopen = () => h.onPhase("open");
      ws.onmessage = (e) => {
        if (typeof e.data !== "string") return;
        try {
          h.onMessage(JSON.parse(e.data));
        } catch {
          /* malformed frame: ignored, never invented */
        }
      };
      ws.onclose = () => {
        if (this.stopped) return;
        h.onPhase("retrying", "RETRYING");
        this.timer = setTimeout(open, 2000);
      };
    };
    open();
  }

  stop(): void {
    this.stopped = true;
    if (this.timer) clearTimeout(this.timer);
    if (this.ws) {
      this.ws.onclose = null;
      this.ws.close();
    }
    this.ws = null;
  }
}

/**
 * Direct USB CDC serial connection via Web Serial API (e.g. Raspberry Pi Pico 2 W over USB).
 * Expects newline-delimited JSON matching docs/telemetry-protocol.md; non-JSON lines are shown
 * in the system terminal so board boot/debug prints remain visible.
 */
class UsbSerialSource implements DataSource {
  private port: WebSerialPort | null = null;
  private reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  private stopped = false;
  private baudRate: number;

  constructor(baudRaw: string) {
    this.baudRate = parseBaudRate(baudRaw);
  }

  start(h: LinkHandlers): void {
    this.stopped = false;
    const serial = (navigator as Navigator & { serial?: WebSerial }).serial;
    if (!serial) {
      h.onPhase("closed", "WEB SERIAL UNSUPPORTED (USE CHROME OR EDGE)");
      return;
    }
    h.onPhase("connecting");
    void this.connect(serial, h);
  }

  private async connect(serial: WebSerial, h: LinkHandlers): Promise<void> {
    try {
      const port = await serial.requestPort();
      if (this.stopped) return;
      this.port = port;
      await port.open({ baudRate: this.baudRate });
      if (this.stopped) {
        await port.close().catch(() => undefined);
        return;
      }

      const info = port.getInfo?.();
      const vidPid =
        info?.usbVendorId != null && info?.usbProductId != null
          ? `${info.usbVendorId.toString(16).padStart(4, "0").toUpperCase()}:${info.usbProductId.toString(16).padStart(4, "0").toUpperCase()}`
          : null;

      h.onPhase("open");
      h.onMessage({
        type: "status",
        device: vidPid ? `USB SERIAL (${vidPid})` : "USB SERIAL DEVICE",
        model: `USB CDC @ ${this.baudRate} BAUD`,
      });

      await this.readLoop(port, h);
      if (!this.stopped) {
        await this.cleanup();
        h.onPhase("closed", "USB SERIAL DISCONNECTED");
      }
    } catch (err) {
      if (this.stopped) return;
      await this.cleanup();
      const name = err instanceof Error ? err.name : "";
      const detail =
        name === "NotFoundError" || name === "AbortError"
          ? "NO USB PORT SELECTED"
          : name === "InvalidStateError" || name === "NetworkError"
            ? "USB PORT BUSY OR FAILED TO OPEN"
            : "USB SERIAL ERROR";
      h.onPhase("closed", detail);
    }
  }

  private async readLoop(port: WebSerialPort, h: LinkHandlers): Promise<void> {
    if (!port.readable) return;
    const reader = port.readable.getReader();
    this.reader = reader;
    const decoder = new TextDecoder("utf-8", { fatal: false });
    let buffer = "";

    while (!this.stopped) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value) continue;
      buffer += decoder.decode(value, { stream: true });
      let nl = buffer.indexOf("\n");
      while (nl !== -1) {
        const line = buffer.slice(0, nl).replace(/\r$/, "").trim();
        buffer = buffer.slice(nl + 1);
        if (line) this.dispatchLine(line, h);
        nl = buffer.indexOf("\n");
      }
    }
    const tail = (buffer + decoder.decode()).replace(/\r$/, "").trim();
    if (tail && !this.stopped) this.dispatchLine(tail, h);
  }

  private dispatchLine(line: string, h: LinkHandlers): void {
    if (line.startsWith("{") && line.endsWith("}")) {
      try {
        h.onMessage(JSON.parse(line));
        return;
      } catch {
        /* fall through and show malformed JSON line as terminal text */
      }
    }
    h.onMessage({ type: "log", text: line });
  }

  private async cleanup(): Promise<void> {
    const reader = this.reader;
    const port = this.port;
    this.reader = null;
    this.port = null;
    if (reader) {
      await reader.cancel().catch(() => undefined);
      try {
        reader.releaseLock();
      } catch {
        /* already released */
      }
    }
    if (port) await port.close().catch(() => undefined);
  }

  stop(): void {
    this.stopped = true;
    void this.cleanup();
  }
}

/**
 * Direct audio capture via Web Audio API for a laptop microphone or USB audio interface.
 * Produces real-time waveform, spectrum, RMS level, and per-channel mic meters without
 * inventing SNN classification or direction-of-arrival estimates.
 */
class MicAudioSource implements DataSource {
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  private stopped = false;

  constructor(private deviceId: string) {}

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

  private async connect(h: LinkHandlers): Promise<void> {
    try {
      const stream = await this.openStream();
      if (this.stopped) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      this.stream = stream;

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
      const track = stream.getAudioTracks()[0];
      const channels = clamp(track?.getSettings().channelCount ?? src.channelCount ?? 1, 1, MAX_MICS);

      const main = ctx.createAnalyser();
      main.fftSize = 1024;
      main.smoothingTimeConstant = 0.45;
      src.connect(main);

      const splitter = ctx.createChannelSplitter(channels);
      src.connect(splitter);
      const chAnalysers: AnalyserNode[] = [];
      for (let i = 0; i < channels; i++) {
        const a = ctx.createAnalyser();
        a.fftSize = 256;
        splitter.connect(a, i);
        chAnalysers.push(a);
      }

      if (track) {
        track.addEventListener("ended", () => {
          if (this.stopped) return;
          this.cleanup();
          h.onPhase("closed", "MICROPHONE DISCONNECTED");
        });
      }

      h.onPhase("open");
      h.onMessage({
        type: "status",
        device: track?.label || "MICROPHONE INPUT",
        channels,
        sample_rate: ctx.sampleRate,
        model: "DIRECT AUDIO (NO SNN)",
      });
      h.onMessage({ type: "log", text: "DIRECT AUDIO INPUT ACTIVE (TELEMETRY ONLY - NO SNN CLASSIFIER)." });

      const tdBuf = new Float32Array(main.fftSize);
      const freqBuf = new Uint8Array(main.frequencyBinCount);
      const chBuf = new Float32Array(256);
      const binHz = ctx.sampleRate / main.fftSize;

      this.timer = setInterval(() => {
        if (this.stopped) return;
        main.getFloatTimeDomainData(tdBuf);
        main.getByteFrequencyData(freqBuf);

        let sumSq = 0;
        for (let i = 0; i < tdBuf.length; i++) {
          const v = tdBuf[i] ?? 0;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / tdBuf.length);
        const db = 20 * Math.log10(Math.max(rms, 1e-5));
        const level = clamp((db + 60) / 60, 0, 1);

        const waveform: number[] = [];
        const step = Math.max(1, Math.floor(tdBuf.length / 256));
        for (let i = 0; i < 256; i++) waveform.push(clamp(tdBuf[i * step] ?? 0, -1, 1));

        const bins = 64;
        const specStep = Math.max(1, Math.floor(freqBuf.length / bins));
        const spectrum: number[] = [];
        let maxMag = 0;
        let maxIdx = 0;
        let weightedHz = 0;
        let totalMag = 0;
        for (let i = 0; i < bins; i++) {
          let sum = 0;
          for (let j = 0; j < specStep; j++) {
            const idx = i * specStep + j;
            const mag = (freqBuf[idx] ?? 0) / 255;
            sum += mag;
            if (idx > 0 && mag > maxMag) {
              maxMag = mag;
              maxIdx = idx;
            }
            if (idx > 0) {
              weightedHz += idx * binHz * mag;
              totalMag += mag;
            }
          }
          spectrum.push(clamp(sum / specStep, 0, 1));
        }

        const mics = chAnalysers.map((a) => {
          a.getFloatTimeDomainData(chBuf);
          let chSq = 0;
          for (let i = 0; i < chBuf.length; i++) {
            const v = chBuf[i] ?? 0;
            chSq += v * v;
          }
          const chDb = 20 * Math.log10(Math.max(Math.sqrt(chSq / chBuf.length), 1e-5));
          return clamp((chDb + 60) / 60, 0, 1);
        });

        const audible = db > -55;
        h.onMessage({
          type: "telemetry",
          level,
          db,
          spectrum,
          waveform,
          mics,
          peak_hz: audible && maxMag > 0.02 ? maxIdx * binHz : null,
          centroid_hz: audible && totalMag > 0 ? weightedHz / totalMag : null,
          snr_db: null,
        });
      }, 33);
    } catch (err) {
      if (this.stopped) return;
      this.cleanup();
      const name = err instanceof Error ? err.name : "";
      const detail =
        name === "NotAllowedError" || name === "PermissionDeniedError"
          ? "MICROPHONE PERMISSION DENIED"
          : name === "NotFoundError"
            ? "MICROPHONE NOT FOUND"
            : "MICROPHONE ERROR";
      h.onPhase("closed", detail);
    }
  }

  private cleanup(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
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
    id: "websocket",
    label: "WEBSOCKET",
    addressHint: "ws://localhost:8765",
    create: (address) => new WebSocketSource(address),
  },
  {
    id: "serial",
    label: "USB SERIAL",
    addressHint: "115200",
    create: (baud) => new UsbSerialSource(baud),
  },
  {
    id: "mic",
    label: "LAPTOP / USB MIC",
    addressHint: "",
    create: (deviceId) => new MicAudioSource(deviceId),
  },
];
