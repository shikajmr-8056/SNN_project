import { useSyncExternalStore } from "react";
import { applyDetection, DEFAULT_RULES, EMPTY_TRACKER, type Alert, type AlertRules, type Tracker } from "./alerts";
import { applyFrontOffset, directionLabel, formatAzimuth } from "./angles";
import { CATEGORY_META } from "./categories";
import { TRANSPORTS, type DataSource, type LinkPhase } from "./link";
import { live, resetLive, MAX_MICS } from "./live";
import { isThemeId, type ThemeId } from "./themes";
import { backendMessage, type Category, type Detection, type MonitoringMode } from "./types";

export type LinkState = "offline" | "connecting" | "live";

export interface Settings {
  transport: string;
  address: string;
  serialPort: string;
  serialBaud: number;
  micDeviceId: string;
  monitoringMode: MonitoringMode;
  machineType: string;
  /** Degrees added to backend azimuths so 0° matches the physical front. */
  frontOffset: number;
  sensitivity: number;
  /** 0 = off. A reported confidence below this relabels the class as unknown. */
  unknownBelow: number;
  lowLocThreshold: number;
  staleSec: number;
  idleMotion: boolean;
  showHistory: boolean;
  theme: ThemeId;
  rules: AlertRules;
}

export interface Metrics {
  level: number;
  db: number | null;
  peakHz: number | null;
  centroidHz: number | null;
  snrDb: number | null;
}

export interface DeviceStatus {
  audioSource: string | null;
  device: string | null;
  channels: number | null;
  sampleRate: number | null;
  model: string | null;
  latencyMs: number | null;
  firmware: string | null;
  hardwareConnected: boolean | null;
  modelReady: boolean | null;
  monitoringMode: MonitoringMode | null;
  supportedMachineTypes: string[];
  machineProfiles: Record<string, string>;
  machineType: string | null;
  usbDiagnostics?: {
    port: string | null;
    baudrate: number | null;
    sampleRate: number | null;
    channels: number | null;
    packetsOk: number;
    bytesOk: number;
    crcErrors: number;
    syncLosses: number;
    droppedPackets: number;
  } | null;
}

export interface TermLine {
  id: number;
  text: string;
  kind: "sys" | "cmd" | "evt";
}

export type DetailModal =
  | { kind: "live"; detection: Detection; alertId: string | null }
  | { kind: "alert"; alert: Alert };

export interface SonarState {
  link: LinkState;
  linkDetail: string;
  hasTelemetry: boolean;
  detection: Detection | null;
  metrics: Metrics | null;
  status: DeviceStatus | null;
  tracker: Tracker;
  terminal: TermLine[];
  settings: Settings;
  panelsHidden: boolean;
  detailId: string | null;
  detailModal: DetailModal | null;
}

const DEFAULT_SETTINGS: Settings = {
  transport: "mic",
  address: "ws://localhost:8765",
  serialPort: "",
  serialBaud: 115200,
  micDeviceId: "",
  monitoringMode: "alarm_siren",
  machineType: "pump",
  frontOffset: 0,
  sensitivity: 1,
  unknownBelow: 0,
  lowLocThreshold: 0.28,
  staleSec: 2,
  idleMotion: true,
  showHistory: true,
  theme: "red",
  rules: DEFAULT_RULES,
};

let state: SonarState = {
  link: "offline",
  linkDetail: "",
  hasTelemetry: false,
  detection: null,
  metrics: null,
  status: null,
  tracker: EMPTY_TRACKER,
  terminal: [],
  settings: DEFAULT_SETTINGS,
  panelsHidden: false,
  detailId: null,
  detailModal: null,
};

const listeners = new Set<() => void>();
const subscribe = (fn: () => void) => {
  listeners.add(fn);
  return () => listeners.delete(fn);
};
function set(patch: Partial<SonarState>): void {
  state = { ...state, ...patch };
  listeners.forEach((fn) => fn());
}
export const getState = (): SonarState => state;
export function useSonar<T>(sel: (s: SonarState) => T): T {
  return useSyncExternalStore(
    subscribe,
    () => sel(state),
    () => sel(state),
  );
}

let termSeq = 0;
export function log(text: string, kind: TermLine["kind"] = "sys"): void {
  set({ terminal: [...state.terminal, { id: ++termSeq, text, kind }].slice(-80) });
}

// ---- settings -------------------------------------------------------------------------------

const STORAGE_KEY = "sonar.settings.v1";
function syncLive(): void {
  live.sensitivity = state.settings.sensitivity;
  live.staleMs = state.settings.staleSec * 1000;
}
export function updateSettings(patch: Partial<Settings>): void {
  set({ settings: { ...state.settings, ...patch } });
  syncLive();
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.settings));
  } catch {
    /* storage unavailable */
  }
}
export function updateRules(fn: (r: AlertRules) => AlertRules): void {
  updateSettings({ rules: fn(state.settings.rules) });
}

// ---- ingest ---------------------------------------------------------------------------------

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
function resampleInto(src: number[], dst: Float32Array, lo: number, hi: number): void {
  const n = dst.length;
  const m = src.length;
  for (let i = 0; i < n; i++) {
    const a = Math.floor((i * m) / n);
    const b = Math.max(a + 1, Math.floor(((i + 1) * m) / n));
    let s = 0;
    for (let j = a; j < b; j++) s += src[j] ?? 0;
    dst[i] = clamp(s / (b - a), lo, hi);
  }
}

let metricsAt = 0;
let detectionAt = -1e9;
let historyAt = 0;

export function ingest(raw: unknown): void {
  const parsed = backendMessage.safeParse(raw);
  if (!parsed.success) return;
  const m = parsed.data;
  const now = performance.now();

  if (m.type === "telemetry") {
    const level = m.level ?? (m.db != null ? (m.db + 60) / 60 : 0);
    live.level = clamp(level, 0, 1);
    live.hasSpectrum = !!m.spectrum?.length;
    if (m.spectrum?.length) resampleInto(m.spectrum, live.spectrum, 0, 1);
    else live.spectrum.fill(0);
    live.hasWaveform = !!m.waveform?.length;
    if (m.waveform?.length) resampleInto(m.waveform, live.waveform, -1, 1);
    live.micCount = Math.min(MAX_MICS, m.mics?.length ?? 0);
    for (let i = 0; i < live.micCount; i++) live.mics[i] = clamp(m.mics?.[i] ?? 0, 0, 1);
    live.telemetryAt = now;
    if (now - metricsAt > 200) {
      metricsAt = now;
      set({
        hasTelemetry: true,
        metrics: {
          level: live.level,
          db: m.db ?? null,
          peakHz: m.peak_hz ?? null,
          centroidHz: m.centroid_hz ?? null,
          snrDb: m.snr_db ?? null,
        },
      });
    }
    return;
  }

  if (m.type === "detection") {
    const s = state.settings;
    const confidence = m.confidence ?? null;
    let category: Category = m.category;
    let thresholded = false;
    if (category !== "silence" && category !== "unknown" && s.unknownBelow > 0 && confidence !== null && confidence < s.unknownBelow) {
      category = "unknown";
      thresholded = true;
    }
    const locQuality = m.loc_confidence ?? null;
    const lowLoc = locQuality !== null && locQuality < s.lowLocThreshold;
    // Reject low-confidence localization uniformly so radar, event card, and active alert stay synchronized.
    const azimuth = m.azimuth != null && category !== "silence" && !lowLoc ? applyFrontOffset(m.azimuth, s.frontOffset) : null;
    const det: Detection = {
      category,
      thresholded,
      confidence,
      azimuth,
      uncertainty: azimuth === null ? null : (m.uncertainty ?? null),
      locQuality,
      intensityDb: m.intensity_db ?? null,
      durationMs: m.duration_ms ?? null,
      spikeRate: m.spike_rate ?? null,
      displayLabel: m.display_label ?? null,
      machineType: m.machine_type ?? null,
      machineCondition: m.machine_condition ?? null,
      anomalyScore: m.anomaly_score ?? null,
      anomalyThreshold: m.anomaly_threshold ?? null,
      alertState: m.alert_state ?? null,
      alertActive: m.alert_active ?? null,
      hardwareConnected: m.hardware_connected ?? null,
      modelReady: m.model_ready ?? null,
      scoresCalibrated: m.scores_calibrated ?? null,
      reason: m.reason ?? null,
      at: Date.now(),
    };
    const onset = live.category !== category;
    if (onset) live.onsetAt = now;
    live.category = category;
    live.azimuth = azimuth;
    live.uncertainty = azimuth === null ? null : det.uncertainty;
    live.lowLoc = lowLoc;
    if (azimuth !== null) {
      live.directionAt = now;
      if (now - historyAt > 500) {
        historyAt = now;
        live.history.push({ azimuth, at: now });
        if (live.history.length > 24) live.history.shift();
      }
    }
    detectionAt = now;
    const before = state.tracker;
    let tracker = applyDetection(before, det, Date.now(), s.rules);
    if (det.alertState === "resolved" && tracker.currentId !== null) {
      tracker = { ...tracker, currentId: null };
    }
    set({ detection: det, tracker });
    if (onset && category !== "silence") {
      const where = azimuth === null ? "DIRECTION UNAVAILABLE" : `AZ ${formatAzimuth(azimuth)} ${directionLabel(azimuth)}`;
      const headline = det.displayLabel ? det.displayLabel.toUpperCase() : CATEGORY_META[category].headline;
      log(`${headline} // ${where}`, "evt");
    }
    const cur = tracker.alerts.find((a) => a.id === tracker.currentId);
    const prev = before.alerts.find((a) => a.id === tracker.currentId);
    if (cur && prev && cur.severity !== prev.severity) log(`ALERT ${cur.id} ESCALATED TO ${cur.severity.toUpperCase()}`, "cmd");
    return;
  }

  if (m.type === "status") {
    live.sampleRate = m.sample_rate ?? null;
    set({
      status: {
        audioSource: m.audio_source ?? null,
        device: m.device ?? null,
        channels: m.channels ?? null,
        sampleRate: m.sample_rate ?? null,
        model: m.model ?? null,
        latencyMs: m.latency_ms ?? null,
        firmware: m.firmware ?? null,
        hardwareConnected: m.hardware_connected ?? null,
        modelReady: m.model_ready ?? null,
        monitoringMode: m.monitoring_mode === "machine" ? "machine" : m.monitoring_mode === "alarm_siren" ? "alarm_siren" : null,
        supportedMachineTypes: m.supported_machine_types ?? [],
        machineProfiles: m.machine_profiles ?? {},
        machineType: m.machine_type ?? null,
        usbDiagnostics: m.usb_diagnostics
          ? {
              port: m.usb_diagnostics.port ?? null,
              baudrate: m.usb_diagnostics.baudrate ?? null,
              sampleRate: m.usb_diagnostics.sample_rate ?? null,
              channels: m.usb_diagnostics.channels ?? null,
              packetsOk: m.usb_diagnostics.packets_ok ?? 0,
              bytesOk: m.usb_diagnostics.bytes_ok ?? 0,
              crcErrors: m.usb_diagnostics.crc_errors ?? 0,
              syncLosses: m.usb_diagnostics.sync_losses ?? 0,
              droppedPackets: m.usb_diagnostics.dropped_packets ?? 0,
            }
          : null,
      },
    });
    return;
  }

  log(m.text.slice(0, 200));
}

// ---- link control ---------------------------------------------------------------------------

let source: DataSource | null = null;

function clearSignal(): void {
  resetLive();
  syncLive();
  detectionAt = -1e9;
  set({ detection: null, metrics: null, status: null, hasTelemetry: false, tracker: { ...state.tracker, currentId: null } });
}

export function disconnect(): void {
  if (!source) return;
  source.stop();
  source = null;
  clearSignal();
  set({ link: "offline", linkDetail: "" });
  log("DATA LINK CLOSED.");
}

function open(next: DataSource, name: string): void {
  if (source) source.stop();
  clearSignal();
  source = next;
  log(`link.open(${name})`, "cmd");
  next.start({
    onMessage: (raw) => {
      if (source === next) ingest(raw);
    },
    onPhase: (phase: LinkPhase, detail) => {
      if (source !== next) return;
      if (phase === "open") {
        set({ link: "live", linkDetail: "" });
        log("DATA LINK ESTABLISHED. AWAITING BACKEND FRAMES.");
      } else if (phase === "connecting") {
        set({ link: "connecting", linkDetail: "" });
      } else if (phase === "retrying") {
        if (state.link === "live") log("DATA LINK LOST.");
        clearSignal();
        set({ link: "connecting", linkDetail: detail ?? "RETRYING" });
      } else {
        source = null;
        clearSignal();
        set({ link: "offline", linkDetail: "" });
        log(detail || "DATA LINK CLOSED.");
      }
    },
  });
}

export function connect(): void {
  const s = state.settings;
  const t = TRANSPORTS.find((x) => x.id === s.transport) ?? TRANSPORTS[0];
  if (!t) return;
  if (t.id === "mic" || t.id === "serial") {
    try {
      const u = new URL(s.address);
      const origin = `${u.protocol === "wss:" ? "https:" : "http:"}//${u.host}`;
      void fetch(`${origin}/api/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ monitoring_mode: s.monitoringMode, machine_type: s.machineType }),
      }).catch(() => undefined);
    } catch {
      /* invalid URL handled by DataSource */
    }
  }
  const target =
    t.id === "serial"
      ? `${s.serialPort}|${s.serialBaud}`
      : t.id === "mic"
        ? s.micDeviceId
        : s.address;
  const label =
    t.id === "serial"
      ? `${t.label} ${s.serialPort || "UNSELECTED"} @ ${s.serialBaud}`
      : t.id === "mic"
        ? `${t.label}${s.micDeviceId ? "" : " DEFAULT"}`
        : `${t.label} ${s.address}`;
  open(t.create(target, s.address), label);
}

// ---- alerts and UI --------------------------------------------------------------------------

function patchAlert(id: string, patch: { acknowledged?: boolean; dismissed?: boolean }): void {
  set({ tracker: { ...state.tracker, alerts: state.tracker.alerts.map((a) => (a.id === id ? { ...a, ...patch } : a)) } });
}
export function acknowledgeAlert(id: string): void {
  patchAlert(id, { acknowledged: true });
  log(`alert.ack(${id})`, "cmd");
}
export function dismissAlert(id: string): void {
  patchAlert(id, { dismissed: true });
}
export function clearAlerts(): void {
  set({ tracker: { ...state.tracker, alerts: [], currentId: null }, detailId: null, detailModal: null });
}
export function clearHistory(): void {
  live.history = [];
  set({ tracker: { ...state.tracker, alerts: [], currentId: null }, detailId: null, detailModal: null });
  log("HISTORY CLEARED.", "cmd");
}
export const setPanelsHidden = (panelsHidden: boolean): void => set({ panelsHidden });
export const setDetailId = (detailId: string | null): void => set({ detailId });
export function openLiveDetails(): void {
  if (!state.detection || state.detection.category === "silence") return;
  set({ detailModal: { kind: "live", detection: state.detection, alertId: state.tracker.currentId } });
}
export function openAlertDetails(alert: Alert): void {
  set({ detailModal: { kind: "alert", alert } });
}
export const closeDetailModal = (): void => set({ detailModal: null });

// ---- lifecycle ------------------------------------------------------------------------------

let watchdog: ReturnType<typeof setInterval> | null = null;

export function initStore(): void {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) {
      const p = JSON.parse(saved) as Partial<Settings>;
      const mergedCriticalCats = (p.rules?.critical?.categories ?? DEFAULT_RULES.critical.categories).filter((c) =>
        (["alarm", "siren", "machinery", "unknown"] as string[]).includes(c),
      );
      set({
        settings: {
          ...DEFAULT_SETTINGS,
          ...p,
          transport: TRANSPORTS.some((t) => t.id === p.transport) ? (p.transport as string) : DEFAULT_SETTINGS.transport,
          monitoringMode: p.monitoringMode === "machine" ? "machine" : "alarm_siren",
          machineType: typeof p.machineType === "string" && p.machineType ? p.machineType : DEFAULT_SETTINGS.machineType,
          theme: isThemeId(p.theme) ? p.theme : DEFAULT_SETTINGS.theme,
          rules: {
            ...DEFAULT_RULES,
            ...p.rules,
            base: {
              alarm: p.rules?.base?.alarm ?? DEFAULT_RULES.base.alarm,
              siren: p.rules?.base?.siren ?? DEFAULT_RULES.base.siren,
              machinery: p.rules?.base?.machinery ?? DEFAULT_RULES.base.machinery,
              unknown: p.rules?.base?.unknown ?? DEFAULT_RULES.base.unknown,
            },
            critical: {
              ...DEFAULT_RULES.critical,
              ...p.rules?.critical,
              categories: mergedCriticalCats,
            },
          },
        },
      });
    }
  } catch {
    /* corrupt or unavailable storage: defaults */
  }
  syncLive();
  if (state.terminal.length === 0) {
    log("SONAR INTERFACE INITIALIZED.");
    log("NO DATA LINK. CONNECT THE BACKEND OR RUN THE SIMULATION.");
  }
  if (watchdog) clearInterval(watchdog);
  watchdog = setInterval(() => {
    const now = performance.now();
    // The classifier went quiet: say so instead of holding the last prediction on screen.
    if (state.detection && now - detectionAt > 3000) {
      live.category = null;
      live.azimuth = null;
      set({ detection: null, tracker: { ...state.tracker, currentId: null } });
      log("CLASSIFIER FRAMES STOPPED. CLASSIFICATION UNAVAILABLE.");
    }
    if (state.hasTelemetry && now - live.telemetryAt > 3000) set({ hasTelemetry: false, metrics: null });
  }, 500);
}

export function shutdownStore(): void {
  if (watchdog) clearInterval(watchdog);
  watchdog = null;
  if (source) source.stop();
  source = null;
  clearSignal();
  set({ link: "offline" });
}
