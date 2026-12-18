import { z } from "zod";

/** Active acoustic classes reported by the SNN classifier, plus non-event states. */
export const EVENT_CATEGORIES = ["alarm", "siren", "machinery", "unknown"] as const;
export type EventCategory = (typeof EVENT_CATEGORIES)[number];
export type LegacyCategory = "impact";
export type Category = EventCategory | "silence";
export type Severity = "info" | "warning" | "critical";
export type MachineCondition = "normal" | "abnormal" | "inactive" | "unknown" | "unavailable";
export type MonitoringMode = "alarm_siren" | "machine";

/** One classifier/localizer result, normalised from a backend `detection` message. */
export interface Detection {
  category: Category;
  /** True when the app relabelled a low-confidence class as "unknown" using the user's threshold. */
  thresholded: boolean;
  confidence: number | null;
  /** Degrees clockwise from the calibrated front, 0-360. null = backend gave no direction. */
  azimuth: number | null;
  uncertainty: number | null;
  locQuality: number | null;
  intensityDb: number | null;
  durationMs: number | null;
  spikeRate: number | null;
  displayLabel: string | null;
  machineType: string | null;
  machineCondition: MachineCondition | null;
  anomalyScore: number | null;
  anomalyThreshold: number | null;
  alertState: string | null;
  alertActive: boolean | null;
  hardwareConnected: boolean | null;
  modelReady: boolean | null;
  scoresCalibrated: boolean | null;
  reason: string | null;
  at: number;
}

const num = z.number().finite().nullish();
const bool = z.boolean().nullish();
const str = z.string().nullish();

/**
 * Wire protocol (JSON, one object per message). See shared/protocols/websocket/telemetry-protocol.md.
 * Every optional field is displayed only when the backend sends it.
 */
export const backendMessage = z.discriminatedUnion("type", [
  z.object({
    type: z.literal("telemetry"),
    level: num,
    db: num,
    spectrum: z.array(z.number()).nullish(),
    waveform: z.array(z.number()).nullish(),
    mics: z.array(z.number()).nullish(),
    peak_hz: num,
    centroid_hz: num,
    snr_db: num,
  }),
  z.object({
    type: z.literal("detection"),
    schema_version: num,
    category: z.enum(["alarm", "siren", "machinery", "unknown", "silence"]),
    raw_category: str,
    display_label: str,
    confidence: num,
    scores_calibrated: bool,
    azimuth: num,
    uncertainty: num,
    loc_confidence: num,
    intensity_db: num,
    duration_ms: num,
    spike_rate: num,
    machine_type: str,
    machine_condition: z.enum(["normal", "abnormal", "inactive", "unknown", "unavailable"]).nullish(),
    anomaly_score: num,
    anomaly_threshold: num,
    alert_active: bool,
    alert_id: str,
    alert_severity: str,
    alert_state: str,
    hardware_connected: bool,
    model_ready: bool,
    reason: str,
    secondary_events: z.array(z.object({ category: z.string(), confidence: num })).nullish(),
    class_scores: z.record(z.string(), z.number()).nullish(),
  }),
  z.object({
    type: z.literal("status"),
    audio_source: str,
    device: str,
    channels: num,
    sample_rate: num,
    model: str,
    latency_ms: num,
    firmware: str,
    hardware_connected: bool,
    model_ready: bool,
    monitoring_mode: str,
    supported_machine_types: z.array(z.string()).nullish(),
    machine_profiles: z.record(z.string(), z.string()).nullish(),
    machine_type: str,
    usb_diagnostics: z
      .object({
        port: str,
        baudrate: num,
        sample_rate: num,
        channels: num,
        packets_ok: num,
        bytes_ok: num,
        crc_errors: num,
        sync_losses: num,
        dropped_packets: num,
        last_flags: num,
      })
      .nullish(),
  }),
  z.object({ type: z.literal("log"), text: z.string() }),
]);
export type BackendMessage = z.infer<typeof backendMessage>;
