import { z } from "zod";

/** Acoustic classes the SNN classifier reports, plus the two backend-reported non-event states. */
export const EVENT_CATEGORIES = ["alarm", "siren", "machinery", "impact", "unknown"] as const;
export type EventCategory = (typeof EVENT_CATEGORIES)[number];
export type Category = EventCategory | "silence";
export type Severity = "info" | "warning" | "critical";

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
  at: number;
}

const num = z.number().finite().nullish();

/**
 * Wire protocol (JSON, one object per message). See docs/telemetry-protocol.md.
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
    category: z.enum(["alarm", "siren", "machinery", "impact", "unknown", "silence"]),
    confidence: num,
    azimuth: num,
    uncertainty: num,
    loc_confidence: num,
    intensity_db: num,
    duration_ms: num,
    spike_rate: num,
  }),
  z.object({
    type: z.literal("status"),
    device: z.string().nullish(),
    channels: num,
    sample_rate: num,
    model: z.string().nullish(),
    latency_ms: num,
    firmware: z.string().nullish(),
  }),
  z.object({ type: z.literal("log"), text: z.string() }),
]);
export type BackendMessage = z.infer<typeof backendMessage>;
