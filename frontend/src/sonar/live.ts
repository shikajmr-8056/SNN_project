import type { Category } from "./types";

export const SPECTRUM_BINS = 64;
export const WAVEFORM_POINTS = 256;
export const MAX_MICS = 8;

/**
 * Per-frame signal state, written by the data link and read by render loops.
 * Kept outside React: it changes far faster than the UI needs to re-render.
 * Timestamps are performance.now() ms.
 */
export const live = {
  level: 0,
  spectrum: new Float32Array(SPECTRUM_BINS),
  hasSpectrum: false,
  waveform: new Float32Array(WAVEFORM_POINTS),
  hasWaveform: false,
  mics: new Float32Array(MAX_MICS),
  micCount: 0,
  telemetryAt: -1e9,

  category: null as Category | null,
  azimuth: null as number | null,
  uncertainty: null as number | null,
  lowLoc: false,
  directionAt: -1e9,
  onsetAt: -1e9,
  history: [] as { azimuth: number; at: number }[],

  sampleRate: null as number | null,
  sensitivity: 1,
  staleMs: 2000,
};

export function resetLive(): void {
  live.level = 0;
  live.spectrum.fill(0);
  live.waveform.fill(0);
  live.mics.fill(0);
  live.hasSpectrum = false;
  live.hasWaveform = false;
  live.micCount = 0;
  live.telemetryAt = -1e9;
  live.category = null;
  live.azimuth = null;
  live.uncertainty = null;
  live.lowLoc = false;
  live.directionAt = -1e9;
  live.history = [];
  live.sampleRate = null;
}
