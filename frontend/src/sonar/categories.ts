import type { Category, LegacyCategory } from "./types";

export interface WaveProfile {
  /** Wavefronts visible at once between the outer ring and the array. */
  bands: number;
  /** Inward travel speed, in band-spacings per second. */
  speed: number;
  /** Wavefront thickness (fraction of band spacing). */
  sharp: number;
  strength: number;
  /** Rhythmic on/off gating in Hz; 0 = continuous. */
  gateHz: number;
  /** One fast transient front at event onset. */
  burst: boolean;
  /** Source marker pulses. */
  pulse: boolean;
}

export interface CategoryMeta {
  label: string;
  color: string;
  headline: string;
  note: string;
  context: string;
  wave: WaveProfile;
}

export const ACCENT = "#ff4e42";

export const CATEGORY_META: Record<Category, CategoryMeta> = {
  alarm: {
    label: "ALARM",
    color: "#ffa01f",
    headline: "ALARM DETECTED",
    note: "CHECK SOURCE",
    context: "Alarm-like sound detected. Check the source.",
    wave: { bands: 3, speed: 0.55, sharp: 0.09, strength: 0.95, gateHz: 2, burst: false, pulse: false },
  },
  siren: {
    label: "SIREN",
    color: "#ff2b2b",
    headline: "SIREN DETECTED",
    note: "POSSIBLE EMERGENCY SIGNAL",
    context: "Possible emergency signal detected. Remain aware of your surroundings.",
    wave: { bands: 4, speed: 0.8, sharp: 0.11, strength: 1.25, gateHz: 0, burst: false, pulse: true },
  },
  machinery: {
    label: "MACHINERY",
    color: "#2fd6e6",
    headline: "MACHINERY SOUND DETECTED",
    note: "",
    context: "Continuous machinery-like sound detected.",
    wave: { bands: 7, speed: 0.3, sharp: 0.16, strength: 0.5, gateHz: 0, burst: false, pulse: false },
  },
  unknown: {
    label: "UNKNOWN",
    color: "#f3ede9",
    headline: "UNCLASSIFIED ACOUSTIC EVENT",
    note: "",
    context: "Acoustic activity that the classifier could not assign to a known class.",
    wave: { bands: 2, speed: 0.35, sharp: 0.1, strength: 0.4, gateHz: 0, burst: false, pulse: false },
  },
  silence: {
    label: "SILENCE",
    color: ACCENT,
    headline: "MONITORING",
    note: "NO SIGNIFICANT ACOUSTIC EVENT",
    context: "",
    wave: { bands: 1, speed: 0, sharp: 0.1, strength: 0, gateHz: 0, burst: false, pulse: false },
  },
};

/** Read-only metadata preserved so archived historic alerts remain accurately labelled. */
export const LEGACY_CATEGORY_META: Record<LegacyCategory, CategoryMeta> = {
  impact: {
    label: "IMPACT (ARCHIVED)",
    color: "#b56bff",
    headline: "IMPACT DETECTED (ARCHIVED)",
    note: "HISTORICAL RECORD",
    context: "Historical impact event preserved from an earlier session.",
    wave: { bands: 1, speed: 0, sharp: 0.1, strength: 0, gateHz: 0, burst: false, pulse: false },
  },
};

export function getCategoryMeta(cat: Category | LegacyCategory): CategoryMeta {
  if (cat in LEGACY_CATEGORY_META) {
    return LEGACY_CATEGORY_META[cat as LegacyCategory];
  }
  return CATEGORY_META[cat as Category];
}
