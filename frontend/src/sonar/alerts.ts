import type { Category, EventCategory, Severity } from "./types";

/** User-configurable escalation policy. Nothing is "dangerous" by loudness alone. */
export interface AlertRules {
  /** Severity a class starts at; "off" raises no alert for it. */
  base: Record<EventCategory, Severity | "off">;
  /** A class recurring within this many seconds joins the previous alert instead of raising a new one. */
  cooldownSec: number;
  critical: {
    enabled: boolean;
    categories: EventCategory[];
    minConfidence: number;
    minPersistenceSec: number;
    minRepeats: number;
    /** null = intensity not part of the criteria. */
    minIntensityDb: number | null;
  };
}

export const DEFAULT_RULES: AlertRules = {
  base: { alarm: "warning", siren: "warning", impact: "warning", machinery: "info", unknown: "info" },
  cooldownSec: 10,
  critical: {
    enabled: true,
    categories: ["siren", "alarm"],
    minConfidence: 0.85,
    minPersistenceSec: 5,
    minRepeats: 3,
    minIntensityDb: null,
  },
};

export interface SeverityInput {
  category: EventCategory;
  confidence: number | null;
  persistenceMs: number;
  repeats: number;
  intensityDb: number | null;
}

const RANK: Record<Severity, number> = { info: 0, warning: 1, critical: 2 };

/**
 * CRITICAL needs every configured criterion: an escalating class, a reported confidence at or above
 * the minimum, the intensity floor when set, and either persistence or repetition.
 */
export function computeSeverity(i: SeverityInput, rules: AlertRules): Severity | null {
  const base = rules.base[i.category];
  if (base === "off") return null;
  const c = rules.critical;
  const escalates =
    c.enabled &&
    c.categories.includes(i.category) &&
    i.confidence !== null &&
    i.confidence >= c.minConfidence &&
    (c.minIntensityDb === null || (i.intensityDb !== null && i.intensityDb >= c.minIntensityDb)) &&
    (i.persistenceMs >= c.minPersistenceSec * 1000 || i.repeats >= c.minRepeats);
  return escalates ? "critical" : base;
}

export interface Alert {
  id: string;
  category: EventCategory;
  severity: Severity;
  firstSeen: number;
  lastSeen: number;
  /** Start of the most recent occurrence in this group. */
  onsetAt: number;
  /** Occurrences grouped into this alert. */
  count: number;
  azimuth: number | null;
  confidence: number | null;
  intensityDb: number | null;
  durationMs: number;
  acknowledged: boolean;
  dismissed: boolean;
}

export interface Tracker {
  /** Newest first. */
  alerts: Alert[];
  currentId: string | null;
  seq: number;
}

export const EMPTY_TRACKER: Tracker = { alerts: [], currentId: null, seq: 0 };
const MAX_ALERTS = 200;

export interface DetectionInput {
  category: Category;
  confidence: number | null;
  azimuth: number | null;
  intensityDb: number | null;
  durationMs: number | null;
}

/** Folds one detection into the alert history: continue, group within cooldown, or raise new. */
export function applyDetection(
  tr: Tracker,
  det: DetectionInput,
  now: number,
  rules: AlertRules,
): Tracker {
  if (det.category === "silence") return tr.currentId === null ? tr : { ...tr, currentId: null };
  const category = det.category;
  const current = tr.currentId === null ? undefined : tr.alerts.find((a) => a.id === tr.currentId);
  const continuing = current !== undefined && current.category === category;
  const grouped = continuing
    ? current
    : tr.alerts.find((a) => a.category === category && now - a.lastSeen <= rules.cooldownSec * 1000);

  if (grouped) {
    const onsetAt = continuing ? grouped.onsetAt : now;
    const count = continuing ? grouped.count : grouped.count + 1;
    const durationMs = det.durationMs ?? now - onsetAt;
    const sev =
      computeSeverity(
        { category, confidence: det.confidence, persistenceMs: durationMs, repeats: count, intensityDb: det.intensityDb },
        rules,
      ) ?? grouped.severity;
    const next: Alert = {
      ...grouped,
      onsetAt,
      count,
      durationMs,
      lastSeen: now,
      azimuth: det.azimuth ?? grouped.azimuth,
      confidence: det.confidence ?? grouped.confidence,
      intensityDb: det.intensityDb ?? grouped.intensityDb,
      severity: RANK[sev] > RANK[grouped.severity] ? sev : grouped.severity,
    };
    // An escalation after acknowledgement must be seen again.
    if (next.severity !== grouped.severity) next.acknowledged = false;
    return {
      ...tr,
      currentId: grouped.id,
      alerts: tr.alerts.map((a) => (a.id === grouped.id ? next : a)),
    };
  }

  const durationMs = det.durationMs ?? 0;
  const severity = computeSeverity(
    { category, confidence: det.confidence, persistenceMs: durationMs, repeats: 1, intensityDb: det.intensityDb },
    rules,
  );
  if (severity === null) return { ...tr, currentId: null };
  const id = `A${String(tr.seq + 1).padStart(4, "0")}`;
  const alert: Alert = {
    id,
    category,
    severity,
    firstSeen: now,
    lastSeen: now,
    onsetAt: now,
    count: 1,
    azimuth: det.azimuth,
    confidence: det.confidence,
    intensityDb: det.intensityDb,
    durationMs,
    acknowledged: false,
    dismissed: false,
  };
  return { alerts: [alert, ...tr.alerts].slice(0, MAX_ALERTS), currentId: id, seq: tr.seq + 1 };
}
