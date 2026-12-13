import { describe, expect, it } from "vitest";
import { applyDetection, computeSeverity, DEFAULT_RULES, EMPTY_TRACKER, type DetectionInput } from "@/sonar/alerts";

const det = (over: Partial<DetectionInput>): DetectionInput => ({
  category: "siren", confidence: 0.94, azimuth: 45, intensityDb: null, durationMs: null, ...over,
});
const silence = det({ category: "silence", confidence: null, azimuth: null });

describe("alert severity", () => {
  it("does not treat a detected siren, alarm or impact as critical on its own", () => {
    for (const category of ["siren", "alarm", "impact"] as const) {
      expect(computeSeverity({ category, confidence: 0.99, persistenceMs: 0, repeats: 1, intensityDb: 0 }, DEFAULT_RULES)).toBe("warning");
    }
  });

  it("escalates to critical only when confidence and persistence or repetition are met", () => {
    const base = { category: "siren" as const, intensityDb: null };
    expect(computeSeverity({ ...base, confidence: 0.9, persistenceMs: 5000, repeats: 1 }, DEFAULT_RULES)).toBe("critical");
    expect(computeSeverity({ ...base, confidence: 0.9, persistenceMs: 0, repeats: 3 }, DEFAULT_RULES)).toBe("critical");
    expect(computeSeverity({ ...base, confidence: 0.7, persistenceMs: 9000, repeats: 5 }, DEFAULT_RULES)).toBe("warning");
    expect(computeSeverity({ ...base, confidence: null, persistenceMs: 9000, repeats: 5 }, DEFAULT_RULES)).toBe("warning");
  });

  it("keeps routine classes at info and never escalates a class outside the policy", () => {
    expect(computeSeverity({ category: "machinery", confidence: 0.99, persistenceMs: 60000, repeats: 9, intensityDb: 0 }, DEFAULT_RULES)).toBe("info");
  });

  it("raises nothing for a class switched off", () => {
    const rules = { ...DEFAULT_RULES, base: { ...DEFAULT_RULES.base, machinery: "off" as const } };
    expect(applyDetection(EMPTY_TRACKER, det({ category: "machinery" }), 0, rules).alerts).toHaveLength(0);
  });
});

describe("alert grouping", () => {
  it("keeps one alert while an event continues and tracks its duration", () => {
    let t = applyDetection(EMPTY_TRACKER, det({}), 1000, DEFAULT_RULES);
    t = applyDetection(t, det({ azimuth: 60 }), 3000, DEFAULT_RULES);
    expect(t.alerts).toHaveLength(1);
    expect(t.alerts[0]).toMatchObject({ count: 1, durationMs: 2000, azimuth: 60, severity: "warning" });
    t = applyDetection(t, det({}), 6000, DEFAULT_RULES);
    expect(t.alerts[0]?.severity).toBe("critical");
  });

  it("groups a repeat inside the cooldown and raises a new alert after it", () => {
    let t = applyDetection(EMPTY_TRACKER, det({ category: "impact" }), 0, DEFAULT_RULES);
    t = applyDetection(t, silence, 1000, DEFAULT_RULES);
    t = applyDetection(t, det({ category: "impact" }), 5000, DEFAULT_RULES);
    expect(t.alerts).toHaveLength(1);
    expect(t.alerts[0]?.count).toBe(2);
    t = applyDetection(t, silence, 6000, DEFAULT_RULES);
    t = applyDetection(t, det({ category: "impact" }), 5000 + 10_001, DEFAULT_RULES);
    expect(t.alerts).toHaveLength(2);
  });

  it("re-opens an acknowledged alert when it escalates", () => {
    let t = applyDetection(EMPTY_TRACKER, det({}), 0, DEFAULT_RULES);
    t = { ...t, alerts: t.alerts.map((a) => ({ ...a, acknowledged: true })) };
    t = applyDetection(t, det({}), 2000, DEFAULT_RULES);
    expect(t.alerts[0]?.acknowledged).toBe(true);
    t = applyDetection(t, det({}), 5000, DEFAULT_RULES);
    expect(t.alerts[0]).toMatchObject({ severity: "critical", acknowledged: false });
  });
});
