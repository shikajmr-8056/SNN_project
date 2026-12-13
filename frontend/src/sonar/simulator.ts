import { lerpAngle } from "./angles";
import { DEFAULT_HARDWARE, rotateXZ } from "./hardware";
import type { DataSource, LinkHandlers } from "./link";
import type { Category } from "./types";

/**
 * SIMULATION ONLY. Emits the same messages a real backend would, from a fixed script, so the
 * interface can be demonstrated without hardware. Its output is synthetic and labelled as such.
 */
interface Step {
  cat: Category;
  dur: number;
  az?: [number, number] | null;
  conf?: number | null;
  unc?: number | null;
  q?: number | null;
}

const SCRIPT: Step[] = [
  { cat: "silence", dur: 3 },
  { cat: "siren", dur: 8, az: [30, 70], conf: 0.94, unc: 12, q: 0.9 },
  { cat: "silence", dur: 2.5 },
  { cat: "machinery", dur: 7, az: [200, 200], conf: 0.88, unc: 18, q: 0.8 },
  { cat: "silence", dur: 2 },
  { cat: "impact", dur: 1.2, az: [310, 310], conf: 0.81, unc: 25, q: 0.7 },
  { cat: "silence", dur: 2.5 },
  { cat: "alarm", dur: 6, az: [120, 120], conf: 0.9, unc: 10, q: 0.85 },
  { cat: "silence", dur: 2 },
  { cat: "unknown", dur: 5, az: [340, 25], conf: null, unc: null, q: 0.3 },
  { cat: "silence", dur: 2 },
  { cat: "machinery", dur: 4, az: null, conf: 0.76 },
  { cat: "silence", dur: 3 },
];
const TOTAL = SCRIPT.reduce((s, x) => s + x.dur, 0);
const SR = 16000;
const BINS = 64;

function at(t: number): { step: Step; p: number; local: number } {
  let x = t % TOTAL;
  for (const step of SCRIPT) {
    if (x < step.dur) return { step, p: x / step.dur, local: x };
    x -= step.dur;
  }
  return { step: SCRIPT[0] as Step, p: 0, local: 0 };
}

const peak = (f: number, centre: number, width: number) => Math.exp(-(((f - centre) / width) ** 2));

export class SimulatorSource implements DataSource {
  private timer: ReturnType<typeof setInterval> | null = null;

  start(h: LinkHandlers): void {
    const t0 = performance.now();
    let n = 0;
    h.onPhase("open");
    h.onMessage({
      type: "status",
      device: "SIMULATED ARRAY",
      channels: DEFAULT_HARDWARE.mics.length,
      sample_rate: SR,
      model: "SCRIPTED DEMO (NO SNN)",
    });
    this.timer = setInterval(() => {
      const t = (performance.now() - t0) / 1000;
      const { step, p, local } = at(t);
      const az = step.az ? lerpAngle(step.az[0], step.az[1], p) : null;

      let level = 0.04 + Math.random() * 0.01;
      let dom = 0;
      const spec: number[] = [];
      const gate = Math.sin(t * Math.PI * 5) > 0 ? 1 : 0.15;
      if (step.cat === "siren") level = 0.72 + 0.06 * Math.sin(t * 3);
      if (step.cat === "machinery") level = 0.5 + 0.04 * Math.sin(t * 40);
      if (step.cat === "impact") level = 0.95 * Math.exp(-local * 3.5);
      if (step.cat === "alarm") level = 0.7 * gate;
      if (step.cat === "unknown") level = 0.38 + 0.08 * Math.sin(t * 1.7);
      const sirenF = 950 + 450 * Math.sin(t * Math.PI * 1.2);
      for (let i = 0; i < BINS; i++) {
        const f = ((i + 0.5) / BINS) * (SR / 2);
        let v = 0.02 + Math.random() * 0.02;
        if (step.cat === "siren") v += 0.9 * peak(f, sirenF, 140) + 0.45 * peak(f, sirenF * 2, 180) + 0.2 * peak(f, sirenF * 3, 220);
        if (step.cat === "machinery") v += (0.75 * (0.6 + 0.4 * Math.sin(i * 2.1 + t * 30))) / (1 + f / 500) + 0.25 * peak(f, 2400, 300);
        if (step.cat === "impact") v += 0.9 * Math.exp(-local * 3.5) * (0.6 + 0.4 * Math.random()) * Math.exp(-f / 5000);
        if (step.cat === "alarm") v += gate * (0.9 * peak(f, 3000, 130) + 0.5 * peak(f, 3500, 130));
        if (step.cat === "unknown") v += 0.45 * peak(f, 1800 + 400 * Math.sin(t), 900) * (0.7 + 0.3 * Math.random());
        spec.push(Math.min(1, v));
      }
      if (step.cat === "siren") dom = sirenF;
      if (step.cat === "alarm") dom = 3000;
      if (step.cat === "machinery") dom = 120;
      if (step.cat === "unknown") dom = 1800;
      const wave: number[] = [];
      for (let i = 0; i < 256; i++) {
        const ts = t + i / SR;
        wave.push(level * (dom ? Math.sin(2 * Math.PI * dom * ts) * 0.8 : 0) + (Math.random() - 0.5) * (dom ? 0.05 : level));
      }
      const mics = DEFAULT_HARDWARE.mics.map((m) => {
        if (az === null) return level * (0.9 + Math.random() * 0.05);
        const a = (az * Math.PI) / 180;
        const [mx, mz] = rotateXZ(m.x, m.z, DEFAULT_HARDWARE.rotationDeg);
        const toward = (mx * Math.sin(a) + -mz * Math.cos(a)) / 45;
        return Math.max(0, Math.min(1, level * (0.85 + 0.15 * toward)));
      });
      h.onMessage({
        type: "telemetry",
        level,
        db: -60 + level * 60,
        spectrum: spec,
        waveform: wave,
        mics,
        peak_hz: dom || null,
        snr_db: step.cat === "silence" ? null : 6 + level * 30,
      });
      if (n++ % 3 === 0) {
        h.onMessage({
          type: "detection",
          category: step.cat,
          confidence: step.cat === "silence" ? null : (step.conf ?? null),
          azimuth: az,
          uncertainty: step.unc ?? null,
          loc_confidence: step.q ?? null,
          intensity_db: step.cat === "silence" ? null : -60 + level * 60,
        });
      }
    }, 33);
  }

  stop(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }
}
