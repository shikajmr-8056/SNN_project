import { useEffect, useRef } from "react";
import { live, SPECTRUM_BINS, WAVEFORM_POINTS } from "@/sonar/live";
import { getState } from "@/sonar/store";
import { getTheme } from "@/sonar/themes";

const FONT = '10px "TheGoodMonolith", ui-monospace, monospace';

function useCanvasLoop(draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drawRef = useRef(draw);
  drawRef.current = draw;
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    let raf = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const dpr = Math.min(window.devicePixelRatio, 2);
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      drawRef.current(ctx, w, h);
    };
    loop();
    return () => cancelAnimationFrame(raf);
  }, []);
  return ref;
}

const fresh = () => performance.now() - live.telemetryAt < 700;

function emptyNote(ctx: CanvasRenderingContext2D, w: number, h: number, text: string) {
  ctx.fillStyle = "rgba(194, 184, 178, 0.6)";
  ctx.font = FONT;
  ctx.textAlign = "center";
  ctx.fillText(text, w / 2, h / 2 + 3);
}

/** Time-domain trace, drawn only from waveform samples the backend sends. */
export function Waveform() {
  const ref = useCanvasLoop((ctx, w, h) => {
    const { accentRgba, gridRgba } = getTheme(getState().settings.theme).canvas;
    if (!fresh() || !live.hasWaveform) {
      ctx.strokeStyle = gridRgba;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();
      emptyNote(ctx, w, h - 16, "NO WAVEFORM DATA");
      return;
    }
    ctx.strokeStyle = accentRgba;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < WAVEFORM_POINTS; i++) {
      const x = (i / (WAVEFORM_POINTS - 1)) * w;
      const y = h / 2 - (live.waveform[i] ?? 0) * live.sensitivity * (h / 2 - 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
  return <canvas ref={ref} className="canvas-box" style={{ height: 50 }} aria-label="Waveform" />;
}

/** Bar spectrum with the reference's red-to-orange ramp. Frequency labels need the backend's sample rate. */
export function Spectrum() {
  const smooth = useRef(new Float32Array(SPECTRUM_BINS));
  const ref = useCanvasLoop((ctx, w, h) => {
    const { gridRgba, labelRgba, spectrumHueRange } = getTheme(getState().settings.theme).canvas;
    const [hueStart, hueEnd] = spectrumHueRange;
    const ok = fresh() && live.hasSpectrum;
    const bw = w / SPECTRUM_BINS;
    for (let i = 0; i < SPECTRUM_BINS; i++) {
      const target = ok ? Math.min(1, (live.spectrum[i] ?? 0) * live.sensitivity) : 0;
      const v = (smooth.current[i] ?? 0) + (target - (smooth.current[i] ?? 0)) * 0.35;
      smooth.current[i] = v;
      const hue = hueStart + (i / SPECTRUM_BINS) * (hueEnd - hueStart);
      ctx.fillStyle = `hsl(${hue}, 100%, 50%)`;
      ctx.fillRect(i * bw, h - v * h, bw - 1, v * h);
    }
    ctx.strokeStyle = gridRgba;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= 4; i++) {
      const y = Math.round((h * i) / 4) + 0.5;
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
    }
    for (let i = 0; i <= 8; i++) {
      const x = Math.round((w * i) / 8) + 0.5;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
    }
    ctx.stroke();
    if (!ok) return emptyNote(ctx, w, h, "NO SPECTRUM DATA");
    if (live.sampleRate) {
      ctx.fillStyle = labelRgba;
      ctx.font = FONT;
      const nyq = live.sampleRate / 2;
      for (let i = 0; i <= 4; i++) {
        const f = (nyq * i) / 4;
        ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
        ctx.fillText(f >= 1000 ? `${(f / 1000).toFixed(f % 1000 ? 1 : 0)}K` : String(Math.round(f)), (w * i) / 4, h - 4);
      }
    }
  });
  return <canvas ref={ref} className="canvas-box" style={{ height: 96 }} aria-label="Frequency spectrum" />;
}

/** Per-channel level meters; a channel shows activity only when the backend reports it. */
export function MicMeters({ ids }: { ids: string[] }) {
  const fills = useRef<(HTMLDivElement | null)[]>([]);
  const values = useRef<(HTMLSpanElement | null)[]>([]);
  const smooth = useRef(new Float32Array(ids.length));
  useEffect(() => {
    if (smooth.current.length !== ids.length) smooth.current = new Float32Array(ids.length);
    let raf = 0;
    let n = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const ok = fresh();
      n++;
      ids.forEach((_, i) => {
        const has = ok && i < live.micCount;
        const target = has ? Math.min(1, (live.mics[i] ?? 0) * live.sensitivity) : 0;
        const v = (smooth.current[i] ?? 0) + (target - (smooth.current[i] ?? 0)) * 0.35;
        smooth.current[i] = v;
        const fill = fills.current[i];
        if (fill) fill.style.transform = `scaleX(${v.toFixed(3)})`;
        const val = values.current[i];
        if (val && n % 6 === 0) val.textContent = has ? `${Math.round((live.mics[i] ?? 0) * 100)}%` : "--";
      });
    };
    loop();
    return () => cancelAnimationFrame(raf);
  }, [ids]);
  return (
    <div>
      {ids.map((id, i) => (
        <div className="mic-row" key={id}>
          <span className="hi">{id}</span>
          <div className="mic-track">
            <div className="mic-fill" ref={(el) => void (fills.current[i] = el)} />
          </div>
          <span className="muted" style={{ textAlign: "right" }} ref={(el) => void (values.current[i] = el)}>
            --
          </span>
        </div>
      ))}
    </div>
  );
}
