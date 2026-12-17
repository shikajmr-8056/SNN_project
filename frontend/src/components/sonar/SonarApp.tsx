import { useEffect, useRef, useState, type CSSProperties } from "react";
import { CATEGORY_META } from "@/sonar/categories";
import { DEFAULT_HARDWARE } from "@/sonar/hardware";
import { SonarScene, type ViewName } from "@/sonar/scene/SonarScene";
import { getState, initStore, setPanelsHidden, shutdownStore, updateSettings, useSonar } from "@/sonar/store";
import { getTheme, THEME_LIST } from "@/sonar/themes";
import { AlertNotice, AlertsPanel, EventDetailsModal, EventLabelContent, EventPanel, HardwarePanel, MetricsPanel, SpectrumPanel, Terminal } from "./Panels";

const VIEW_BUTTONS: { id: ViewName; label: string }[] = [
  { id: "perspective", label: "PERSPECTIVE" },
  { id: "top", label: "TOP" },
  { id: "iso", label: "ISOMETRIC" },
];
const SIDE_INSET_PX = 320;

export default function SonarApp() {
  const canvasHost = useRef<HTMLDivElement>(null);
  const label = useRef<HTMLDivElement>(null);
  const scene = useRef<SonarScene | null>(null);
  const themePickerRef = useRef<HTMLDivElement>(null);
  const [now, setNow] = useState(() => Date.now());
  const [view, setView] = useState<ViewName>("perspective");
  const [themeOpen, setThemeOpen] = useState(false);
  const link = useSonar((s) => s.link);
  const hasData = useSonar((s) => s.hasTelemetry || s.detection !== null);
  const hidden = useSonar((s) => s.panelsHidden);
  const idleMotion = useSonar((s) => s.settings.idleMotion);
  const showHistory = useSonar((s) => s.settings.showHistory);
  const theme = useSonar((s) => s.settings.theme);
  const det = useSonar((s) => s.detection);
  const category = det?.category ?? null;
  const activeTheme = getTheme(theme);

  useEffect(() => {
    if (!canvasHost.current) return;
    initStore();
    const s = new SonarScene(canvasHost.current, label.current, DEFAULT_HARDWARE, getState().settings.theme);
    scene.current = s;
    const tick = setInterval(() => setNow(Date.now()), 1000);
    return () => {
      clearInterval(tick);
      s.dispose();
      scene.current = null;
      shutdownStore();
    };
  }, []);

  useEffect(() => scene.current?.setIdleMotion(idleMotion), [idleMotion]);
  useEffect(() => scene.current?.setShowHistory(showHistory), [showHistory]);
  useEffect(() => scene.current?.setTheme(theme), [theme]);
  useEffect(() => scene.current?.setLabelInset(hidden ? 0 : SIDE_INSET_PX), [hidden]);

  useEffect(() => {
    if (!themeOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (!themePickerRef.current?.contains(e.target as Node)) setThemeOpen(false);
    };
    const onEscape = (e: KeyboardEvent) => {
      if (e.key === "Escape") setThemeOpen(false);
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onEscape);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onEscape);
    };
  }, [themeOpen]);

  const goTo = (v: ViewName) => {
    setView(v);
    scene.current?.setView(v);
  };
  const toggleFullscreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void document.documentElement.requestFullscreen().catch(() => undefined);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "h") setPanelsHidden(!hidden);
      if (k === "f") toggleFullscreen();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [hidden]);

  const status =
    link === "sim" ? { dot: "dot-sim", text: "SIMULATION — SYNTHETIC DATA, NOT HARDWARE" }
    : link === "live" ? (
      det?.hardwareConnected === false
        ? { dot: "dot-off", text: "MONITORING UNAVAILABLE — AUDIO DISCONNECTED" }
        : det?.modelReady === false
          ? { dot: "dot-off", text: "TELEMETRY ONLY — MODEL NOT READY" }
          : hasData
            ? { dot: "dot-live", text: "LIVE MONITORING" }
            : { dot: "dot-off", text: "LINK OPEN — AWAITING DATA" }
    )
    : link === "connecting" ? { dot: "dot-off", text: "CONNECTING TO BACKEND" }
    : { dot: "dot-off", text: "OFFLINE — NO DATA LINK" };
  const stateLine =
    det?.hardwareConnected === false ? "MONITORING UNAVAILABLE"
    : det?.modelReady === false ? "MODEL NOT READY"
    : det?.displayLabel ? det.displayLabel.toUpperCase()
    : category === null ? "CLASSIFICATION UNAVAILABLE"
    : category === "silence" ? "MONITORING — NO SIGNIFICANT ACOUSTIC EVENT"
    : CATEGORY_META[category].headline;

  const themeVars = {
    "--primary": activeTheme.css.primary,
    "--primary-glow": activeTheme.css.primaryGlow,
    "--accent": activeTheme.css.accent,
    "--bg-spot": activeTheme.css.bgSpot,
  } as CSSProperties;

  return (
    <main className="sonar-root" style={themeVars}>
      <div className="sonar-bg" />
      <div className="sonar-grid" />
      <div ref={canvasHost} className="sonar-canvas" aria-label="3D view of the microphone array and acoustic field" />

      <div className="sonar-ui">
        <div className="hdr-center">NEUROSONAR</div>

        <header className="brand-hdr">
          <h1 className="brand-title">NEUROSONIC</h1>
          <div className="brand-sub">NEUROMORPHIC ACOUSTIC INTELLIGENCE</div>
          <div className="hdr-status">
            <span className={`dot ${status.dot}`} />
            {status.text} · TIME: {new Date(now).toLocaleTimeString("en-GB")}
          </div>
        </header>

        <div className="scanner-frame" aria-hidden>
          <i className="tl" /><i className="tr" /><i className="bl" /><i className="br" />
          {link !== "offline" && <div className="scanner-line" />}
          <div className="scanner-id">ARRAY: {DEFAULT_HARDWARE.mics.length}× INMP441 / PICO 2 W</div>
          <div className="scanner-id-right">{DEFAULT_HARDWARE.illustrative ? "GEOMETRY: ILLUSTRATIVE" : "GEOMETRY: MEASURED"}</div>
        </div>

        <div ref={label} className="event-label"><EventLabelContent /></div>
        <AlertNotice />
        <EventDetailsModal />

        <div className={`col col-left ${hidden ? "hidden-col" : ""}`} inert={hidden}>
          <EventPanel />
          <HardwarePanel />
          <Terminal />
        </div>
        <div className={`col col-right ${hidden ? "hidden-col" : ""}`} inert={hidden}>
          <MetricsPanel />
          <SpectrumPanel />
          <AlertsPanel />
        </div>

        <nav className={`dock ${hidden ? "dock-wide" : ""}`} aria-label="View controls">
          {VIEW_BUTTONS.map((b) => (
            <button type="button" key={b.id} className={`btn ${view === b.id ? "on" : ""}`} aria-pressed={view === b.id} onClick={() => goTo(b.id)}>{b.label}</button>
          ))}
          <button type="button" className="btn" onClick={() => goTo("perspective")}>RESET</button>
          <span className="sep" />
          <button type="button" className={`btn ${idleMotion ? "on" : ""}`} aria-pressed={idleMotion} onClick={() => updateSettings({ idleMotion: !idleMotion })}>IDLE MOTION</button>
          <button type="button" className={`btn ${showHistory ? "on" : ""}`} aria-pressed={showHistory} onClick={() => updateSettings({ showHistory: !showHistory })}>DIR. HISTORY</button>
          <span className="sep" />
          <div className="theme-picker" ref={themePickerRef}>
            <button
              type="button"
              className={`btn theme-btn ${themeOpen ? "on" : ""}`}
              aria-expanded={themeOpen}
              aria-haspopup="menu"
              onClick={() => setThemeOpen((o) => !o)}
            >
              <span className="theme-dot" style={{ background: activeTheme.swatch, color: activeTheme.swatch }} />
              THEME: {activeTheme.label}
            </button>
            {themeOpen && (
              <div className="theme-menu" role="menu" aria-label="Color themes">
                {THEME_LIST.map((t) => (
                  <button
                    type="button"
                    key={t.id}
                    role="menuitemradio"
                    aria-checked={theme === t.id}
                    className={`theme-opt ${theme === t.id ? "on" : ""}`}
                    onClick={() => {
                      updateSettings({ theme: t.id });
                      setThemeOpen(false);
                    }}
                  >
                    <span className="theme-dot" style={{ background: t.swatch, color: t.swatch }} />
                    <span>{t.label}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
          <span className="sep" />
          <button type="button" className={`btn ${hidden ? "on" : ""}`} aria-pressed={hidden} onClick={() => setPanelsHidden(!hidden)}>{hidden ? "SHOW PANELS" : "HIDE PANELS"}</button>
          <button type="button" className="btn" onClick={toggleFullscreen}>FULLSCREEN</button>
        </nav>
        <div className="sr-only" role="status">{stateLine}</div>
      </div>

      <div className="boot" aria-hidden><span />INITIALIZING SCANNER</div>
    </main>
  );
}
