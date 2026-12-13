import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import type { Alert, AlertRules } from "@/sonar/alerts";
import { directionLabel, formatAzimuth } from "@/sonar/angles";
import { CATEGORY_META } from "@/sonar/categories";
import { DEFAULT_HARDWARE } from "@/sonar/hardware";
import { TRANSPORTS } from "@/sonar/link";
import {
  acknowledgeAlert, clearHistory, closeDetailModal, connect, disconnect, dismissAlert, openAlertDetails,
  setDetailId, startSimulation, updateRules, updateSettings, useSonar,
} from "@/sonar/store";
import { EVENT_CATEGORIES, type EventCategory, type Severity } from "@/sonar/types";
import { MicMeters, Spectrum, Waveform } from "./Signal";

const evt = (color: string) => ({ "--evt": color }) as CSSProperties;
const pct = (v: number) => `${Math.round(v * 100)}%`;
const clock = (ms: number) => new Date(ms).toLocaleTimeString("en-GB");
const secs = (ms: number) => `${(ms / 1000).toFixed(1)} S`;

export function Panel({ title, right, children, wide, className = "", defaultOpen = true }: {
  title: string; right?: ReactNode; children: ReactNode; wide?: boolean; className?: string; defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className={`panel ${wide ? "panel-wide" : ""} ${open ? className : ""}`}>
      <button type="button" className="panel-title" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span>{title}</span>
        <span>{right} {open ? "▾" : "▸"}</span>
      </button>
      {open && <div className="panel-body">{children}</div>}
    </section>
  );
}

function Row({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="row">
      <span className="lbl">{label}</span>
      <span className="val">{value}</span>
    </div>
  );
}

function Slider({ label, value, display, min, max, step, onChange }: {
  label: string; value: number; display: string; min: number; max: number; step: number; onChange: (v: number) => void;
}) {
  return (
    <label style={{ display: "block" }}>
      <span className="row" style={{ marginBottom: 0 }}>
        <span className="lbl">{label}</span>
        <span className="val">{display}</span>
      </span>
      <input type="range" className="slider" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

// ---- upper left: what the classifier and localizer currently report -------------------------

export function EventPanel() {
  const det = useSonar((s) => s.detection);
  const link = useSonar((s) => s.link);

  if (!det) {
    return (
      <Panel title="ACOUSTIC EVENT INTELLIGENCE" right="○">
        <div className="headline">CLASSIFICATION UNAVAILABLE</div>
        <p className="note" style={{ marginTop: "0.4rem" }}>
          {link === "offline" ? "NO DATA LINK. NOTHING IS BEING DETECTED OR ESTIMATED." : "WAITING FOR CLASSIFIER FRAMES FROM THE BACKEND."}
        </p>
      </Panel>
    );
  }
  const meta = CATEGORY_META[det.category];
  const silent = det.category === "silence";
  return (
    <Panel title="ACOUSTIC EVENT INTELLIGENCE" right="●">
      <div style={evt(silent ? "var(--primary)" : meta.color)}>
        <div className="headline">
          {meta.headline}
          {meta.note && <span className="muted"> — {meta.note}</span>}
        </div>
        <div className="bar" role="img" aria-label="Classification confidence">
          <div style={{ width: det.confidence === null || silent ? "0%" : pct(det.confidence) }} />
        </div>
      </div>
      <Row label="SOUND:" value={meta.label + (det.thresholded ? " (BELOW THRESHOLD)" : "")} />
    </Panel>
  );
}

// ---- lower left: link, calibration, terminal -------------------------------------------------

const SERIAL_BAUDS = [9600, 19200, 38400, 57600, 115200, 230400, 460800, 921600] as const;

interface MicOption {
  deviceId: string;
  label: string;
}

export function HardwarePanel() {
  const link = useSonar((s) => s.link);
  const detail = useSonar((s) => s.linkDetail);
  const status = useSonar((s) => s.status);
  const st = useSonar((s) => s.settings);
  const [mics, setMics] = useState<MicOption[]>([]);
  const transport = TRANSPORTS.find((t) => t.id === st.transport) ?? TRANSPORTS[0];
  const linkText = { offline: "OFFLINE", connecting: detail ? `CONNECTING (${detail})` : "CONNECTING", live: "LINK OPEN", sim: "SIMULATION" }[link];

  const refreshMics = async (askPermission = false) => {
    const md = navigator.mediaDevices;
    if (!md?.enumerateDevices) return;
    try {
      let list = await md.enumerateDevices();
      const inputs = list.filter((d) => d.kind === "audioinput");
      if (askPermission && inputs.every((d) => !d.label) && md.getUserMedia) {
        const stream = await md.getUserMedia({ audio: true });
        stream.getTracks().forEach((t) => t.stop());
        list = await md.enumerateDevices();
      }
      setMics(
        list
          .filter((d) => d.kind === "audioinput" && d.deviceId)
          .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `MICROPHONE ${i + 1}` })),
      );
    } catch {
      /* permission denied or devices unavailable */
    }
  };

  useEffect(() => {
    if (st.transport !== "mic") return;
    void refreshMics();
    const md = navigator.mediaDevices;
    if (!md?.addEventListener) return;
    const onChange = () => void refreshMics();
    md.addEventListener("devicechange", onChange);
    return () => md.removeEventListener("devicechange", onChange);
  }, [st.transport, link]);

  const selectTransport = (id: string) => {
    if (id === st.transport) return;
    if (link !== "offline") disconnect();
    updateSettings({ transport: id });
  };

  return (
    <Panel title="HARDWARE LINK" right={link === "live" ? "●" : link === "sim" ? "◐" : "○"}>
      <Row label="STATE:" value={<span className={link === "offline" ? "muted" : "hi"}>{linkText}</span>} />
      {TRANSPORTS.length > 1 && (
        <div className="chips">
          {TRANSPORTS.map((t) => (
            <button type="button" key={t.id} className={`chip ${t.id === st.transport ? "on" : ""}`} onClick={() => selectTransport(t.id)}>{t.label}</button>
          ))}
        </div>
      )}
      {st.transport === "serial" ? (
        <>
          <select
            className="field"
            aria-label="USB serial baud rate"
            value={st.serialBaud}
            onChange={(e) => updateSettings({ serialBaud: Number(e.target.value) })}
          >
            {SERIAL_BAUDS.map((b) => (
              <option key={b} value={b}>USB BAUD: {b}</option>
            ))}
          </select>
          <p className="note" style={{ marginBottom: "0.45rem" }}>
            CONNECT OPENS YOUR USB PORT PICKER (CHROME/EDGE) FOR PICO OR USB-UART.
          </p>
        </>
      ) : st.transport === "mic" ? (
        <>
          <div className="field-row">
            <select
              className="field"
              aria-label="Microphone device"
              value={st.micDeviceId}
              onChange={(e) => {
                updateSettings({ micDeviceId: e.target.value });
                if (link === "live") connect();
              }}
            >
              <option value="">SYSTEM DEFAULT MICROPHONE</option>
              {mics.map((m) => (
                <option key={m.deviceId} value={m.deviceId}>{m.label}</option>
              ))}
            </select>
            <button type="button" className="btn field-btn" onClick={() => void refreshMics(true)}>SCAN</button>
          </div>
          <p className="note" style={{ marginBottom: "0.45rem" }}>
            SELECT LAPTOP OR USB MICROPHONE FOR LIVE AUDIO TELEMETRY.
          </p>
        </>
      ) : (
        <input className="field" aria-label="Backend address" spellCheck={false} placeholder={transport?.addressHint} value={st.address} onChange={(e) => updateSettings({ address: e.target.value })} />
      )}
      <div className="btn-row" style={{ marginBottom: "0.65rem" }}>
        {link === "live" || link === "connecting" ? (
          <button type="button" className="btn on" onClick={disconnect}>DISCONNECT</button>
        ) : (
          <button type="button" className="btn" onClick={connect}>CONNECT</button>
        )}
        {link === "sim" ? (
          <button type="button" className="btn on" onClick={disconnect}>STOP SIMULATION</button>
        ) : (
          <button type="button" className="btn" onClick={startSimulation}>SIMULATE</button>
        )}
      </div>
      <Slider label="FRONT CALIBRATION" display={`${st.frontOffset > 0 ? "+" : ""}${st.frontOffset}°`} min={-180} max={180} step={1} value={st.frontOffset} onChange={(v) => updateSettings({ frontOffset: v })} />
      <Slider label="VISUAL SENSITIVITY" display={st.sensitivity.toFixed(1)} min={0.2} max={3} step={0.1} value={st.sensitivity} onChange={(v) => updateSettings({ sensitivity: v })} />
      {status ? (
        <>
          {status.device && <Row label="DEVICE:" value={status.device} />}
          {status.channels !== null && <Row label="CHANNELS:" value={status.channels} />}
          {status.sampleRate !== null && <Row label="SAMPLE RATE:" value={`${status.sampleRate} HZ`} />}
          {status.model && <Row label="MODEL:" value={status.model} />}
          {status.latencyMs !== null && <Row label="LATENCY:" value={`${status.latencyMs.toFixed(0)} MS`} />}
          {status.firmware && <Row label="FIRMWARE:" value={status.firmware} />}
        </>
      ) : (
        <p className="note">DEVICE DETAILS APPEAR WHEN THE BACKEND REPORTS THEM.</p>
      )}
    </Panel>
  );
}

export function Terminal() {
  const lines = useSonar((s) => s.terminal);
  const link = useSonar((s) => s.link);
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = body.current?.parentElement;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines]);
  return (
    <Panel title="SYSTEM TERMINAL" right={link === "offline" ? "OFFLINE" : link === "sim" ? "SIMULATION" : "ONLINE"} className="terminal">
      <div ref={body} aria-live="off">
        {lines.map((l) => (
          <div key={l.id} className={l.kind === "cmd" ? "t-cmd" : l.kind === "evt" ? "t-evt" : ""}>{l.kind === "cmd" ? `> ${l.text}` : l.text}</div>
        ))}
        <div className="cursor" />
      </div>
    </Panel>
  );
}

// ---- right: signal -------------------------------------------------------------------------

export function MetricsPanel() {
  const m = useSonar((s) => s.metrics);
  const dash = <span className="muted">--</span>;
  return (
    <Panel title="ACOUSTIC SIGNAL METRICS" right={m ? "●" : "○"}>
      <Waveform />
      <div style={{ marginTop: "0.5rem" }}>
        <Row label="SIGNAL LEVEL:" value={m ? (m.db !== null ? `${m.db.toFixed(1)} DBFS` : pct(m.level)) : dash} />
        <Row label="PEAK FREQUENCY:" value={m?.peakHz != null ? `${m.peakHz.toFixed(0)} HZ` : dash} />
        <Row label="SPECTRAL CENTROID:" value={m?.centroidHz != null ? `${m.centroidHz.toFixed(0)} HZ` : dash} />
        <Row label="SNR:" value={m?.snrDb != null ? `${m.snrDb.toFixed(1)} DB` : dash} />
      </div>
    </Panel>
  );
}

const MIC_IDS = DEFAULT_HARDWARE.mics.map((m) => m.id);
export function SpectrumPanel() {
  return (
    <Panel title="SPECTRUM / MICROPHONE ARRAY">
      <Spectrum />
      <MicMeters ids={MIC_IDS} />
    </Panel>
  );
}

// ---- lower right: alert history and rules ----------------------------------------------------

function alertContext(a: Alert): string {
  const base = CATEGORY_META[a.category].context;
  return a.severity === "critical" ? `${base} Configured escalation criteria met.` : base;
}

function AlertFields({ a }: { a: Alert }) {
  return (
    <>
      <Row label="EVENT:" value={CATEGORY_META[a.category].label} />
      <Row label="SEVERITY:" value={<span className={`sev-${a.severity}`} style={{ animation: "none" }}>{a.severity}</span>} />
      <Row label="AZIMUTH:" value={a.azimuth === null ? "UNAVAILABLE" : formatAzimuth(a.azimuth)} />
      {a.azimuth !== null && <Row label="DIRECTION:" value={directionLabel(a.azimuth)} />}
      {a.confidence !== null && <Row label="CONFIDENCE:" value={pct(a.confidence)} />}
      {a.intensityDb !== null && <Row label="INTENSITY:" value={`${a.intensityDb.toFixed(1)} DBFS`} />}
      <Row label="DURATION:" value={secs(a.durationMs)} />
      <Row label="DETECTED:" value={clock(a.firstSeen)} />
      {a.count > 1 && <Row label="OCCURRENCES:" value={`×${a.count}`} />}
    </>
  );
}

const SEV_FILTERS: (Severity | "all")[] = ["all", "info", "warning", "critical"];
const BASE_CYCLE: (Severity | "off")[] = ["info", "warning", "off"];

function RulesEditor({ rules }: { rules: AlertRules }) {
  const st = useSonar((s) => s.settings);
  const c = rules.critical;
  const setCrit = (patch: Partial<AlertRules["critical"]>) => updateRules((r) => ({ ...r, critical: { ...r.critical, ...patch } }));
  return (
    <div className="rules-scroll">
      <p className="note" style={{ marginBottom: "0.4rem" }}>STARTING SEVERITY PER CLASS (CLICK TO CHANGE)</p>
      <div className="chips">
        {EVENT_CATEGORIES.map((cat) => (
          <button type="button" key={cat} className="chip on" onClick={() => updateRules((r) => ({ ...r, base: { ...r.base, [cat]: BASE_CYCLE[(BASE_CYCLE.indexOf(r.base[cat]) + 1) % 3] ?? "info" } }))}>
            {cat}: {rules.base[cat]}
          </button>
        ))}
      </div>
      <Slider label="GROUPING COOLDOWN" display={`${rules.cooldownSec} S`} min={0} max={60} step={1} value={rules.cooldownSec} onChange={(v) => updateRules((r) => ({ ...r, cooldownSec: v }))} />
      <div className="row"><span className="lbl">CRITICAL ESCALATION</span>
        <button type="button" className={`chip ${c.enabled ? "on" : ""}`} aria-pressed={c.enabled} onClick={() => setCrit({ enabled: !c.enabled })}>{c.enabled ? "ENABLED" : "DISABLED"}</button>
      </div>
      {c.enabled && (
        <>
          <div className="chips">
            {EVENT_CATEGORIES.map((cat) => (
              <button type="button" key={cat} aria-pressed={c.categories.includes(cat)} className={`chip ${c.categories.includes(cat) ? "on" : ""}`}
                onClick={() => setCrit({ categories: c.categories.includes(cat) ? c.categories.filter((x) => x !== cat) : [...c.categories, cat] })}>{cat}</button>
            ))}
          </div>
          <Slider label="MIN CONFIDENCE" display={pct(c.minConfidence)} min={0.5} max={1} step={0.01} value={c.minConfidence} onChange={(v) => setCrit({ minConfidence: v })} />
          <Slider label="PERSISTS FOR" display={`${c.minPersistenceSec} S`} min={1} max={30} step={1} value={c.minPersistenceSec} onChange={(v) => setCrit({ minPersistenceSec: v })} />
          <Slider label="OR REPEATS" display={`×${c.minRepeats}`} min={2} max={10} step={1} value={c.minRepeats} onChange={(v) => setCrit({ minRepeats: v })} />
          <Slider label="MIN INTENSITY" display={c.minIntensityDb === null ? "NOT USED" : `${c.minIntensityDb} DBFS`} min={-61} max={0} step={1} value={c.minIntensityDb ?? -61} onChange={(v) => setCrit({ minIntensityDb: v <= -61 ? null : v })} />
        </>
      )}
      <Slider label="TREAT AS UNKNOWN BELOW" display={st.unknownBelow === 0 ? "OFF" : pct(st.unknownBelow)} min={0} max={0.9} step={0.05} value={st.unknownBelow} onChange={(v) => updateSettings({ unknownBelow: v })} />
      <Slider label="LOW LOC. CONFIDENCE BELOW" display={pct(st.lowLocThreshold)} min={0} max={1} step={0.05} value={st.lowLocThreshold} onChange={(v) => updateSettings({ lowLocThreshold: v })} />
      <Slider label="DIRECTION STALE AFTER" display={`${st.staleSec.toFixed(1)} S`} min={0.5} max={10} step={0.5} value={st.staleSec} onChange={(v) => updateSettings({ staleSec: v })} />
    </div>
  );
}

export function AlertsPanel() {
  const alerts = useSonar((s) => s.tracker.alerts);
  const rules = useSonar((s) => s.settings.rules);
  const detailId = useSonar((s) => s.detailId);
  const [tab, setTab] = useState<"events" | "rules">("events");
  const [sev, setSev] = useState<Severity | "all">("all");
  const [cat, setCat] = useState<EventCategory | "all">("all");
  useEffect(() => {
    if (detailId) setTab("events");
  }, [detailId]);
  const shown = alerts.filter((a) => !a.dismissed && (sev === "all" || a.severity === sev) && (cat === "all" || a.category === cat));
  const open = alerts.filter((a) => !a.dismissed && !a.acknowledged).length;
  return (
    <Panel title="EVENTS / ALERT CONTROL" right={open ? `${open} OPEN` : ""} className="alerts-panel">
      <div className="btn-row" style={{ marginBottom: "0.5rem" }}>
        <button type="button" className={`btn ${tab === "events" ? "on" : ""}`} onClick={() => setTab("events")}>RECENT EVENTS</button>
        <button type="button" className={`btn ${tab === "rules" ? "on" : ""}`} onClick={() => setTab("rules")}>ALERT RULES</button>
      </div>
      {tab === "rules" ? (
        <RulesEditor rules={rules} />
      ) : (
        <>
          <div className="chips">
            {SEV_FILTERS.map((s) => (
              <button type="button" key={s} className={`chip ${sev === s ? "on" : ""}`} aria-pressed={sev === s} onClick={() => setSev(s)}>{s}</button>
            ))}
          </div>
          <div className="chips">
            {(["all", ...EVENT_CATEGORIES] as const).map((c) => (
              <button type="button" key={c} className={`chip ${cat === c ? "on" : ""}`} aria-pressed={cat === c} onClick={() => setCat(c)}>{c}</button>
            ))}
          </div>
          <div className="events-list">
            {shown.length === 0 && <p className="note">{alerts.length ? "NO EVENTS MATCH THESE FILTERS." : "NO EVENTS RECORDED THIS SESSION."}</p>}
            {shown.slice(0, 40).map((a) => (
              <div key={a.id} style={evt(CATEGORY_META[a.category].color)}>
                <button type="button" className={`evt-item ${a.acknowledged ? "acked" : ""}`} aria-expanded={detailId === a.id} onClick={() => setDetailId(detailId === a.id ? null : a.id)}>
                  <span className="muted">{clock(a.lastSeen)}</span>
                  <span style={{ color: "var(--evt)" }}>{CATEGORY_META[a.category].label}{a.count > 1 ? ` ×${a.count}` : ""}</span>
                  <span>{a.azimuth === null ? "---" : formatAzimuth(a.azimuth)}</span>
                  <span className={`sev sev-${a.severity}`}>{a.severity === "warning" ? "WARN" : a.severity === "critical" ? "CRIT" : "INFO"}</span>
                </button>
                {detailId === a.id && (
                  <div className="evt-detail">
                    <AlertFields a={a} />
                    <p className="note" style={{ margin: "0.3rem 0 0.5rem", textTransform: "none" }}>{alertContext(a)}</p>
                    <div className="btn-row">
                      <button type="button" className="btn" disabled={a.acknowledged} onClick={() => acknowledgeAlert(a.id)}>{a.acknowledged ? "ACKNOWLEDGED" : "ACKNOWLEDGE"}</button>
                      <button type="button" className="btn" onClick={() => dismissAlert(a.id)}>DISMISS</button>
                      <button type="button" className="btn" onClick={() => openAlertDetails(a)}>DETAILS</button>
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
          <div className="btn-row" style={{ marginTop: "0.45rem" }}>
            <button type="button" className="btn" disabled={alerts.length === 0} onClick={clearHistory}>CLEAR HISTORY</button>
          </div>
        </>
      )}
    </Panel>
  );
}

// ---- floating alert --------------------------------------------------------------------------

/** Active unacknowledged alert; vanishes immediately when no event is detected. */
export function AlertNotice() {
  const det = useSonar((s) => s.detection);
  const currentId = useSonar((s) => s.tracker.currentId);
  const a = useSonar((s) => (currentId ? s.tracker.alerts.find((x) => x.id === currentId) : undefined));
  if (!det || det.category === "silence" || !a || a.acknowledged || a.dismissed) return null;
  const meta = CATEGORY_META[a.category];
  return (
    <div className="alert" role="status" style={evt(meta.color)}>
      <div className="alert-head">
        <span>ACOUSTIC ALERT</span>
        <span className={`sev sev-${a.severity}`}>{a.severity}</span>
      </div>
      <div className="alert-stats">
        <div className="alert-stat">
          <span className="lbl">SOUND</span>
          <span className="val" style={{ color: "var(--evt)" }}>{meta.label}</span>
        </div>
        <div className="alert-stat">
          <span className="lbl">DIRECTION</span>
          <span className="val">{a.azimuth === null ? "UNAVAILABLE" : directionLabel(a.azimuth)}</span>
        </div>
        <div className="alert-stat">
          <span className="lbl">CONFIDENCE</span>
          <span className="val">{a.confidence === null ? "N/A" : pct(a.confidence)}</span>
        </div>
      </div>
      <div className="alert-foot">
        <span className="note alert-note">TIME: {clock(a.firstSeen)}</span>
        <div className="btn-row alert-actions">
          <button type="button" className="btn" onClick={() => acknowledgeAlert(a.id)}>ACKNOWLEDGE</button>
          <button type="button" className="btn" onClick={() => dismissAlert(a.id)}>DISMISS</button>
          <button type="button" className="btn" onClick={() => openAlertDetails(a)}>DETAILS</button>
        </div>
      </div>
    </div>
  );
}

/** Centered modal popup showing full telemetry and classification values for an active detection or alert. */
export function EventDetailsModal() {
  const modal = useSonar((s) => s.detailModal);
  const liveDet = useSonar((s) => s.detection);
  const alerts = useSonar((s) => s.tracker.alerts);
  const currentId = useSonar((s) => s.tracker.currentId);
  const lowLocAt = useSonar((s) => s.settings.lowLocThreshold);

  useEffect(() => {
    if (!modal) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeDetailModal();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [modal]);

  if (!modal) return null;

  const isLive = modal.kind === "live";
  const det = isLive && liveDet && liveDet.category !== "silence" ? liveDet : isLive ? modal.detection : null;
  const linkedAlert = isLive
    ? alerts.find((a) => a.id === (liveDet && liveDet.category !== "silence" ? currentId : modal.alertId))
    : (alerts.find((a) => a.id === modal.alert.id) ?? modal.alert);

  const category = det ? det.category : (linkedAlert?.category ?? "unknown");
  const meta = CATEGORY_META[category];
  const confidence = det ? det.confidence : (linkedAlert?.confidence ?? null);
  const azimuth = det ? det.azimuth : (linkedAlert?.azimuth ?? null);
  const uncertainty = det ? det.uncertainty : null;
  const locQuality = det ? det.locQuality : null;
  const intensityDb = det ? det.intensityDb : (linkedAlert?.intensityDb ?? null);
  const spikeRate = det ? det.spikeRate : null;
  const durationMs = linkedAlert ? linkedAlert.durationMs : det?.durationMs ?? null;
  const lowLoc = locQuality !== null && locQuality < lowLocAt;
  const contextText = linkedAlert ? alertContext(linkedAlert) : meta.context;

  return (
    <div className="modal-backdrop" onClick={closeDetailModal}>
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-label="Acoustic event details"
        style={evt(meta.color)}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <span>{linkedAlert ? `EVENT DETAILS · ${linkedAlert.id}` : "EVENT DETAILS"}</span>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            {linkedAlert && <span className={`sev sev-${linkedAlert.severity}`}>{linkedAlert.severity}</span>}
            <button type="button" className="btn modal-close" onClick={closeDetailModal}>CLOSE</button>
          </div>
        </div>

        <div className="headline">
          {meta.headline}
          {meta.note && <span className="muted"> — {meta.note}</span>}
        </div>
        <div className="bar" role="img" aria-label="Classification confidence">
          <div style={{ width: confidence === null ? "0%" : pct(confidence) }} />
        </div>

        <div className="modal-grid">
          <Row label="EVENT CLASS:" value={meta.label + (det?.thresholded ? " (BELOW THRESHOLD)" : "")} />
          <Row label="CONFIDENCE:" value={confidence === null ? "NOT REPORTED" : pct(confidence)} />
          <Row label="AZIMUTH:" value={azimuth === null ? "UNAVAILABLE" : formatAzimuth(azimuth)} />
          <Row label="DIRECTION:" value={azimuth === null ? "UNAVAILABLE" : directionLabel(azimuth)} />
          <Row label="UNCERTAINTY:" value={uncertainty === null ? "--" : `±${Math.round(uncertainty)}°`} />
          <Row label="LOC. QUALITY:" value={locQuality === null ? "--" : pct(locQuality)} />
          <Row label="DURATION:" value={durationMs === null ? "--" : secs(durationMs)} />
          <Row label="INTENSITY:" value={intensityDb === null ? "--" : `${intensityDb.toFixed(1)} DBFS`} />
          <Row label="SNN SPIKE RATE:" value={spikeRate === null ? "--" : `${spikeRate.toFixed(1)} HZ`} />
          {linkedAlert && <Row label="DETECTED:" value={clock(linkedAlert.firstSeen)} />}
          {linkedAlert && linkedAlert.count > 1 && <Row label="OCCURRENCES:" value={`×${linkedAlert.count}`} />}
        </div>

        {lowLoc && azimuth !== null && <p className="note hi" style={{ marginTop: "0.35rem" }}>LOW LOCALIZATION CONFIDENCE</p>}
        {contextText && (
          <p className="note" style={{ marginTop: "0.45rem", textTransform: "none" }}>
            {contextText} A detection alone does not confirm an emergency.
          </p>
        )}

        <div className="btn-row" style={{ marginTop: "0.75rem" }}>
          {linkedAlert && (
            <>
              <button
                type="button"
                className="btn"
                disabled={linkedAlert.acknowledged}
                onClick={() => acknowledgeAlert(linkedAlert.id)}
              >
                {linkedAlert.acknowledged ? "ACKNOWLEDGED" : "ACKNOWLEDGE"}
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => {
                  dismissAlert(linkedAlert.id);
                  closeDetailModal();
                }}
              >
                DISMISS
              </button>
            </>
          )}
          <button type="button" className="btn on" onClick={closeDetailModal}>CLOSE</button>
        </div>
      </div>
    </div>
  );
}

/** Text of the label the 3D scene pins to the sound source. */
export function EventLabelContent() {
  const det = useSonar((s) => s.detection);
  const lowLocAt = useSonar((s) => s.settings.lowLocThreshold);
  if (!det || det.category === "silence") return null;
  const meta = CATEGORY_META[det.category];
  return (
    <div style={evt(meta.color)}>
      <b>{meta.headline}</b>
      {det.azimuth === null ? (
        <span className="hi">DIRECTION UNAVAILABLE</span>
      ) : (
        <>
          AZIMUTH: {formatAzimuth(det.azimuth)}{det.uncertainty !== null && ` ±${Math.round(det.uncertainty)}°`}<br />
          DIRECTION: {directionLabel(det.azimuth)}
          {det.locQuality !== null && det.locQuality < lowLocAt && (<><br /><span className="hi">LOW LOCALIZATION CONFIDENCE</span></>)}
        </>
      )}
      {meta.note && (<><br /><span className="muted">{meta.note}</span></>)}
    </div>
  );
}
