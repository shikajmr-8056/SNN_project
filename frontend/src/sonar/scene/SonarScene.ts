import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { azimuthToXZ, lerpAngle } from "../angles";
import { CATEGORY_META, type WaveProfile } from "../categories";
import type { HardwareGeometry } from "../hardware";
import { live, SPECTRUM_BINS } from "../live";
import { getTheme, type ThemeId } from "../themes";
import { buildPrototype, type PrototypeModel } from "./prototype";
import * as sh from "./shaders";

export type ViewName = "perspective" | "top" | "iso";

// Scene units. Radii are visual placement only and never encode a measured source distance.
const FIELD_Y = -0.6;
const R_IN = 2.25;
const R_OUT = 4.6;
const R_MARKER = 4.45;
const R_HISTORY = 4.78;
const R_LABEL = 5.05;
const RING_RADII = [2.55, 2.9, 3.25] as const;
const RING_POINTS = 180;
const BAR_COUNT = 96;
const BAR_RADIUS = 3.72;
const HISTORY_MAX = 24;
const HISTORY_FADE_MS = 9000;
const SECTOR_SPREAD = (22 * Math.PI) / 180;
const TARGET = new THREE.Vector3(0, 0, 0);
const VIEW_TWEEN_MS = 1000;
const VIEWS: Record<ViewName, THREE.Vector3> = {
  perspective: new THREE.Vector3(0, 6.8, 10.3),
  top: new THREE.Vector3(0, 14.5, 0.001),
  iso: new THREE.Vector3(7.2, 7.0, 7.2),
};
const IDLE_SWAY_RAD = 0.05;

const damp = (rate: number, dt: number) => 1 - Math.exp(-rate * dt);

function textSprite(text: string, color: string, height: number, opacity: number): THREE.Sprite {
  const c = document.createElement("canvas");
  const ctx = c.getContext("2d");
  const px = 30;
  const font = `${px}px "TheGoodMonolith", ui-monospace, Menlo, monospace`;
  let w = 64;
  if (ctx) {
    ctx.font = font;
    w = Math.ceil(ctx.measureText(text).width) + 16;
  }
  c.width = w;
  c.height = px + 14;
  if (ctx) {
    ctx.font = font;
    ctx.fillStyle = "#ffffff";
    ctx.textBaseline = "middle";
    ctx.fillText(text, 8, c.height / 2 + 1);
  }
  const mat = new THREE.SpriteMaterial({
    map: new THREE.CanvasTexture(c),
    color: new THREE.Color(color),
    transparent: true,
    opacity,
    depthWrite: false,
    depthTest: false,
    sizeAttenuation: false,
  });
  const s = new THREE.Sprite(mat);
  s.scale.set((height * w) / c.height, height, 1);
  return s;
}

function glowTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d");
  if (ctx) {
    const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
    g.addColorStop(0, "rgba(255,255,255,1)");
    g.addColorStop(0.18, "rgba(255,255,255,0.85)");
    g.addColorStop(0.45, "rgba(255,255,255,0.18)");
    g.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 128, 128);
  }
  return new THREE.CanvasTexture(c);
}

export class SonarScene {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private clock = new THREE.Clock();
  private raf = 0;
  private ro: ResizeObserver;
  private proto: PrototypeModel;

  private level = 0;
  private spec = new Float32Array(SPECTRUM_BINS);
  private specData = new Uint8Array(SPECTRUM_BINS);
  private specTex: THREE.DataTexture;
  private micLevels = new Float32Array(8);

  private az = 0;
  private dirStrength = 0;
  private eventMix = 0;
  private wavePhase = 0;
  private wave: WaveProfile = CATEGORY_META.silence.wave;
  private accent = new THREE.Color();
  private secondary = new THREE.Color();
  private glowColor = new THREE.Color();
  private barColor = new THREE.Color();
  private targetAccent = new THREE.Color();
  private targetSecondary = new THREE.Color();
  private targetGlow = new THREE.Color();
  private targetBar = new THREE.Color();
  private eventColor = new THREE.Color();
  private targetColor = new THREE.Color();
  private tmpColor = new THREE.Color();

  private shellU = { time: { value: 0 }, color: { value: new THREE.Color() }, audioLevel: { value: 0 }, uBass: { value: 0 }, uHigh: { value: 0 } };
  private glowU = { time: { value: 0 }, color: { value: new THREE.Color() }, audioLevel: { value: 0 } };
  private particleU = { time: { value: 0 }, uBoost: { value: 1 } };
  private polarU = { uRin: { value: R_IN }, uRout: { value: R_OUT }, uDir: { value: 0 }, uSpread: { value: SECTOR_SPREAD } };
  private fieldU;
  private waveU;
  private shell: THREE.Mesh;

  private micSprites: THREE.Sprite[] = [];
  private compassMats: THREE.LineBasicMaterial[] = [];
  private cardinalSprites: THREE.Sprite[] = [];
  private particleAttr: THREE.BufferAttribute | null = null;
  private particlePaletteIdx: Uint8Array | null = null;

  private rings: { attr: THREE.BufferAttribute; arr: Float32Array; mat: THREE.LineBasicMaterial }[] = [];
  private barArr = new Float32Array(BAR_COUNT * 6);
  private barAttr: THREE.BufferAttribute;
  private barMat: THREE.LineBasicMaterial;

  private dirGroup = new THREE.Group();
  private beamMat: THREE.LineBasicMaterial;
  private headMat: THREE.MeshBasicMaterial;
  private marker: THREE.Sprite;
  private histPos = new Float32Array(HISTORY_MAX * 3);
  private histCol = new Float32Array(HISTORY_MAX * 4);
  private histGeom = new THREE.BufferGeometry();
  private history: THREE.Points;

  private tween: { from: THREE.Spherical; to: THREE.Spherical; dTheta: number; start: number } | null = null;
  private tweenSph = new THREE.Spherical();
  private view: ViewName = "perspective";
  private idleMotion = true;
  private interacting = false;
  private sway = 0;
  private swayPhase = 0;
  private swayMix = 1;
  private labelInset = 0;
  private proj = new THREE.Vector3();
  private ready = false;

  constructor(
    private container: HTMLElement,
    private labelEl: HTMLElement | null,
    hw: HardwareGeometry,
    initialTheme: ThemeId = "red",
  ) {
    // Colours are authored as display values and written straight to the framebuffer.
    THREE.ColorManagement.enabled = false;
    const theme = getTheme(initialTheme);
    this.accent.set(theme.scene.primary);
    this.secondary.set(theme.scene.secondary);
    this.glowColor.set(theme.scene.glow);
    this.barColor.set(theme.scene.bar);
    this.targetAccent.copy(this.accent);
    this.targetSecondary.copy(this.secondary);
    this.targetGlow.copy(this.glowColor);
    this.targetBar.copy(this.barColor);
    this.eventColor.copy(this.accent);
    this.targetColor.copy(this.accent);
    this.shellU.color.value.copy(this.accent);
    this.glowU.color.value.copy(this.accent);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance", stencil: false });
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.scene.fog = new THREE.FogExp2(0x0a0e17, 0.05);
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.1, 1000);
    this.camera.position.copy(VIEWS.perspective);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.copy(TARGET);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.1;
    this.controls.rotateSpeed = 0.5;
    this.controls.zoomSpeed = 0.7;
    this.controls.enablePan = false;
    this.controls.minDistance = 3.5;
    this.controls.maxDistance = 26;
    this.controls.addEventListener("start", () => {
      this.interacting = true;
      this.tween = null;
      this.controls.enableDamping = true;
      this.swayPhase = 0;
      this.sway = 0;
      this.swayMix = 0;
    });
    this.controls.addEventListener("end", () => (this.interacting = false));

    this.specTex = new THREE.DataTexture(this.specData, SPECTRUM_BINS, 1, THREE.RedFormat);
    this.specTex.magFilter = THREE.LinearFilter;
    this.specTex.minFilter = THREE.LinearFilter;
    this.specTex.needsUpdate = true;

    this.fieldU = { ...this.polarU, uSpec: { value: this.specTex }, uTime: { value: 0 }, uLevel: { value: 0 }, uDirStrength: { value: 0 }, uBase: { value: new THREE.Color(theme.scene.primary) }, uEvent: { value: this.eventColor } };
    this.waveU = { ...this.polarU, uColor: { value: this.eventColor }, uStrength: { value: 0 }, uBands: { value: 3 }, uPhase: { value: 0 }, uSharp: { value: 0.1 }, uGate: { value: 1 }, uWave: { value: 0 }, uImpact: { value: -1 }, uUnc: { value: 0 } };

    // --- prototype hologram (rigid) and the audio-reactive shell around it
    this.proto = buildPrototype(hw, this.accent.getHex(), this.glowColor.getHex());
    this.scene.add(this.proto.group);
    hw.mics.forEach((m, i) => {
      const p = this.proto.micPositions[i];
      if (!p) return;
      const s = textSprite(m.id, theme.scene.glow, 0.02, 0.85);
      s.position.set(p.x * 1.22, p.y + 0.22, p.z * 1.22);
      this.micSprites.push(s);
      this.scene.add(s);
    });

    this.shell = new THREE.Mesh(
      new THREE.IcosahedronGeometry(2, 4),
      new THREE.ShaderMaterial({ uniforms: this.shellU, vertexShader: sh.shellVert, fragmentShader: sh.shellFrag, wireframe: true, transparent: true, depthWrite: false }),
    );
    this.scene.add(this.shell);
    this.scene.add(
      new THREE.Mesh(
        new THREE.SphereGeometry(2.4, 32, 32),
        new THREE.ShaderMaterial({ uniforms: this.glowU, vertexShader: sh.glowVert, fragmentShader: sh.glowFrag, transparent: true, side: THREE.BackSide, blending: THREE.AdditiveBlending, depthWrite: false }),
      ),
    );

    // --- acoustic field floor + wavefront layer
    const fieldGeom = new THREE.RingGeometry(R_IN, R_OUT, 132, 22);
    fieldGeom.rotateX(-Math.PI / 2);
    const field = new THREE.Mesh(fieldGeom, new THREE.ShaderMaterial({ uniforms: this.fieldU, vertexShader: sh.fieldVert, fragmentShader: sh.fieldFrag, wireframe: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    field.position.y = FIELD_Y;
    this.scene.add(field);
    const waveGeom = new THREE.RingGeometry(R_IN, R_OUT, 160, 1);
    waveGeom.rotateX(-Math.PI / 2);
    const waves = new THREE.Mesh(waveGeom, new THREE.ShaderMaterial({ uniforms: this.waveU, vertexShader: sh.waveVert, fragmentShader: sh.waveFrag, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
    waves.position.y = FIELD_Y + 0.02;
    this.scene.add(waves);

    // --- frequency rings and radial spectrum bars
    [this.accent, this.secondary, this.glowColor].forEach((color) => {
      const arr = new Float32Array(RING_POINTS * 3);
      const attr = new THREE.BufferAttribute(arr, 3);
      attr.setUsage(THREE.DynamicDrawUsage);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", attr);
      const mat = new THREE.LineBasicMaterial({ color: color.getHex(), transparent: true, opacity: 0.4, blending: THREE.AdditiveBlending, depthWrite: false });
      const loop = new THREE.LineLoop(g, mat);
      loop.frustumCulled = false;
      this.scene.add(loop);
      this.rings.push({ attr, arr, mat });
    });
    this.barAttr = new THREE.BufferAttribute(this.barArr, 3);
    this.barAttr.setUsage(THREE.DynamicDrawUsage);
    const barGeom = new THREE.BufferGeometry();
    barGeom.setAttribute("position", this.barAttr);
    this.barMat = new THREE.LineBasicMaterial({ color: this.barColor.getHex(), transparent: true, opacity: 0.7, blending: THREE.AdditiveBlending, depthWrite: false });
    const bars = new THREE.LineSegments(barGeom, this.barMat);
    bars.frustumCulled = false;
    this.scene.add(bars);

    this.buildCompass(theme.scene.primary);

    // --- direction-of-arrival indicator (children lie along -Z = azimuth 0; group yaw = -azimuth)
    const y = FIELD_Y + 0.04;
    this.beamMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
    this.headMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
    const beamGeom = new THREE.BufferGeometry();
    beamGeom.setAttribute("position", new THREE.Float32BufferAttribute([0, y, -R_MARKER, 0, y, -2.5, 0, y, -R_MARKER, 0, y + 0.7, -R_MARKER], 3));
    this.dirGroup.add(new THREE.LineSegments(beamGeom, this.beamMat));
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.42, 4), this.headMat);
    head.rotation.x = Math.PI / 2; // tip toward the array
    head.position.set(0, y, -2.55);
    this.dirGroup.add(head);
    this.marker = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(), transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false }));
    this.marker.position.set(0, y, -R_MARKER);
    this.dirGroup.add(this.marker);
    this.scene.add(this.dirGroup);

    this.histGeom.setAttribute("position", new THREE.BufferAttribute(this.histPos, 3));
    this.histGeom.setAttribute("color", new THREE.BufferAttribute(this.histCol, 4));
    this.histGeom.setDrawRange(0, 0);
    this.history = new THREE.Points(this.histGeom, new THREE.PointsMaterial({ size: 4, sizeAttenuation: false, vertexColors: true, transparent: true, depthWrite: false }));
    this.history.frustumCulled = false;
    this.scene.add(this.history);

    this.buildParticles();

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(container);
    this.resize();
    this.frame();
  }

  /** Fixed angular reference: rings, 5° ticks and the eight bearing labels. */
  private buildCompass(primaryHex: string): void {
    const mat = new THREE.LineBasicMaterial({ color: primaryHex, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false });
    const strong = new THREE.LineBasicMaterial({ color: primaryHex, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false });
    this.compassMats.push(mat, strong);
    for (const r of [R_IN, 3.45, R_OUT]) {
      const loop = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(new THREE.EllipseCurve(0, 0, r, r).getPoints(160)), r === R_OUT ? strong : mat);
      loop.rotation.x = Math.PI / 2;
      loop.position.y = FIELD_Y;
      this.scene.add(loop);
    }
    const minor: number[] = [];
    const major: number[] = [];
    for (let a = 0; a < 360; a += 5) {
      const [x, z] = azimuthToXZ(a);
      const isMajor = a % 45 === 0;
      const len = isMajor ? 0.26 : a % 15 === 0 ? 0.14 : 0.07;
      (isMajor ? major : minor).push(x * R_OUT, FIELD_Y, z * R_OUT, x * (R_OUT + len), FIELD_Y, z * (R_OUT + len));
      if (isMajor) major.push(x * R_IN, FIELD_Y, z * R_IN, x * (R_IN + 0.18), FIELD_Y, z * (R_IN + 0.18));
    }
    for (const [pts, m] of [[minor, mat], [major, strong]] as const) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      this.scene.add(new THREE.LineSegments(g, m));
    }
    const names: Record<number, string> = { 0: "000° FRONT", 90: "090° RIGHT", 180: "180° REAR", 270: "270° LEFT" };
    for (let a = 0; a < 360; a += 45) {
      const cardinal = a % 90 === 0;
      const s = textSprite(names[a] ?? `${String(a).padStart(3, "0")}°`, cardinal ? primaryHex : "#c2b8b2", cardinal ? 0.024 : 0.021, cardinal ? 0.95 : 0.6);
      const [x, z] = azimuthToXZ(a);
      s.position.set(x * R_LABEL, FIELD_Y + 0.05, z * R_LABEL);
      if (cardinal) this.cardinalSprites.push(s);
      this.scene.add(s);
    }
  }

  private buildParticles(): void {
    const n = 3000;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    const size = new Float32Array(n).fill(0.05);
    const paletteIdx = new Uint8Array(n);
    const palette = [this.accent, this.secondary, this.glowColor];
    for (let i = 0; i < n; i++) {
      const idx = Math.floor(Math.random() * 3);
      paletteIdx[i] = idx;
      const c = palette[idx] ?? this.accent;
      for (let k = 0; k < 3; k++) pos[i * 3 + k] = (Math.random() - 0.5) * 100;
      col[i * 3] = c.r;
      col[i * 3 + 1] = c.g;
      col[i * 3 + 2] = c.b;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    this.particleAttr = new THREE.BufferAttribute(col, 3);
    this.particlePaletteIdx = paletteIdx;
    g.setAttribute("color", this.particleAttr);
    g.setAttribute("size", new THREE.BufferAttribute(size, 1));
    this.scene.add(new THREE.Points(g, new THREE.ShaderMaterial({ uniforms: this.particleU, vertexShader: sh.particleVert, fragmentShader: sh.particleFrag, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, vertexColors: true })));
  }

  setTheme(themeId: ThemeId): void {
    const theme = getTheme(themeId);
    this.targetAccent.set(theme.scene.primary);
    this.targetSecondary.set(theme.scene.secondary);
    this.targetGlow.set(theme.scene.glow);
    this.targetBar.set(theme.scene.bar);
    if (this.particleAttr && this.particlePaletteIdx) {
      const palette = [this.targetAccent, this.targetSecondary, this.targetGlow];
      const arr = this.particleAttr.array as Float32Array;
      for (let i = 0; i < this.particlePaletteIdx.length; i++) {
        const c = palette[this.particlePaletteIdx[i] ?? 0] ?? this.targetAccent;
        arr[i * 3] = c.r;
        arr[i * 3 + 1] = c.g;
        arr[i * 3 + 2] = c.b;
      }
      this.particleAttr.needsUpdate = true;
    }
  }

  setView(view: ViewName): void {
    this.view = view;
    this.swayPhase = 0;
    this.sway = 0;
    this.swayMix = 0;
    this.controls.enableDamping = false;
    this.controls.update();
    const from = new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(TARGET));
    const to = new THREE.Spherical().setFromVector3(VIEWS[view].clone().sub(TARGET));
    const dTheta = Math.atan2(Math.sin(to.theta - from.theta), Math.cos(to.theta - from.theta));
    this.tween = { from, to, dTheta, start: performance.now() };
  }
  setIdleMotion(on: boolean): void {
    this.idleMotion = on;
  }
  setShowHistory(on: boolean): void {
    this.history.visible = on;
  }
  /** Horizontal space (px) the side panels cover, so the event label stays readable. */
  setLabelInset(px: number): void {
    this.labelInset = px;
  }

  private resize(): void {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  private frame = (): void => {
    this.raf = requestAnimationFrame(this.frame);
    const dt = Math.min(this.clock.getDelta(), 0.05);
    const t = this.clock.elapsedTime;
    const now = performance.now();

    // --- signal: only measured telemetry moves these; stale data decays to the calm idle state
    const fresh = now - live.telemetryAt < 700;
    const sens = live.sensitivity;
    const k = damp(10, dt);
    this.level += ((fresh ? Math.min(1, live.level * sens) : 0) - this.level) * k;
    let bass = 0;
    let high = 0;
    for (let i = 0; i < SPECTRUM_BINS; i++) {
      const target = fresh ? Math.min(1, (live.spectrum[i] ?? 0) * sens) : 0;
      const v = (this.spec[i] ?? 0) + (target - (this.spec[i] ?? 0)) * k;
      this.spec[i] = v;
      this.specData[i] = v * 255;
      if (i < 10) bass += v / 10;
      else if (i >= 32) high += v / 32;
    }
    this.specTex.needsUpdate = true;
    const level = this.level;

    // --- theme color smoothing
    const tk = damp(8, dt);
    this.accent.lerp(this.targetAccent, tk);
    this.secondary.lerp(this.targetSecondary, tk);
    this.glowColor.lerp(this.targetGlow, tk);
    this.barColor.lerp(this.targetBar, tk);
    this.fieldU.uBase.value.copy(this.accent);
    this.proto.line.color.copy(this.accent);
    this.proto.fill.color.copy(this.accent);
    this.proto.dim.color.copy(this.glowColor);
    for (const pm of this.proto.pointsMats) pm.color.copy(this.accent);
    for (const s of this.micSprites) s.material.color.copy(this.glowColor);
    for (const m of this.compassMats) m.color.copy(this.accent);
    for (const s of this.cardinalSprites) s.material.color.copy(this.accent);
    this.rings[0]?.mat.color.copy(this.accent);
    this.rings[1]?.mat.color.copy(this.secondary);
    this.rings[2]?.mat.color.copy(this.glowColor);
    this.barMat.color.copy(this.barColor);

    // --- event + direction state
    const cat = live.category;
    const active = cat !== null && cat !== "silence";
    if (active) {
      const meta = CATEGORY_META[cat];
      this.wave = meta.wave;
      this.targetColor.set(meta.color);
    } else {
      this.targetColor.copy(this.targetAccent);
    }
    this.eventMix += ((active ? 1 : 0) - this.eventMix) * damp(4, dt);
    this.eventColor.lerp(this.targetColor, damp(8, dt));
    const dirFresh = active && live.azimuth !== null && now - live.directionAt < live.staleMs;
    if (dirFresh && live.azimuth !== null) {
      // Shortest-arc smoothing: 359° -> 1° crosses the front, never sweeps the long way round.
      this.az = this.dirStrength < 0.03 ? live.azimuth : lerpAngle(this.az, live.azimuth, damp(6, dt));
    }
    const dirTarget = dirFresh ? (live.lowLoc ? 0.4 : 1) : 0;
    this.dirStrength += (dirTarget - this.dirStrength) * damp(dirTarget > this.dirStrength ? 8 : 1.6, dt);
    const ds = this.dirStrength;
    const azRad = (this.az * Math.PI) / 180;

    this.polarU.uDir.value = azRad;
    this.wavePhase += dt * this.wave.speed;
    const w = this.waveU;
    w.uStrength.value = ds * this.wave.strength;
    w.uBands.value = this.wave.bands;
    w.uPhase.value = this.wavePhase;
    w.uSharp.value = this.wave.sharp;
    w.uGate.value = this.wave.gateHz > 0 ? 0.25 + 0.75 * THREE.MathUtils.smoothstep(Math.sin(t * Math.PI * 2 * this.wave.gateHz), -0.2, 0.2) : 1;
    w.uWave.value = this.wave.burst ? 0 : 0.45 + level * 0.9;
    const burst = (now - live.onsetAt) / 900;
    w.uImpact.value = this.wave.burst && burst < 1 ? burst : -1;
    w.uUnc.value = live.uncertainty !== null ? (Math.min(170, live.uncertainty) * Math.PI) / 180 : 0;

    const f = this.fieldU;
    f.uTime.value = t;
    f.uLevel.value = level;
    f.uDirStrength.value = ds;

    this.tmpColor.copy(this.accent).lerp(this.eventColor, this.eventMix * 0.4);
    this.shellU.color.value.copy(this.tmpColor);
    this.glowU.color.value.copy(this.tmpColor);
    this.shellU.time.value = this.glowU.time.value = this.particleU.time.value = t;
    this.shellU.audioLevel.value = this.glowU.audioLevel.value = level;
    this.shellU.uBass.value = bass;
    this.shellU.uHigh.value = high;
    this.particleU.uBoost.value = 1 + level * 1.6;
    this.shell.rotation.y += dt * 0.04; // ambient only; the shell carries no directional meaning

    // --- frequency rings (three bands) and radial bars, straight from the spectrum
    this.rings.forEach((ring, r) => {
      const base = RING_RADII[r] ?? 3;
      const start = r * 16;
      for (let i = 0; i < RING_POINTS; i++) {
        const frac = i / RING_POINTS;
        const mirrored = frac < 0.5 ? frac * 2 : (1 - frac) * 2;
        const v = this.spec[start + Math.floor(mirrored * 27)] ?? 0;
        const rad = base * (1 + v * 0.22);
        const a = frac * Math.PI * 2;
        ring.arr[i * 3] = Math.sin(a) * rad;
        ring.arr[i * 3 + 1] = FIELD_Y + 0.03 + v * 0.22;
        ring.arr[i * 3 + 2] = -Math.cos(a) * rad;
      }
      ring.attr.needsUpdate = true;
      ring.mat.opacity = 0.3 + level * 0.6;
    });
    for (let i = 0; i < BAR_COUNT; i++) {
      const frac = i / BAR_COUNT;
      const mirrored = frac < 0.5 ? frac * 2 : (1 - frac) * 2;
      const v = this.spec[Math.floor(mirrored * (SPECTRUM_BINS - 1))] ?? 0;
      const a = frac * Math.PI * 2;
      const x = Math.sin(a) * BAR_RADIUS;
      const z = -Math.cos(a) * BAR_RADIUS;
      this.barArr.set([x, FIELD_Y, z, x, FIELD_Y + 0.03 + v * 1.25, z], i * 6);
    }
    this.barAttr.needsUpdate = true;
    this.barMat.opacity = 0.35 + level * 0.6;

    // --- microphones: each glow follows its own measured channel level
    this.proto.micGlows.forEach((glow, i) => {
      const target = fresh && i < live.micCount ? Math.min(1, (live.mics[i] ?? 0) * sens) : 0;
      const v = (this.micLevels[i] ?? 0) + (target - (this.micLevels[i] ?? 0)) * k;
      this.micLevels[i] = v;
      glow.material.opacity = v * 0.85;
      glow.material.color.copy(this.tmpColor);
      glow.scale.setScalar(1 + v * 0.25);
    });
    this.proto.line.opacity = 0.8 + level * 0.2;

    // --- direction indicator
    this.dirGroup.rotation.y = -azRad;
    this.dirGroup.visible = ds > 0.01;
    const pulse = this.wave.pulse ? 0.65 + 0.35 * Math.sin(t * 9) : 1;
    this.beamMat.color.copy(this.eventColor);
    this.headMat.color.copy(this.eventColor);
    this.marker.material.color.copy(this.eventColor);
    this.beamMat.opacity = ds * 0.9;
    this.headMat.opacity = ds * 0.9;
    this.marker.material.opacity = ds * pulse;
    this.marker.scale.setScalar(0.85 + (this.wave.pulse ? 0.35 * Math.sin(t * 9) : 0) + level * 0.3);

    if (this.history.visible) {
      const n = Math.min(HISTORY_MAX, live.history.length);
      for (let i = 0; i < n; i++) {
        const h = live.history[live.history.length - 1 - i];
        if (!h) continue;
        const fade = Math.max(0, 1 - (now - h.at) / HISTORY_FADE_MS) * 0.8;
        const [x, z] = azimuthToXZ(h.azimuth);
        this.histPos.set([x * R_HISTORY, FIELD_Y + 0.04, z * R_HISTORY], i * 3);
        // Fade through alpha: on the transparent canvas a dark additive point would show as a black dot.
        this.histCol.set([this.eventColor.r, this.eventColor.g, this.eventColor.b, fade], i * 4);
      }
      this.histGeom.setDrawRange(0, n);
      (this.histGeom.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
      (this.histGeom.getAttribute("color") as THREE.BufferAttribute).needsUpdate = true;
    }

    // --- camera
    const shouldSway = this.idleMotion && !this.interacting && !this.tween && this.view !== "top";
    this.swayMix += ((shouldSway ? 1 : 0) - this.swayMix) * damp(3.5, dt);

    if (this.tween) {
      const p = Math.min(1, (now - this.tween.start) / VIEW_TWEEN_MS);
      const e = p * p * p * (p * (p * 6 - 15) + 10);
      const { from, dTheta, to } = this.tween;
      this.tweenSph.set(
        THREE.MathUtils.lerp(from.radius, to.radius, e),
        THREE.MathUtils.lerp(from.phi, to.phi, e),
        from.theta + dTheta * e,
      );
      this.camera.position.setFromSpherical(this.tweenSph).add(TARGET);
      if (p >= 1) {
        this.tween = null;
        this.controls.enableDamping = true;
        this.swayPhase = 0;
        this.sway = 0;
      }
    } else if (!this.interacting && this.view !== "top" && this.swayMix > 0.001) {
      // A few degrees of sway for depth. Never a continuous spin, and never in the top-down
      // monitoring view, so bearings on screen stay where they are.
      if (shouldSway) this.swayPhase += dt * 0.25;
      const next = Math.sin(this.swayPhase) * IDLE_SWAY_RAD * this.swayMix;
      const d = next - this.sway;
      this.sway = next;
      const p = this.camera.position;
      const c = Math.cos(d);
      const s = Math.sin(d);
      p.set(p.x * c - p.z * s, p.y, p.x * s + p.z * c);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);

    this.placeLabel(ds);
    if (!this.ready) {
      this.ready = true;
      this.container.dataset["sceneReady"] = "true";
    }
  };

  /** Pins the floating event label to the source marker, or above the array when no direction exists. */
  private placeLabel(ds: number): void {
    const el = this.labelEl;
    if (!el) return;
    const show = this.eventMix > 0.15 && live.category !== null && live.category !== "silence";
    if (!show) {
      el.style.opacity = "0";
      return;
    }
    if (ds > 0.08) {
      const a = (this.az * Math.PI) / 180;
      this.proj.set(Math.sin(a) * R_MARKER, FIELD_Y + 0.8, -Math.cos(a) * R_MARKER);
    } else this.proj.set(0, 2.5, 0);
    this.proj.project(this.camera);
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    const vh = this.container.parentElement?.clientHeight || h;
    const top = this.container.offsetTop;
    const lw = el.offsetWidth;
    const x = Math.min(w - this.labelInset - lw - 12, Math.max(this.labelInset + 12, (this.proj.x * 0.5 + 0.5) * w + 14));
    const y = Math.min(vh - el.offsetHeight - 70, Math.max(70, top + (-this.proj.y * 0.5 + 0.5) * h - el.offsetHeight));
    el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
    el.style.opacity = this.proj.z < 1 ? "1" : "0";
  }

  resetCamera(): void {
    this.setView("perspective");
  }

  dispose(): void {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.controls.dispose();
    this.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
      const mat = m.material;
      if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
      else mat?.dispose();
    });
    this.specTex.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    delete this.container.dataset["sceneReady"];
  }
}

if (import.meta.hot) {
  import.meta.hot.accept(() => window.location.reload());
}
