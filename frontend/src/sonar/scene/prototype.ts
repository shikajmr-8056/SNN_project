import * as THREE from "three";
import { rotateXZ, type HardwareGeometry } from "../hardware";

/**
 * Hologram of the physical prototype, built from HardwareGeometry (mm), so changing board size
 * or mic positions there rebuilds it. The group is rigid: nothing here deforms with audio.
 *
 * To use the real CAD model instead: load a GLB with GLTFLoader, wrap each mesh's geometry in
 * EdgesGeometry with `line` below, add it to `group` in place of the generated parts, and keep
 * `micGlows` (one per channel, in channel order) positioned over the real microphone ports.
 */
export interface PrototypeModel {
  group: THREE.Group;
  micGlows: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>[];
  /** Scene-unit positions of the mic ports, in channel order. */
  micPositions: THREE.Vector3[];
  line: THREE.LineBasicMaterial;
  dim: THREE.LineBasicMaterial;
  fill: THREE.MeshBasicMaterial;
  pointsMats: THREE.PointsMaterial[];
}

const PICO = { w: 51, d: 21, t: 1 };
const MIC_DIA = 14;
const PITCH = 2.54;

export function buildPrototype(hw: HardwareGeometry, color: number, dimColor = 0xffb3ab): PrototypeModel {
  const s = 1 / hw.mmPerUnit;
  const group = new THREE.Group();
  const line = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false });
  const dim = new THREE.LineBasicMaterial({ color: dimColor, transparent: true, opacity: 0.38, blending: THREE.AdditiveBlending, depthWrite: false });
  const fill = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.05, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
  const pointsMats: THREE.PointsMaterial[] = [];

  /** Box in mm: centre (x, y, z), size (w, h, d). */
  const box = (x: number, y: number, z: number, w: number, h: number, d: number, mat = line, solid = false, target: THREE.Group = group) => {
    const g = new THREE.BoxGeometry(w * s, h * s, d * s);
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(g), mat);
    e.position.set(x * s, y * s, z * s);
    target.add(e);
    if (solid) {
      const m = new THREE.Mesh(g, fill);
      m.position.copy(e.position);
      target.add(m);
    }
  };
  const segments = (pts: number[], mat: THREE.LineBasicMaterial, target: THREE.Group = group) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pts.map((v) => v * s), 3));
    target.add(new THREE.LineSegments(g, mat));
  };
  const dots = (pts: number[], size: number, opacity: number, target: THREE.Group = group) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pts.map((v) => v * s), 3));
    const mat = new THREE.PointsMaterial({ color, size, sizeAttenuation: false, transparent: true, opacity, blending: THREE.AdditiveBlending, depthWrite: false });
    pointsMats.push(mat);
    target.add(new THREE.Points(g, mat));
  };

  // Perfboard with its hole grid.
  const { width: bw, depth: bd, thickness: bt } = hw.board;
  box(0, 0, 0, bw, bt, bd, line, true);
  const holes: number[] = [];
  for (let x = -bw / 2 + PITCH * 1.5; x < bw / 2 - PITCH; x += PITCH * 2)
    for (let z = -bd / 2 + PITCH * 1.5; z < bd / 2 - PITCH; z += PITCH * 2) holes.push(x, bt / 2, z);
  dots(holes, 1.4, 0.4);
  for (const [cx, cz] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const) {
    // mounting holes
    const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(new THREE.EllipseCurve(0, 0, 1.6 * s, 1.6 * s).getPoints(16)), dim);
    ring.rotation.x = Math.PI / 2;
    ring.position.set(cx * (bw / 2 - 3.5) * s, (bt / 2) * s, cz * (bd / 2 - 3.5) * s);
    group.add(ring);
  }

  // Raspberry Pi Pico 2 W mounted vertically on header pins: Wi-Fi shield at Top (-z / 0 deg "up"), USB at Bottom (+z / 180 deg).
  const px = hw.pico.x;
  const pz = hw.pico.z;
  const py = bt / 2 + 3;
  const picoGroup = new THREE.Group();
  picoGroup.position.set(px * s, 0, pz * s);
  picoGroup.rotation.y = Math.PI / 2;
  group.add(picoGroup);

  box(0, py, 0, PICO.w, PICO.t, PICO.d, line, true, picoGroup);
  box(-PICO.w / 2 + 2.2, py + 1.8, 0, 5.6, 2.6, 7.6, line, false, picoGroup); // micro-USB (+z Bottom)
  box(-2, py + 0.9, 0, 7, 0.8, 7, line, true, picoGroup); // RP2350
  box(PICO.w / 2 - 12, py + 1.3, 0, 10, 1.6, 12, line, true, picoGroup); // wireless module shield (-z Top)
  box(-13, py + 1.2, 4, 3.5, 1.4, 3, line, false, picoGroup); // BOOTSEL (Bottom-Right)
  box(-11, py + 0.8, -4.5, 3, 0.8, 2, dim, false, picoGroup); // regulator
  box(7, py + 0.8, -5, 2, 0.8, 3.2, dim, false, picoGroup); // crystal
  const ant = PICO.w / 2;
  segments([ant - 5, py + 0.55, -6, ant - 1, py + 0.55, -6, ant - 1, py + 0.55, -6, ant - 1, py + 0.55, 6, ant - 1, py + 0.55, 6, ant - 5, py + 0.55, 6, ant - 3, py + 0.55, -6, ant - 3, py + 0.55, 2], dim, picoGroup); // PCB antenna
  const pins: number[] = [];
  const posts: number[] = [];
  const pinX = (i: number) => px - PICO.w / 2 + 1.37 + i * PITCH;
  const localPinX = (i: number) => -PICO.w / 2 + 1.37 + i * PITCH;
  for (let i = 0; i < 20; i++)
    for (const side of [-1, 1]) {
      const z = side * (PICO.d / 2 - 1.6);
      pins.push(localPinX(i), py + PICO.t / 2, z);
      posts.push(localPinX(i), py - PICO.t / 2, z, localPinX(i), bt / 2, z);
    }
  dots(pins, 2.2, 0.85, picoGroup);
  segments(posts, dim, picoGroup);

  // Supporting parts: pull resistors, decoupling capacitor, header strip.
  box(-bw / 2 + 12, bt / 2 + 1.2, 0, 2.4, 2.4, 6.5, dim);
  box(-bw / 2 + 17, bt / 2 + 1.2, 0, 2.4, 2.4, 6.5, dim);
  box(bw / 2 - 11, bt / 2 + 2.5, 0, 4, 5, 4, dim);
  box(0, bt / 2 + 1.3, bd / 2 - 5, 4 * PITCH, 2.6, PITCH, dim);

  // INMP441 breakouts (round PCB, raised on pins) and their signal traces to the Pico.
  const micGlows: PrototypeModel["micGlows"] = [];
  const micPositions: THREE.Vector3[] = [];
  const traces: number[] = [];
  const micY = bt / 2 + 7;
  hw.mics.forEach((m, idx) => {
    const cyl = new THREE.CylinderGeometry((MIC_DIA / 2) * s, (MIC_DIA / 2) * s, 1.6 * s, 28);
    const pcb = new THREE.LineSegments(new THREE.EdgesGeometry(cyl, 30), line);
    pcb.position.set(m.x * s, micY * s, m.z * s);
    group.add(pcb);
    const pad = new THREE.Mesh(cyl, fill);
    pad.position.copy(pcb.position);
    group.add(pad);
    box(m.x, micY + 1.3, m.z, 4, 1, 3, line, true); // MEMS can
    const legs: number[] = [];
    const pinDots: number[] = [];
    for (let k = 0; k < 6; k++) {
      const a = (k / 6) * Math.PI * 2 + 0.3;
      const lx = m.x + Math.cos(a) * (MIC_DIA / 2 - 1.3);
      const lz = m.z + Math.sin(a) * (MIC_DIA / 2 - 1.3);
      legs.push(lx, micY - 0.8, lz, lx, bt / 2, lz);
      pinDots.push(lx, micY + 0.8, lz);
    }
    segments(legs, dim);
    dots([m.x, micY + 1.85, m.z, ...pinDots], 2.4, 0.9);

    // SCK / WS / SD routed as perfboard traces (simplified, not the real netlist).
    const side = m.z < pz ? -1 : 1;
    const zPin = pz + side * (PICO.d / 2 - 1.6);
    const inward = m.x < px ? 1 : -1;
    for (let k = 0; k < 3; k++) {
      const x0 = m.x + inward * (MIC_DIA / 2 - 1.3);
      const zRun = m.z - side * (2 + k * PITCH);
      const xPin = pinX(m.x < px ? 3 + idx + k * 2 : 16 - idx - k * 2);
      const y = bt / 2 + 0.15;
      traces.push(x0, y, m.z, x0, y, zRun, x0, y, zRun, xPin, y, zRun, xPin, y, zRun, xPin, y, zPin);
    }

    const glow = new THREE.Mesh(
      new THREE.RingGeometry((MIC_DIA / 2 + 1.5) * s, (MIC_DIA / 2 + 4.5) * s, 40),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }),
    );
    glow.rotation.x = -Math.PI / 2;
    glow.position.set(m.x * s, (micY + 1) * s, m.z * s);
    group.add(glow);
    micGlows.push(glow);
    micPositions.push(new THREE.Vector3(m.x * s, (micY + 2) * s, m.z * s));
  });
  segments(traces, dim);

  const rotDeg = hw.rotationDeg ?? 0;
  if (rotDeg !== 0) {
    group.rotation.y = -(rotDeg * Math.PI) / 180;
    for (const p of micPositions) {
      const [rx, rz] = rotateXZ(p.x, p.z, rotDeg);
      p.set(rx, p.y, rz);
    }
  }

  return { group, micGlows, micPositions, line, dim, fill, pointsMats };
}
