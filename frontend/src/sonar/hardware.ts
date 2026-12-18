/**
 * Physical layout of the prototype, in millimetres. Origin = centre of the perfboard,
 * +x = right, -z = front (azimuth 0°), seen from above.
 *
 * ILLUSTRATIVE until the real board is measured: edit these numbers (or swap the model,
 * see scene/prototype.ts) and the hologram, mic markers and simulator follow.
 */
export interface HardwareGeometry {
  illustrative: boolean;
  /** Millimetres per scene unit. */
  mmPerUnit: number;
  /** Default clockwise yaw (degrees, seen from above) applied to the board in all views. */
  rotationDeg?: number;
  board: { width: number; depth: number; thickness: number };
  pico: { x: number; z: number };
  mics: { id: string; x: number; z: number }[];
}

export const DEFAULT_HARDWARE: HardwareGeometry = {
  illustrative: false,
  mmPerUnit: 32,
  rotationDeg: 0,
  board: { width: 105, depth: 115, thickness: 1.6 },
  pico: { x: 0, z: 0 },
  // Physical array spacing: 8.5 cm (85 mm) horizontal x 9.5 cm (95 mm) vertical
  // M1 (ch0): Front-Left | M2 (ch1): Front-Right | M3 (ch2): Rear-Left | M4 (ch3): Rear-Right
  mics: [
    { id: "M1", x: -42.5, z: -47.5 },
    { id: "M2", x: 42.5, z: -47.5 },
    { id: "M3", x: -42.5, z: 47.5 },
    { id: "M4", x: 42.5, z: 47.5 },
  ],
};

/** Rotates local (x, z) coordinates clockwise by `deg` degrees when seen from above (+Y up). */
export function rotateXZ(x: number, z: number, deg = 0): [number, number] {
  if (deg === 0) return [x, z];
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r);
  const s = Math.sin(r);
  return [x * c - z * s, x * s + z * c];
}
