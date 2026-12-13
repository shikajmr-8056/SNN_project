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
  illustrative: true,
  mmPerUnit: 32,
  rotationDeg: 90,
  board: { width: 90, depth: 70, thickness: 1.6 },
  pico: { x: 0, z: 0 },
  mics: [
    { id: "M1", x: -34, z: -25 },
    { id: "M2", x: 34, z: -25 },
    { id: "M3", x: 34, z: 25 },
    { id: "M4", x: -34, z: 25 },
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
