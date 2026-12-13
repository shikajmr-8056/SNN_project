/** Azimuth convention: 0° = front of the array, increasing clockwise seen from above. */

export const wrap360 = (a: number): number => ((a % 360) + 360) % 360;

/** Signed shortest rotation from `from` to `to`, in (-180, 180]. */
export function shortestDelta(from: number, to: number): number {
  const d = wrap360(to - from);
  return d > 180 ? d - 360 : d;
}

/** Interpolates along the shortest arc, so 350° -> 10° passes through 0°, not 180°. */
export const lerpAngle = (from: number, to: number, t: number): number =>
  wrap360(from + shortestDelta(from, to) * t);

export const DIRECTION_LABELS = [
  "FRONT",
  "FRONT RIGHT",
  "RIGHT",
  "REAR RIGHT",
  "REAR",
  "REAR LEFT",
  "LEFT",
  "FRONT LEFT",
] as const;

export const directionLabel = (a: number): string =>
  DIRECTION_LABELS[Math.round(wrap360(a) / 45) % 8] ?? "FRONT";

export const formatAzimuth = (a: number): string =>
  `${String(Math.round(wrap360(a)) % 360).padStart(3, "0")}°`;

/** Rotates a backend azimuth by the user's front calibration. */
export const applyFrontOffset = (a: number, offset: number): number => wrap360(a + offset);

/** Scene placement for an azimuth: front is -Z, right is +X (Y up). Returns [x, z] on the unit circle. */
export function azimuthToXZ(a: number): [number, number] {
  const r = (wrap360(a) * Math.PI) / 180;
  return [Math.sin(r), -Math.cos(r)];
}
