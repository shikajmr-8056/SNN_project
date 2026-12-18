import { describe, expect, it } from "vitest";
import { DEFAULT_HARDWARE, rotateXZ } from "@/sonar/hardware";
import { buildPrototype } from "@/sonar/scene/prototype";

describe("hardware geometry and rotation", () => {
  it("uses calibrated 85 mm x 95 mm array geometry with 0-degree front alignment", () => {
    expect(DEFAULT_HARDWARE.illustrative).toBe(false);
    expect(DEFAULT_HARDWARE.rotationDeg).toBe(0);
    expect(DEFAULT_HARDWARE.mics).toHaveLength(4);
    const [m1, m2, m3, m4] = DEFAULT_HARDWARE.mics;
    expect(Math.abs((m2?.x ?? 0) - (m1?.x ?? 0))).toBeCloseTo(85);
    expect(Math.abs((m3?.z ?? 0) - (m1?.z ?? 0))).toBeCloseTo(95);
    expect(m3?.x).toBeCloseTo(-42.5);
    expect(m4?.x).toBeCloseTo(42.5);
  });

  it("rotates local (x, z) coordinates clockwise when seen from above", () => {
    const [rx, rz] = rotateXZ(-42.5, -47.5, 90);
    expect(rx).toBeCloseTo(47.5);
    expect(rz).toBeCloseTo(-42.5);
  });

  it("positions prototype group and mic markers consistently", () => {
    const proto = buildPrototype(DEFAULT_HARDWARE, 0xff4e42);
    expect(proto.group.rotation.y).toBeCloseTo(0);

    const m1 = proto.micPositions[0];
    expect(m1).toBeDefined();
    if (m1) {
      expect(m1.x).toBeCloseTo(-42.5 / DEFAULT_HARDWARE.mmPerUnit);
      expect(m1.z).toBeCloseTo(-47.5 / DEFAULT_HARDWARE.mmPerUnit);
    }
  });
});
