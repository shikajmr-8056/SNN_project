import { describe, expect, it } from "vitest";
import { DEFAULT_HARDWARE, rotateXZ } from "@/sonar/hardware";
import { buildPrototype } from "@/sonar/scene/prototype";

describe("hardware default rotation", () => {
  it("defaults to a 90-degree clockwise rotation", () => {
    expect(DEFAULT_HARDWARE.rotationDeg).toBe(90);
  });

  it("rotates local (x, z) coordinates clockwise when seen from above", () => {
    const [rx, rz] = rotateXZ(-34, -25, 90);
    expect(rx).toBeCloseTo(25);
    expect(rz).toBeCloseTo(-34);
  });

  it("rotates the prototype group and mic label positions together", () => {
    const proto = buildPrototype(DEFAULT_HARDWARE, 0xff4e42);
    expect(proto.group.rotation.y).toBeCloseTo(-Math.PI / 2);

    const m1 = proto.micPositions[0];
    expect(m1).toBeDefined();
    if (m1) {
      expect(m1.x).toBeCloseTo(25 / DEFAULT_HARDWARE.mmPerUnit);
      expect(m1.z).toBeCloseTo(-34 / DEFAULT_HARDWARE.mmPerUnit);
    }
  });
});
