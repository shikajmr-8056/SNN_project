import { describe, expect, it } from "vitest";
import { applyFrontOffset, azimuthToXZ, directionLabel, formatAzimuth, lerpAngle, shortestDelta, wrap360 } from "@/sonar/angles";

describe("azimuth convention", () => {
  it("names the eight bearings clockwise from the front", () => {
    expect([0, 45, 90, 135, 180, 225, 270, 315].map(directionLabel)).toEqual([
      "FRONT", "FRONT RIGHT", "RIGHT", "REAR RIGHT", "REAR", "REAR LEFT", "LEFT", "FRONT LEFT",
    ]);
    expect(directionLabel(350)).toBe("FRONT");
  });

  it("places 0° at the front (-Z) and 90° on the right (+X)", () => {
    const [fx, fz] = azimuthToXZ(0);
    const [rx, rz] = azimuthToXZ(90);
    expect(fx).toBeCloseTo(0);
    expect(fz).toBeCloseTo(-1);
    expect(rx).toBeCloseTo(1);
    expect(rz).toBeCloseTo(0);
  });

  it("wraps between 359° and 0°", () => {
    expect(wrap360(-1)).toBe(359);
    expect(wrap360(360)).toBe(0);
    expect(formatAzimuth(45)).toBe("045°");
    expect(formatAzimuth(359.7)).toBe("000°");
  });

  it("interpolates along the shortest arc across the front", () => {
    expect(shortestDelta(350, 10)).toBe(20);
    expect(shortestDelta(10, 350)).toBe(-20);
    expect(lerpAngle(350, 10, 0.5)).toBeCloseTo(0);
    expect(lerpAngle(10, 350, 0.25)).toBeCloseTo(5);
  });

  it("applies the front calibration with wrapping", () => {
    expect(applyFrontOffset(350, 20)).toBe(10);
    expect(applyFrontOffset(10, -20)).toBe(350);
  });
});
