import { describe, expect, it } from "vitest";
import { getTheme, isThemeId, THEME_LIST } from "@/sonar/themes";

describe("color themes", () => {
  it("includes red, light-blue, neon-green, and purple themes", () => {
    expect(THEME_LIST.map((t) => t.id)).toEqual(["red", "light-blue", "neon-green", "purple"]);
  });

  it("validates theme ids and falls back to red", () => {
    expect(isThemeId("light-blue")).toBe(true);
    expect(isThemeId("neon-green")).toBe(true);
    expect(isThemeId("purple")).toBe(true);
    expect(isThemeId("red")).toBe(true);
    expect(isThemeId("unknown-theme")).toBe(false);
    expect(getTheme("purple").label).toBe("PURPLE");
    expect(getTheme("invalid" as never).id).toBe("red");
  });
});
