export type ThemeId = "red" | "light-blue" | "neon-green" | "purple";

export interface SonarTheme {
  id: ThemeId;
  label: string;
  swatch: string;
  css: {
    primary: string;
    primaryGlow: string;
    accent: string;
    bgSpot: string;
  };
  scene: {
    primary: string;
    secondary: string;
    glow: string;
    bar: string;
  };
  canvas: {
    accentRgba: string;
    gridRgba: string;
    labelRgba: string;
    spectrumHueRange: [number, number];
  };
}

export const THEME_LIST: SonarTheme[] = [
  {
    id: "red",
    label: "RED",
    swatch: "#ff4e42",
    css: {
      primary: "oklch(0.68 0.215 27)",
      primaryGlow: "oklch(0.84 0.09 25)",
      accent: "oklch(0.54 0.18 27)",
      bgSpot: "oklch(0.7 0.18 55)",
    },
    scene: {
      primary: "#ff4e42",
      secondary: "#c2362f",
      glow: "#ffb3ab",
      bar: "#ff7a45",
    },
    canvas: {
      accentRgba: "rgba(255, 78, 66, 0.85)",
      gridRgba: "rgba(255, 78, 66, 0.2)",
      labelRgba: "rgba(255, 78, 66, 0.8)",
      spectrumHueRange: [0, 24],
    },
  },
  {
    id: "light-blue",
    label: "LIGHT BLUE",
    swatch: "#4fd8ff",
    css: {
      primary: "oklch(0.78 0.145 220)",
      primaryGlow: "oklch(0.9 0.075 215)",
      accent: "oklch(0.62 0.14 230)",
      bgSpot: "oklch(0.74 0.14 200)",
    },
    scene: {
      primary: "#4fd8ff",
      secondary: "#1f8ec7",
      glow: "#b8f0ff",
      bar: "#7ce8ff",
    },
    canvas: {
      accentRgba: "rgba(79, 216, 255, 0.85)",
      gridRgba: "rgba(79, 216, 255, 0.2)",
      labelRgba: "rgba(79, 216, 255, 0.8)",
      spectrumHueRange: [190, 216],
    },
  },
  {
    id: "neon-green",
    label: "NEON GREEN",
    swatch: "#39ff6a",
    css: {
      primary: "oklch(0.83 0.23 145)",
      primaryGlow: "oklch(0.92 0.11 145)",
      accent: "oklch(0.65 0.19 148)",
      bgSpot: "oklch(0.76 0.18 165)",
    },
    scene: {
      primary: "#39ff6a",
      secondary: "#15a846",
      glow: "#a8ffc0",
      bar: "#7dff4f",
    },
    canvas: {
      accentRgba: "rgba(57, 255, 106, 0.85)",
      gridRgba: "rgba(57, 255, 106, 0.2)",
      labelRgba: "rgba(57, 255, 106, 0.8)",
      spectrumHueRange: [124, 152],
    },
  },
  {
    id: "purple",
    label: "PURPLE",
    swatch: "#b86bff",
    css: {
      primary: "oklch(0.7 0.22 302)",
      primaryGlow: "oklch(0.85 0.1 300)",
      accent: "oklch(0.55 0.19 298)",
      bgSpot: "oklch(0.68 0.2 330)",
    },
    scene: {
      primary: "#b86bff",
      secondary: "#7d38c9",
      glow: "#e0c2ff",
      bar: "#d66bff",
    },
    canvas: {
      accentRgba: "rgba(184, 107, 255, 0.85)",
      gridRgba: "rgba(184, 107, 255, 0.2)",
      labelRgba: "rgba(184, 107, 255, 0.8)",
      spectrumHueRange: [274, 306],
    },
  },
];

export const THEMES: Record<ThemeId, SonarTheme> = {
  red: THEME_LIST[0] as SonarTheme,
  "light-blue": THEME_LIST[1] as SonarTheme,
  "neon-green": THEME_LIST[2] as SonarTheme,
  purple: THEME_LIST[3] as SonarTheme,
};

export function isThemeId(value: unknown): value is ThemeId {
  return typeof value === "string" && value in THEMES;
}

export function getTheme(id: ThemeId): SonarTheme {
  return THEMES[id] ?? THEMES.red;
}
