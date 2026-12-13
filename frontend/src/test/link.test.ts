import { describe, expect, it } from "vitest";
import { parseBaudRate, TRANSPORTS } from "@/sonar/link";

describe("hardware transports", () => {
  it("registers websocket, USB serial, and laptop/USB mic transports", () => {
    expect(TRANSPORTS.map((t) => t.id)).toEqual(["websocket", "serial", "mic"]);
  });

  it("parses valid USB serial baud rates and falls back to 115200", () => {
    expect(parseBaudRate("921600")).toBe(921600);
    expect(parseBaudRate("115200")).toBe(115200);
    expect(parseBaudRate("invalid")).toBe(115200);
    expect(parseBaudRate("50")).toBe(115200);
  });
});
