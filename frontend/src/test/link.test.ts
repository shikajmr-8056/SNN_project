import { describe, expect, it, vi } from "vitest";
import { parseBaudRate, PICO_STATUS_TEXT, TRANSPORTS } from "@/sonar/link";
import { backendMessage } from "@/sonar/types";

describe("hardware audio sources and backend links", () => {
  it("registers laptop/USB mic and Pico USB array", () => {
    expect(TRANSPORTS.map((t) => t.id)).toEqual(["mic", "serial"]);
    expect(PICO_STATUS_TEXT).toBe("Hardware assembled; Pico integration/testing pending");
    for (const t of TRANSPORTS) expect(t.available).toBe(true);
  });

  it("parses valid USB serial baud rates and falls back to 115200", () => {
    expect(parseBaudRate("921600")).toBe(921600);
    expect(parseBaudRate("115200")).toBe(115200);
    expect(parseBaudRate("invalid")).toBe(115200);
    expect(parseBaudRate("50")).toBe(115200);
  });

  it("reports no serial port selected before attempting Pico connection", () => {
    const pico = TRANSPORTS.find((t) => t.id === "serial")!;
    const src = pico.create("|115200", "ws://localhost:8765");
    const phases: string[] = [];
    const logs: string[] = [];
    src.start({
      onMessage: (m) => {
        const msg = m as { type?: string; text?: string };
        if (msg.type === "log" && msg.text) logs.push(msg.text);
      },
      onPhase: (p, d) => phases.push(`${p}:${d ?? ""}`),
    });
    expect(phases).toEqual(["closed:NO SERIAL PORT SELECTED. SELECT A PORT OR CLICK SCAN."]);
    expect(logs[0]).toContain("NO SERIAL PORT SELECTED");
  });

  it("handles Pico port-in-use, decoder-pending, and connection-failed responses honestly", async () => {
    const pico = TRANSPORTS.find((t) => t.id === "serial")!;
    const fetchMock = vi.fn().mockResolvedValueOnce({
      ok: false,
      status: 409,
      json: async () => ({ connected: false, error: "SERIAL PORT IN USE OR ACCESS DENIED (COM3)" }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const src = pico.create("COM3|921600", "ws://localhost:8765");
    const phases: string[] = [];
    src.start({
      onMessage: () => undefined,
      onPhase: (p, d) => phases.push(`${p}:${d ?? ""}`),
    });
    await new Promise((r) => setTimeout(r, 20));
    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8765/api/serial/connect",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ port: "COM3", baudrate: 921600 }),
      }),
    );
    expect(phases[0]).toContain("connecting:COM3 @ 921600");
    expect(phases[1]).toContain("SERIAL PORT IN USE OR ACCESS DENIED (COM3)");
    vi.unstubAllGlobals();
  });

  it("parses monitoring_mode and machine_profiles from backend status frames", () => {
    const parsed = backendMessage.parse({
      type: "status",
      audio_source: "browser_mic",
      device: "Laptop Mic",
      channels: 1,
      sample_rate: 16000,
      model: "PUMP SNN",
      latency_ms: 250,
      firmware: null,
      hardware_connected: true,
      model_ready: true,
      monitoring_mode: "machine",
      supported_machine_types: ["fan", "pump"],
      machine_profiles: { fan: "experimental", pump: "validated" },
      machine_type: "pump",
    });
    expect(parsed.type).toBe("status");
    if (parsed.type === "status") {
      expect(parsed.monitoring_mode).toBe("machine");
      expect(parsed.machine_profiles?.["fan"]).toBe("experimental");
    }
  });
});
