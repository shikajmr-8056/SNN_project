# Frontend Protocol Reference

The canonical WebSocket telemetry and detection protocol specification and minimal Python bridge example have been consolidated into `shared/protocols/websocket/` to avoid duplicate definitions:

- Wire protocol specification: [../../shared/protocols/websocket/telemetry-protocol.md](../../shared/protocols/websocket/telemetry-protocol.md)
- Minimal example sender: [../../shared/protocols/websocket/sonar_bridge_example.py](../../shared/protocols/websocket/sonar_bridge_example.py)
- TypeScript Zod schema (authoritative frontend parser): [../src/sonar/types.ts](../src/sonar/types.ts)
