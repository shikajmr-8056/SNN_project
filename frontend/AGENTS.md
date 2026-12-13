<!-- LOVABLE:BEGIN -->
> [!IMPORTANT]
> This project is connected to [Lovable](https://lovable.dev). Avoid rewriting
> published git history — force pushing, or rebasing/amending/squashing commits
> that are already pushed — as it rewrites history on Lovable's side and the
> user will likely lose their project history.
>
> Commits you push to the connected branch sync back to Lovable and show up in
> the editor, so keep the branch in a working state.

## What Lovable manages

Rules outside this block are the project's own. Change the pieces below in
Lovable, not by hand. With the [Lovable MCP](https://mcp.lovable.dev)
connected, `send_message` asks Lovable to do it; otherwise ask the user to
use the editor.

- **Database.** Do not add or edit `supabase/migrations/` or `drizzle/`.
  Ask Lovable to change the schema.
- **Generated files.** Do not edit a file whose header says it is automatically
  generated.
- **AI gateway.** Keep model calls on Lovable's gateway, and keep
  `LOVABLE_API_KEY` out of browser code.
- **Connectors.** Lovable provides native connectors. `list_connectors` shows
  which are enabled; `get_connector_setup_url` only returns the dashboard link. When a
  connector is enabled, calls go through the connector gateway and need
  `LOVABLE_API_KEY`. When Lovable does not provide one, users can bring their
  own key and store it in Secrets.
- **Secrets.** Lovable manages them. Do not put secret values in the repo.
<!-- LOVABLE:END -->

## Project rules

- All app logic lives in `src/sonar/`; UI in `src/components/sonar/`. Why: one instrument screen, no pages.
- `src/sonar/live.ts` holds per-frame signal state as a plain mutable object read in rAF loops; the store (`store.ts`, useSyncExternalStore) holds only what React renders. Why: telemetry arrives far faster than React should re-render.
- Every data source implements `DataSource` in `src/sonar/link.ts` and feeds `ingest()`; register transports in `TRANSPORTS`. Why: the hardware transport is undecided and must stay swappable; the simulator is just another source.
- The wire format is the zod schema in `src/sonar/types.ts`, mirrored in `docs/telemetry-protocol.md`; change both together. Why: the Python backend is written against the doc.
- Pure rules (`angles.ts`, `alerts.ts`) import neither React nor three and are covered in `src/test/`. Why: bearing and severity logic must be testable without a GPU.
- The 3D scene is vanilla three.js in `src/sonar/scene/` (no React Three Fiber), route `/` uses `ssr: false`. Why: mirrors the reference implementation and WebGL cannot render on the server.
- Scene axes: Y up, azimuth 0° = -Z, 90° = +X; use `azimuthToXZ`. Colour management is disabled, so hex colours are display values. Why: one convention for every directional element.
- Prototype geometry comes only from `src/sonar/hardware.ts` (mm). Why: real dimensions or a GLB replace it later.
- Reference-derived code keeps its attribution (`NOTICE.md`). Why: MIT licence requirement.
