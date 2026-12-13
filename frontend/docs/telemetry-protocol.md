# SONAR backend protocol

SONAR draws only what the backend sends. Messages are JSON objects, one per frame, on any
transport (`src/sonar/link.ts`; WebSocket text frames are the built-in adapter). Unknown or
malformed messages are ignored. Every field marked optional is shown **only when present** —
omit what your pipeline does not really measure.

## `telemetry` — send 20–60 times per second

| Field | Type | Meaning |
| --- | --- | --- |
| `level` | 0–1, optional | Normalised loudness. If absent, derived from `db` as `(db + 60) / 60`. |
| `db` | dBFS, optional | Signal level. |
| `spectrum` | number[] 0–1, optional | Magnitudes from 0 Hz to Nyquist, any length (resampled to 64 bins). |
| `waveform` | number[] −1…1, optional | Recent time-domain samples, any length. |
| `mics` | number[] 0–1, optional | Per-channel level, in channel order M1…M4. |
| `peak_hz`, `centroid_hz`, `snr_db` | number, optional | Signal metrics. |

## `detection` — send on every classifier/localizer result (≥ 1 per 3 s, else "classification unavailable")

| Field | Type | Meaning |
| --- | --- | --- |
| `category` | `alarm` \| `siren` \| `machinery` \| `impact` \| `unknown` \| `silence` | Required. `unknown` and `silence` must come from your own detection logic. |
| `confidence` | 0–1, optional | Classifier confidence. |
| `azimuth` | degrees or null | Direction of arrival: 0 = front of the array, clockwise from above. `null`/absent → "DIRECTION UNAVAILABLE". Never estimated by the app. |
| `uncertainty` | ± degrees, optional | Draws the uncertainty sector. |
| `loc_confidence` | 0–1, optional | Below the user's threshold → "LOW LOCALIZATION CONFIDENCE". |
| `intensity_db`, `duration_ms`, `spike_rate` | number, optional | Shown when present; duration is otherwise timed by the app. |

## `status` — send once after connecting, and when it changes

`device`, `model`, `firmware` (strings), `channels`, `sample_rate`, `latency_ms` (numbers); all optional.
`sample_rate` enables the frequency axis on the spectrum.

## `log`

`{ "type": "log", "text": "..." }` appears in the system terminal.

## Example

```json
{"type":"detection","category":"siren","confidence":0.94,"azimuth":45,"uncertainty":12,"loc_confidence":0.9}
```

A minimal Python sender is in `docs/sonar_bridge_example.py`. Browsers allow `ws://localhost`
from the hosted app; for another machine on the network use `wss://` or open SONAR locally.

## Hardware geometry

Board size and microphone positions live in `src/sonar/hardware.ts` (millimetres) and are
illustrative until measured. The front calibration slider rotates incoming azimuths.
