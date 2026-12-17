# SONAR backend protocol

SONAR draws only what the backend sends. Messages are JSON objects, one per frame, on any
transport (`frontend/src/sonar/link.ts`; WebSocket text frames are the built-in adapter). Unknown or
malformed messages are ignored. Every field marked optional is shown **only when present** —
omit what your pipeline does not really measure.

## `telemetry` — send 20–60 times per second

| Field | Type | Meaning |
| --- | --- | --- |
| `level` | 0–1, optional | Normalised loudness. If absent, derived from `db` as `(db + 60) / 60`. |
| `db` | dBFS, optional | Signal level. |
| `spectrum` | number[] 0–1, optional | Magnitudes from 0 Hz to Nyquist, any length (resampled to 64 bins). |
| `waveform` | number[] −1…1, optional | Recent time-domain samples, any length. |
| `mics` | number[] 0–1, optional | Per-channel level, in channel order M1…M4 (1 value for mono laptop mic). |
| `peak_hz`, `centroid_hz`, `snr_db` | number, optional | Signal metrics. |

## `detection` — send on every classifier/localizer result (≥ 1 per 3 s, else "classification unavailable")

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | number, optional | Schema version (`2` for extended lifecycle/condition fields). |
| `category` | `alarm` \| `siren` \| `machinery` \| `unknown` \| `silence` | Required active wire categories. `unknown` and `silence` must come from backend detection logic (`impact` was retired and is retained read-only only in historical UI alerts). |
| `display_label` | string, optional | Human-readable status headline (e.g. `Normal machinery operation`, `Possible abnormal machine sound`). |
| `confidence` | 0–1, optional | Classifier score (marked uncalibrated unless `scores_calibrated: true`). |
| `scores_calibrated` | boolean, optional | `false` when raw spike/softmax scores are uncalibrated. |
| `azimuth` | degrees or null | Direction of arrival: 0 = front of the array, clockwise from above. `null`/absent → "DIRECTION UNAVAILABLE" (always `null` for mono laptop mic). |
| `uncertainty` | ± degrees, optional | Draws the uncertainty sector. |
| `loc_confidence` | 0–1, optional | Below the user's threshold → "LOW LOCALIZATION CONFIDENCE". |
| `intensity_db`, `duration_ms`, `spike_rate` | number, optional | Shown when present; duration is otherwise timed by the app. |
| `machine_type` | string, optional | Configured supported machine profile (`fan`, `pump`, etc.). |
| `machine_condition` | `normal` \| `abnormal` \| `unavailable`, optional | Machinery anomaly result. `normal` and `unavailable` never raise fault alerts. |
| `anomaly_score`, `anomaly_threshold` | number, optional | Reconstruction MSE and validation-selected threshold for supported machinery. |
| `alert_active`, `alert_id`, `alert_severity`, `alert_state` | boolean / string, optional | Lifecycle state (`monitoring`, `active`, `resolved`, `unavailable`). |
| `hardware_connected` | boolean, optional | `false` when audio device disconnects ("Monitoring unavailable"). |
| `model_ready` | boolean, optional | `false` when no compatible trained model is loaded ("Model not ready"). |
| `secondary_events` | array, optional | Reserved for future multi-label simultaneous events (currently `[]` for single-label SNN). |

## `status` — send once after connecting, and when it changes

`audio_source` (`browser_mic` | `laptop_mic` | `file_replay` | `pico_usb_cdc`), `device`, `model`, `firmware` (strings), `channels`, `sample_rate`, `latency_ms`, `inference_ms` (numbers), `hardware_connected`, `model_ready`, `machine_type` (string), `supported_machine_types` (string[]); all optional.

## Client -> Backend Messages (`/ws`)

- `{"type": "audio_source_start", "source": "browser_mic" | "backend_mic", "device": "...", "sample_rate": 48000, "channels": 1}` — switches active backend transport to browser-streamed mic PCM or backend-host `sounddevice` mic.
- **Binary WebSocket frames (`<f4` mono float32 PCM):** Streamed at `sample_rate` from the browser microphone (`MicAudioSource`) into `BrowserMicTransport`, resampled to `16,000 Hz` for the shared ring buffer and SNN pipeline.
- `{"type": "audio_source_error", "reason": "..."}` — notifies backend when browser microphone access is denied or unplugged so `"Monitoring unavailable"` is emitted without claiming an ongoing alarm stopped.
- `{"type": "audio_source_stop"}` — cleanly stops browser audio streaming.

## `log`

`{ "type": "log", "text": "..." }` appears in the system terminal.

## Example

```json
{"type":"detection","schema_version":2,"category":"siren","display_label":"Siren detected","confidence":0.91,"scores_calibrated":false,"azimuth":null,"hardware_connected":true,"model_ready":true}
```
