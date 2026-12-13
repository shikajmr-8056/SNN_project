# Repository Folder Structure

```text
SNN_project/
├── frontend/                   # SONAR React + Three.js + TanStack Start dashboard
│   ├── src/
│   │   ├── components/sonar/   # HUD panels, alerts, terminal, metrics
│   │   ├── components/ui/      # Radix UI primitives
│   │   ├── routes/             # TanStack Start routes (SSR disabled on `/`)
│   │   ├── sonar/              # Store, wire schema, WebSocket/Serial/Mic link, Three.js scene
│   │   └── test/               # Vitest unit & routing tests
│   ├── docs/                   # Pointer to shared/protocols/websocket/
│   └── package.json
├── backend/                    # Planned FastAPI + pyserial + WebSocket backend boundary
├── snn/                        # Consolidated Python AI/DSP/localization package (`acoustic_snn`)
│   ├── src/acoustic_snn/
│   │   ├── audio/              # Loading, inspection, visualization, recording stub
│   │   ├── preprocessing/      # Filtering, segmentation, pad/trim, Stage 1 clip prep
│   │   ├── features/           # MFCC, Mel spectrogram, ZCR, spectral centroid
│   │   ├── encoding/           # Rate & latency spike encoders
│   │   ├── networks/           # Two-layer snnTorch LIFClassifier
│   │   ├── training/           # Training loop & checkpoint helpers
│   │   ├── evaluation/         # Accuracy, classification report, confusion matrix
│   │   ├── localization/       # GCC-PHAT & cross-correlation TDOA estimators
│   │   ├── inference/          # Offline prototype helper (`detect_and_localize`)
│   │   ├── utils/config.py     # Central paths and DSP/SNN hyperparameters
│   │   └── pipeline.py         # Stage 1-4 proof-of-concept runner
│   ├── tests/                  # Unit tests & smoke scripts
│   └── pyproject.toml
├── hardware/                   # Pico 2 W + 4x INMP441 hardware workspace (firmware incomplete)
│   └── firmware/pico_blink     # Existing 0-byte placeholder
├── shared/
│   └── protocols/
│       ├── usb/                # Proposed USB CDC binary packet design targets
│       └── websocket/          # Canonical JSON telemetry/detection protocol & bridge example
├── dataset/
│   ├── raw/                    # 5 unmodified original recordings across 4 classes
│   ├── processed/              # 319 prepared 2 s 16 kHz mono WAV clips + 4 example WAVs
│   └── manifests/              # 16-column manifest.csv + timestamped backups
├── models/                     # Model checkpoint & export directory (currently empty)
├── outputs/
│   └── results/                # Generated MFCC and spike example .npy arrays
├── scripts/
│   ├── dataset/                # prepare_dataset.py, audit_dataset.py, migrate_manifest.py, etc.
│   ├── diagnostics/            # inspect_audio.py
│   ├── development/            # extract_feature.py, encode_spikes.py, streamlit_dashboard.py
│   ├── setup.ps1
│   ├── start.ps1
│   └── validate-*.ps1          # GSD workspace validators
├── tests/
│   └── integration/            # Monorepo integration & package resolution tests
├── docs/
│   ├── architecture/           # System architecture, folder structure, migration & roadmap docs
│   ├── hardware/               # Hardware overview and wiring configuration notes
│   └── api/                    # Backend API & WebSocket overview
├── main.py                     # Root CLI entry point (`pipeline`, `audit`, `inspect`)
├── requirements.txt            # Python environment requirements
├── .env.example                # Safe environment variable template
├── .gitignore                  # Monorepo exclusions
└── README.md
```
