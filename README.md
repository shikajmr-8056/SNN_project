# Neuromorphic Acoustic Detection System

An ECE mini-project that classifies sounds (alarms, sirens, machinery, impacts)
using a Spiking Neural Network (SNN) and estimates the direction the sound came from.

---

## What currently works

| Step | Status |
|---|---|
| Project structure | Done |
| Original recordings in `sounds/original/` | Done — 5 files across 4 categories |
| Clip preparation (`prepare_dataset.py`) | Done — 319 clips, manifest CSV written |
| MFCC feature extraction | Done (single-file proof-of-concept) |
| Spike encoding | Done (single-file proof-of-concept) |
| LIF neuron layer smoke test | Done — passes on all 4 categories |
| Unit tests (SNN, localization, audio) | Done — 18 tests, all pass |
| Model training | NOT STARTED — needs more data |
| Dashboard | Skeleton only — not connected |
| Live microphone recording | Not implemented |

---

## Folder layout

```
SNN_project/
|
|-- sounds/
|   |-- original/          Original recordings (never modified)
|   |   |-- alarms/
|   |   |-- sirens/
|   |   |-- machinery/
|   |   `-- impacts/
|   `-- prepared/          2-second 16kHz mono WAV clips + manifest.csv
|       |-- alarms/
|       |-- sirens/
|       |-- machinery/
|       `-- impacts/
|
|-- snn/                   SNN pipeline: config, features, spikes, model, training
|-- audio/                 Audio loading, recording, visualization, processing
|-- localization/          GCC-PHAT and cross-correlation direction estimation
|-- app/                   Streamlit dashboard (skeleton)
|-- results/               Saved models, graphs, reports
|-- tests/                 Unit tests
|-- docs/                  Documentation
|
|-- prepare_dataset.py     << Run this to prepare clips from originals
|-- audit_dataset.py       << Run this to check what recordings you have
|-- main.py                Entry point for the pipeline
|-- requirements.txt
`-- README.md
```

---

## Quick start

### 1. Activate the virtual environment

Open PowerShell in the project root and run:

```powershell
.\.venv\Scripts\Activate.ps1
```

You will see `(.venv)` at the start of the prompt. You need to do this once
per terminal session.

### 2. Check what recordings you have

```powershell
python audit_dataset.py
```

This scans `sounds/original/` and prints a table of every file — duration,
sample rate, channels — and flags exact duplicates.

### 3. Prepare 2-second clips

```powershell
python prepare_dataset.py
```

Reads every file in `sounds/original/<category>/`, cuts it into non-overlapping
2-second WAV clips at 16 kHz mono, and saves them in `sounds/prepared/<category>/`.
It also writes a manifest to `sounds/prepared/manifest.csv`.

To see what would happen without writing any files:

```powershell
python prepare_dataset.py --dry-run
```

The script will never overwrite a clip that already exists.

### 4. Run the full pipeline (stages 1-4)

```powershell
python main.py pipeline
```

This runs: prepare clips -> extract MFCCs -> encode spikes -> LIF smoke test.

### 5. Run the tests

```powershell
python -m unittest tests.test_snn tests.test_localization tests.test_audio -v
```

All 18 tests pass.

### 6. Launch the dashboard (skeleton only)

```powershell
streamlit run app/dashboard.py
```

The file-upload widget works. Classification and localization are not yet connected.

---

## Current recordings

| Category | Source files | Independent sources | Clips prepared |
|---|---|---|---|
| alarms | alarm_clip.wav, sample.mp3 | **1** (alarm_clip.wav was cut from sample.mp3) | 281 |
| sirens | audiopapkin-medical-ambulance-siren-290716.mp3 | 1 | 8 |
| machinery | freesound_community-industrial-machine-cycle-73890.mp3 | 1 | 29 |
| impacts | floraphonic-metal-hit-10-193281.mp3 | 1 | 1 |

**Important:** All 319 alarm clips come from the same 9-minute recording.
All 8 siren clips come from the same 15-second recording.
This means you have **1 independent source per category**, not 319 independent
alarms. See the data split note below.

---

## Data split note — read this before training

A proper train/validation/test split requires that **all clips from the same
original recording go into only one split**. If you train on clip 5 of sample.mp3
and test on clip 23 of sample.mp3, your results will be misleading because the
model has already heard the same recording.

With 1 independent source per category you **cannot make a meaningful 3-way split**.
What you CAN do:

- **Minimum viable experiment (1 source per category):** Train on 80% of clips
  from each recording, test on the remaining 20%. This tells you whether the
  SNN can memorize the sounds it was trained on — which is useful for debugging,
  but does not tell you whether it can recognize new recordings.

- **Proper experiment:** Collect at least 5-10 independent recordings per
  category before splitting. Each recording goes entirely into train, val, or test.

---

## What is still needed before real training

1. **More independent recordings** — at least 5 per category from different sources.
   See the audio collection guide in `docs/` (to be created).
2. **A dataset loader** — code to read the manifest, load clips, and serve
   (spike_tensor, label) batches to the training loop.
3. **Connect training loop** — `snn/train.py` exists but has no DataLoader yet.
4. **Evaluation** — `snn/evaluate.py` exists but needs a test DataLoader.

---

## References

- snnTorch: https://snntorch.readthedocs.io/
- Librosa audio analysis: https://librosa.org/
- GCC-PHAT: Knapp & Carter (1976)
- Freesound (CC-licensed recordings): https://freesound.org/

---

**Python version:** 3.11.9  
**Last updated:** December 2026
