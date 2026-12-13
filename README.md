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
python prepare_dataset.py --report-only
```

Shows a summary of the manifest: how many clips, how many source files, and
how many confirmed independent recordings per category.  Nothing is written.

### 3. Preview clip preparation without writing anything

```powershell
python prepare_dataset.py --dry-run
```

Shows exactly what would be created.  Safe to run any time.

### 4. Prepare clips from new recordings

```powershell
python prepare_dataset.py
```

Reads every audio file in `sounds/original/<category>/`, cuts each into
non-overlapping 2-second WAV clips at 16 kHz mono, and saves them in
`sounds/prepared/<category>/`.  Existing clips are always skipped — never
overwritten.  The manifest is backed up before every update and written
atomically, so a crash cannot corrupt it.

### 5. Run the full pipeline (stages 1-4)

```powershell
python main.py pipeline
```

### 6. Run the tests

```powershell
python -m unittest tests.test_snn tests.test_localization tests.test_audio tests.test_prepare_dataset -v
```

All 31 tests pass (18 existing + 13 new dataset-preparation tests).

### 7. Launch the dashboard (skeleton only)

```powershell
streamlit run app/dashboard.py
```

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

## How to add more recordings

To collect more independent recordings for a category:

1. Download a sound file from [Freesound](https://freesound.org) —
   use the CC0 or Attribution licence filter so you can use it freely.
2. Copy it into the correct folder:
   - `sounds\original\alarms\`
   - `sounds\original\sirens\`
   - `sounds\original\machinery\`
   - `sounds\original\impacts\`
3. Run the preparation script — it finds the new file, skips already-processed
   ones, and appends new clips to the manifest:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python prepare_dataset.py
   ```
4. Confirm the new clips appear: `python prepare_dataset.py --report-only`

**Keep a note of the URL and licence** for each file you download.
The manifest stores the SHA-256 hash of each original, so you can always
trace which clips came from which recording.

**If two files are related** (one is an excerpt of the other, or the same
recording saved under two names), add both their SHA-256 hashes to the
`KNOWN_SOURCE_GROUPS` dictionary in `prepare_dataset.py` under the same group
name.  The report will then count them as one independent source.

## How many recordings do I need?

This target is a minimum to run experiments.  It does **not** guarantee good model accuracy.

| Use case | Independent recordings per category |
|---|---|
| Pipeline smoke test (does the code run?) | 1 — you have this now |
| Meaningful train/test split | 5 — each recording goes entirely into train or test |
| Initial accuracy estimate worth reporting | 10+ from varied sources |

With fewer than 5 independent recordings per category you cannot create a valid
train/validation/test split.  Any accuracy number you get will describe how well
the model memorized the training recordings, not whether it generalizes.

---

## Data split rule

All clips from the same original recording must go into **only one** of
training, validation, or test.  If you put clip 5 from `sample.mp3` in
training and clip 23 from the same file in test, the model will have already
heard that recording — the test result means nothing.

The `source_group` column in `manifest.csv` is how the split loader will
enforce this.  All clips sharing a group name will be assigned together.

---

## What is still needed before real training

1. At least 5 independent recordings per category.
2. A dataset loader that reads the manifest and serves batches to the training loop.
3. Connect `snn/train.py` to a real DataLoader.
4. Connect `snn/evaluate.py` to a test DataLoader.

---

## References

- snnTorch: https://snntorch.readthedocs.io/
- Librosa audio analysis: https://librosa.org/
- GCC-PHAT: Knapp & Carter (1976)
- Freesound (CC-licensed recordings): https://freesound.org/

---

**Python version:** 3.11.9  
**Last updated:** December 2026
