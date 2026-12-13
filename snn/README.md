# acoustic_snn

Consolidated Python package for neuromorphic acoustic event detection and TDOA sound source localization.

## Package Structure

- `acoustic_snn/audio/` — Audio file loading (`load_audio`, `load_stereo`), WAV export, visualization, and CLI inspection
- `acoustic_snn/preprocessing/` — Bandpass filtering, segmentation, padding/trimming, and Stage 1 clip preparation
- `acoustic_snn/features/` — MFCC, Mel spectrogram, ZCR, and spectral centroid extraction
- `acoustic_snn/encoding/` — Rate and latency spike encoding
- `acoustic_snn/networks/` — `LIFClassifier` two-layer snnTorch LIF network
- `acoustic_snn/training/` — Training loop and checkpoint helpers (awaiting source-grouped dataset loader)
- `acoustic_snn/evaluation/` — Accuracy, classification report, and confusion matrix helpers
- `acoustic_snn/localization/` — GCC-PHAT and cross-correlation TDOA estimation (2-channel verified; 4-channel array localization pending hardware geometry)
- `acoustic_snn/inference/` — Offline prototype integration helper
- `acoustic_snn/utils/config.py` — Central configuration (`16 kHz`, `2 s`, `N_MFCC=13`, `N_FFT=1024`, `HOP_LENGTH=256`, `STEPS_PER_FRAME=10`)

## Local Editable Installation

```powershell
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .\snn
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s snn/tests -v
```
