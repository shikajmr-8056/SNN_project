# snn/config.py
# Central configuration for the whole project.
# Every script imports from here instead of using its own magic numbers.
# Edit the values here and all scripts pick up the change automatically.

from pathlib import Path

# ── Project root (the SNN_project folder itself) ─────────────────────────────
# Path(__file__) is snn/config.py, so .parent.parent is SNN_project/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Sound file locations ──────────────────────────────────────────────────────
SOUNDS_DIR        = PROJECT_ROOT / "sounds"
ORIGINALS_DIR     = SOUNDS_DIR / "original"
PREPARED_DIR      = SOUNDS_DIR / "prepared"

# Map each label to the one original file we currently have for it.
# Add more entries here as you collect additional recordings.
ORIGINAL_FILES = {
    "alarm":    ORIGINALS_DIR / "alarms"   / "alarm_clip.wav",
    "siren":    ORIGINALS_DIR / "sirens"   / "audiopapkin-medical-ambulance-siren-290716.mp3",
    "impact":   ORIGINALS_DIR / "impacts"  / "floraphonic-metal-hit-10-193281.mp3",
    "machinery": ORIGINALS_DIR / "machinery" / "freesound_community-industrial-machine-cycle-73890.mp3",
}

CLASS_NAMES  = ["alarms", "sirens", "machinery", "impacts"]
NUM_CLASSES  = len(CLASS_NAMES)   # 4

# ── Audio processing ──────────────────────────────────────────────────────────
SAMPLE_RATE    = 16000   # Hz — used by the data-preparation pipeline
CLIP_SECONDS   = 2       # Length each prepared clip is trimmed/padded to
TARGET_SAMPLES = SAMPLE_RATE * CLIP_SECONDS   # = 32 000 samples

# ── MFCC feature extraction ───────────────────────────────────────────────────
# These values produce shape (13, 126) for a 2-second 16 kHz clip.
N_MFCC      = 13
N_FFT       = 1024
HOP_LENGTH  = 256

# ── Spike encoding ────────────────────────────────────────────────────────────
STEPS_PER_FRAME = 10          # Bernoulli samples drawn per MFCC frame
RANDOM_SEED     = 42

# ── SNN model ─────────────────────────────────────────────────────────────────
INPUT_SIZE  = N_MFCC   # one input neuron per MFCC coefficient
HIDDEN_SIZE = 128
OUTPUT_SIZE = NUM_CLASSES
BETA        = 0.9      # LIF membrane decay rate  (0 < beta < 1)

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE     = 32
LEARNING_RATE  = 1e-3
NUM_EPOCHS     = 20
TRAIN_SPLIT    = 0.8

# ── Localization ──────────────────────────────────────────────────────────────
MIC_DISTANCE        = 0.10    # metres between microphones
SPEED_OF_SOUND      = 343.0   # m/s at ~20 °C
LOCALIZATION_METHOD = "gcc_phat"

# ── Result locations ──────────────────────────────────────────────────────────
RESULTS_DIR  = PROJECT_ROOT / "results"
MODELS_DIR   = RESULTS_DIR / "models"
GRAPHS_DIR   = RESULTS_DIR / "graphs"
REPORTS_DIR  = RESULTS_DIR / "reports"
MODEL_PATH   = MODELS_DIR / "snn_model.pth"
