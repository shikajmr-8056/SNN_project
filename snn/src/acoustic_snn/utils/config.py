"""Central configuration for the acoustic_snn package and repository paths."""

from pathlib import Path

# Project root: snn/src/acoustic_snn/utils/config.py -> parents[4] == SNN_project/
PROJECT_ROOT = Path(__file__).resolve().parents[4]

# Dataset locations
DATASET_DIR = PROJECT_ROOT / "dataset"
SOUNDS_DIR = DATASET_DIR  # legacy alias
ORIGINALS_DIR = DATASET_DIR / "raw"
PREPARED_DIR = DATASET_DIR / "processed"
MANIFESTS_DIR = DATASET_DIR / "manifests"
MANIFEST_PATH = MANIFESTS_DIR / "manifest.csv"

# One representative raw recording per class used by the stage 1-4 proof-of-concept pipeline.
ORIGINAL_FILES = {
    "alarm": ORIGINALS_DIR / "alarms" / "alarm_clip.wav",
    "siren": ORIGINALS_DIR / "sirens" / "audiopapkin-medical-ambulance-siren-290716.mp3",
    "impact": ORIGINALS_DIR / "impacts" / "floraphonic-metal-hit-10-193281.mp3",
    "machinery": ORIGINALS_DIR / "machinery" / "freesound_community-industrial-machine-cycle-73890.mp3",
}

CLASS_NAMES = ["alarms", "sirens", "machinery", "impacts"]
NUM_CLASSES = len(CLASS_NAMES)  # 4

# Audio processing
SAMPLE_RATE = 16000
CLIP_SECONDS = 2
TARGET_SAMPLES = SAMPLE_RATE * CLIP_SECONDS  # 32,000 samples

# MFCC feature extraction (produces shape (13, 126) for a 2-second 16 kHz clip)
N_MFCC = 13
N_FFT = 1024
HOP_LENGTH = 256

# Spike encoding
STEPS_PER_FRAME = 10  # Bernoulli samples drawn per MFCC frame
RANDOM_SEED = 42

# SNN model
INPUT_SIZE = N_MFCC
HIDDEN_SIZE = 128
OUTPUT_SIZE = NUM_CLASSES
BETA = 0.9  # LIF membrane decay rate (0 < beta < 1)

# Training
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 20
TRAIN_SPLIT = 0.8

# Localization
MIC_DISTANCE = 0.10  # metres between microphones
SPEED_OF_SOUND = 343.0  # m/s at ~20 C
LOCALIZATION_METHOD = "gcc_phat"

# Models and experimental output locations
MODELS_DIR = PROJECT_ROOT / "models" / "checkpoints"
EXPORTED_MODELS_DIR = PROJECT_ROOT / "models" / "exported"
MODEL_PATH = MODELS_DIR / "snn_model.pth"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = OUTPUTS_DIR  # legacy alias
GRAPHS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "results"
LOGS_DIR = OUTPUTS_DIR / "logs"
MFCC_EXAMPLES_DIR = REPORTS_DIR / "mfcc_examples"
SPIKE_EXAMPLES_DIR = REPORTS_DIR / "spike_examples"
