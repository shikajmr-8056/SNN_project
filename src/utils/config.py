# config.py
# Purpose: Central configuration file for the entire project.
# All adjustable parameters are defined here so you only need to change one file.

import os

# ─── Project Root ────────────────────────────────────────────────────────────
# Automatically computed relative to this file's location
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ─── Dataset Paths ───────────────────────────────────────────────────────────
DATASET_ROOT    = os.path.join(PROJECT_ROOT, "dataset")
RAW_DATA_DIR    = os.path.join(DATASET_ROOT, "raw")
PROCESSED_DIR   = os.path.join(DATASET_ROOT, "processed")

CLASS_FOLDERS = {
    0: "alarms",
    1: "sirens",
    2: "machinery",
    3: "impacts",
}

CLASS_NAMES = list(CLASS_FOLDERS.values())  # ['alarms', 'sirens', 'machinery', 'impacts']
NUM_CLASSES = len(CLASS_NAMES)              # 4

# ─── Audio Parameters ─────────────────────────────────────────────────────────
SAMPLE_RATE    = 22050    # Target sample rate in Hz
MONO           = True     # Load audio as mono for classification
SEGMENT_LENGTH = 1.0      # Length of each audio segment in seconds
HOP_SIZE       = 0.5      # Overlap step size in seconds

# ─── Feature Extraction ───────────────────────────────────────────────────────
N_MFCC        = 13        # Number of MFCC coefficients
N_MELS        = 128       # Number of Mel filterbank bins
N_FFT         = 2048      # FFT window size (number of samples)
HOP_LENGTH    = 512       # FFT hop length (number of samples)

# ─── SNN / Model Parameters ───────────────────────────────────────────────────
INPUT_SIZE    = N_MFCC    # Input neurons = number of MFCC features
HIDDEN_SIZE   = 128       # Hidden layer size
OUTPUT_SIZE   = NUM_CLASSES
BETA          = 0.9       # LIF membrane potential decay factor
NUM_STEPS     = 50        # Number of simulation time steps

# ─── Training Parameters ──────────────────────────────────────────────────────
BATCH_SIZE    = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS    = 20
TRAIN_SPLIT   = 0.8       # 80% training, 20% testing
RANDOM_SEED   = 42

# ─── Localization Parameters ──────────────────────────────────────────────────
MIC_DISTANCE      = 0.10  # Distance between microphones in meters
SPEED_OF_SOUND    = 343.0 # Speed of sound in m/s at ~20°C
LOCALIZATION_METHOD = "gcc_phat"  # "gcc_phat" or "cross_correlation"

# ─── Output Paths ─────────────────────────────────────────────────────────────
OUTPUT_ROOT   = os.path.join(PROJECT_ROOT, "outputs")
PLOTS_DIR     = os.path.join(OUTPUT_ROOT, "plots")
MODELS_DIR    = os.path.join(OUTPUT_ROOT, "models")
RESULTS_DIR   = os.path.join(OUTPUT_ROOT, "results")
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "snn_model.pth")
