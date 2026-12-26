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
UNIFIED_MANIFEST_PATH = MANIFESTS_DIR / "unified_manifest.csv"
MODE1_MANIFEST_PATH = MANIFESTS_DIR / "mode1_priority_manifest.csv"
MACHINERY_MANIFEST_PATH = MANIFESTS_DIR / "machinery_manifest.csv"

# One representative raw recording per class used by the stage 1-4 proof-of-concept pipeline.
ORIGINAL_FILES = {
    "alarm": ORIGINALS_DIR / "alarms" / "alarm_clip.wav",
    "siren": ORIGINALS_DIR / "sirens" / "audiopapkin-medical-ambulance-siren-290716.mp3",
    "impact": ORIGINALS_DIR / "impacts" / "floraphonic-metal-hit-10-193281.mp3",
    "machinery": ORIGINALS_DIR / "machinery" / "freesound_community-industrial-machine-cycle-73890.mp3",
}

CLASS_NAMES = ["alarms", "sirens", "machinery", "impacts"]
NUM_CLASSES = len(CLASS_NAMES)  # 4
EVENT_CLASS_NAMES = ["alarm", "siren", "machinery", "background"]
NUM_EVENT_CLASSES = len(EVENT_CLASS_NAMES)  # 4
PRIORITY_CLASS_NAMES = ["alarm", "siren", "background"]
MACHINERY_CLASS_NAMES = ["normal", "abnormal"]

# Live inference & decision thresholds (configurable; uncalibrated score thresholds)
LIVE_STEPS_PER_FRAME = 1
SILENCE_DB_THRESHOLD = -52.0
UNKNOWN_CONFIDENCE_THRESHOLD = 0.35
UNKNOWN_MARGIN_THRESHOLD = 0.06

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

# Localization (Pico 2 W + 4 x INMP441 rectangular array: 8.5 cm horizontal x 9.5 cm vertical)
MIC_HORIZONTAL_SPACING_M = 0.085  # 8.5 cm
MIC_VERTICAL_SPACING_M = 0.095    # 9.5 cm
MIC_DISTANCE = MIC_HORIZONTAL_SPACING_M
SPEED_OF_SOUND = 343.0  # m/s at ~20 C
LOCALIZATION_METHOD = "gcc_phat"
# Coordinates (x_right_m, y_front_m) seen from above; 0 deg = +y (Front), 90 deg = +x (Right)
ARRAY_MIC_COORDS_M = (
    (-MIC_HORIZONTAL_SPACING_M / 2.0, +MIC_VERTICAL_SPACING_M / 2.0),  # M1 (ch0): GP12 Right (L/R=3.3V), Front-Left
    (+MIC_HORIZONTAL_SPACING_M / 2.0, +MIC_VERTICAL_SPACING_M / 2.0),  # M2 (ch1): GP12 Left  (L/R=GND),  Front-Right
    (-MIC_HORIZONTAL_SPACING_M / 2.0, -MIC_VERTICAL_SPACING_M / 2.0),  # M3 (ch2): GP13 Right (L/R=3.3V), Rear-Left
    (+MIC_HORIZONTAL_SPACING_M / 2.0, -MIC_VERTICAL_SPACING_M / 2.0),  # M4 (ch3): GP13 Left  (L/R=GND),  Rear-Right
)

# Models and experimental output locations
MODELS_DIR = PROJECT_ROOT / "models" / "checkpoints"
EXPORTED_MODELS_DIR = PROJECT_ROOT / "models" / "exported"
MODEL_PATH = MODELS_DIR / "snn_model.pth"
EVENT_MODEL_DIR = MODELS_DIR / "event_snn"
EVENT_V2_MODEL_DIR = MODELS_DIR / "event_snn_v2"
EVENT_V3_MODEL_DIR = MODELS_DIR / "event_snn_v3"
EVENT_4CLS_MODEL_DIR = MODELS_DIR / "event_snn_4cls"
EVENT_PRIORITY_MODEL_DIR = MODELS_DIR / "event_snn_priority"
EVENT_V4_DISTILLED_MODEL_DIR = MODELS_DIR / "event_snn_v4_distilled"
EVENT_HYBRID_MODEL_DIR = MODELS_DIR / "event_hybrid_snn_yamnet"
EVENT_TRAFFIC_SNN_MODEL_DIR = MODELS_DIR / "event_snn_traffic"
EVENT_TRAFFIC_HYBRID_MODEL_DIR = MODELS_DIR / "event_hybrid_traffic"
MACHINERY_MODELS_DIR = MODELS_DIR / "machinery"
MACHINERY_LOGMEL_MODELS_DIR = MODELS_DIR / "machinery_logmel"
MACHINERY_SNN_MODELS_DIR = MODELS_DIR / "machinery_snn"
MACHINERY_BASELINE_DIR = MODELS_DIR / "machinery_baseline"
MACHINERY_SNN_V2_DIR = MODELS_DIR / "machinery_snn_v2"
MACHINERY_BASELINE_V2_DIR = MODELS_DIR / "machinery_baseline_v2"
MACHINERY_SNN_V3_DIR = MODELS_DIR / "machinery_snn_v3"
MACHINERY_BASELINE_V3_DIR = MODELS_DIR / "machinery_baseline_v3"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = OUTPUTS_DIR  # legacy alias
GRAPHS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "results"
LOGS_DIR = OUTPUTS_DIR / "logs"
MFCC_EXAMPLES_DIR = REPORTS_DIR / "mfcc_examples"
SPIKE_EXAMPLES_DIR = REPORTS_DIR / "spike_examples"
