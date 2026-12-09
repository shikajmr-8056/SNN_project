# 🎧 Neuromorphic Acoustic Detection and Sound Localization System

## Project Overview

This ECE mini-project implements a **Spiking Neural Network (SNN)** system for real-time acoustic event detection and sound source localization. The system uses neuromorphic computing principles to efficiently detect and classify sounds (alarms, sirens, machinery, impacts) while estimating their spatial direction.

---

## 🎯 Objectives

1. **Sound Detection**: Classify acoustic events into predefined categories using an SNN
2. **Sound Localization**: Estimate the direction of sound sources using Time Difference of Arrival (TDOA)
3. **Neuromorphic Computing**: Leverage spiking neurons for energy-efficient processing
4. **Real-time Processing**: Enable live audio monitoring and analysis

---

## 🏗️ System Architecture

```
Audio Input (Stereo)
        ↓
   Preprocessing
   ├─ Noise Reduction
   ├─ Segmentation
   └─ Feature Extraction (MFCC)
        ↓
   Spike Encoding (Rate/Latency)
        ↓
   SNN Classification (LIF Model)
        ↓
   Sound Localization (GCC-PHAT)
        ↓
   Output: Class + Direction
```

---

## 📂 Project Structure

```
SNN_project/
│
├── dataset/              # Audio data storage
│   ├── raw/             # Original audio files by category
│   └── processed/       # Preprocessed features
│
├── src/                 # Source code modules
│   ├── audio/          # Audio I/O and visualization
│   ├── preprocessing/  # Signal processing
│   ├── snn/            # Spiking Neural Network
│   ├── localization/   # Direction estimation
│   ├── integration/    # Main system pipeline
│   └── utils/          # Configuration
│
├── outputs/            # Results and trained models
│   ├── plots/         # Visualizations
│   ├── models/        # Saved SNN models
│   └── results/       # Evaluation metrics
│
├── tests/             # Unit tests
├── app/               # Interactive dashboard
└── docs/              # Documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.11.9
- Virtual environment (already created)

### 2. Install Dependencies

Activate your virtual environment and install packages:

```bash
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 3. Prepare Dataset

Place your audio files in the appropriate folders:

```
dataset/raw/alarms/
dataset/raw/sirens/
dataset/raw/machinery/
dataset/raw/impacts/
```

Supported formats: WAV, MP3, FLAC

### 4. Run the System

```bash
# Test audio loading
python src/audio/audio_loader.py

# Train the SNN
python src/snn/train.py

# Run the full pipeline
python src/integration/main_system.py

# Launch the dashboard
streamlit run app/dashboard.py
```

---

## 🧠 Key Technologies

| Component | Technology |
|-----------|-----------|
| **Framework** | PyTorch 2.5.0 |
| **SNN Library** | snnTorch 1.0.0 |
| **Audio Processing** | Librosa, SoundFile |
| **Signal Processing** | NumPy, SciPy |
| **Visualization** | Matplotlib, Seaborn |
| **Dashboard** | Streamlit |

---

## 📊 Features

### Audio Processing
- Multi-channel audio loading
- Noise reduction and filtering
- MFCC and Mel-spectrogram extraction
- Audio segmentation and windowing

### Spiking Neural Network
- Leaky Integrate-and-Fire (LIF) neurons
- Rate and latency spike encoding
- Event-driven computation
- Low-power neuromorphic processing

### Sound Localization
- Time Difference of Arrival (TDOA)
- Generalized Cross-Correlation with Phase Transform (GCC-PHAT)
- Direction estimation (angle of arrival)
- Stereo and multi-microphone support

---

## 📈 Development Roadmap

- [x] Project structure setup
- [ ] Dataset collection and preparation
- [ ] Audio preprocessing pipeline
- [ ] SNN model training
- [ ] Localization algorithm testing
- [ ] System integration
- [ ] Dashboard development
- [ ] Performance evaluation
- [ ] Documentation and report

---

## 🧪 Testing

Run unit tests:

```bash
# Test audio modules
python -m unittest tests/test_audio.py

# Test SNN modules
python -m unittest tests/test_snn.py

# Test localization
python -m unittest tests/test_localization.py
```

---

## 📖 Configuration

All system parameters are centralized in `src/utils/config.py`:

- Audio sample rate and segment length
- Feature extraction parameters (MFCC, Mel)
- SNN architecture (neurons, layers, beta)
- Training hyperparameters
- Localization settings (mic distance, speed of sound)

---

## 🤝 Contributing

This is an educational project. Feel free to experiment and extend functionality!

---

## 📝 License

Educational project for ECE coursework.

---

## 👨‍💻 Author

**ECE Student** – Mini Project on Neuromorphic Computing

---

## 📚 References

1. snnTorch Documentation: https://snntorch.readthedocs.io/
2. Librosa Audio Analysis: https://librosa.org/
3. GCC-PHAT Algorithm: Knapp & Carter (1976)
4. Neuromorphic Computing: Davies et al. (2018)

---

**Version**: 1.0.0  
**Last Updated**: December 2026
