# main_system.py
# Purpose: Integrate all components into a unified detection and localization system.
# This is the main entry point to run the full pipeline.

import sys
import os

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from audio.audio_loader import load_stereo_audio
from preprocessing.noise_reduction import reduce_noise
from preprocessing.feature_extraction import extract_mfcc
from snn.spike_encoding import rate_encode
from snn.lif_model import LIFClassifier
from snn.train import load_model
from localization.direction_estimation import estimate_sound_direction, visualize_direction
import torch


def detect_and_localize(audio_file_path: str, model_path: str = "outputs/models/snn_model.pth"):
    """
    Full pipeline: load audio, classify sound type, and estimate direction.

    Args:
        audio_file_path : Path to a stereo audio file
        model_path      : Path to trained SNN model

    Returns:
        predicted_class : Detected sound class (int)
        direction       : Estimated direction in degrees
    """
    print(f"Processing audio file: {audio_file_path}")

    # Step 1: Load stereo audio
    signal, sample_rate = load_stereo_audio(audio_file_path, sample_rate=22050)
    left_channel = signal[0]
    right_channel = signal[1]
    print(f"Loaded stereo audio: {len(left_channel)} samples at {sample_rate} Hz")

    # Step 2: Noise reduction (optional)
    left_channel = reduce_noise(left_channel, sample_rate)
    right_channel = reduce_noise(right_channel, sample_rate)
    print("Applied noise reduction.")

    # Step 3: Extract features from mono version for classification
    mono_signal = (left_channel + right_channel) / 2.0
    features = extract_mfcc(mono_signal, sample_rate, n_mfcc=13)
    print(f"Extracted MFCC features: {features.shape}")

    # Step 4: Encode features into spikes
    spikes = rate_encode(features, num_steps=50, gain=1.0)
    spikes = spikes.unsqueeze(1)  # Add batch dimension
    print(f"Encoded spikes: {spikes.shape}")

    # Step 5: Load trained SNN model and classify
    input_size = features.shape[0]
    hidden_size = 128
    output_size = 4  # Example: 4 sound classes
    model = LIFClassifier(input_size=input_size, hidden_size=hidden_size, output_size=output_size)
    
    if os.path.exists(model_path):
        model = load_model(model, model_path)
        with torch.no_grad():
            spk_out, _ = model(spikes)
            spike_counts = spk_out.sum(dim=0)
            predicted_class = spike_counts.argmax(dim=1).item()
        print(f"Predicted sound class: {predicted_class}")
    else:
        print(f"Model not found at {model_path}. Skipping classification.")
        predicted_class = -1

    # Step 6: Estimate sound direction using localization
    direction = estimate_sound_direction(left_channel, right_channel, sample_rate, method="gcc_phat")
    visualize_direction(direction)

    return predicted_class, direction


def main():
    """
    Main entry point for the system.
    """
    print("=" * 60)
    print("Neuromorphic Acoustic Detection & Localization System")
    print("=" * 60)

    # Example: process a sample audio file
    audio_file = "dataset/raw/alarms/sample_alarm.wav"

    if not os.path.exists(audio_file):
        print(f"\nAudio file not found: {audio_file}")
        print("Please add audio files to the dataset folder and try again.")
        return

    predicted_class, direction = detect_and_localize(audio_file)

    print("\n" + "=" * 60)
    print("Processing complete.")
    print(f"Detected class: {predicted_class}")
    print(f"Direction: {direction:.2f}°")
    print("=" * 60)


if __name__ == "__main__":
    main()
