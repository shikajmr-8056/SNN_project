"""Prototype offline inference helper combining classification and stereo localization."""

from pathlib import Path
import torch

from acoustic_snn.audio.loader import load_stereo
from acoustic_snn.encoding.spike_encoding import rate_encode
from acoustic_snn.features.mfcc import extract_mfcc
from acoustic_snn.localization.direction import describe_direction, estimate_direction
from acoustic_snn.networks.lif_model import LIFClassifier
from acoustic_snn.preprocessing.processing import reduce_noise
from acoustic_snn.training.train import load_model
from acoustic_snn.utils.config import (
    HIDDEN_SIZE,
    HOP_LENGTH,
    LOCALIZATION_METHOD,
    MODEL_PATH,
    N_FFT,
    N_MFCC,
    NUM_CLASSES,
    SAMPLE_RATE,
)


def detect_and_localize(audio_file_path: str, model_path: str | Path | None = None):
    """
    Prototype pipeline: load stereo audio, classify sound category (if a trained
    checkpoint exists), and estimate 2-channel TDOA direction.

    Note: No trained model checkpoint currently exists in models/checkpoints/.
    """
    target_model = Path(model_path) if model_path is not None else MODEL_PATH
    signal, sample_rate = load_stereo(audio_file_path, sample_rate=SAMPLE_RATE)
    left_channel, right_channel = signal[0], signal[1]

    left_clean = reduce_noise(left_channel, sample_rate)
    right_clean = reduce_noise(right_channel, sample_rate)

    mono_signal = (left_clean + right_clean) / 2.0
    features = extract_mfcc(
        mono_signal,
        sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    spikes = rate_encode(features, num_steps=50, gain=1.0).unsqueeze(1)

    model = LIFClassifier(
        input_size=features.shape[0],
        hidden_size=HIDDEN_SIZE,
        output_size=NUM_CLASSES,
    )

    if target_model.is_file():
        model = load_model(model, target_model)
        with torch.no_grad():
            spk_out, _ = model(spikes)
            predicted_class = int(spk_out.sum(dim=0).argmax(dim=1).item())
    else:
        print(f"Model checkpoint not found at {target_model}. Skipping classification.")
        predicted_class = -1

    direction = estimate_direction(
        left_channel,
        right_channel,
        sample_rate,
        method=LOCALIZATION_METHOD,
    )
    print(describe_direction(direction))
    return predicted_class, direction
