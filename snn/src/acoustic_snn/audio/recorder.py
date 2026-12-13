"""Live microphone recording stub and WAV saving utility."""

import numpy as np
import soundfile as sf


def record_audio(duration: float = 5.0, sample_rate: int = 22050, channels: int = 1):
    """
    Record audio from the default microphone.
    NOT YET IMPLEMENTED — requires sounddevice or PyAudio.
    """
    raise NotImplementedError(
        "Live recording requires sounddevice. "
        "Install it with:  pip install sounddevice"
    )


def save_audio(signal: np.ndarray, sample_rate: int, output_path: str) -> None:
    """Write a NumPy array to a WAV file."""
    sf.write(output_path, signal, sample_rate)
    print(f"Saved -> {output_path}")
