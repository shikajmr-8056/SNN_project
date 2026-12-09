# audio_recorder.py
# Purpose: Record real-time audio from microphones using sounddevice or PyAudio.
# Useful for capturing live sound data for detection and localization.

import numpy as np
import soundfile as sf


def record_audio(duration: float = 5.0, sample_rate: int = 22050, channels: int = 1):
    """
    Record audio from the default microphone.

    Args:
        duration    : Recording duration in seconds
        sample_rate : Sample rate in Hz
        channels    : Number of channels (1 = mono, 2 = stereo)

    Returns:
        signal      : NumPy array of recorded audio samples
        sample_rate : Integer sample rate used
    """
    # TODO: Implement using sounddevice or PyAudio library
    # Example:
    # import sounddevice as sd
    # signal = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=channels, dtype='float32')
    # sd.wait()  # Wait until recording is finished
    # return signal.squeeze(), sample_rate

    print(f"Recording {duration}s of audio at {sample_rate} Hz with {channels} channel(s)...")
    raise NotImplementedError("Audio recording functionality to be implemented.")


def save_recorded_audio(signal: np.ndarray, sample_rate: int, output_path: str):
    """
    Save a recorded audio signal to a file.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz
        output_path : Path to save the file (e.g., 'output.wav')
    """
    sf.write(output_path, signal, sample_rate)
    print(f"Audio saved to {output_path}")
