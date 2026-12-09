# audio/recorder.py
# Record live audio from a microphone.
#
# record_audio() is NOT yet implemented — it needs the `sounddevice`
# package, which is currently commented out in requirements.txt.
# save_audio() is fully functional.

import numpy as np
import soundfile as sf


def record_audio(duration: float = 5.0, sample_rate: int = 22050, channels: int = 1):
    """
    Record audio from the default microphone.
    NOT YET IMPLEMENTED — install sounddevice first.
    """
    # Uncomment and install sounddevice to enable:
    # import sounddevice as sd
    # signal = sd.rec(int(duration * sample_rate),
    #                 samplerate=sample_rate, channels=channels, dtype='float32')
    # sd.wait()
    # return signal.squeeze(), sample_rate
    raise NotImplementedError(
        "Live recording requires sounddevice. "
        "Install it with:  pip install sounddevice"
    )


def save_audio(signal: np.ndarray, sample_rate: int, output_path: str) -> None:
    """Write a NumPy array to a WAV file."""
    sf.write(output_path, signal, sample_rate)
    print(f"Saved → {output_path}")
