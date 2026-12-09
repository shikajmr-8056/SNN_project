# main.py
# Entry point for the SNN Acoustic Detection project.
#
# This script connects to the parts of the project that are already working.
# Sections that are not yet finished are clearly labelled as UNFINISHED.
#
# Usage:
#   python main.py pipeline          — run the full data-preparation pipeline
#   python main.py audit             — scan and report on recordings
#   python main.py inspect <file>    — show waveform and spectrogram for one file

import sys


def run_pipeline():
    """Run all four data-preparation stages in order."""
    print("\n── Stage 1: Prepare 2-second clips ──────────────────────")
    from snn.prepare_clips import main as prepare
    prepare()

    print("\n── Stage 2: Extract MFCC features ───────────────────────")
    from snn.extract_features import main as extract
    extract()

    print("\n── Stage 3: Encode spike trains ─────────────────────────")
    from snn.encode_spikes import main as encode
    encode()

    print("\n── Stage 4: LIF layer smoke test ────────────────────────")
    from snn.test_pipeline import main as test_lif
    test_lif()


def run_audit():
    """Scan sounds/original/ and print a dataset report."""
    from audit_dataset import main as audit
    audit()


def run_inspect(file_path: str):
    """Display metadata and plots for one audio file."""
    sys.argv = ["inspect", file_path]   # audio.inspect reads sys.argv[1]
    from audio.inspect import main as inspect
    inspect()


# ── UNFINISHED sections ───────────────────────────────────────────────────────
# The following cannot be run yet because training hasn't happened:
#
#   def run_detect(audio_file):
#       from audio.loader import load_stereo
#       from snn.lif_model import LIFClassifier
#       from snn.train import load_model
#       from localization.direction import estimate_direction, describe_direction
#       ...


USAGE = """
Usage:
  python main.py pipeline            Run the data-preparation pipeline (stages 1–4)
  python main.py audit               Scan sounds/original/ and report file details
  python main.py inspect <file>      Show waveform and spectrogram for one audio file

Examples:
  python main.py pipeline
  python main.py audit
  python main.py inspect sounds\\original\\alarms\\alarm_clip.wav
"""


def main():
    if len(sys.argv) < 2:
        print(USAGE)
        return

    command = sys.argv[1].lower()

    if command == "pipeline":
        run_pipeline()
    elif command == "audit":
        run_audit()
    elif command == "inspect":
        if len(sys.argv) < 3:
            print("Error: 'inspect' needs a file path.\n")
            print(USAGE)
        else:
            run_inspect(sys.argv[2])
    else:
        print(f"Unknown command: {command}")
        print(USAGE)


if __name__ == "__main__":
    main()
