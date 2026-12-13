# main.py
# Entry point for the SNN Acoustic Detection project.
#
# Usage:
#   python main.py pipeline          — run stages 1–4 of the proof-of-concept pipeline
#   python main.py audit             — scan and report on recordings in dataset/raw/
#   python main.py inspect <file>    — show waveform and spectrogram for one file

import sys
from pathlib import Path


def run_pipeline():
    """Run all four data-preparation stages in order."""
    from acoustic_snn.pipeline import run_pipeline as _run_pipeline

    _run_pipeline()


def run_audit():
    """Scan dataset/raw/ and print a dataset report."""
    scripts_dataset = str(Path(__file__).resolve().parent / "scripts" / "dataset")
    if scripts_dataset not in sys.path:
        sys.path.insert(0, scripts_dataset)
    from audit_dataset import main as audit

    audit()


def run_inspect(file_path: str):
    """Display metadata and plots for one audio file."""
    sys.argv = ["inspect", file_path]
    from acoustic_snn.audio.inspect import main as inspect

    inspect()


USAGE = """
Usage:
  python main.py pipeline            Run the data-preparation pipeline (stages 1–4)
  python main.py audit               Scan dataset/raw/ and report file details
  python main.py inspect <file>      Show waveform and spectrogram for one audio file

Examples:
  python main.py pipeline
  python main.py audit
  python main.py inspect dataset\\raw\\alarms\\alarm_clip.wav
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
