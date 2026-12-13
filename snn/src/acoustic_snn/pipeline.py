"""Stage 1-4 proof-of-concept pipeline and Stage 4 LIF layer smoke test."""

import numpy as np
import snntorch as snn
import torch

from acoustic_snn.encoding.encode_examples import main as encode_examples
from acoustic_snn.features.extract_examples import main as extract_examples
from acoustic_snn.preprocessing.prepare_clips import main as prepare_examples
from acoustic_snn.utils.config import INPUT_SIZE, ORIGINAL_FILES, SPIKE_EXAMPLES_DIR


def test_lif_layer_smoke() -> None:
    """Stage 4 sanity check: feed encoded example spike arrays through one LIF layer."""
    torch.manual_seed(42)
    fc = torch.nn.Linear(INPUT_SIZE, 8, bias=False)
    torch.nn.init.uniform_(fc.weight, a=0.02, b=0.08)
    lif = snn.Leaky(beta=0.9, threshold=1.0)

    print("=== Stage 4: LIF layer smoke test ===")
    for label in ORIGINAL_FILES:
        source = SPIKE_EXAMPLES_DIR / f"{label}_spikes.npy"
        if not source.is_file():
            print(f"  MISSING: {source}")
            continue

        spikes = np.load(source)
        if spikes.shape[1] != INPUT_SIZE:
            print(f"  {label}: unexpected shape {spikes.shape} — expected (*, {INPUT_SIZE})")
            continue

        input_seq = torch.from_numpy(spikes).float()
        membrane = lif.init_leaky()
        out_spikes = []
        with torch.no_grad():
            for t in input_seq:
                fired, membrane = lif(fc(t), membrane)
                out_spikes.append(fired)

        output = torch.stack(out_spikes)
        print(
            f"  {label}: input={tuple(input_seq.shape)} "
            f"-> LIF output={tuple(output.shape)} "
            f"| output spikes={int(output.sum().item())}"
        )
    print("Done.")


def run_pipeline() -> None:
    """Run all four proof-of-concept data-preparation and smoke-test stages in order."""
    print("\n-- Stage 1: Prepare 2-second clips ----------------------")
    prepare_examples()

    print("\n-- Stage 2: Extract MFCC features -----------------------")
    extract_examples()

    print("\n-- Stage 3: Encode spike trains -------------------------")
    encode_examples()

    print("\n-- Stage 4: LIF layer smoke test ------------------------")
    test_lif_layer_smoke()


if __name__ == "__main__":
    run_pipeline()
