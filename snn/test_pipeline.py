# snn/test_pipeline.py
# Stage 4 — sanity check: feeds the encoded spike arrays through one
# randomly-initialised LIF layer and prints the output spike counts.
#
# This is not a training step.  It just confirms that the data pipeline
# (prepare_clips → extract_features → encode_spikes) produced arrays
# that can flow through a LIF neuron without errors.
#
# Run from the project root:
#   python -m snn.test_pipeline

import numpy as np
import torch
import snntorch as snn

from snn.config import ORIGINAL_FILES, REPORTS_DIR, INPUT_SIZE

torch.manual_seed(42)

# A single fully-connected layer followed by one LIF neuron layer.
# Weights are small and random — this is only a shape/flow check.
fc  = torch.nn.Linear(INPUT_SIZE, 8, bias=False)
torch.nn.init.uniform_(fc.weight, a=0.02, b=0.08)
lif = snn.Leaky(beta=0.9, threshold=1.0)


def test_label(label: str) -> None:
    source = REPORTS_DIR / f"{label}_spikes.npy"
    if not source.is_file():
        print(f"  MISSING: {source}")
        return

    spikes = np.load(source)
    if spikes.shape[1] != INPUT_SIZE:
        print(f"  {label}: unexpected shape {spikes.shape} — expected (*, {INPUT_SIZE})")
        return

    input_seq = torch.from_numpy(spikes).float()
    membrane  = lif.init_leaky()
    out_spikes = []

    with torch.no_grad():
        for t in input_seq:
            fired, membrane = lif(fc(t), membrane)
            out_spikes.append(fired)

    output = torch.stack(out_spikes)
    print(
        f"  {label}: input={tuple(input_seq.shape)} "
        f"→ LIF output={tuple(output.shape)} "
        f"| output spikes={int(output.sum().item())}"
    )


def main():
    print("=== Stage 4: LIF layer smoke test ===")
    for label in ORIGINAL_FILES:
        test_label(label)
    print("Done.")


if __name__ == "__main__":
    main()
