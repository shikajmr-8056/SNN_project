from pathlib import Path

import numpy as np
import torch
import snntorch as snn


PROJECT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT / "outputs" / "results" / "spike_examples"

torch.manual_seed(42)

# 13 input features connect to 8 LIF neurons.
connections = torch.nn.Linear(13, 8, bias=False)
torch.nn.init.uniform_(connections.weight, a=0.02, b=0.08)

lif = snn.Leaky(beta=0.9, threshold=1.0)

for name in ("alarm", "siren", "impact", "machinery"):
    source = INPUT_DIR / f"{name}_spikes.npy"
    if not source.is_file():
        print(f"Missing: {source}")
        continue

    spikes = np.load(source)
    if spikes.shape != (1260, 13):
        print(f"Unexpected shape for {name}: {spikes.shape}")
        continue

    input_sequence = torch.from_numpy(spikes).float()
    membrane = lif.init_leaky()
    output_spikes = []

    with torch.no_grad():
        for time_step in input_sequence:
            current = connections(time_step)
            fired, membrane = lif(current, membrane)
            output_spikes.append(fired)

    output = torch.stack(output_spikes)
    print(
        f"{name}: input={tuple(input_sequence.shape)}, "
        f"LIF output={tuple(output.shape)}, "
        f"output spikes={int(output.sum().item())}"
    )