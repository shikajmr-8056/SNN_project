"""Leaky Integrate-and-Fire (LIF) spiking neural network classifier."""

import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F


class LIFClassifier(nn.Module):
    """Two-layer spiking neural network classifier using LIF neurons."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        beta: float = 0.9,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif1 = snn.Leaky(beta=beta)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.lif2 = snn.Leaky(beta=beta)
        self.dropout = float(dropout)

    def forward(self, x):
        """
        Args:
            x : (num_steps, batch_size, input_size) — spike input tensor

        Returns:
            spk_out : (num_steps, batch_size, output_size)
            mem_out : (num_steps, batch_size, output_size)
        """
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        spk_out_rec, mem_out_rec = [], []

        for step in range(x.size(0)):
            spk1, mem1 = self.lif1(self.fc1(x[step]), mem1)
            if self.dropout > 0.0 and self.training:
                spk1 = F.dropout(spk1, p=self.dropout, training=True)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            spk_out_rec.append(spk2)
            mem_out_rec.append(mem2)

        return torch.stack(spk_out_rec), torch.stack(mem_out_rec)


def count_spikes(spike_tensor: torch.Tensor) -> int:
    """Return total number of spikes in a tensor."""
    return int(torch.sum(spike_tensor).item())


def get_spike_rate(spike_tensor: torch.Tensor) -> float:
    """Return average firing rate (spikes per neuron per time step)."""
    steps, batch, neurons = spike_tensor.shape
    return count_spikes(spike_tensor) / (steps * batch * neurons)
