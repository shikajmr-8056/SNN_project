# lif_model.py
# Purpose: Define the Leaky Integrate-and-Fire (LIF) spiking neural network model.
# This is the core model for sound detection and classification.

import torch
import torch.nn as nn
import snntorch as snn


class LIFClassifier(nn.Module):
    """
    A simple spiking neural network classifier using LIF neurons.
    Architecture: Input -> Linear -> LIF -> Linear -> LIF -> Output
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int, beta: float = 0.9):
        """
        Initialize the LIF-based classifier.

        Args:
            input_size  : Number of input features
            hidden_size : Number of hidden layer neurons
            output_size : Number of output classes
            beta        : Membrane potential decay rate (0 < beta < 1)
        """
        super(LIFClassifier, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif1 = snn.Leaky(beta=beta)

        self.fc2 = nn.Linear(hidden_size, output_size)
        self.lif2 = snn.Leaky(beta=beta)

    def forward(self, x):
        """
        Forward pass through the spiking network.

        Args:
            x : Input spike tensor of shape (num_steps, batch_size, input_size)

        Returns:
            spk_out : Output spikes of shape (num_steps, batch_size, output_size)
            mem_out : Membrane potential of output layer (for loss computation)
        """
        num_steps = x.size(0)

        # Initialize membrane potentials
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        # Record output spikes
        spk_out_rec = []
        mem_out_rec = []

        for step in range(num_steps):
            cur1 = self.fc1(x[step])
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            spk_out_rec.append(spk2)
            mem_out_rec.append(mem2)

        spk_out = torch.stack(spk_out_rec)
        mem_out = torch.stack(mem_out_rec)

        return spk_out, mem_out


def count_spikes(spike_tensor: torch.Tensor):
    """
    Count the total number of spikes in a spike tensor.

    Args:
        spike_tensor : Tensor of binary spike values

    Returns:
        spike_count  : Total number of spikes
    """
    return torch.sum(spike_tensor).item()


def get_spike_rate(spike_tensor: torch.Tensor):
    """
    Calculate the average firing rate across all neurons and time steps.

    Args:
        spike_tensor : Tensor of binary spike values (num_steps, batch_size, num_neurons)

    Returns:
        firing_rate  : Average firing rate (spikes per time step)
    """
    total_spikes = count_spikes(spike_tensor)
    num_steps, batch_size, num_neurons = spike_tensor.shape
    return total_spikes / (num_steps * batch_size * num_neurons)
