"""Spiking Convolutional Neural Network (LIF neurons) for spectro-temporal acoustic classification."""

import snntorch as snn
from snntorch import surrogate
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpikingConvClassifier(nn.Module):
    """
    Genuine multi-layer Leaky Integrate-and-Fire (LIF) temporal convolutional SNN.

    The input stage applies 1D temporal-spectral convolutions + batch normalization to
    normalized Log-Mel + delta-Log-Mel channels (batch, channels, time_steps) and converts
    frame currents into discrete binary spikes via `lif1`. Every subsequent layer (`lif2`,
    `lif3`, `lif_out`) communicates strictly via binary LIF spike events `{0, 1}` integrated
    over `time_steps` simulation steps using surrogate gradients (`fast_sigmoid`).
    """

    def __init__(
        self,
        in_channels: int = 128,
        hidden_channels: int = 96,
        output_size: int = 3,
        beta: float = 0.85,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.output_size = int(output_size)
        self.beta = float(beta)
        self.dropout = float(dropout)

        sg = surrogate.fast_sigmoid()
        self.conv1 = nn.Conv1d(self.in_channels, self.hidden_channels, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(self.hidden_channels)
        self.lif1 = snn.Leaky(beta=self.beta, spike_grad=sg)

        self.conv2 = nn.Conv1d(self.hidden_channels, self.hidden_channels, kernel_size=3, padding=2, dilation=2)
        self.bn2 = nn.BatchNorm1d(self.hidden_channels)
        self.lif2 = snn.Leaky(beta=self.beta, spike_grad=sg)

        self.conv3 = nn.Conv1d(self.hidden_channels, self.hidden_channels, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(self.hidden_channels)
        self.lif3 = snn.Leaky(beta=self.beta, spike_grad=sg)

        self.fc = nn.Linear(self.hidden_channels, self.output_size)
        self.lif_out = snn.Leaky(beta=min(0.95, self.beta + 0.05), spike_grad=sg)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spk_out, mem_out, _ = self.forward_with_latent(x)
        return spk_out, mem_out

    def forward_with_latent(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Feature tensor of shape `(batch, in_channels, time_steps)`.

        Returns:
            spk_out: Output spike train `(time_steps, batch, output_size)` in `{0, 1}`.
            mem_out: Output membrane potential trace `(time_steps, batch, output_size)`.
            latent_rate: Mean `lif3` firing-rate embedding `(batch, hidden_channels)`.
        """
        steps = x.shape[2]

        h1 = self.bn1(self.conv1(x))
        m1 = self.lif1.init_leaky()
        s1_seq = []
        for t in range(steps):
            s1, m1 = self.lif1(h1[:, :, t], m1)
            if self.dropout > 0.0 and self.training:
                s1 = F.dropout(s1, p=self.dropout, training=True)
            s1_seq.append(s1)
        spk1 = torch.stack(s1_seq, dim=2)  # (B, H, T)

        h2 = self.bn2(self.conv2(spk1))
        m2 = self.lif2.init_leaky()
        s2_seq = []
        for t in range(steps):
            s2, m2 = self.lif2(h2[:, :, t], m2)
            s2_seq.append(s2)
        spk2 = torch.stack(s2_seq, dim=2)

        h3 = self.bn3(self.conv3(spk2))
        m3 = self.lif3.init_leaky()
        m_out = self.lif_out.init_leaky()
        spk3_rec, spk_out_rec, mem_out_rec = [], [], []
        for t in range(steps):
            s3, m3 = self.lif3(h3[:, :, t], m3)
            if self.dropout > 0.0 and self.training:
                s3 = F.dropout(s3, p=self.dropout, training=True)
            so, m_out = self.lif_out(self.fc(s3), m_out)
            spk3_rec.append(s3)
            spk_out_rec.append(so)
            mem_out_rec.append(m_out)

        latent_rate = torch.stack(spk3_rec).mean(dim=0)
        return torch.stack(spk_out_rec), torch.stack(mem_out_rec), latent_rate


class SpikingSpectroTemporalSNN(nn.Module):
    """
    Genuine 2D Spectro-Temporal Spiking Neural Network (Conv2d acoustic front-end + snnTorch LIF head).

    Expects `(batch, 2 * n_mels, time_frames)` where channels `[0:n_mels]` are normalized
    Log-Mel energies and `[n_mels:2*n_mels]` are normalized temporal deltas.
    A vectorized 2D ConvNet extracts translation-equivariant spectro-temporal features
    `(batch, hidden_dim, T_steps)` (fast on 8 GB CPU), and a stacked two-layer
    `snn.Leaky` LIF spiking network (`lif1 -> fc_out -> lif_out`) integrates across
    temporal steps to emit binary output spikes `{0, 1}` and membrane potentials.
    """

    def __init__(
        self,
        n_mels: int = 64,
        base_channels: int = 32,
        output_size: int = 3,
        beta: float = 0.85,
        threshold: float = 0.5,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_mels = int(n_mels)
        self.base_channels = int(base_channels)
        self.output_size = int(output_size)
        self.beta = float(beta)
        self.dropout = float(dropout)

        c1 = self.base_channels
        c2 = self.base_channels * 2
        c3 = self.base_channels * 3
        sg = surrogate.fast_sigmoid()

        self.backbone = nn.Sequential(
            nn.Conv2d(2, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, None)),  # (B, c3, 8, T_steps)
        )

        feat_dim = c3 * 8
        lif_hidden = max(96, c3)
        self.lif_hidden = lif_hidden
        self.fc_in = nn.Linear(feat_dim, lif_hidden)
        self.lif1 = snn.Leaky(beta=self.beta, threshold=threshold, learn_beta=True, learn_threshold=True, spike_grad=sg)
        self.fc_out = nn.Linear(lif_hidden, self.output_size)
        self.lif_out = snn.Leaky(beta=min(0.95, self.beta + 0.05), threshold=threshold, learn_beta=True, spike_grad=sg)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: `(batch, 2 * n_mels, time_frames)`
        Returns:
            spk_out: `(T_steps, batch, output_size)` binary LIF spikes
            mem_out: `(T_steps, batch, output_size)` membrane potentials
        """
        spk_out, mem_out, _ = self.forward_with_features(x)
        return spk_out, mem_out

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run SNN and also return mean hidden LIF (`lif1`) spike-rate representation."""
        b, _, t_len = x.shape
        x2d = x.view(b, 2, self.n_mels, t_len)
        feat = self.backbone(x2d)              # (B, c3, 8, steps)
        steps = feat.shape[3]
        seq = feat.reshape(b, -1, steps)       # (B, feat_dim, steps)

        m1 = self.lif1.init_leaky()
        m_out = self.lif_out.init_leaky()
        s1_rec, spk_out_rec, mem_out_rec = [], [], []
        for t in range(steps):
            frame_feat = seq[:, :, t]
            if self.dropout > 0.0 and self.training:
                frame_feat = F.dropout(frame_feat, p=self.dropout, training=True)
            s1, m1 = self.lif1(self.fc_in(frame_feat), m1)
            s1_rec.append(s1)
            if self.dropout > 0.0 and self.training:
                s1 = F.dropout(s1, p=self.dropout, training=True)
            so, m_out = self.lif_out(self.fc_out(s1), m_out)
            spk_out_rec.append(so)
            mem_out_rec.append(m_out)

        lif1_rate = torch.stack(s1_rec).mean(dim=0)
        return torch.stack(spk_out_rec), torch.stack(mem_out_rec), lif1_rate

