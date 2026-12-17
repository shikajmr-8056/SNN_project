"""Lightweight unsupervised anomaly detector trained strictly on normal machine features."""

import numpy as np
import torch
import torch.nn as nn


class MachineryAnomalyAutoencoder(nn.Module):
    """
    Compact autoencoder trained ONLY on normal operating sound of a specific machine
    type (e.g. DCASE 2020 Task 2 'fan' or 'pump').
    Anomalous inputs yield higher MSE reconstruction error.
    """

    def __init__(self, input_dim: int = 13, latent_dim: int = 6, hidden_dim: int | None = None):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim if hidden_dim is not None else max(32, min(128, input_dim // 2))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    @torch.no_grad()
    def anomaly_score(self, feature_frames: np.ndarray) -> float:
        """
        Compute mean reconstruction MSE across frames.
        Accepts either (N_MFCC, T) [transposed internally when cols != input_dim]
        or pre-stacked (T_windows, input_dim).
        """
        self.eval()
        arr = np.asarray(feature_frames, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] != self.input_dim and arr.shape[0] == self.input_dim:
            arr = arr.T
        frames = torch.from_numpy(arr)
        recon = self.forward(frames)
        mse = torch.mean((frames - recon) ** 2).item()
        return float(mse)
