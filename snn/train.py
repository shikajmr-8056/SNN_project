# snn/train.py
# Training loop for the LIF classifier.
#
# This module is NOT yet connected to a real labelled dataset.
# It will work correctly once a DataLoader of (spike_tensor, label) pairs
# is built from the prepared sounds.

import torch
import snntorch.functional as SF

from snn.config import MODEL_PATH


def train_snn(model, train_loader, optimizer, num_epochs: int = 10, device: str = "cpu"):
    """
    Train the SNN for a fixed number of epochs.

    Args:
        model        : LIFClassifier instance
        train_loader : DataLoader yielding (data, labels) batches
        optimizer    : e.g. torch.optim.Adam(model.parameters(), lr=1e-3)
        num_epochs   : Number of complete passes through the training data
        device       : "cpu" or "cuda"

    Returns:
        model : The trained model (same object, modified in place)
    """
    model.to(device).train()
    loss_fn = SF.ce_rate_loss()

    for epoch in range(num_epochs):
        total_loss = 0.0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            spk_out, _ = model(data)
            loss = loss_fn(spk_out, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / max(len(train_loader), 1)
        print(f"  Epoch [{epoch+1}/{num_epochs}]  loss={avg:.4f}")

    print("Training complete.")
    return model


def save_model(model, path=None) -> None:
    """Save model weights to disk."""
    path = path or MODEL_PATH
    torch.save(model.state_dict(), path)
    print(f"Model saved → {path}")


def load_model(model, path=None):
    """Load model weights from disk and return the model in eval mode."""
    path = path or MODEL_PATH
    model.load_state_dict(torch.load(path))
    model.eval()
    print(f"Model loaded ← {path}")
    return model
