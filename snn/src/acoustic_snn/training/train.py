"""Training loop and checkpoint utilities for the LIF classifier."""

from pathlib import Path
import snntorch.functional as SF
import torch

from acoustic_snn.utils.config import MODEL_PATH


def train_snn(model, train_loader, optimizer, num_epochs: int = 10, device: str = "cpu"):
    """
    Train the SNN for a fixed number of epochs.

    Note: Not yet connected to a real source-grouped dataset loader.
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
    target = Path(path) if path is not None else MODEL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), target)
    print(f"Model saved -> {target}")


def load_model(model, path=None, map_location="cpu"):
    """Load model weights from disk and return the model in eval mode."""
    target = Path(path) if path is not None else MODEL_PATH
    model.load_state_dict(torch.load(target, map_location=map_location, weights_only=True))
    model.eval()
    print(f"Model loaded <- {target}")
    return model
