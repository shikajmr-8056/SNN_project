# train.py
# Purpose: Train the spiking neural network on labeled audio data.
# Implements training loop, loss computation, and model checkpointing.

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import snntorch.functional as SF


def train_snn(model, train_loader: DataLoader, optimizer, num_epochs: int = 10, device: str = "cpu"):
    """
    Train the SNN model on a given dataset.

    Args:
        model        : The SNN model (e.g., LIFClassifier)
        train_loader : DataLoader providing training batches
        optimizer    : PyTorch optimizer (e.g., Adam)
        num_epochs   : Number of training epochs
        device       : Device to train on ("cpu" or "cuda")

    Returns:
        model        : Trained SNN model
    """
    model.to(device)
    model.train()

    loss_fn = SF.ce_rate_loss()  # Cross-entropy loss based on spike rates

    for epoch in range(num_epochs):
        epoch_loss = 0.0

        for batch_idx, (data, labels) in enumerate(train_loader):
            data, labels = data.to(device), labels.to(device)

            # Forward pass
            spk_out, mem_out = model(data)

            # Compute loss
            loss = loss_fn(spk_out, labels)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

    print("Training complete.")
    return model


def save_model(model, path: str = "outputs/models/snn_model.pth"):
    """
    Save the trained model to disk.

    Args:
        model : The trained SNN model
        path  : File path to save the model
    """
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")


def load_model(model, path: str = "outputs/models/snn_model.pth"):
    """
    Load a trained model from disk.

    Args:
        model : An initialized SNN model (architecture must match)
        path  : File path to the saved model

    Returns:
        model : Model with loaded weights
    """
    model.load_state_dict(torch.load(path))
    model.eval()
    print(f"Model loaded from {path}")
    return model
