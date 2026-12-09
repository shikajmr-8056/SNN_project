# evaluate.py
# Purpose: Evaluate the trained SNN on test data and compute performance metrics.
# Reports accuracy, precision, recall, and confusion matrix.

import torch
from torch.utils.data import DataLoader
import numpy as np


def evaluate_snn(model, test_loader: DataLoader, class_names: list, device: str = "cpu"):
    """
    Evaluate the SNN model on test data.

    Args:
        model        : Trained SNN model
        test_loader  : DataLoader with test data
        class_names  : List of class label names
        device       : Device to run evaluation on

    Returns:
        accuracy     : Classification accuracy (0 to 1)
    """
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)

            spk_out, _ = model(data)

            # Sum spikes over time steps, pick the class with most spikes
            spike_counts = spk_out.sum(dim=0)  # shape: (batch_size, num_classes)
            predictions = spike_counts.argmax(dim=1)

            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = np.mean(all_preds == all_labels)
    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    return accuracy


def print_classification_report(all_labels: np.ndarray, all_preds: np.ndarray, class_names: list):
    """
    Print precision, recall, and F1-score for each class.

    Args:
        all_labels  : Ground truth labels
        all_preds   : Predicted labels
        class_names : List of class name strings
    """
    from sklearn.metrics import classification_report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))


def plot_confusion_matrix(all_labels: np.ndarray, all_preds: np.ndarray, class_names: list):
    """
    Plot the confusion matrix for classification results.

    Args:
        all_labels  : Ground truth labels
        all_preds   : Predicted labels
        class_names : List of class name strings
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    import seaborn  # optional: pip install seaborn

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    seaborn.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()
