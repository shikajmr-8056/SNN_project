"""Evaluation utilities for the trained LIF classifier."""

import numpy as np
import torch


def evaluate_snn(model, test_loader, device: str = "cpu") -> float:
    """Run the model on the test set and return classification accuracy."""
    model.to(device).eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(device)
            spk_out, _ = model(data)
            preds = spk_out.sum(dim=0).argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = float(np.mean(all_preds == all_labels))
    print(f"Test accuracy: {accuracy*100:.2f}%")
    return accuracy


def print_report(all_labels, all_preds, class_names) -> None:
    """Print per-class precision, recall, and F1 score."""
    from sklearn.metrics import classification_report

    print(classification_report(all_labels, all_preds, target_names=class_names))


def plot_confusion_matrix(all_labels, all_preds, class_names) -> None:
    """Display a confusion matrix heatmap."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()
