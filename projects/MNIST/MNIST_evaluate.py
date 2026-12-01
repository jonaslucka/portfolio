"""
MNIST Model Evaluation

This module provides the functionality to evaluate the trained MNIST
neural network using the test dataset.

The evaluation process includes:
    - Calculation of test loss and classification accuracy.
    - Calculation of precision, recall and F1-score.
    - Generation of a confusion matrix.
    - Visualization of incorrectly classified digits.

Evaluation results and visualizations are saved in the results
directory.

Author: Jonas Lucka
Date: 2026
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

from projects.MNIST import (
    mnist_forward,
    mnist_loss,
    load_mnist_data
)


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"


def mnist_accuracy(params, x, y):
    """
    Calculate the classification acuracy of the neural network.

    Parameters
    ----------
    params : dict
        Dictionary containing the trained network parameters.
    
    x : torch.Tensor
        Input data with shape (n_samples, 784).
    
    y : torch.Tensor
        True integer labels with shape (n_samples,).
    
    Returns
    -------
    tuple
        A tuple containing:
    
        correct : int
            Number of correctly classified samples.
    
        accuracy : float
            Classification accuracy between 0 and 1.
    """

    with torch.no_grad():

        logits = mnist_forward(params, x)

        predictions = torch.argmax(logits, dim=1)

        correct = (predictions == y).sum().item()

        accuracy = correct / len(y)

    return int(correct), float(accuracy)


def evaluate_model(params, test_loader):
    """
    Evaluate the trained neural network on the test dataset.

    The model is evaluated using cross-entropy loss and 
    classificaiton accuracy.

    Predictions and the corresponding true labels are collected
    for further evaluation and visualization

    Parameters
    ----------
    params : dict
        Dictionary containing the trained network parameters.

    test_loader : DataLoader
        DataLoader containing the test dataset.

    Returns
    -------
    tuple
        A tuple containing:

        test_loss : float
            Average cross-entropy loss over the test dataset.

        acuracy : float
            Classification accuracy between 0 and 1.

        all_predictions : numpy.ndarray
            Predicted digit labels.

        all_labels : numpy.ndarray
            Actual digit labels.

    Raises
    ------
    ValueError
        If the test dataset is empty.
    """

    if len(test_loader.dataset) == 0:
        raise ValueError("Test dataset must not be empty.")

    total_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            logits = mnist_forward(params, images)

            # Calculate loss
            loss = mnist_loss(params, images, labels)

            total_loss += loss.item() * images.size(0)

            # Get predicted classes
            predictions = torch.argmax(logits, dim=1)

            # Count correct predictions
            correct += (predictions == labels).sum().item()

            total += labels.size(0)

            # Store predictions and actual labels
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_loss = total_loss / total
    accuracy = correct / total

    return (
        float(test_loss),
        float(accuracy),
        np.array(all_predictions),
        np.array(all_labels)
    )


def plot_confusion_matrix(
    all_labels,
    all_predictions,
    save_path=RESULTS_DIR / "confusion_matrix.png"
):
    """
    Generate and save the confusion matrix.

    The confusion matrix visualizes the relationship between
    actual and predicted digit classes.

    Parameters
    ----------
    all_labels : numpy.ndarray
        Array containing the actual digit labels.

    all_predictions : numpy.ndarray
        Array containing the predicted digit labels.

    save_path : str or Path
        Path where the confusion matrix is saved.
    """

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=range(10)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=range(10)
    )

    fig, ax = plt.subplots(figsize=(9, 9))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title("MNIST Confusion Matrix")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_incorect_predictions(
    params,
    test_loader,
    num_images=10,
    save_path=RESULTS_DIR / "incorrect_predictions.png"
):
    """
    Display and save examples of incorrectly classified digits.

    The function identifies misclassified images and displays
    their actual labels alongside the predicted labels

    Parameters
    ----------
    params : dict
        Dictionary containing the trained network parameters.

    test_loader : DataLoader
        DataLoader containing the test dataset.

    num_images : int, default=10
        Maximum number of incorrectly classified images to display.

    save_path : str or Path
        Path where the visualization is saved.
    """

    if num_images <= 0:
        raise ValueError("num_images must be positive.")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    incorrect_images = []
    incorrect_labels = []
    incorrect_predictions = []

    with torch.no_grad():

        for images, labels in test_loader:

            logits = mnist_forward(params, images)

            predictions = torch.argmax(logits, dim=1)

            incorrect_mask = predictions != labels

            for image, label, prediction in zip(
                images[incorrect_mask],
                labels[incorrect_mask],
                predictions[incorrect_mask]
            ):

                incorrect_images.append(image.reshape(28, 28).cpu())
                incorrect_labels.append(label.item())
                incorrect_predictions.append(prediction.item())

                if len(incorrect_images) >= num_images:
                    break

            if len(incorrect_images) >= num_images:
                break

    if not incorrect_images:
        print("No incorrect predictions found!")
        return

    # Determine subplot dimensions
    columns = min(5, len(incorrect_images))
    rows = (len(incorrect_images) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(3 * columns, 3 * rows),
        squeeze=False
    )

    for i, ax in enumerate(axes.flat):

        if i >= len(incorrect_images):
            ax.axis("off")
            continue

        ax.imshow(
            incorrect_images[i],
            cmap="gray"
        )

        ax.set_title(
            f"True: {incorrect_labels[i]} | "
            f"Pred: {incorrect_predictions[i]}"
        )

        ax.axis("off")

    fig.suptitle("Incorrect MNIST Predictions")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def load_trained_model(model_path=MODEL_DIR / "mnist_model.pth"):
    """
    Load the trained neural network parameters from a checkpoint.

    The checkpoint contains the trained parameters and additional
    training information.

    Parameters
    ----------
    model_path : str or Path
        Path to the saved model checkpoint.

    Returns
    -------
    dict
        Dictionary containing the trained network parameters.
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    return checkpoint["model_state_dict"]
