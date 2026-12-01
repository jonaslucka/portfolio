"""
MNIST Model Evaluation

This module provides the functionality to evaluate the trained MNIST
neural network using the test dataset.

Evaluation results and visualizations are saved in the results
directory.

Author: Jonas Lucka
Date: 2026
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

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
