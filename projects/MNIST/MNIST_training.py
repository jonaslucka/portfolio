"""
MNIST Model Training

This module provides functionality to train the MNIST neural network
using a minibatch gradient descent.

The training process uses:
    - Stochastic Gradient Descent optimizer.
    - Cross-entropy loss function.
    - Minibatch gradient descent.
    - Validation loss monitoring.

Training and validation losses are recorded after each epoch
and can be visualized to monitor the training process

Author: Jonas Lucka
Date: 2026
"""

from pathlib import Path
import matplotlib.pyplot as plt
import torch

from projects.MNIST import init_mnist_params, mnist_loss, load_mnist_data

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

def train_model(
    params,
    train_loader,
    val_loader,
    learning_rate=0.1,
    epochs=10
):
    """
    Train the neural network using minibatch gradient descent.

    For each epoch the model is trained on minibatches from the
    training dataset. After each epoch the model is evaluated on
    the validation dataset to monitor its  performance

    Parameters
    ----------
    params : dict
        Dictionary containing the initial network weights and biases.

    train_loader : DataLoader
        DataLoader containing the training datsaet.

    val_loader : DataLoader
        DataLoader containing the validation dataset.

    learning_rate : float, default=0.1
        Learning rate used by the SGD optimizer.

    epochs : int, default=10
        Number of training epochs

    Returns
    -------
    params : dict
        Updated network parameters after training.

    history : dict
        Dictionary containing the average training and validation
        losses recorded after each epoch.

    Raises
    ------
    ValueError
        If learning_rate or epochs is not positive
    """

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    if len(train_loader.dataset) == 0:
        raise ValueError("Training dataset must not be empty.")

    if len(val_loader.dataset) == 0:
        raise ValueError("Validation dataset must not be empty")

    best_val_loss = float("inf")
    best_params = None

    optimizer = torch.optim.SGD(
        params.values(),
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(epochs):

        # Training phase
        total_train_loss = 0.0

        for images, labels in train_loader:

            optimizer.zero_grad()

            loss = mnist_loss(params, images, labels)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item() * images.size(0)

        average_train_loss = (
            total_train_loss / len(train_loader.dataset)
        )

        # Validation phase
        total_val_loss = 0.0

        with torch.no_grad():

            for images, labels in val_loader:

                loss = mnist_loss(params, images, labels)

                total_val_loss += loss.item() * images.size(0)

        average_val_loss = (
            total_val_loss / len(val_loader.dataset)
        )

        # Store training history
        history["train_loss"].append(average_train_loss)
        history["val_loss"].append(average_val_loss)

        if average_val_loss < best_val_loss:
            best_val_loss = average_val_loss

            best_params = {
                key: value.detach().clone()
                for key, value in params.items()
            }

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {average_train_loss:.4f} "
            f"Validation Loss: {average_val_loss:.4f}"
        )
    return best_params, history


def plot_training_history(history, save_path=RESULTS_DIR / "training_loss.png"):
    """
    Plot training and validation loss over epochs.

    Parameters
    ----------
    history : dict
        Dictionary containing training and validation losses.

    save_path : str, default="results/training_loss.png"
        Path where the training loss plot is saved.
    """

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def save_model(params, history, learning_rate, save_path=MODEL_DIR / "mnist_model.pth"):
    """
    Save the trained neural network parameters.

    Parameters
    ----------
    params : dict
        Dictionary containing the trained network parameters.

    save_path : str, default="models/mnist_model.pth"
        Path where the model parameters are saved.
    """

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
    "model_state_dict": params,
    "history": history,
    "epochs": len(history["train_loss"]),
    "learning_rate": learning_rate,
}
    torch.save(checkpoint, save_path)
    print(f"Model saved to: {save_path}")


def main():
    """
    Execute the complete MNIST training pipeline.

    The pipeline consists of:

        1. Setting the random seed.
        2. Loading the MNIST dataset.
        3. Initializing the neural network.
        4. Training the model.
        5. Saving the trained parameters.
        6. Plotting the training history
    """

    # 1. Set random seed for reproducibility
    torch.manual_seed(32)

    # 2. Load MNIST data
    train_loader, val_loader, _ = load_mnist_data(
        data_dir=DATA_DIR,
        batch_size=64
    )

    # 3. Initialize neural network parameters
    params = init_mnist_params()

    # 4. Train the model
    params, history = train_model(
        params,
        train_loader,
        val_loader,
        learning_rate=0.1,
        epochs=10
    )

    # 5. Save trained model parameters
    save_model(params, history, learning_rate=0.1)

    # 6. Plot training history
    plot_training_history(history)

    print("\nTraining complete!")
    print("Model saved to models/mnist_model.pth")


if __name__ == "__main__":
    main()
