import json
from pathlib import Path

import matplotlib.pyplot as plt


AUTOENCODER_HISTORY_PATH = Path(
    "results/final_training_history.json"
)

VAE_HISTORY_PATH = Path(
    "results/vae_training_history.json"
)

OUTPUT_DIR = Path("results/figures")


def load_history(path: Path) -> list[dict]:
    """Load a training-history JSON file."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_current_figure(output_path: Path) -> None:
    """Save the current Matplotlib figure and release its memory."""

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("Saved:", output_path)


def plot_autoencoder_classification_metrics(
    history: list[dict],
) -> None:
    """Plot Autoencoder F1, precision, and recall."""

    train_batches = [
        item["global_train_batches"]
        for item in history
    ]

    f1_scores = [
        item["f1"]
        for item in history
    ]

    precision_scores = [
        item["precision"]
        for item in history
    ]

    recall_scores = [
        item["recall"]
        for item in history
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        train_batches,
        f1_scores,
        marker="o",
        label="F1",
    )

    plt.plot(
        train_batches,
        precision_scores,
        marker="o",
        label="Precision",
    )

    plt.plot(
        train_batches,
        recall_scores,
        marker="o",
        label="Recall",
    )

    plt.xlabel("Global training batches")
    plt.ylabel("Score")
    plt.title(
        "Autoencoder validation metrics during training"
    )

    plt.grid(True, alpha=0.3)
    plt.legend()

    output_path = (
        OUTPUT_DIR
        / "autoencoder_validation_metrics.png"
    )

    save_current_figure(output_path)


def plot_autoencoder_velocity_mae(
    history: list[dict],
) -> None:
    """Plot Autoencoder velocity MAE."""

    train_batches = [
        item["global_train_batches"]
        for item in history
    ]

    velocity_mae = [
        item["velocity_mae"]
        for item in history
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        train_batches,
        velocity_mae,
        marker="o",
    )

    plt.xlabel("Global training batches")
    plt.ylabel("Velocity MAE")
    plt.title(
        "Autoencoder velocity reconstruction error"
    )

    plt.grid(True, alpha=0.3)

    output_path = (
        OUTPUT_DIR
        / "autoencoder_velocity_mae.png"
    )

    save_current_figure(output_path)


def plot_vae_classification_metrics(
    history: list[dict],
) -> None:
    """Plot VAE F1, precision, and recall."""

    train_batches = [
        item["global_train_batches"]
        for item in history
    ]

    f1_scores = [
        item["f1"]
        for item in history
    ]

    precision_scores = [
        item["precision"]
        for item in history
    ]

    recall_scores = [
        item["recall"]
        for item in history
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        train_batches,
        f1_scores,
        marker="o",
        label="F1",
    )

    plt.plot(
        train_batches,
        precision_scores,
        marker="o",
        label="Precision",
    )

    plt.plot(
        train_batches,
        recall_scores,
        marker="o",
        label="Recall",
    )

    plt.xlabel("Global training batches")
    plt.ylabel("Score")
    plt.title(
        "VAE validation metrics during training"
    )

    plt.grid(True, alpha=0.3)
    plt.legend()

    output_path = (
        OUTPUT_DIR
        / "vae_validation_metrics.png"
    )

    save_current_figure(output_path)


def plot_vae_velocity_mae(
    history: list[dict],
) -> None:
    """Plot VAE velocity MAE."""

    train_batches = [
        item["global_train_batches"]
        for item in history
    ]

    velocity_mae = [
        item["velocity_mae"]
        for item in history
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        train_batches,
        velocity_mae,
        marker="o",
    )

    plt.xlabel("Global training batches")
    plt.ylabel("Velocity MAE")
    plt.title(
        "VAE velocity reconstruction error"
    )

    plt.grid(True, alpha=0.3)

    output_path = (
        OUTPUT_DIR
        / "vae_velocity_mae.png"
    )

    save_current_figure(output_path)


def plot_vae_reconstruction_loss(
    history: list[dict],
) -> None:
    """Plot VAE reconstruction loss."""

    train_batches = [
        item["global_train_batches"]
        for item in history
    ]

    reconstruction_loss = [
        item["reconstruction_loss"]
        for item in history
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        train_batches,
        reconstruction_loss,
        marker="o",
    )

    plt.xlabel("Global training batches")
    plt.ylabel("Reconstruction loss")
    plt.title("VAE reconstruction loss")

    plt.grid(True, alpha=0.3)

    output_path = (
        OUTPUT_DIR
        / "vae_reconstruction_loss.png"
    )

    save_current_figure(output_path)


def plot_vae_kl_divergence(
    history: list[dict],
) -> None:
    """Plot KL divergence during VAE training."""

    train_batches = [
        item["global_train_batches"]
        for item in history
    ]

    kl_values = [
        item["kl"]
        for item in history
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        train_batches,
        kl_values,
        marker="o",
    )

    plt.xlabel("Global training batches")
    plt.ylabel("KL divergence")
    plt.title(
        "KL divergence during VAE training"
    )

    plt.grid(True, alpha=0.3)

    output_path = (
        OUTPUT_DIR
        / "vae_kl_divergence.png"
    )

    save_current_figure(output_path)


def plot_vae_beta_schedule(
    history: list[dict],
) -> None:
    """Plot the KL warm-up beta schedule."""

    train_batches = [
        item["global_train_batches"]
        for item in history
    ]

    beta_values = [
        item["beta"]
        for item in history
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        train_batches,
        beta_values,
        marker="o",
    )

    plt.xlabel("Global training batches")
    plt.ylabel("Beta")
    plt.title("KL warm-up schedule")

    plt.grid(True, alpha=0.3)

    output_path = (
        OUTPUT_DIR
        / "vae_beta_schedule.png"
    )

    save_current_figure(output_path)


def main() -> None:
    """Generate all training-history figures."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    autoencoder_history = load_history(
        AUTOENCODER_HISTORY_PATH
    )

    vae_history = load_history(
        VAE_HISTORY_PATH
    )

    plot_autoencoder_classification_metrics(
        autoencoder_history
    )

    plot_autoencoder_velocity_mae(
        autoencoder_history
    )

    plot_vae_classification_metrics(
        vae_history
    )

    plot_vae_velocity_mae(
        vae_history
    )

    plot_vae_reconstruction_loss(
        vae_history
    )

    plot_vae_kl_divergence(
        vae_history
    )

    plot_vae_beta_schedule(
        vae_history
    )


if __name__ == "__main__":
    main()