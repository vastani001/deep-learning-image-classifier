
import json
from pathlib import Path

import matplotlib.pyplot as plt


HISTORY_PATH = Path("outputs/reports/training_history.json")
PLOT_DIR = Path("outputs/plots")

PLOT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    with open(HISTORY_PATH, "r", encoding="utf-8") as file:
        history = json.load(file)

    epochs = range(1, len(history["train_accuracy"]) + 1)

    # Accuracy graph
    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        history["train_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        marker="o",
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "accuracy_curve.png",
        dpi=300
    )

    plt.close()

    # Loss graph
    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "loss_curve.png",
        dpi=300
    )

    plt.close()

    print("Training graphs generated successfully!")
    print("Saved: outputs/plots/accuracy_curve.png")
    print("Saved: outputs/plots/loss_curve.png")


if __name__ == "__main__":
    main()
