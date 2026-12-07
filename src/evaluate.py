
import json
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

from src.dataset import get_data_loaders
from src.model import create_model


CHECKPOINT_PATH = Path("models/best_model.pth")
REPORT_DIR = Path("outputs/reports")
PLOT_DIR = Path("outputs/plots")

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Load test dataset
    _, _, test_loader, classes = get_data_loaders()

    # Load the best saved model
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError("Trained model checkpoint not found.")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    if checkpoint["classes"] != classes:
        raise ValueError("Checkpoint classes do not match dataset classes.")

    model = create_model(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    all_predictions = []
    all_labels = []

    print("\nEvaluating on test dataset...")

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    # Calculate evaluation metrics
    accuracy = accuracy_score(all_labels, all_predictions)

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    print("\n========== TEST RESULTS ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    # Detailed per-class report
    report = classification_report(
        all_labels,
        all_predictions,
        target_names=classes,
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report)

    # Save metrics
    report_data = classification_report(
        all_labels,
        all_predictions,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    results = {
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1_score": f1,
        "classification_report": report_data,
        "test_samples": len(all_labels)
    }

    with open(
        REPORT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    # Generate confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    display.plot(
        ax=ax,
        xticks_rotation=45,
        values_format="d",
        colorbar=False
    )

    plt.title("ResNet18 - Test Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nEvaluation completed!")
    print("Metrics saved: outputs/reports/test_metrics.json")
    print("Confusion matrix saved: outputs/plots/confusion_matrix.png")


if __name__ == "__main__":
    main()
