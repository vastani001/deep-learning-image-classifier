
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.model import create_model


CHECKPOINT_PATH = Path("models/best_model.pth")

IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    classes = checkpoint["classes"]

    model = create_model(num_classes=len(classes))

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    return model, classes


def predict_image(image_path, model, classes):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_index = probabilities.max(dim=1)

    predicted_class = classes[predicted_index.item()]
    confidence_score = confidence.item() * 100

    return predicted_class, confidence_score


def main():

    parser = argparse.ArgumentParser(
        description="ResNet18 Scene Image Classifier"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the image to classify"
    )

    args = parser.parse_args()

    print("Using device:", DEVICE)

    model, classes = load_model()

    predicted_class, confidence = predict_image(
        args.image,
        model,
        classes
    )

    print("\n========== PREDICTION ==========")
    print("Image:", args.image)
    print("Predicted class:", predicted_class)
    print(f"Confidence: {confidence:.2f}%")


if __name__ == "__main__":
    main()
