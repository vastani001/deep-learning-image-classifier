
import torch.nn as nn
from torchvision import models


def create_model(num_classes=6):

    # Load pretrained ResNet18
    weights = models.ResNet18_Weights.DEFAULT

    model = models.resnet18(weights=weights)

    # Freeze pretrained feature extraction layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace final classification layer
    input_features = model.fc.in_features

    model.fc = nn.Linear(
        input_features,
        num_classes
    )

    return model
