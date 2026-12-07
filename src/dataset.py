
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# Dataset paths
TRAIN_DIR = Path("data/raw/seg_train/seg_train")
TEST_DIR = Path("data/raw/seg_test/seg_test")

# Configuration
IMAGE_SIZE = 224
BATCH_SIZE = 16
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42


# Training transformations
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Validation and testing transformations
evaluation_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def get_data_loaders():

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training folder not found: {TRAIN_DIR}")

    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Testing folder not found: {TEST_DIR}")

    # Create datasets with separate transformations
    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    validation_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=evaluation_transform
    )

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=evaluation_transform
    )

    # Verify class consistency
    if train_dataset.classes != test_dataset.classes:
        raise ValueError("Training and testing classes do not match.")

    # Reproducible train-validation split
    generator = torch.Generator().manual_seed(RANDOM_SEED)

    indices = torch.randperm(
        len(train_dataset),
        generator=generator
    ).tolist()

    validation_size = int(
        len(indices) * VALIDATION_SPLIT
    )

    validation_indices = indices[:validation_size]
    training_indices = indices[validation_size:]

    train_subset = Subset(
        train_dataset,
        training_indices
    )

    validation_subset = Subset(
        validation_dataset,
        validation_indices
    )

    # Data loaders
    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    validation_loader = DataLoader(
        validation_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
        train_dataset.classes
    )
