
# Deep Learning Image Classification System

A deep learning image classification application built with PyTorch and ResNet18 transfer learning. The system classifies natural scene images into six categories through a trained convolutional neural network and provides predictions through a Streamlit web interface.

## Project Overview

This project uses transfer learning with a pretrained ResNet18 model to recognize natural scenes.

**Supported categories:**
- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

## Model Performance

Evaluated on 3,000 previously unseen test images.

| Metric | Score |
|---|---:|
| Test Accuracy | 89.93% |
| Macro Precision | 90.19% |
| Macro Recall | 90.17% |
| Macro F1-Score | 90.08% |

### Per-Class F1-Score

| Category | F1-Score |
|---|---:|
| Buildings | 0.89 |
| Forest | 0.98 |
| Glacier | 0.84 |
| Mountain | 0.84 |
| Sea | 0.94 |
| Street | 0.91 |

## Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- Transfer Learning
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Streamlit
- Pillow

## Model Architecture

- Pretrained ResNet18 backbone
- ImageNet pretrained weights
- Frozen feature extraction parameters
- Custom fully connected classification layer
- Six output classes
- CrossEntropyLoss
- Adam optimizer
- Learning rate: 0.001
- Training epochs: 10
- Input image size: 224 × 224

## Dataset

Intel Image Classification / Natural Scenes dataset.

Dataset organization:

```text
data/
└── raw/
    ├── seg_train/
    │   └── seg_train/
    │       ├── buildings/
    │       ├── forest/
    │       ├── glacier/
    │       ├── mountain/
    │       ├── sea/
    │       └── street/
    ├── seg_test/
    │   └── seg_test/
    │       ├── buildings/
    │       ├── forest/
    │       ├── glacier/
    │       ├── mountain/
    │       ├── sea/
    │       └── street/
    └── seg_pred/
        └── seg_pred/
```

The training dataset is split into training and validation subsets using an 80:20 split. The original test dataset is kept separate for final evaluation.

## Project Structure

```text
deep-learning-image-classifier/
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── best_model.pth
├── outputs/
│   ├── plots/
│   └── reports/
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── plot_training.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/deep-learning-image-classifier.git
cd deep-learning-image-classifier
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows CMD:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download and extract the dataset into the directory structure shown above.

## Training

```bash
python -m src.train
```

## Evaluation

```bash
python -m src.evaluate
```

## Single Image Prediction

```bash
python -m src.predict --image "path/to/image.jpg"
```

## Launch Web Application

```bash
streamlit run app.py
```

Open:

http://localhost:8501

## Evaluation Visualizations

Generated plots are saved in `outputs/plots/`:

- `accuracy_curve.png`
- `loss_curve.png`
- `confusion_matrix.png`

Detailed evaluation metrics are saved in `outputs/reports/test_metrics.json`.

## Future Improvements

- Fine-tune additional ResNet18 layers
- Experiment with EfficientNet and MobileNet
- Improve glacier and mountain classification
- Add top-k predictions
- Deploy the application online
- Compare multiple model architectures

## Author

**Vastani Yash**

AI & Machine Learning Enthusiast

GitHub: https://github.com/vastani001
