# Siamese Network for Face Verification

A PyTorch implementation of a Siamese Network using a frozen EfficientNet-B0 backbone for face verification on the Labeled Faces in the Wild (LFW) dataset.

## Overview

Given two face images, the network predicts whether they belong to the same person. Both images pass through a **shared** EfficientNet-B0 backbone (fully frozen) followed by a trainable linear projection to a 128-dimensional L2-normalized embedding space. The model is trained with a contrastive loss: similar pairs are pulled together, dissimilar pairs are pushed apart beyond a margin.

![](images/architecture.png)

## Features

- **Contrastive loss** with configurable margin
- **Early stopping** with automatic best-weight checkpointing
- **Evaluation suite** — ROC curve, PR curve, distance distribution, and sample prediction plots
- **Config-driven design** — all hyperparameters and paths in a single `config.py`

## Data

The project expects the [LFW-deepfunneled](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset) dataset under `data/`.

## Usage

Train and evaluate:

```bash
uv run python -m src.main
```

Or run just evaluation on a trained model:

```python
from src.main import evaluate
evaluate()
```

## Project Structure

```
src/
├── config.py             # Central configuration
├── main.py               # Training & evaluation entry point
├── utils.py              # Metrics computation & plotting
├── data/
│   └── dataset.py        # SiameseLFWDataset (LFW pairs)
├── model/
│   └── model.py          # SiameseNetwork (EfficientNet-B0 backbone)
└── train/
    ├── loss.py           # ContrastiveLoss
    ├── early_stopping.py # Early stopping callback
    └── train.py          # Trainer (training/validation loop)
```

## Results

Results are saved to `images/` after evaluation:

![ROC Curve](images/roc_curve.png)
![PR Curve](images/precision_recall_curve.png)
![Distance Distribution](images/distance_distribution.png)
![Loss Evolution](images/loss_evolution.png)
![Sample Predictions](images/sample_predictions.png)
