"""Script to define the configuration of the project."""

from dataclasses import dataclass

import torch


@dataclass
class PathsConfig:
    """Configuration for the paths used in the project."""

    data_root = "data/"
    weights = "weights/siamese_network.pt"
    loss = "images/loss_evolution.png"
    images = "images"


@dataclass
class DatasetConfig:
    """Configuration for the dataset."""

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    img_size = 224


@dataclass
class ModelConfig:
    """Configuration for the model."""

    embedding_dim = 128


@dataclass
class TrainingConfig:
    """Configuration for the training process."""

    patience_early_stopping = 3
    delta_early_stopping = 5e-3
    optimizer = torch.optim.Adam
    lr = 1e-3
    margin = 1.0
    batch_size = 32
    epochs = 20
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Config:
    """Main configuration class for the project."""

    paths = PathsConfig()
    dataset = DatasetConfig()
    model = ModelConfig()
    training = TrainingConfig()


config = Config()
