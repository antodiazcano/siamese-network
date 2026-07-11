"""Train and evaluate the Siamese Network on LFW pairs."""

import pathlib

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import config
from src.data.dataset import SiameseLFWDataset
from src.model.model import SiameseNetwork
from src.train.train import Trainer
from src.utils import (
    compute_metrics,
    plot_sample_predictions,
    print_metrics,
    save_distance_distribution,
    save_pr_curve,
    save_roc_curve,
)


def train() -> None:
    """Trains the Siamese network and save the best weights to disk."""

    model = SiameseNetwork(config.model.embedding_dim).to(config.training.device)
    Trainer(model).fit(epochs=config.training.epochs)


@torch.no_grad()
def compute_distances_and_labels(
    model: SiameseNetwork, loader: DataLoader
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and return pairwise (Euclidean) distances and labels.

    Args:
        model: Trained model.
        loader: Loader where we compute the distances.

    Returns:
        Distance for each pair and label of each pair.
    """

    all_distances, all_labels = [], []

    for img1, img2, labels in loader:
        img1 = img1.to(config.training.device)
        img2 = img2.to(config.training.device)
        distances = model(img1, img2)
        all_distances.append(distances.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_distances), np.concatenate(all_labels)


def evaluate() -> None:
    """Evaluates the trained model on the LFW test split."""

    output_dir = pathlib.Path(config.paths.images)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_dataset = SiameseLFWDataset(root=config.paths.data_root, split="test")
    test_loader: DataLoader = DataLoader(
        test_dataset, batch_size=config.training.batch_size
    )

    model = SiameseNetwork(config.model.embedding_dim).to(config.training.device)
    model.load_state_dict(torch.load(config.paths.weights, weights_only=True))
    model.eval()

    distances, labels = compute_distances_and_labels(model, test_loader)
    roc_auc, best_thr, preds, similarity, pr_labels = compute_metrics(labels, distances)

    print_metrics(roc_auc, best_thr, preds, similarity, pr_labels, labels=labels)
    save_roc_curve(labels, distances, output_dir)
    save_pr_curve(pr_labels, similarity, output_dir)
    save_distance_distribution(labels, distances, best_thr, output_dir)
    plot_sample_predictions(test_dataset, model, best_thr, output_dir)

    print(f"\nResults saved to {output_dir}")


def main() -> None:
    """Trains the model and evaluates it."""

    # train()
    evaluate()


if __name__ == "__main__":
    main()
