"""Utility functions for evaluation and visualization of the Siamese Network."""

import pathlib

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from src.config import config
from src.data.dataset import SiameseLFWDataset
from src.model.model import SiameseNetwork


def reverse_norm(tensor: torch.Tensor) -> np.ndarray:
    """Reverse ImageNet normalization

    Args:
        tensor: Original tensor. Dimensions: [3, height, width]

    Returns:
        Numpy array in [0, 1].
    """

    mean = torch.tensor(config.dataset.imagenet_mean).view(3, 1, 1)
    std = torch.tensor(config.dataset.imagenet_std).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def compute_metrics(
    labels: np.ndarray, distances: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Computes ROC AUC, best threshold, predictions for each pair, similarity for each
    pair, and PR labels.

    Args:
        labels: Labels of the test.
        distances: Distances between each pair.

    Returns:
        ROC AUC, best threshold, predictions for each pair, similarity for each pair,
        and PR labels.
    """

    roc_auc = roc_auc_score(labels, distances)
    fpr, tpr, thresholds = roc_curve(labels, distances)
    best_idx = int(np.argmax(tpr - fpr))
    best_thr = float(thresholds[best_idx])
    preds = (distances >= best_thr).astype(int)
    similarity = 1.0 - np.clip(distances / 2.0, 0.0, 1.0)
    pr_labels = 1 - labels

    return roc_auc, best_thr, preds, similarity, pr_labels


def print_metrics(
    roc_auc: float,
    best_thr: float,
    preds: np.ndarray,
    similarity: np.ndarray,
    pr_labels: np.ndarray,
    *,
    labels: np.ndarray,
) -> None:
    """Prints evaluation metrics to stdout.

    Args:
        roc_auc: ROC AUC.
        best_thr: Best threshold found.
        preds: Prediction for each pair.
        similarity: Similarity for each pair.
        pr_labels: Pr labels for each pair.
        labels: Label for each pair.
    """

    print("\n=== Evaluation Metrics ===")
    print(f"  ROC AUC          : {roc_auc:.4f}")
    print(f"  Best threshold   : {best_thr:.4f}")
    print(f"  Accuracy @ best  : {accuracy_score(labels, preds):.4f}")
    print(f"  F1 @ best        : {f1_score(labels, preds, zero_division=0):.4f}")
    print(f"  Avg. Precision   : {average_precision_score(pr_labels, similarity):.4f}")


def save_roc_curve(
    labels: np.ndarray, distances: np.ndarray, output_dir: pathlib.Path
) -> None:
    """Saves ROC curve figure.

    Args:
        labels: Label of each pair.
        distances: Distance for each pair.
        output_dir: Directory where the curve is saved.
    """

    fig, ax = plt.subplots(figsize=(7, 6))
    RocCurveDisplay.from_predictions(labels, distances, ax=ax, name="Siamese")
    ax.set_title("ROC Curve — LFW Pair Verification")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close(fig)


def save_pr_curve(
    pr_labels: np.ndarray, similarity: np.ndarray, output_dir: pathlib.Path
) -> None:
    """Saves Precision-Recall curve figure.

    Args:
        pr_labels: Pr label of each pair.
        similarity: Similarity for each pair.
        output_dir: Directory where the curve is saved.
    """

    fig, ax = plt.subplots(figsize=(7, 6))
    PrecisionRecallDisplay.from_predictions(
        pr_labels, similarity, ax=ax, name="Siamese"
    )
    ax.set_title("Precision-Recall Curve — Similar Pairs")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=150)
    plt.close(fig)


def save_distance_distribution(
    labels: np.ndarray, distances: np.ndarray, best_thr: float, output_dir: pathlib.Path
) -> None:
    """Save histogram of pairwise distances by ground-truth class.

    Args:
        labels: Label for each pair.
        distances: Distance between each pair.
        best_thr: Best threshold found.
        output_dir: Directory where the curve is saved.
    """

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, distances.max(), 60).tolist()
    ax.hist(
        distances[labels == 0],
        bins=bins,
        alpha=0.6,
        color="steelblue",
        label="Same person",
    )
    ax.hist(
        distances[labels == 1],
        bins=bins,
        alpha=0.6,
        color="tomato",
        label="Different person",
    )
    ax.axvline(
        best_thr,
        color="black",
        linestyle="--",
        lw=1.5,
        label=f"Best threshold ({best_thr:.3f})",
    )
    ax.set_xlabel("Euclidean Distance")
    ax.set_ylabel("Count")
    ax.set_title("Pairwise Distance Distribution")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "distance_distribution.png", dpi=150)
    plt.close(fig)


def plot_sample_predictions(
    dataset: SiameseLFWDataset,
    model: SiameseNetwork,
    threshold: float,
    output_dir: pathlib.Path,
    n_samples: int = 8,
) -> None:
    """Save a figure showing random pairs with the model's predictions.

    Args:
        dataset: Dataset used.
        model: Trained model.
        threshold: Best threshold found to make the predictions.
        output_dir: Directory where the image is saved.
        n_samples: Number of images to plot.
    """

    indices = np.random.choice(len(dataset), n_samples, replace=False)

    imgs1, imgs2, labels_list = [], [], []
    for idx in indices:
        img1, img2, label = dataset[int(idx)]
        imgs1.append(img1)
        imgs2.append(img2)
        labels_list.append(label)

    imgs1_t = torch.stack(imgs1).to(config.training.device)
    imgs2_t = torch.stack(imgs2).to(config.training.device)
    labels_arr = torch.stack(labels_list).numpy()

    with torch.no_grad():
        distances = model(imgs1_t, imgs2_t).cpu().numpy()

    preds = (distances >= threshold).astype(int)

    fig, axes = plt.subplots(
        n_samples,
        2,
        figsize=(5, 2.8 * n_samples),
        gridspec_kw={"wspace": 0.05, "hspace": 0.6},
    )
    fig.subplots_adjust(top=0.96)
    for i in range(n_samples):
        correct = labels_arr[i] == preds[i]
        color = "#2ca02c" if correct else "#d62728"
        mark = "\u2713" if correct else "\u2717"
        for ax, img_t in zip(axes[i], [imgs1[i], imgs2[i]]):
            ax.imshow(reverse_norm(img_t))
            ax.axis("off")
        axes[i, 0].set_title(
            f"GT: {'Same' if labels_arr[i] == 0 else 'Diff'}  |  "
            f"Pred: {'Same' if preds[i] == 0 else 'Diff'}  |  "
            f"d = {distances[i]:.3f}  {mark}",
            fontsize=8.5,
            color=color,
            loc="left",
            pad=4,
        )
    fig.suptitle("Sample Pair Predictions", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(output_dir / "sample_predictions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
