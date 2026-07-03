"""Contrastive loss for Siamese Network training."""

import torch
from torch import nn


class ContrastiveLoss(nn.Module):
    """Contrastive loss for a Siamese Network.

    Given a pair of L2-normalized embeddings and a binary label, the loss
    encourages similar pairs to be close and dissimilar pairs to be separated
    by at least ``margin`` in Euclidean distance.
    """

    def __init__(self, margin: float = 1.0) -> None:
        """Constructor of the class.

        Args:
            margin: Margin for dissimilar pairs. Default is 1.0. Note that if embeddings
                are normalized, the maximum distance is 2.
                If we choose 2, dissimilar pairs always receive a gradient pushing them
                apart, with no 'good enough' zone. However, this can destabilize
                training: the network spends gradient budget pushing already-distant
                pairs even further instead of focusing on hard negatives near the
                decision boundary. Therefore, 1.0 is a reasonable default.
        """

        super().__init__()

        self.margin = margin

    def forward(self, distances: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute the mean contrastive loss over a batch.

        Args:
            distances: Distance between each pair of images. Dimensions: [batch].
            labels: Binary labels of shape. Dimensions: [batch].

        Returns:
            Scalar tensor with the mean contrastive loss for the batch.
        """

        similar_loss = (1 - labels) * 0.5 * distances**2
        dissimilar_loss = (
            labels
            * 0.5
            * torch.max(
                torch.tensor(0.0, device=distances.device), self.margin - distances
            )
            ** 2
        )

        return (similar_loss + dissimilar_loss).mean()
