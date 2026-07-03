"""Triplet loss for Siamese/Triplet Network training."""

import torch
from torch import nn


class TripletLoss(nn.Module):
    """Triplet loss for a Siamese/Triplet Network.

    Given distances between positive and negative pairs, the loss encourages the anchor
    to be closer to the pos example than to the negative example by at least a margin.
    """

    def __init__(self, margin: float = 1.0) -> None:
        """Constructor of the class.

        Args:
            margin: Margin by which the dissimilar pair distance should exceed the
                similar pair distance. Note that if embeddings are normalized, scaling
                considerations apply just like in contrastive loss.
        """

        super().__init__()

        self.margin = margin

    def forward(
        self, distance_pos: torch.Tensor, distance_neg: torch.Tensor
    ) -> torch.Tensor:
        """Compute the mean triplet loss over a batch.

        Args:
            distance_pos: Distance between positive images. Dimensions: [batch].
            distance_neg: Distance between negative images. Dimensions: [batch].

        Returns:
            Scalar tensor with the mean triplet loss for the batch.
        """

        losses = torch.max(
            torch.tensor(0.0, device=distance_pos.device),
            distance_pos - distance_neg + self.margin,
        )

        return losses.mean()
