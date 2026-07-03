"""Siamese Network model based on a pretrained EfficientNet-B0 backbone."""

import torch
from torch import nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights
from torchvision.models.efficientnet import EfficientNet


class SiameseNetwork(nn.Module):
    """Siamese Network with a shared EfficientNet-B0 backbone. The backbone is fully
    frozen. Only the final embedding head (replacing the classifier) is trainable.
    """

    def __init__(self, embedding_dim: int = 128) -> None:
        """Constructor of the class.

        Args:
            embedding_dim: Dimensionality of the output embedding.
        """

        super().__init__()

        self.backbone = self._get_backbone()
        self.embedding_head = nn.Linear(
            self.backbone.classifier[-1].in_features, embedding_dim
        )

    @staticmethod
    def _get_backbone() -> EfficientNet:
        """Obtains the backbone of the siamese network with freezed parameters.

        Returns:
            The backbone model (EfficientNet-B0).
        """

        backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)

        for param in backbone.parameters():
            param.requires_grad = False

        return backbone

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        """Compute an L2-normalized embedding for a single image batch.

        Args:
            x: Input tensor. Dimensions: [batch, channels, height, width].

        Returns:
            L2-normalized embedding. Dimensions: [batch, embedding_dim].
        """

        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.embedding_head(x)
        return nn.functional.normalize(x, p=2, dim=1)

    def forward(self, x_1: torch.Tensor, x_2: torch.Tensor) -> torch.Tensor:
        """Forward pass through both branches of the Siamese network.

        Args:
            x_1: First image batch. Dimensions: [batch, channels, height, width].
            x_2: Second image batch. Dimensions: [batch, channels, height, width].

        Returns:
            Distance between the embeddings of the images.
        """

        emb_1 = self._embed(x_1)
        emb_2 = self._embed(x_2)

        # pylint: disable=not-callable
        distance = torch.nn.functional.pairwise_distance(emb_1, emb_2)

        return distance

    @torch.no_grad()
    def predict(
        self, x_1: torch.Tensor, x_2: torch.Tensor, threshold: float = 1.0
    ) -> torch.Tensor:
        """Predicts if a pair of images belong to the same class or not.

        Args:
            x_1: First image batch. Dimensions: [batch, channels, height, width].
            x_2: Second image batch. Dimensions: [batch, channels, height, width].
            threshold: If the distance of the embeddings is greater than the threshold,
                we predict distinct class, otherwise the same class.

        Returns:
            Tensor where each position is a 0 if they belong to the same class, 1
            otherwise. Dimensions: [batch].
        """

        self.eval()
        distances = self(x_1, x_2)

        return distances >= threshold
