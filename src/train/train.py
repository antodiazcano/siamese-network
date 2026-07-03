"""Script to train the Siamese Network."""

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.config import config
from src.data.dataset import TripletLFWDataset
from src.model.model import SiameseNetwork
from src.train.early_stopping import EarlyStopping
from src.train.loss import TripletLoss


class Trainer:
    """Class to train the Siamese Network."""

    def __init__(self, model: SiameseNetwork) -> None:
        """Constructor of the class.

        Args:
            model: Model to train.
        """

        self.model = model
        self.training_history: dict[str, list[float]] = {"train": [], "valid": []}

        self.optimizer = config.training.optimizer(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            config.training.lr,
        )
        self.criterion = TripletLoss(margin=config.training.margin)
        self.early_stopping = EarlyStopping(
            config.training.patience_early_stopping,
            delta=config.training.delta_early_stopping,
        )

    @staticmethod
    def _get_loaders() -> tuple[DataLoader, DataLoader]:
        """Obtains the train and validation loaders.

        Returns:
            Train and validation loaders.
        """

        # Load full dataset
        full_train_dataset = TripletLFWDataset(
            root=config.paths.data_root, split="train"
        )

        # Divide in train and validation
        val_size = int(0.2 * len(full_train_dataset))
        train_size = len(full_train_dataset) - val_size
        train_dataset, val_dataset = random_split(  # type: ignore
            full_train_dataset, [train_size, val_size]
        )

        # Transform to loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
        )
        val_loader: DataLoader = DataLoader(
            val_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
        )

        return train_loader, val_loader

    def _train_one_epoch(self, train_loader: DataLoader) -> None:
        """Trains the model one epoch.

        Args:
            train_loader: Train loader.
        """

        self.model.train()
        total_loss = 0.0

        for anchor, positive, negative in train_loader:
            anchor = anchor.to(config.training.device)
            positive = positive.to(config.training.device)
            negative = negative.to(config.training.device)

            emb_a = self.model.embed(anchor)
            emb_p = self.model.embed(positive)
            emb_n = self.model.embed(negative)

            # pylint: disable=not-callable
            dist_pos = nn.functional.pairwise_distance(emb_a, emb_p)
            dist_neg = nn.functional.pairwise_distance(emb_a, emb_n)

            loss = self.criterion(dist_pos, dist_neg)
            total_loss += loss.item()

            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

        self.training_history["train"].append(total_loss / len(train_loader))

    @torch.no_grad()
    def _valid_one_epoch(self, val_loader: DataLoader) -> None:
        """Performs the validation one epoch.

        Args:
            val_loader: Validation loader.
        """

        self.model.eval()
        total_loss = 0.0

        for anchor, positive, negative in val_loader:
            anchor = anchor.to(config.training.device)
            positive = positive.to(config.training.device)
            negative = negative.to(config.training.device)

            emb_a = self.model.embed(anchor)
            emb_p = self.model.embed(positive)
            emb_n = self.model.embed(negative)

            # pylint: disable=not-callable
            dist_pos = nn.functional.pairwise_distance(emb_a, emb_p)
            dist_neg = nn.functional.pairwise_distance(emb_a, emb_n)

            loss = self.criterion(dist_pos, dist_neg)
            total_loss += loss.item()

        self.training_history["valid"].append(total_loss / len(val_loader))

    def fit(
        self,
        epochs: int,
        *,
        path_weights: str = config.paths.weights,
        path_figure: str = config.paths.loss,
    ) -> None:
        """Trains the model.

        Args:
            epochs: Number of epochs to train.
            path_weights: Path where the weights of the model are saved.
            path_figure: Path where the figure is saved.
        """

        print_every = max(1, epochs // 10)
        train_loader, val_loader = self._get_loaders()

        for epoch in range(1, epochs + 1):
            self._train_one_epoch(train_loader)
            self._valid_one_epoch(val_loader)

            self.early_stopping(
                self.training_history["valid"][-1], self.model, path_weights
            )
            if self.early_stopping.apply_early_stop:
                break

            if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
                last_loss_train = self.training_history["train"][-1]
                last_loss_valid = self.training_history["valid"][-1]
                print(
                    f"Epoch: {epoch}. Loss train: {last_loss_train:.3f}; Loss "
                    f"validation: {last_loss_valid:.3f}."
                )

        self.save_training_figures(path_figure)

    def save_training_figures(self, path_figure: str) -> None:
        """Saves the evolution of the loss during training.

        Args:
            path_figure: Path where the figure is saved.
        """

        x = list(range(1, len(self.training_history["train"]) + 1))
        _, axs = plt.subplots(1, 1, figsize=(12, 6))

        axs.plot(x, self.training_history["train"], label="Train")
        axs.plot(x, self.training_history["valid"], label="Validation")
        axs.set_xlabel("Epoch")
        axs.set_ylabel("Loss")
        axs.set_title("Evolution of the loss")
        axs.legend()
        axs.grid()

        plt.tight_layout()
        plt.savefig(path_figure)
        plt.close()
