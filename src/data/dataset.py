"""Dataset utilities for the Siamese/Triplet Network using LFW pairs."""

import csv
import os
from collections.abc import Callable
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import config


class SiameseLFWDataset(Dataset):
    """LFW pairs dataset adapted for Siamese Network training.

    Labels follow the contrastive-loss convention:
    - 0: Same person (similar pair).
    - 1: Different person (dissimilar pair).
    """

    def __init__(self, root: str, split: Literal["train", "test"]) -> None:
        """Constructor of the class.

        Args:
            root: Path to the data.
            split: Split of the dataset.
        """

        super().__init__()

        self.root = root
        self.split = split
        self.transform = self._transform()
        self.pairs = self._load_pairs()

    def _load_pairs(self) -> list[tuple[str, int, str, int, int]]:
        """Loads in memory all the image pairs.

        Returns:
            List where each element contains a tuple that consists of:
                - The name of the first image.
                - The number of the first image.
                - The name of the second image.
                - The number of the second image.
                - The label of the pair.
        """

        train_test = "Train" if self.split == "train" else "Test"

        matched_pairs = self._read_csv(
            os.path.join(self.root, f"matchpairsDev{train_test}.csv")
        )
        mismatched_pairs = self._read_csv(
            os.path.join(self.root, f"mismatchpairsDev{train_test}.csv")
        )

        pairs: list[tuple[str, int, str, int, int]] = []
        for row in matched_pairs:
            name, img1, img2 = row[0], int(row[1]), int(row[2])
            pairs.append((name, img1, name, img2, 0))

        for row in mismatched_pairs:
            name1, img1, name2, img2 = row[0], int(row[1]), row[2], int(row[3])
            pairs.append((name1, img1, name2, img2, 1))

        return pairs

    @staticmethod
    def _read_csv(path: str) -> list[list[str]]:
        """Reads a csv.

        Args:
            path: Path to the csv.

        Returns:
            Each row of the csv.
        """

        with open(path, newline="", encoding="utf8") as f:
            reader = csv.reader(f)
            next(reader)
            return [row for row in reader if row]

    @staticmethod
    def _transform(img_size: int = 224) -> Callable[[Image.Image], torch.Tensor]:
        """Creates the transformations for the tensors.

        Args:
            img_size: Size to which we resize the image.

        Returns:
            Transform function.
        """

        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=config.dataset.imagenet_mean,
                    std=config.dataset.imagenet_std,
                ),
            ]
        )

    def __len__(self) -> int:
        """Returns the length of the dataset.

        Returns:
            Length of the dataset.
        """

        return len(self.pairs)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Obtains an item from the dataset.

        Args:
            index: Index of the item.

        Returns:
            Tuple containing the first image of the pair, the second image of the pair
            (both with dimensions [3, height, width]) and the label of the pair (0 if
            they belong to the same class and 1 otherwise).
        """

        name1, img_num1, name2, img_num2, label = self.pairs[index]

        images_subdir = os.path.join("lfw-deepfunneled", "lfw-deepfunneled")

        img1_path = os.path.join(
            self.root, images_subdir, name1, f"{name1}_{img_num1:04d}.jpg"
        )
        img2_path = os.path.join(
            self.root, images_subdir, name2, f"{name2}_{img_num2:04d}.jpg"
        )

        img_1 = Image.open(img1_path).convert("RGB")
        img_2 = Image.open(img2_path).convert("RGB")
        img_1_tensor = self.transform(img_1)
        img_2_tensor = self.transform(img_2)

        return img_1_tensor, img_2_tensor, torch.tensor(label, dtype=torch.long)


class TripletLFWDataset(Dataset):
    """LFW dataset adapted for triplet training.

    Each sample is a triplet of (anchor, positive, negative), where anchor and
    positive are images of the same person and negative is a different person.
    Negatives are sampled on the fly, so each epoch sees different triplets.
    """

    def __init__(self, root: str, split: Literal["train", "test"]) -> None:
        """Constructor of the class.

        Args:
            root: Path to the data.
            split: Split of the dataset.
        """

        super().__init__()

        self.root = root
        self.split = split
        self.transform = self._transform()
        self.positive_pairs, self.person_to_images = self._load_triplet_data()

    def _load_triplet_data(
        self,
    ) -> tuple[list[tuple[str, int, int]], dict[str, list[tuple[str, int]]]]:
        """Loads matched pairs and builds a person-to-images index.

        Returns:
            Tuple containing:
                - List of (name, anchor_img_num, positive_img_num) triplets.
                - Mapping from person name to list of their (name, img_num) pairs.
        """

        train_test = "Train" if self.split == "train" else "Test"

        matched = self._read_csv(
            os.path.join(self.root, f"matchpairsDev{train_test}.csv")
        )
        mismatched = self._read_csv(
            os.path.join(self.root, f"mismatchpairsDev{train_test}.csv")
        )

        positive_pairs: list[tuple[str, int, int]] = []
        person_to_images: dict[str, list[tuple[str, int]]] = {}

        def _add_image(name: str, img_num: int) -> None:
            person_to_images.setdefault(name, []).append((name, img_num))

        for row in matched:
            name, img1, img2 = row[0], int(row[1]), int(row[2])
            positive_pairs.append((name, img1, img2))
            _add_image(name, img1)
            _add_image(name, img2)

        for row in mismatched:
            name1, img1, name2, img2 = row[0], int(row[1]), row[2], int(row[3])
            _add_image(name1, img1)
            _add_image(name2, img2)

        return positive_pairs, person_to_images

    @staticmethod
    def _read_csv(path: str) -> list[list[str]]:
        """Reads a csv.

        Args:
            path: Path to the csv.

        Returns:
            Each row of the csv.
        """

        with open(path, newline="", encoding="utf8") as f:
            reader = csv.reader(f)
            next(reader)
            return [row for row in reader if row]

    @staticmethod
    def _transform(img_size: int = 224) -> Callable[[Image.Image], torch.Tensor]:
        """Creates the transformations for the tensors.

        Args:
            img_size: Size to which we resize the image.

        Returns:
            Transform function.
        """

        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=config.dataset.imagenet_mean,
                    std=config.dataset.imagenet_std,
                ),
            ]
        )

    def _sample_negative(self, anchor_name: str) -> tuple[str, int]:
        """Samples a random image from a different person.

        Args:
            anchor_name: Name of the anchor person to avoid.

        Returns:
            (name, img_num) of the negative sample.
        """

        names = [n for n in self.person_to_images if n != anchor_name]
        neg_name = names[int(torch.randint(0, len(names), (1,)).item())]
        neg_images = self.person_to_images[neg_name]
        return neg_images[int(torch.randint(0, len(neg_images), (1,)).item())]

    def _load_image(self, name: str, img_num: int) -> torch.Tensor:
        """Loads and transforms a single image.

        Args:
            name: Person name.
            img_num: Image number.

        Returns:
            Transformed image tensor. Dimensions: [3, height, width].
        """

        images_subdir = os.path.join("lfw-deepfunneled", "lfw-deepfunneled")
        img_path = os.path.join(
            self.root, images_subdir, name, f"{name}_{img_num:04d}.jpg"
        )
        img = Image.open(img_path).convert("RGB")
        return self.transform(img)

    def __len__(self) -> int:
        """Returns the length of the dataset.

        Returns:
            Length of the dataset.
        """

        return len(self.positive_pairs)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Obtains a triplet from the dataset.

        Args:
            index: Index of the item.

        Returns:
            Tuple containing the anchor image, the positive image, and the negative
            image (all with dimensions [3, height, width]).
        """

        name, anchor_num, positive_num = self.positive_pairs[index]

        anchor = self._load_image(name, anchor_num)
        positive = self._load_image(name, positive_num)

        neg_name, neg_num = self._sample_negative(name)
        negative = self._load_image(neg_name, neg_num)

        return anchor, positive, negative
