"""
Dataset for multi-label patch classification.

Handles patches with two independent binary labels: nablonki and leukocyty.
Filename format: {original_stem}_{x}_{y}_{class_A}_{class_B}.png
"""

import logging
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class PatchDataset(Dataset):
    """
    Dataset for patch images with filename-based multi-labels.

    Filename format: {original_stem}_{x}_{y}_{class_A}_{class_B}.png
    where class_A is nablonki and class_B is leukocyty.
    Returns: (image_tensor, labels, image_id)
    """

    def __init__(self, data_dir: Path, transform=None):
        """
        Args:
            data_dir: Directory containing patch PNG files
            transform: Optional transform to apply to images
        """
        self.data_dir = Path(data_dir)
        self.transform = transform

        # Find all PNG files recursively
        self.samples = []
        self.image_stems = []
        self.labels_nablonki = []
        self.labels_leukocyty = []

        for patch_file in sorted(self.data_dir.rglob("*.png")):
            # Parse filename: {stem}_{x}_{y}_{class_A}_{class_B}.png
            filename = patch_file.stem  # Remove .png
            parent_path = str(patch_file.parent)
            parts = filename.rsplit("_", 4)  # Split from right to get last 4 parts

            if len(parts) != 5:
                logger.warning(f"Skipping invalid filename: {patch_file}")
                continue

            stem, x, y, class_a_str, class_b_str = parts

            try:
                label_nablonki = int(class_a_str)
                label_leukocyty = int(class_b_str)
                if label_nablonki not in [0, 1] or label_leukocyty not in [0, 1]:
                    logger.warning(f"Invalid classes in {patch_file}")
                    continue
            except ValueError:
                logger.warning(f"Cannot parse classes from {patch_file}")
                continue

            self.samples.append(patch_file)
            self.image_stems.append(parent_path + "/" + stem)
            self.labels_nablonki.append(label_nablonki)
            self.labels_leukocyty.append(label_leukocyty)

        logger.info(
            f"Loaded {len(self.samples)} patches from {len(set(self.image_stems))} images"
        )
        logger.info(
            f"Nablonki distribution: {sum(self.labels_nablonki)} positive, {len(self.labels_nablonki) - sum(self.labels_nablonki)} negative"
        )
        logger.info(
            f"Leukocyty distribution: {sum(self.labels_leukocyty)} positive, {len(self.labels_leukocyty) - sum(self.labels_leukocyty)} negative"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        Returns:
            image: Tensor of shape (C, H, W)
            labels: Tensor of shape (2,) with [nablonki_label, leukocyty_label]
            image_id: Original image stem for grouping
        """
        img_path = self.samples[idx]
        label_nablonki = self.labels_nablonki[idx]
        label_leukocyty = self.labels_leukocyty[idx]
        image_id = self.image_stems[idx]

        # Load image
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.error(f"Error loading image {img_path}: {e}")
            raise e

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Create multi-label tensor
        labels = torch.tensor([label_nablonki, label_leukocyty], dtype=torch.float32)

        return image, labels, image_id

    def get_image_stems(self) -> List[str]:
        """Get list of image stems for grouping."""
        return self.image_stems

    def get_labels_nablonki(self) -> List[int]:
        """Get list of nablonki labels."""
        return self.labels_nablonki

    def get_labels_leukocyty(self) -> List[int]:
        """Get list of leukocyty labels."""
        return self.labels_leukocyty
