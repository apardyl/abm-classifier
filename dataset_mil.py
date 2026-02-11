"""
Bag-based dataset for Multiple Instance Learning (MIL).

Groups patches from the same image into bags for attention-based pooling.
Filename format: {original_stem}_{x}_{y}_{class_A}_{class_B}.png
"""

import logging
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class BagDataset(Dataset):
    """
    Bag-based dataset for MIL with multi-label classification.

    Groups patches from the same image into a bag. Image-level labels are
    derived using max aggregation (if any patch has label=1, image has label=1).

    Filename format: {original_stem}_{x}_{y}_{class_A}_{class_B}.png
    where class_A is nablonki and class_B is leukocyty.

    Returns: (list_of_patches, image_labels, image_id)
    """

    def __init__(self, data_dir: Path, transform=None):
        """
        Args:
            data_dir: Directory containing patch PNG files
            transform: Optional transform to apply to each patch
        """
        self.data_dir = Path(data_dir)
        self.transform = transform

        # Group patches by image
        image_to_patches = defaultdict(list)
        image_to_labels_nablonki = defaultdict(list)
        image_to_labels_leukocyty = defaultdict(list)

        # Find all PNG files and group by image stem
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

            # Group by image stem
            image_id = parent_path + "/" + stem
            image_to_patches[image_id].append(patch_file)
            image_to_labels_nablonki[image_id].append(label_nablonki)
            image_to_labels_leukocyty[image_id].append(label_leukocyty)

        # Convert to lists for indexing
        self.image_ids = sorted(image_to_patches.keys())
        self.bags = [image_to_patches[img_id] for img_id in self.image_ids]
        
        # Store patch-level labels for each bag
        self.bags_labels_nablonki = [
            image_to_labels_nablonki[img_id] for img_id in self.image_ids
        ]
        self.bags_labels_leukocyty = [
            image_to_labels_leukocyty[img_id] for img_id in self.image_ids
        ]

        # Compute image-level labels using max aggregation
        self.image_labels_nablonki = [
            max(image_to_labels_nablonki[img_id]) for img_id in self.image_ids
        ]
        self.image_labels_leukocyty = [
            max(image_to_labels_leukocyty[img_id]) for img_id in self.image_ids
        ]

        # Compute statistics
        total_patches = sum(len(bag) for bag in self.bags)
        bag_sizes = [len(bag) for bag in self.bags]

        logger.info(f"Loaded {len(self.bags)} bags with {total_patches} total patches")
        
        if bag_sizes:  # Only log statistics if there are bags
            logger.info(
                f"Bag sizes: min={min(bag_sizes)}, max={max(bag_sizes)}, "
                f"mean={sum(bag_sizes) / len(bag_sizes):.1f}"
            )
            logger.info(
                f"Image-level Nablonki distribution: {sum(self.image_labels_nablonki)} positive, "
                f"{len(self.image_labels_nablonki) - sum(self.image_labels_nablonki)} negative"
            )
            logger.info(
                f"Image-level Leukocyty distribution: {sum(self.image_labels_leukocyty)} positive, "
                f"{len(self.image_labels_leukocyty) - sum(self.image_labels_leukocyty)} negative"
            )

    def __len__(self) -> int:
        """Returns number of bags (images)."""
        return len(self.bags)

    def __getitem__(self, idx: int) -> Tuple[List[torch.Tensor], torch.Tensor, str, List[int], List[int]]:
        """
        Returns:
            patches: List of patch tensors, each of shape (C, H, W)
            labels: Tensor of shape (2,) with [nablonki_label, leukocyty_label] (image-level)
            image_id: Image identifier for grouping
            patch_labels_nablonki: List of nablonki labels for each patch
            patch_labels_leukocyty: List of leukocyty labels for each patch
        """
        bag = self.bags[idx]
        image_id = self.image_ids[idx]
        label_nablonki = self.image_labels_nablonki[idx]
        label_leukocyty = self.image_labels_leukocyty[idx]
        
        # Get patch-level labels
        patch_labels_nablonki = self.bags_labels_nablonki[idx]
        patch_labels_leukocyty = self.bags_labels_leukocyty[idx]

        # Load all patches in the bag
        patches = []
        for patch_file in bag:
            try:
                image = Image.open(patch_file).convert("RGB")
            except Exception as e:
                logger.error(f"Error loading image {patch_file}: {e}")
                raise e

            # Apply transforms
            if self.transform:
                image = self.transform(image)

            patches.append(image)

        # Create image-level label tensor
        labels = torch.tensor([label_nablonki, label_leukocyty], dtype=torch.float32)

        return patches, labels, image_id, patch_labels_nablonki, patch_labels_leukocyty

    def get_image_ids(self) -> List[str]:
        """Get list of image IDs."""
        return self.image_ids

    def get_labels_nablonki(self) -> List[int]:
        """Get list of image-level nablonki labels."""
        return self.image_labels_nablonki

    def get_labels_leukocyty(self) -> List[int]:
        """Get list of image-level leukocyty labels."""
        return self.image_labels_leukocyty

    def get_bag_sizes(self) -> List[int]:
        """Get list of bag sizes (number of patches per image)."""
        return [len(bag) for bag in self.bags]
