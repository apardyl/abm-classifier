"""
Custom collate function for batching variable-size bags in MIL.

Handles padding of bags to enable batching while preserving actual bag sizes.
"""

import random
import torch
from typing import List, Tuple


def collate_bags(
    batch: List[Tuple[List[torch.Tensor], torch.Tensor, str, List[int], List[int], List[int]]],
    patch_dropout: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, List[str], torch.Tensor]:
    """
    Collate function for batching bags of variable size.

    Args:
        batch: List of tuples (patches, labels, image_id, patch_labels_nablonki, 
               patch_labels_leukocyty, patch_labels_cluecells)
        patch_dropout: Probability of dropping each patch during training (default: 0.0).
                      Applied independently to each patch. At least 1 patch is kept per bag.
                      When patches are dropped, image-level labels are recomputed using max aggregation.

    Returns:
        bags: Padded tensor of shape (batch_size, max_bag_size, C, H, W)
        labels: Tensor of shape (batch_size, 3) with recomputed labels after patch dropout
        image_ids: List of image identifiers
        bag_sizes: Tensor of shape (batch_size,) with actual bag sizes after dropout
    """
    # Apply patch dropout if specified
    if patch_dropout > 0.0:
        new_batch = []
        for patches, labels, image_id, patch_labels_nab, patch_labels_leu, patch_labels_clue in batch:
            # Randomly keep patches (keep at least 1)
            if len(patches) > 1:
                keep_mask = [random.random() > patch_dropout for _ in patches]
                # Ensure at least one patch is kept
                if not any(keep_mask):
                    keep_mask[random.randint(0, len(patches) - 1)] = True
                
                # Filter patches and their labels
                patches = [p for p, keep in zip(patches, keep_mask) if keep]
                patch_labels_nab = [label for label, keep in zip(patch_labels_nab, keep_mask) if keep]
                patch_labels_leu = [label for label, keep in zip(patch_labels_leu, keep_mask) if keep]
                patch_labels_clue = [label for label, keep in zip(patch_labels_clue, keep_mask) if keep]
                
                # Recompute image-level labels using max aggregation
                # If all positive patches are dropped, label becomes 0
                new_label_nab = max(patch_labels_nab) if patch_labels_nab else 0
                new_label_leu = max(patch_labels_leu) if patch_labels_leu else 0
                new_label_clue = max(patch_labels_clue) if patch_labels_clue else 0
                labels = torch.tensor([new_label_nab, new_label_leu, new_label_clue], dtype=torch.float32)
            
            new_batch.append((patches, labels, image_id))
        batch = new_batch
    else:
        # No dropout: just remove patch-level labels from batch
        batch = [(patches, labels, image_id) for patches, labels, image_id, _, _, _ in batch]

    return _collate_bags_internal(batch)


def _collate_bags_internal(
    batch: List[Tuple[List[torch.Tensor], torch.Tensor, str]]
) -> Tuple[torch.Tensor, torch.Tensor, List[str], torch.Tensor]:
    """
    Internal collate function for batching bags of variable size.

    Pads bags to the maximum bag size in the batch.

    Args:
        batch: List of tuples (patches, labels, image_id)
            - patches: List of tensors, each of shape (C, H, W)
            - labels: Tensor of shape (3,) with [nablonki, leukocyty, cluecells]
            - image_id: String identifier

    Returns:
        bags: Padded tensor of shape (batch_size, max_bag_size, C, H, W)
        labels: Tensor of shape (batch_size, 3)
        image_ids: List of image identifiers
        bag_sizes: Tensor of shape (batch_size,) with actual bag sizes
    """
    # Unpack batch
    patches_list = [item[0] for item in batch]
    labels_list = [item[1] for item in batch]
    image_ids = [item[2] for item in batch]

    # Get bag sizes
    bag_sizes = torch.tensor([len(patches) for patches in patches_list])
    max_bag_size = bag_sizes.max().item()

    # Get patch dimensions from first patch
    first_patch = patches_list[0][0]
    C, H, W = first_patch.shape

    batch_size = len(batch)

    # Initialize padded tensor with zeros
    bags = torch.zeros(batch_size, max_bag_size, C, H, W, dtype=first_patch.dtype)

    # Fill in the actual patches
    for i, patches in enumerate(patches_list):
        num_patches = len(patches)
        # Stack patches: (num_patches, C, H, W)
        stacked_patches = torch.stack(patches)
        # Assign to padded tensor
        bags[i, :num_patches] = stacked_patches

    # Stack labels: (batch_size, 3)
    labels = torch.stack(labels_list)

    return bags, labels, image_ids, bag_sizes
