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
) -> Tuple[torch.Tensor, torch.Tensor, List[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate function for batching bags of variable size.

    Args:
        batch: List of tuples (patches, labels, image_id, patch_labels_nablonki, 
               patch_labels_leukocyty, patch_labels_cluecells)
        patch_dropout: Probability of dropping each patch during training (default: 0.0).
                      Applied independently to each patch. At least 1 patch with known label 
                      (not -1) is kept per class. When patches are dropped, image-level labels 
                      are recomputed using max aggregation.

    Returns:
        bags: Padded tensor of shape (batch_size, max_bag_size, C, H, W)
        labels: Tensor of shape (batch_size, 3) with recomputed labels after patch dropout
        image_ids: List of image identifiers
        bag_sizes: Tensor of shape (batch_size,) with actual bag sizes after dropout
        mask_nablonki: Boolean tensor of shape (batch_size, max_bag_size) for nablonki pooling
        mask_leukocyty: Boolean tensor of shape (batch_size, max_bag_size) for leukocyty pooling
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
                
                # Ensure at least one patch with known label (not -1) is kept per class
                # For nablonki
                known_nab_indices = [i for i, label in enumerate(patch_labels_nab) if label != -1]
                if known_nab_indices and not any(keep_mask[i] for i in known_nab_indices):
                    # Force-keep one random known-label patch for nablonki
                    keep_mask[random.choice(known_nab_indices)] = True
                
                # For leukocyty
                known_leu_indices = [i for i, label in enumerate(patch_labels_leu) if label != -1]
                if known_leu_indices and not any(keep_mask[i] for i in known_leu_indices):
                    # Force-keep one random known-label patch for leukocyty
                    keep_mask[random.choice(known_leu_indices)] = True
                
                # Filter patches and their labels
                patches = [p for p, keep in zip(patches, keep_mask) if keep]
                patch_labels_nab = [label for label, keep in zip(patch_labels_nab, keep_mask) if keep]
                patch_labels_leu = [label for label, keep in zip(patch_labels_leu, keep_mask) if keep]
                patch_labels_clue = [label for label, keep in zip(patch_labels_clue, keep_mask) if keep]
                
                # Recompute image-level labels using max aggregation (only on known labels)
                # Filter out -1 (unknown) labels before taking max
                known_labels_nab = [label for label in patch_labels_nab if label != -1]
                known_labels_leu = [label for label in patch_labels_leu if label != -1]
                
                new_label_nab = max(known_labels_nab) if known_labels_nab else 0
                new_label_leu = max(known_labels_leu) if known_labels_leu else 0
                new_label_clue = max(patch_labels_clue) if patch_labels_clue else 0
                labels = torch.tensor([new_label_nab, new_label_leu, new_label_clue], dtype=torch.float32)
            
            new_batch.append((patches, labels, image_id, patch_labels_nab, patch_labels_leu, patch_labels_clue))
        batch = new_batch

    return _collate_bags_internal(batch)


def _collate_bags_internal(
    batch: List[Tuple[List[torch.Tensor], torch.Tensor, str, List[int], List[int], List[int]]]
) -> Tuple[torch.Tensor, torch.Tensor, List[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Internal collate function for batching bags of variable size.

    Pads bags to the maximum bag size in the batch and computes per-class pooling masks.

    Args:
        batch: List of tuples (patches, labels, image_id, patch_labels_nablonki, 
               patch_labels_leukocyty, patch_labels_cluecells)
            - patches: List of tensors, each of shape (C, H, W)
            - labels: Tensor of shape (3,) with [nablonki, leukocyty, cluecells]
            - image_id: String identifier
            - patch_labels_nablonki: List of nablonki labels (-1, 0, or 1) for each patch
            - patch_labels_leukocyty: List of leukocyty labels (-1, 0, or 1) for each patch
            - patch_labels_cluecells: List of cluecells labels (0 or 1) for each patch

    Returns:
        bags: Padded tensor of shape (batch_size, max_bag_size, C, H, W)
        labels: Tensor of shape (batch_size, 3)
        image_ids: List of image identifiers
        bag_sizes: Tensor of shape (batch_size,) with actual bag sizes
        mask_nablonki: Boolean tensor of shape (batch_size, max_bag_size) for nablonki pooling
        mask_leukocyty: Boolean tensor of shape (batch_size, max_bag_size) for leukocyty pooling
    """
    # Unpack batch
    patches_list = [item[0] for item in batch]
    labels_list = [item[1] for item in batch]
    image_ids = [item[2] for item in batch]
    patch_labels_nab_list = [item[3] for item in batch]
    patch_labels_leu_list = [item[4] for item in batch]

    # Get bag sizes
    bag_sizes = torch.tensor([len(patches) for patches in patches_list])
    max_bag_size = bag_sizes.max().item()

    # Get patch dimensions from first patch
    first_patch = patches_list[0][0]
    C, H, W = first_patch.shape

    batch_size = len(batch)

    # Initialize padded tensor with zeros
    bags = torch.zeros(batch_size, max_bag_size, C, H, W, dtype=first_patch.dtype)

    # Initialize per-class masks (True = unmasked, False = masked)
    mask_nablonki = torch.zeros(batch_size, max_bag_size, dtype=torch.bool)
    mask_leukocyty = torch.zeros(batch_size, max_bag_size, dtype=torch.bool)

    # Fill in the actual patches and compute masks
    for i, patches in enumerate(patches_list):
        num_patches = len(patches)
        # Stack patches: (num_patches, C, H, W)
        stacked_patches = torch.stack(patches)
        # Assign to padded tensor
        bags[i, :num_patches] = stacked_patches
        
        # Compute per-class masks
        image_label_nab = labels_list[i][0].item()  # 0 or 1
        image_label_leu = labels_list[i][1].item()  # 0 or 1
        
        patch_labels_nab = patch_labels_nab_list[i]
        patch_labels_leu = patch_labels_leu_list[i]
        
        # For nablonki: if positive bag, unmask all; if negative bag, mask unknown (-1) patches
        for j in range(num_patches):
            if image_label_nab == 1:
                # Positive bag: all patches unmasked
                mask_nablonki[i, j] = True
            else:
                # Negative bag: only mask patches with known labels (not -1)
                mask_nablonki[i, j] = (patch_labels_nab[j] != -1)
        
        # For leukocyty: if positive bag, unmask all; if negative bag, mask unknown (-1) patches
        for j in range(num_patches):
            if image_label_leu == 1:
                # Positive bag: all patches unmasked
                mask_leukocyty[i, j] = True
            else:
                # Negative bag: only mask patches with known labels (not -1)
                mask_leukocyty[i, j] = (patch_labels_leu[j] != -1)

    # Stack labels: (batch_size, 3)
    labels = torch.stack(labels_list)

    return bags, labels, image_ids, bag_sizes, mask_nablonki, mask_leukocyty
