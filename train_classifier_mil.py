#!/usr/bin/env python3
"""
Train attention-based MIL classifier on bags of patches.

Each bag (image) has two independent binary labels:
- nablonki (class A)
- leukocyty (class B)

Uses stratified 5-fold cross-validation grouped by image to prevent data leakage.
Computes metrics at image-level only using attention-based pooling.
"""

import argparse
import logging
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from typing import Tuple

import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, RichModelSummary, RichProgressBar
from lightning.pytorch.callbacks.progress.rich_progress import RichProgressBarTheme
import torch
import torchvision.transforms as transforms
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from collate_mil import collate_bags
from dataset_mil import BagDataset
from model_mil import MILAttentionClassifier

torch.set_float32_matmul_precision("high")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================================
# Data Splitting
# ============================================================================


def create_data_splits(
    dataset: BagDataset,
    fold_idx: int,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[Subset, Subset]:
    """
    Create train/val split using StratifiedKFold on bags (images).

    For multi-label stratification, combines all three labels into a single stratification key.

    Args:
        dataset: BagDataset instance
        fold_idx: Which fold to use as validation (0 to n_splits-1)
        n_splits: Number of folds
        random_state: Random seed

    Returns:
        train_dataset, val_dataset (Subset instances)
    """
    labels_nablonki = dataset.get_labels_nablonki()
    labels_leukocyty = dataset.get_labels_leukocyty()
    labels_cluecells = dataset.get_labels_cluecells()

    # Create combined label for stratification: (0,0,0)->0, (0,0,1)->1, ..., (1,1,1)->7
    # Formula: nab*4 + leu*2 + clue
    labels_combined = [
        nab * 4 + leu * 2 + clue 
        for nab, leu, clue in zip(labels_nablonki, labels_leukocyty, labels_cluecells)
    ]

    logger.info(f"Splitting {len(dataset)} bags into {n_splits} folds")

    # Count distribution of combined labels
    label_dist = Counter(labels_combined)
    logger.info("Bag-level combined label distribution:")
    for label_code, count in sorted(label_dist.items()):
        nab = label_code // 4
        leu = (label_code % 4) // 2
        clue = label_code % 2
        logger.info(f"  (nablonki={nab}, leukocyty={leu}, cluecells={clue}): {count} bags")

    # Create stratified k-fold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Get train/val indices
    splits = list(skf.split(range(len(dataset)), labels_combined))

    if fold_idx >= len(splits):
        raise ValueError(f"fold_idx {fold_idx} out of range [0, {len(splits) - 1}]")

    train_indices, val_indices = splits[fold_idx]

    logger.info(
        f"Fold {fold_idx}: {len(train_indices)} train bags, {len(val_indices)} val bags"
    )

    # Create subsets
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    return train_dataset, val_dataset


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Train attention-based MIL classifier on bags (nablonki, leukocyty, and cluecells)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing patch PNG files",
    )
    parser.add_argument(
        "--fold",
        type=int,
        required=True,
        help="Cross-validation fold index (0-4 for 5-fold CV)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of training epochs (default: 25)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size in number of bags/images (default: 4)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)",
    )
    parser.add_argument(
        "--attention-dim",
        type=int,
        default=128,
        help="Attention dimension (default: 128)",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze ResNet18 backbone during training",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of DataLoader workers (default: 8)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of CV folds (default: 5)",
    )
    parser.add_argument(
        "--patch-dropout",
        type=float,
        default=0.2,
        help="Probability of dropping each patch during training (default: 0.0, range: 0.0-0.5)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout probability in classification heads (default: 0.0, range: 0.0-0.5)",
    )

    args = parser.parse_args()

    # Validate fold index
    if args.fold < 0 or args.fold >= args.n_splits:
        raise ValueError(f"--fold must be in range [0, {args.n_splits - 1}]")

    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Fold: {args.fold}/{args.n_splits}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size} bags")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Attention dimension: {args.attention_dim}")
    logger.info(f"Freeze backbone: {args.freeze_backbone}")
    logger.info(f"Dropout: {args.dropout}")
    logger.info(f"Patch dropout: {args.patch_dropout}")

    # Define transforms
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            # Rotational invariance: cells have no fixed orientation
            transforms.RandomRotation(180),
            # Affine: slight scaling and shifting to handle centering/size variations
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            # Stronger color jitter: robustness to staining and lighting differences
            transforms.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.01
            ),
            # Random Gaussian blur: simulates focus variations
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
            transforms.ToTensor(),
            # Random erasing: forces model to use multiple regions in each patch
            # transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # Load bag dataset
    full_dataset = BagDataset(args.data_dir, transform=train_transform)

    if len(full_dataset) == 0:
        logger.error("No bags found in data directory!")
        return

    # Create train/val split
    train_dataset, val_dataset = create_data_splits(
        full_dataset,
        fold_idx=args.fold,
        n_splits=args.n_splits,
    )

    # --- Weighted Sampling Logic ---
    # Extract training labels to calculate weights
    # Note: train_dataset is a Subset, so we need to access underlying dataset via indices
    train_indices = train_dataset.indices
    all_labels_nablonki = full_dataset.get_labels_nablonki()
    all_labels_leukocyty = full_dataset.get_labels_leukocyty()
    all_labels_cluecells = full_dataset.get_labels_cluecells()
    train_labels_nablonki = [all_labels_nablonki[i] for i in train_indices]
    train_labels_leukocyty = [all_labels_leukocyty[i] for i in train_indices]
    train_labels_cluecells = [all_labels_cluecells[i] for i in train_indices]

    # Create combined labels for weighting: (0,0,0)->0, (0,0,1)->1, ..., (1,1,1)->7
    # Formula: nab*4 + leu*2 + clue
    train_labels_combined = [
        nab * 4 + leu * 2 + clue 
        for nab, leu, clue in zip(train_labels_nablonki, train_labels_leukocyty, train_labels_cluecells)
    ]

    # Count samples per combined label in training set
    class_counts = defaultdict(int)
    for label_combo in train_labels_combined:
        class_counts[label_combo] += 1

    logger.info("Training set combined label counts:")
    for label_code, count in sorted(class_counts.items()):
        nab = label_code // 4
        leu = (label_code % 4) // 2
        clue = label_code % 2
        logger.info(f"  (nablonki={nab}, leukocyty={leu}, cluecells={clue}): {count} bags")

    # Calculate weight per combined label (inverse frequency)
    class_weights = {}
    for cls, count in class_counts.items():
        if count > 0:
            class_weights[cls] = 1.0 / count
        else:
            class_weights[cls] = 0.0

    # Assign weight to each sample
    sample_weights = [
        class_weights[label_combo] for label_combo in train_labels_combined
    ]
    sample_weights = torch.DoubleTensor(sample_weights)

    # Create sampler
    # replacement=True allows oversampling of minority class combinations
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True
    )
    # -------------------------------

    # Update validation dataset transform
    val_dataset.dataset.transform = val_transform

    # Create collate functions (with patch dropout for training only)
    train_collate_fn = partial(collate_bags, patch_dropout=args.patch_dropout)
    val_collate_fn = collate_bags  # No dropout for validation

    # Create data loaders with custom collate function
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,  # Use weighted sampler
        shuffle=False,  # Shuffle must be False when using a sampler
        num_workers=args.num_workers,
        persistent_workers=True if args.num_workers > 0 else False,
        pin_memory=True,
        collate_fn=train_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=True if args.num_workers > 0 else False,
        pin_memory=True,
        collate_fn=val_collate_fn,
    )

    # Create model
    model = MILAttentionClassifier(
        learning_rate=args.lr,
        attention_dim=args.attention_dim,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout,
    )

    # Create TensorBoard logger
    logger_tb = L.pytorch.loggers.TensorBoardLogger(
        save_dir="lightning_logs",
        name=f"mil_attention_fold{args.fold}",
    )

    callbacks = [
        RichProgressBar(leave=True, theme=RichProgressBarTheme(metrics_format='.2e')),
        RichModelSummary(max_depth=4),
        LearningRateMonitor(logging_interval='step')
    ]

    # Create trainer
    trainer = L.Trainer(
        max_epochs=args.epochs,
        logger=logger_tb,
        accelerator="auto",
        devices=1,
        log_every_n_steps=10,
        callbacks=callbacks,
    )

    # Train
    logger.info("Starting training...")
    trainer.fit(model, train_loader, val_loader)

    logger.info("Training complete!")
    logger.info(f"Logs saved to: {logger_tb.log_dir}")


if __name__ == "__main__":
    main()
