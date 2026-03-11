#!/usr/bin/env python3
"""
Train attention-based MIL classifier on bags of patches.

Each bag (image) has two independent binary labels:
- nablonki (class A)
- leukocyty (class B)

Uses stratified 5-fold cross-validation grouped by image to prevent data leakage.
Computes metrics at image-level using attention-based pooling.
When --split-by-patients is enabled, also computes patient-level metrics by aggregating
image predictions per patient (majority vote) and labels (max aggregation).
"""

import argparse
import logging
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from typing import Tuple

import lightning as L
import torch
import torchvision.transforms as transforms
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    RichModelSummary,
    RichProgressBar,
)
from lightning.pytorch.callbacks.progress.rich_progress import RichProgressBarTheme
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from collate_mil import collate_bags
from dataset_mil import BagDataset
from model_mil import MILAttentionClassifier, count_to_level

torch.set_float32_matmul_precision("high")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================================
# Data Splitting
# ============================================================================


def get_patient_id_from_path(path_str: str, levels_from_bottom: int = 4) -> str:
    """
    Extract patient identifier from a file path by getting the Nth level directory from the bottom.

    Args:
        path_str: Full path string (e.g., "/data/.../patient_id/subdir/image.tif")
        levels_from_bottom: How many levels to count from the bottom (default: 3)

    Returns:
        Patient identifier (directory name at the specified level)

    Raises:
        ValueError: If the path has fewer than levels_from_bottom components

    Example:
        path = "/home/adam/datasets/.../247 N=0_L.crispatue_morfotyp I/A/szkolenie_79079.tif"
        get_patient_id_from_path(path, 3) -> "247 N=0_L.crispatue_morfotyp I"
    """
    parts = Path(path_str).parts
    if len(parts) < levels_from_bottom:
        raise ValueError(
            f"Path '{path_str}' has only {len(parts)} components, "
            f"but {levels_from_bottom} levels from bottom are required for patient ID extraction"
        )
    if (
        parts[-levels_from_bottom]
        == "Biocenoza pochwy preparaty archiwalne ZMMM_wybrane_III tura 23.05.2025"
    ):
        patient_id = parts[-levels_from_bottom + 1]
    else:
        patient_id = parts[-levels_from_bottom]
    return patient_id


def get_split_indices(
    dataset: BagDataset,
    fold_idx: int,
    n_splits: int = 5,
    random_state: int = 42,
    split_by_patients: bool = False,
) -> Tuple[list, list]:
    """
    Get train/val indices using StratifiedKFold or StratifiedGroupKFold on bags (images).

    For multi-label stratification, combines all three labels into a single stratification key.

    Args:
        dataset: BagDataset instance
        fold_idx: Which fold to use as validation (0 to n_splits-1)
        n_splits: Number of folds
        random_state: Random seed
        split_by_patients: If True, use StratifiedGroupKFold to keep all bags from the same
                          patient (3rd level directory from bottom) in the same fold

    Returns:
        train_indices, val_indices (lists of integers)
    """
    labels_nablonki = dataset.get_labels_nablonki()
    labels_leukocyty = dataset.get_labels_leukocyty()
    labels_cluecells = dataset.get_labels_cluecells()

    # Bin leukocyty into 4 levels (brak, pojedyncze, nieliczne, liczne); -1 -> 0
    labels_leukocyty_level = [
        count_to_level(max(0, int(leu))) for leu in labels_leukocyty
    ]

    # Create combined label for stratification: nab*8 + leu_level*2 + clue (16 bins)
    labels_combined = [
        nab * 8 + leu_level * 2 + clue
        for nab, leu_level, clue in zip(
            labels_nablonki, labels_leukocyty_level, labels_cluecells
        )
    ]

    logger.info(f"Splitting {len(dataset)} bags into {n_splits} folds")

    # Count distribution of combined labels
    label_dist = Counter(labels_combined)
    logger.info("Bag-level combined label distribution:")
    level_names = ["brak", "pojedyncze", "nieliczne", "liczne"]
    for label_code, count in sorted(label_dist.items()):
        nab = label_code // 8
        leu_level = (label_code % 8) // 2
        clue = label_code % 2
        leu_name = level_names[leu_level] if leu_level < 4 else str(leu_level)
        logger.info(
            f"  (nablonki={nab}, leukocyty={leu_name}, cluecells={clue}): {count} bags"
        )

    # Extract patient groups if needed
    if split_by_patients:
        image_ids = dataset.get_image_ids()
        patient_groups = [
            get_patient_id_from_path(img_id, levels_from_bottom=4)
            for img_id in image_ids
        ]

        # Log patient group statistics
        unique_patients = set(patient_groups)
        print("Unique patients: ", unique_patients)
        logger.info(f"Found {len(unique_patients)} unique patients")
        patient_counts = Counter(patient_groups)
        logger.info(
            f"Bags per patient: min={min(patient_counts.values())}, "
            f"max={max(patient_counts.values())}, "
            f"mean={sum(patient_counts.values()) / len(patient_counts):.1f}"
        )

        # Use StratifiedGroupKFold to keep patients together
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        splits = list(
            sgkf.split(range(len(dataset)), labels_combined, groups=patient_groups)
        )
    else:
        # Create stratified k-fold (original behavior)
        skf = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        splits = list(skf.split(range(len(dataset)), labels_combined))

    if fold_idx >= len(splits):
        raise ValueError(f"fold_idx {fold_idx} out of range [0, {len(splits) - 1}]")

    train_indices, val_indices = splits[fold_idx]

    logger.info(
        f"Fold {fold_idx}: {len(train_indices)} train bags, {len(val_indices)} val bags"
    )

    return train_indices.tolist(), val_indices.tolist()


def create_data_splits(
    dataset: BagDataset,
    fold_idx: int,
    n_splits: int = 5,
    random_state: int = 42,
    split_by_patients: bool = False,
) -> Tuple[Subset, Subset]:
    """
    Create train/val split using StratifiedKFold on bags (images).

    DEPRECATED: Use get_split_indices instead for more flexibility.

    Args:
        dataset: BagDataset instance
        fold_idx: Which fold to use as validation (0 to n_splits-1)
        n_splits: Number of folds
        random_state: Random seed
        split_by_patients: If True, keep all bags from the same patient in the same fold

    Returns:
        train_dataset, val_dataset (Subset instances)
    """
    train_indices, val_indices = get_split_indices(
        dataset, fold_idx, n_splits, random_state, split_by_patients
    )
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    return train_dataset, val_dataset


# ============================================================================
# Main
# ============================================================================


def train_fold(args, fold_idx):
    # Define transforms (only for image mode)
    if args.use_embeddings:
        train_transform = None
        val_transform = None
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(180),
                transforms.RandomAffine(
                    degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)
                ),
                transforms.ColorJitter(
                    brightness=0.1, contrast=0.1, saturation=0.1, hue=0.01
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        val_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    # Load bag datasets (separate instances for train and val to control augmented embeddings)
    # Training dataset: randomly sample one version per patch (base or augmented)
    full_dataset_train = BagDataset(
        args.data_dir,
        transform=train_transform,
        leukocyty_csv=args.leukocyty_csv,
        use_embeddings=args.use_embeddings,
        embeddings_name=args.embeddings_name,
        load_augmented=True,  # Randomly sample from available versions (base + augmented)
    )

    if len(full_dataset_train) == 0:
        logger.error("No bags found in data directory!")
        return

    # Validation dataset: use base embeddings only (deterministic, no augmentation)
    full_dataset_val = BagDataset(
        args.data_dir,
        transform=val_transform,
        leukocyty_csv=args.leukocyty_csv,
        use_embeddings=args.use_embeddings,
        embeddings_name=args.embeddings_name,
        load_augmented=False,  # Always use base embedding only
    )

    # Create train/val splits using the appropriate dataset
    train_indices, val_indices = get_split_indices(
        full_dataset_train,
        fold_idx=fold_idx,
        n_splits=args.n_splits,
        random_state=args.seed,
        split_by_patients=args.split_by_patients,
    )

    train_dataset = Subset(full_dataset_train, train_indices)
    val_dataset = Subset(full_dataset_val, val_indices)

    # --- Weighted Sampling Logic ---
    # Extract training labels to calculate weights
    all_labels_nablonki = full_dataset_train.get_labels_nablonki()
    all_labels_leukocyty = full_dataset_train.get_labels_leukocyty()
    all_labels_cluecells = full_dataset_train.get_labels_cluecells()
    train_labels_nablonki = [all_labels_nablonki[i] for i in train_indices]
    train_labels_leukocyty = [all_labels_leukocyty[i] for i in train_indices]
    train_labels_cluecells = [all_labels_cluecells[i] for i in train_indices]

    # Bin leukocyty into 4 levels for weighting
    train_labels_leukocyty_level = [
        count_to_level(max(0, int(leu))) for leu in train_labels_leukocyty
    ]

    # Create combined labels for weighting: nab*8 + leu_level*2 + clue (16 bins)
    train_labels_combined = [
        nab * 8 + leu_level * 2 + clue
        for nab, leu_level, clue in zip(
            train_labels_nablonki,
            train_labels_leukocyty_level,
            train_labels_cluecells,
        )
    ]

    # Count samples per combined label in training set
    class_counts = defaultdict(int)
    for label_combo in train_labels_combined:
        class_counts[label_combo] += 1

    logger.info("Training set combined label counts:")
    level_names = ["brak", "pojedyncze", "nieliczne", "liczne"]
    for label_code, count in sorted(class_counts.items()):
        nab = label_code // 8
        leu_level = (label_code % 8) // 2
        clue = label_code % 2
        leu_name = level_names[leu_level] if leu_level < 4 else str(leu_level)
        logger.info(
            f"  (nablonki={nab}, leukocyty={leu_name}, cluecells={clue}): {count} bags"
        )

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

    # Note: validation dataset already uses val_transform from full_dataset_val
    # No need to update it here since we created separate dataset instances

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
        feature_dim=args.feature_dim,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout,
        use_precomputed_embeddings=args.use_embeddings,
        embedding_dim=args.embedding_dim,
        compute_patient_metrics=args.split_by_patients,
        patient_id_extractor_fn=partial(get_patient_id_from_path, levels_from_bottom=4) if args.split_by_patients else None,
    )

    # Create TensorBoard logger
    logger_tb = L.pytorch.loggers.TensorBoardLogger(
        save_dir="lightning_logs",
        name=f"abm_folds{fold_idx}",
    )

    callbacks = [
        RichProgressBar(leave=True, theme=RichProgressBarTheme(metrics_format=".2f")),
        RichModelSummary(max_depth=4),
        LearningRateMonitor(logging_interval="step"),
    ]

    # Create trainer (deterministic=True for full reproducibility; can disable for speed)
    trainer = L.Trainer(
        max_epochs=args.epochs,
        logger=logger_tb,
        accelerator="auto",
        devices=1,
        log_every_n_steps=10,
        callbacks=callbacks,
        deterministic=True,
    )

    # Train
    logger.info("Starting training...")
    trainer.fit(model, train_loader, val_loader)

    logger.info("Training complete!")
    logger.info(f"Logs saved to: {logger_tb.log_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Train attention-based MIL classifier on bags (nablonki, leukocyty, and cluecells)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/home/adam/datasets/abmpatches-new"),
        help="Directory containing patch PNG files",
    )
    parser.add_argument(
        "--leukocyty-csv",
        type=Path,
        default=None,
        help="Path to CSV with leukocyte counts (default: leukocyty.csv in repo root)",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Cross-validation fold indices (0-4 for 5-fold CV)",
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
        "--feature-dim",
        type=int,
        default=512,
        help="Feature dimension (default: 512)",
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
    parser.add_argument(
        "--use-embeddings",
        action="store_true",
        help="Use pre-computed embeddings from NPZ files (e.g. MedSigLIP from extract_embeddings.py)",
    )
    parser.add_argument(
        "--embeddings-name",
        type=str,
        default="embeddings.npz",
        help="Filename of NPZ embedding file in each subdirectory (default: embeddings.npz)",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=1152,
        help="Dimension of pre-computed embeddings, e.g. MedSigLIP (default: 1152)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--split-by-patients",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Split dataset by patients (3rd level directory from bottom) to ensure all bags from the same patient stay in the same fold",
    )

    args = parser.parse_args()

    # Reproducibility: set Python, NumPy, and PyTorch seeds (before any data loading / model init)
    L.seed_everything(args.seed)

    # Validate fold index
    if any(fold < 0 or fold >= args.n_splits for fold in args.folds):
        raise ValueError(f"--folds must be in range [0, {args.n_splits - 1}]")

    logger.info(f"Seed: {args.seed}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(
        f"Leukocyty CSV: {args.leukocyty_csv or 'leukocyty.csv (default)'}"
    )
    logger.info(f"Folds: {args.folds}")
    logger.info(f"Split by patients: {args.split_by_patients}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size} bags")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Attention dimension: {args.attention_dim}")
    logger.info(f"Freeze backbone: {args.freeze_backbone}")
    logger.info(f"Dropout: {args.dropout}")
    logger.info(f"Patch dropout: {args.patch_dropout}")
    if args.use_embeddings:
        logger.info(
            f"Use pre-computed embeddings: yes (file={args.embeddings_name}, dim={args.embedding_dim})"
        )
        logger.info(
            "Augmented embeddings: randomly sample 1 version per patch (training), base only (validation)"
        )

    for fold_idx in args.folds:
        logger.info(f"Training fold {fold_idx}...")
        train_fold(args, fold_idx)


if __name__ == "__main__":
    main()
