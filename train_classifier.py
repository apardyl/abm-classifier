#!/usr/bin/env python3
"""
Train a binary classifier on extracted patches using ResNet18 and PyTorch Lightning.

Uses stratified 5-fold cross-validation grouped by original image to prevent data leakage.
Computes metrics at both patch-level and image-level (max aggregation).

MODIFICATION: Accuracy is computed as Mean Class Average Score (Balanced Accuracy).
MODIFICATION: Switched Learning Rate Scheduler to OneCycleLR.
MODIFICATION: Confusion Matrices are displayed as row-normalized percentages.
MODIFICATION: Added WeightedRandomSampler to handle class imbalance in training.
"""

import argparse
import logging
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import lightning as L
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchmetrics import ConfusionMatrix
from torchvision import models

torch.set_float32_matmul_precision("high")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================================
# Dataset
# ============================================================================


class PatchDataset(Dataset):
    """
    Dataset for patch images with filename-based labels.

    Filename format: {original_stem}_{x}_{y}_{class}.png
    Returns: (image_tensor, label, image_id)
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
        self.labels = []

        for patch_file in sorted(self.data_dir.rglob("*.png")):
            # Parse filename: {stem}_{x}_{y}_{class}.png
            filename = patch_file.stem  # Remove .png
            parent_path = str(patch_file.parent)
            parts = filename.rsplit("_", 3)  # Split from right to get last 3 parts

            if len(parts) != 4:
                logger.warning(f"Skipping invalid filename: {patch_file}")
                continue

            stem, x, y, class_str = parts

            try:
                label = int(class_str)
                if label not in [0, 1]:
                    logger.warning(f"Invalid class {label} in {patch_file}")
                    continue
            except ValueError:
                logger.warning(f"Cannot parse class from {patch_file}")
                continue

            self.samples.append(patch_file)
            self.image_stems.append(parent_path + "/" + stem)
            self.labels.append(label)

        logger.info(
            f"Loaded {len(self.samples)} patches from {len(set(self.image_stems))} images"
        )
        logger.info(
            f"Class distribution: {sum(self.labels)} class-1, {len(self.labels) - sum(self.labels)} class-0"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """
        Returns:
            image: Tensor of shape (C, H, W)
            label: 0 or 1
            image_id: Original image stem for grouping
        """
        img_path = self.samples[idx]
        label = self.labels[idx]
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

        return image, label, image_id

    def get_image_stems(self) -> List[str]:
        """Get list of image stems for grouping."""
        return self.image_stems

    def get_labels(self) -> List[int]:
        """Get list of labels."""
        return self.labels


# ============================================================================
# Model
# ============================================================================


class ResNet18Classifier(L.LightningModule):
    """
    ResNet18-based binary classifier.

    Computes metrics at two levels:
    - Patch-level: Direct predictions on individual patches
    - Image-level: Aggregated predictions using max (if any patch is 1, image is 1)

    Metric Calculation:
    - Accuracy is reported as Mean Class Average Accuracy (Balanced Accuracy).
    """

    def __init__(
        self,
        learning_rate: float = 1e-4,
        num_classes: int = 2,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate

        # Load pretrained ResNet18
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Replace final FC layer
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Metrics - patch level
        self.train_patch_cm = ConfusionMatrix(task="binary", num_classes=2)
        self.val_patch_cm = ConfusionMatrix(task="binary", num_classes=2)

        # Metrics - image level (computed in validation_epoch_end)
        self.val_image_cm = ConfusionMatrix(task="binary", num_classes=2)

        # Storage for validation predictions (for image-level aggregation)
        self.val_predictions = []
        self.val_labels = []
        self.val_image_ids = []

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels, _ = batch

        # Forward pass
        outputs = self(images)
        loss = self.criterion(outputs, labels)

        # Log training loss
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=len(images))

        return loss

    def validation_step(self, batch, batch_idx):
        images, labels, image_ids = batch

        # Forward pass
        outputs = self(images)
        loss = self.criterion(outputs, labels)

        # Get predictions
        preds = torch.argmax(outputs, dim=1)

        # Store for image-level aggregation
        self.val_predictions.extend(preds.cpu().tolist())
        self.val_labels.extend(labels.cpu().tolist())
        self.val_image_ids.extend(image_ids)

        # Patch-level metrics
        self.val_patch_cm.update(preds, labels)

        # Log validation loss
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(images))

        return loss

    def on_validation_epoch_end(self):
        """Compute and log both patch-level and image-level metrics."""

        # ===== Patch-level metrics =====
        patch_cm = self.val_patch_cm.compute()

        # Patch accuracy (Mean Class Average)
        # Row sums are total counts for each true class
        patch_true_counts = patch_cm.sum(dim=1)
        patch_true_correct = patch_cm.diag()

        # Calculate accuracy per class, ignoring classes with 0 samples
        patch_valid_mask = patch_true_counts > 0
        if patch_valid_mask.sum() > 0:
            patch_class_accs = (
                patch_true_correct[patch_valid_mask].float()
                / patch_true_counts[patch_valid_mask].float()
            )
            patch_accuracy = patch_class_accs.mean().item()
        else:
            patch_accuracy = 0.0

        self.log("val/patch_accuracy", patch_accuracy, prog_bar=True)

        # Log patch confusion matrix as image
        self._log_confusion_matrix(patch_cm, "val/patch_confusion_matrix")

        # Reset patch-level metrics
        self.val_patch_cm.reset()

        # ===== Image-level metrics (max aggregation) =====
        if len(self.val_predictions) > 0:
            # Group predictions by image_id
            image_groups = defaultdict(lambda: {"preds": [], "labels": []})

            for pred, label, img_id in zip(
                self.val_predictions, self.val_labels, self.val_image_ids
            ):
                image_groups[img_id]["preds"].append(pred)
                image_groups[img_id]["labels"].append(label)

            # Aggregate: max for both predictions and labels
            image_preds = []
            image_labels = []

            for img_id, data in image_groups.items():
                # Max aggregation: if any patch is 1, image is 1
                image_pred = max(data["preds"])
                image_label = max(data["labels"])

                image_preds.append(image_pred)
                image_labels.append(image_label)

            # Convert to tensors
            image_preds_tensor = torch.tensor(image_preds, device=self.device)
            image_labels_tensor = torch.tensor(image_labels, device=self.device)

            # Compute image-level confusion matrix
            self.val_image_cm.update(image_preds_tensor, image_labels_tensor)
            image_cm = self.val_image_cm.compute()

            # Image accuracy (Mean Class Average)
            image_true_counts = image_cm.sum(dim=1)
            image_true_correct = image_cm.diag()

            image_valid_mask = image_true_counts > 0
            if image_valid_mask.sum() > 0:
                image_class_accs = (
                    image_true_correct[image_valid_mask].float()
                    / image_true_counts[image_valid_mask].float()
                )
                image_accuracy = image_class_accs.mean().item()
            else:
                image_accuracy = 0.0

            self.log("val/image_accuracy", image_accuracy, prog_bar=True)

            # Log image confusion matrix
            self._log_confusion_matrix(image_cm, "val/image_confusion_matrix")

            # Reset image-level metrics
            self.val_image_cm.reset()

        # Clear validation storage
        self.val_predictions = []
        self.val_labels = []
        self.val_image_ids = []

    def _log_confusion_matrix(self, cm: torch.Tensor, name: str):
        """
        Log confusion matrix as an image to TensorBoard.
        Normalized by True Label (Rows) to show Recall percentage.
        """
        cm_numpy = cm.cpu().numpy()

        # Calculate row sums (True counts per class)
        row_sums = cm_numpy.sum(axis=1)[:, None]
        # Avoid division by zero
        row_sums[row_sums == 0] = 1

        # Normalize to get percentages (0.0 to 1.0)
        cm_norm = cm_numpy.astype('float') / row_sums

        # Create figure
        fig, ax = plt.subplots(figsize=(6, 6))
        # Use vmin=0, vmax=1 for consistency in color scaling
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)

        # Add colorbar
        plt.colorbar(im, ax=ax)

        # Set labels
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name.replace("val/", "").replace("_", " ").title())

        # Set tick labels
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Class 0", "Class 1"])
        ax.set_yticklabels(["Class 0", "Class 1"])

        # Add text annotations as percentages
        for i in range(2):
            for j in range(2):
                val = cm_norm[i, j]
                text = ax.text(
                    j,
                    i,
                    f"{val:.1%}",  # Format: 85.3%
                    ha="center",
                    va="center",
                    # Threshold is 0.5 because values are normalized 0-1
                    color="white" if val > 0.5 else "black",
                )

        # Log to TensorBoard
        self.logger.experiment.add_figure(name, fig, self.current_epoch)
        plt.close(fig)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)

        # Use OneCycleLR scheduler
        # Note: self.trainer.estimated_stepping_batches calculates total steps automatically
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.learning_rate,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.3,
            div_factor=25.0,
            final_div_factor=10000.0,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",  # OneCycleLR updates every step
            },
        }


# ============================================================================
# Data Splitting
# ============================================================================


def create_data_splits(
    dataset: PatchDataset,
    fold_idx: int,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[Subset, Subset]:
    """
    Create train/val split using StratifiedGroupKFold.

    Args:
        dataset: PatchDataset instance
        fold_idx: Which fold to use as validation (0 to n_splits-1)
        n_splits: Number of folds
        random_state: Random seed

    Returns:
        train_dataset, val_dataset (Subset instances)
    """
    image_stems = dataset.get_image_stems()
    labels = dataset.get_labels()

    # Get unique image stems and their labels
    # For stratification, use max label per image (same as image-level aggregation)
    image_to_label = {}
    for stem, label in zip(image_stems, labels):
        if stem not in image_to_label:
            image_to_label[stem] = label
        else:
            # Use max (if any patch is 1, image is 1)
            image_to_label[stem] = max(image_to_label[stem], label)

    unique_stems = list(image_to_label.keys())
    unique_labels = [image_to_label[stem] for stem in unique_stems]

    logger.info(f"Splitting {len(unique_stems)} unique images into {n_splits} folds")
    logger.info(
        f"Image-level class distribution: {sum(unique_labels)} class-1, {len(unique_labels) - sum(unique_labels)} class-0"
    )

    # Create stratified group k-fold
    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )

    # Get train/val indices for each image
    splits = list(sgkf.split(unique_stems, unique_labels, groups=unique_stems))

    if fold_idx >= len(splits):
        raise ValueError(f"fold_idx {fold_idx} out of range [0, {len(splits) - 1}]")

    train_image_indices, val_image_indices = splits[fold_idx]
    train_images = set(unique_stems[i] for i in train_image_indices)
    val_images = set(unique_stems[i] for i in val_image_indices)

    logger.info(
        f"Fold {fold_idx}: {len(train_images)} train images, {len(val_images)} val images"
    )

    # Map back to patch indices
    train_indices = [i for i, stem in enumerate(image_stems) if stem in train_images]
    val_indices = [i for i, stem in enumerate(image_stems) if stem in val_images]

    logger.info(
        f"Fold {fold_idx}: {len(train_indices)} train patches, {len(val_indices)} val patches"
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
        description="Train a binary classifier on extracted patches."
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
        help="Number of training epochs (default: 10)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size (default: 32)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=12,
        help="Number of DataLoader workers (default: 4)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of CV folds (default: 5)",
    )

    args = parser.parse_args()

    # Validate fold index
    if args.fold < 0 or args.fold >= args.n_splits:
        raise ValueError(f"--fold must be in range [0, {args.n_splits - 1}]")

    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Fold: {args.fold}/{args.n_splits}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.lr}")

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
            # Color jitter: robustness to staining and lighting differences
            transforms.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.01
            ),
            transforms.ToTensor(),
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

    # Load dataset
    full_dataset = PatchDataset(args.data_dir, transform=train_transform)

    if len(full_dataset) == 0:
        logger.error("No patches found in data directory!")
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
    all_labels = full_dataset.get_labels()
    train_labels = [all_labels[i] for i in train_indices]

    # Count samples per class in training set
    class_counts = defaultdict(int)
    for l in train_labels:
        class_counts[l] += 1
    
    logger.info(f"Training set class counts: {dict(class_counts)}")

    # Calculate weight per class (inverse frequency)
    # Weights for class 0 and 1
    class_weights = {}
    for cls, count in class_counts.items():
        if count > 0:
            class_weights[cls] = 1.0 / count
        else:
            class_weights[cls] = 0.0

    # Assign weight to each sample
    sample_weights = [class_weights[l] for l in train_labels]
    sample_weights = torch.DoubleTensor(sample_weights)

    # Create sampler
    # replacement=True allows oversampling of minority class
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    # -------------------------------

    # Update validation dataset transform
    val_dataset.dataset.transform = val_transform

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,  # Use weighted sampler
        shuffle=False,    # Shuffle must be False when using a sampler
        num_workers=args.num_workers,
        persistent_workers=True if args.num_workers > 0 else False,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=True if args.num_workers > 0 else False,
        pin_memory=True,
    )

    # Create model
    model = ResNet18Classifier(learning_rate=args.lr)

    # Create TensorBoard logger
    logger_tb = L.pytorch.loggers.TensorBoardLogger(
        save_dir="lightning_logs",
        name=f"resnet18_fold{args.fold}",
    )

    # Create trainer
    trainer = L.Trainer(
        max_epochs=args.epochs,
        logger=logger_tb,
        accelerator="auto",
        devices=1,
        log_every_n_steps=10,
    )

    # Train
    logger.info("Starting training...")
    trainer.fit(model, train_loader, val_loader)

    logger.info("Training complete!")
    logger.info(f"Logs saved to: {logger_tb.log_dir}")


if __name__ == "__main__":
    main()
