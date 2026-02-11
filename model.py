"""
Multi-label classifier model for patch classification.

ResNet18-based classifier for two independent binary labels: nablonki and leukocyty.
"""

from collections import defaultdict

import lightning as L
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchmetrics import ConfusionMatrix
from torchvision import models


class ResNet18Classifier(L.LightningModule):
    """
    ResNet18-based multi-label classifier.

    Two independent binary labels: nablonki and leukocyty.

    Computes metrics at two levels:
    - Patch-level: Direct predictions on individual patches
    - Image-level: Aggregated predictions using max (if any patch is 1, image is 1)

    Metric Calculation:
    - Accuracy is reported as Mean Class Average Accuracy (Balanced Accuracy) for each label.
    """

    def __init__(
        self,
        learning_rate: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate

        # Load pretrained ResNet18
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Replace final FC layer for 2 independent binary outputs
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, 2)

        # Loss function for multi-label classification
        self.criterion = nn.BCEWithLogitsLoss()

        # Metrics - patch level (separate for each label)
        self.val_patch_cm_nablonki = ConfusionMatrix(task="binary", num_classes=2)
        self.val_patch_cm_leukocyty = ConfusionMatrix(task="binary", num_classes=2)

        # Metrics - image level (computed in validation_epoch_end)
        self.val_image_cm_nablonki = ConfusionMatrix(task="binary", num_classes=2)
        self.val_image_cm_leukocyty = ConfusionMatrix(task="binary", num_classes=2)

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

        # Get predictions (apply sigmoid and threshold at 0.5)
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).long()

        # Store for image-level aggregation
        self.val_predictions.extend(preds.cpu().tolist())
        self.val_labels.extend(labels.cpu().tolist())
        self.val_image_ids.extend(image_ids)

        # Patch-level metrics for each label
        self.val_patch_cm_nablonki.update(preds[:, 0], labels[:, 0].long())
        self.val_patch_cm_leukocyty.update(preds[:, 1], labels[:, 1].long())

        # Log validation loss
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(images))

        return loss

    def on_validation_epoch_end(self):
        """Compute and log both patch-level and image-level metrics for each label."""

        # ===== Patch-level metrics for Nablonki =====
        patch_cm_nablonki = self.val_patch_cm_nablonki.compute()
        patch_accuracy_nablonki = self._compute_balanced_accuracy(patch_cm_nablonki)
        self.log("val/patch_accuracy_nablonki", patch_accuracy_nablonki, prog_bar=True)
        self._log_confusion_matrix(patch_cm_nablonki, "val/patch_confusion_matrix_nablonki")
        self.val_patch_cm_nablonki.reset()

        # ===== Patch-level metrics for Leukocyty =====
        patch_cm_leukocyty = self.val_patch_cm_leukocyty.compute()
        patch_accuracy_leukocyty = self._compute_balanced_accuracy(patch_cm_leukocyty)
        self.log("val/patch_accuracy_leukocyty", patch_accuracy_leukocyty, prog_bar=True)
        self._log_confusion_matrix(patch_cm_leukocyty, "val/patch_confusion_matrix_leukocyty")
        self.val_patch_cm_leukocyty.reset()

        # ===== Image-level metrics (max aggregation) =====
        if len(self.val_predictions) > 0:
            # Group predictions by image_id
            image_groups = defaultdict(lambda: {"preds_nablonki": [], "preds_leukocyty": [], 
                                                 "labels_nablonki": [], "labels_leukocyty": []})

            for pred, label, img_id in zip(
                self.val_predictions, self.val_labels, self.val_image_ids
            ):
                # pred and label are lists of [nablonki, leukocyty]
                image_groups[img_id]["preds_nablonki"].append(pred[0])
                image_groups[img_id]["preds_leukocyty"].append(pred[1])
                image_groups[img_id]["labels_nablonki"].append(int(label[0]))
                image_groups[img_id]["labels_leukocyty"].append(int(label[1]))

            # Aggregate: max for both predictions and labels
            image_preds_nablonki = []
            image_labels_nablonki = []
            image_preds_leukocyty = []
            image_labels_leukocyty = []

            for img_id, data in image_groups.items():
                # Max aggregation: if any patch is 1, image is 1
                image_preds_nablonki.append(max(data["preds_nablonki"]))
                image_labels_nablonki.append(max(data["labels_nablonki"]))
                image_preds_leukocyty.append(max(data["preds_leukocyty"]))
                image_labels_leukocyty.append(max(data["labels_leukocyty"]))

            # Convert to tensors
            image_preds_nablonki_tensor = torch.tensor(image_preds_nablonki, device=self.device)
            image_labels_nablonki_tensor = torch.tensor(image_labels_nablonki, device=self.device)
            image_preds_leukocyty_tensor = torch.tensor(image_preds_leukocyty, device=self.device)
            image_labels_leukocyty_tensor = torch.tensor(image_labels_leukocyty, device=self.device)

            # Compute image-level confusion matrices
            self.val_image_cm_nablonki.update(image_preds_nablonki_tensor, image_labels_nablonki_tensor)
            image_cm_nablonki = self.val_image_cm_nablonki.compute()
            image_accuracy_nablonki = self._compute_balanced_accuracy(image_cm_nablonki)
            self.log("val/image_accuracy_nablonki", image_accuracy_nablonki, prog_bar=True)
            self._log_confusion_matrix(image_cm_nablonki, "val/image_confusion_matrix_nablonki")
            self.val_image_cm_nablonki.reset()

            self.val_image_cm_leukocyty.update(image_preds_leukocyty_tensor, image_labels_leukocyty_tensor)
            image_cm_leukocyty = self.val_image_cm_leukocyty.compute()
            image_accuracy_leukocyty = self._compute_balanced_accuracy(image_cm_leukocyty)
            self.log("val/image_accuracy_leukocyty", image_accuracy_leukocyty, prog_bar=True)
            self._log_confusion_matrix(image_cm_leukocyty, "val/image_confusion_matrix_leukocyty")
            self.val_image_cm_leukocyty.reset()

        # Clear validation storage
        self.val_predictions = []
        self.val_labels = []
        self.val_image_ids = []

    def _compute_balanced_accuracy(self, cm: torch.Tensor) -> float:
        """Compute balanced accuracy (Mean Class Average) from confusion matrix."""
        true_counts = cm.sum(dim=1)
        true_correct = cm.diag()

        valid_mask = true_counts > 0
        if valid_mask.sum() > 0:
            class_accs = (
                true_correct[valid_mask].float() / true_counts[valid_mask].float()
            )
            return class_accs.mean().item()
        else:
            return 0.0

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
        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])

        # Add text annotations as percentages
        for i in range(2):
            for j in range(2):
                val = cm_norm[i, j]
                ax.text(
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
