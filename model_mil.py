"""
Attention-based Multiple Instance Learning (MIL) classifier.

Uses label-specific attention pooling for end-to-end training on bags of patches.
ResNet18-based feature extractor with attention-weighted aggregation.
"""

import logging

import lightning as L
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import ConfusionMatrix
from torchvision import models

logger = logging.getLogger(__name__)


class AttentionPooling(nn.Module):
    """
    Attention-based pooling for Multiple Instance Learning.

    Uses a learnable query vector to compute attention weights over
    instance features, then aggregates them using weighted sum.
    """

    def __init__(self, feature_dim: int, attention_dim: int = 128):
        """
        Args:
            feature_dim: Dimension of input features
            attention_dim: Dimension of attention projection (default: 128)
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.attention_dim = attention_dim

        # Attention mechanism: project features and query to same space
        self.feature_proj = nn.Linear(feature_dim, attention_dim)
        self.query = nn.Parameter(torch.randn(attention_dim))

        # Initialize parameters
        nn.init.xavier_uniform_(self.feature_proj.weight)
        nn.init.zeros_(self.feature_proj.bias)
        nn.init.normal_(self.query, mean=0.0, std=0.01)

    def forward(self, features: torch.Tensor, padding_mask: torch.Tensor = None, class_mask: torch.Tensor = None) -> tuple:
        """
        Apply attention pooling to aggregate features.

        Args:
            features: Tensor of shape (batch_size, num_instances, feature_dim)
            padding_mask: Optional boolean mask of shape (batch_size, num_instances)
                         True for valid instances, False for padding
            class_mask: Optional boolean mask of shape (batch_size, num_instances)
                       True for instances to include in pooling, False for unknown labels

        Returns:
            pooled_features: Tensor of shape (batch_size, feature_dim)
            attention_weights: Tensor of shape (batch_size, num_instances)
        """
        batch_size, num_instances, _ = features.shape

        # Project features to attention space: (B, N, attention_dim)
        proj_features = torch.tanh(self.feature_proj(features))

        # Compute attention scores: (B, N)
        attention_scores = torch.matmul(proj_features, self.query)

        # Combine masks: padding mask AND class mask
        combined_mask = None
        if padding_mask is not None and class_mask is not None:
            combined_mask = padding_mask & class_mask
        elif class_mask is not None:
            combined_mask = class_mask
        elif padding_mask is not None:
            combined_mask = padding_mask

        # Apply mask if provided (set masked positions to -inf before softmax)
        if combined_mask is not None:
            attention_scores = attention_scores.masked_fill(~combined_mask, float("-inf"))

        # Compute attention weights using softmax: (B, N)
        attention_weights = F.softmax(attention_scores, dim=1)

        # Handle case where entire bag is masked (shouldn't happen in practice)
        attention_weights = torch.nan_to_num(attention_weights, nan=0.0)

        # Aggregate features using attention weights: (B, feature_dim)
        # attention_weights: (B, N) -> (B, N, 1)
        # features: (B, N, feature_dim)
        pooled_features = torch.sum(
            attention_weights.unsqueeze(-1) * features, dim=1
        )

        return pooled_features, attention_weights


class MILAttentionClassifier(L.LightningModule):
    """
    Attention-based Multiple Instance Learning classifier.

    Three independent binary labels with label-specific attention: nablonki, leukocyty, and cluecells.

    Architecture:
    1. ResNet18 feature extractor (pretrained, optionally frozen)
    2. Label-specific attention pooling modules (one per label)
    3. Separate classification heads per label

    Computes metrics at image-level only (no patch-level since MIL operates on bags).
    """

    def __init__(
        self,
        learning_rate: float = 1e-4,
        feature_dim: int = 512,
        attention_dim: int = 128,
        freeze_backbone: bool = False,
        dropout: float = 0.0,
    ):
        """
        Args:
            learning_rate: Learning rate for optimizer
            feature_dim: Feature dimension from ResNet18 (512)
            attention_dim: Dimension for attention projection
            freeze_backbone: Whether to freeze ResNet18 backbone initially
            dropout: Dropout probability for classification heads (default: 0.0)
        """
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.feature_dim = feature_dim
        self.freeze_backbone = freeze_backbone
        self.dropout = dropout

        # Feature extractor: ResNet18 without final FC layer
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # Remove the final FC layer
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])

        # Optionally freeze backbone
        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
            logger.info("Froze ResNet18 backbone")

        # Label-specific attention pooling
        self.attention_nablonki = AttentionPooling(feature_dim, attention_dim)
        self.attention_leukocyty = AttentionPooling(feature_dim, attention_dim)
        self.attention_cluecells = AttentionPooling(feature_dim, attention_dim)

        # Dropout layer (applied before classification)
        self.dropout_layer = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        # Classification heads (separate per label)
        self.classifier_nablonki = nn.Linear(feature_dim, 1)
        self.classifier_leukocyty = nn.Linear(feature_dim, 1)
        self.classifier_cluecells = nn.Linear(feature_dim, 1)

        # Initialize classification heads
        nn.init.xavier_uniform_(self.classifier_nablonki.weight)
        nn.init.zeros_(self.classifier_nablonki.bias)
        nn.init.xavier_uniform_(self.classifier_leukocyty.weight)
        nn.init.zeros_(self.classifier_leukocyty.bias)
        nn.init.xavier_uniform_(self.classifier_cluecells.weight)
        nn.init.zeros_(self.classifier_cluecells.bias)

        # Loss function for multi-label classification
        self.criterion = nn.BCEWithLogitsLoss()

        # Metrics - image level only
        self.val_image_cm_nablonki = ConfusionMatrix(task="binary", num_classes=2)
        self.val_image_cm_leukocyty = ConfusionMatrix(task="binary", num_classes=2)
        self.val_image_cm_cluecells = ConfusionMatrix(task="binary", num_classes=2)

        # Storage for validation predictions and attention weights
        self.val_predictions = []
        self.val_labels = []
        self.val_image_ids = []
        self.val_attention_weights_nablonki = []
        self.val_attention_weights_leukocyty = []
        self.val_attention_weights_cluecells = []

    def forward(
        self, bags: torch.Tensor, bag_sizes: torch.Tensor = None, 
        mask_nablonki: torch.Tensor = None, mask_leukocyty: torch.Tensor = None
    ) -> tuple:
        """
        Forward pass through the MIL model.

        Args:
            bags: Padded tensor of shape (batch_size, max_bag_size, C, H, W)
            bag_sizes: Tensor of shape (batch_size,) with actual bag sizes
            mask_nablonki: Optional boolean tensor of shape (batch_size, max_bag_size) 
                          for nablonki class pooling
            mask_leukocyty: Optional boolean tensor of shape (batch_size, max_bag_size) 
                           for leukocyty class pooling

        Returns:
            logits: Tensor of shape (batch_size, 3) with [nablonki, leukocyty, cluecells] logits
            attention_weights: Dictionary with attention weights for each label
        """
        batch_size, max_bag_size, C, H, W = bags.shape

        # Reshape to process all patches: (batch_size * max_bag_size, C, H, W)
        bags_flat = bags.view(-1, C, H, W)

        # Extract features: (batch_size * max_bag_size, feature_dim, 1, 1)
        features_flat = self.feature_extractor(bags_flat)

        # Remove spatial dimensions: (batch_size * max_bag_size, feature_dim)
        features_flat = features_flat.squeeze(-1).squeeze(-1)

        # Reshape back to bags: (batch_size, max_bag_size, feature_dim)
        features = features_flat.view(batch_size, max_bag_size, self.feature_dim)

        # Create padding mask if bag_sizes provided
        padding_mask = None
        if bag_sizes is not None:
            # Create mask: True for valid patches, False for padding
            padding_mask = torch.arange(max_bag_size, device=bags.device).unsqueeze(0) < bag_sizes.unsqueeze(1)

        # Apply attention pooling for each label with class-specific masks
        pooled_nablonki, attn_weights_nablonki = self.attention_nablonki(
            features, padding_mask=padding_mask, class_mask=mask_nablonki
        )
        pooled_leukocyty, attn_weights_leukocyty = self.attention_leukocyty(
            features, padding_mask=padding_mask, class_mask=mask_leukocyty
        )
        pooled_cluecells, attn_weights_cluecells = self.attention_cluecells(
            features, padding_mask=padding_mask, class_mask=None
        )

        # Apply dropout (only during training)
        pooled_nablonki = self.dropout_layer(pooled_nablonki)
        pooled_leukocyty = self.dropout_layer(pooled_leukocyty)
        pooled_cluecells = self.dropout_layer(pooled_cluecells)

        # Classification
        logit_nablonki = self.classifier_nablonki(pooled_nablonki)  # (batch_size, 1)
        logit_leukocyty = self.classifier_leukocyty(pooled_leukocyty)  # (batch_size, 1)
        logit_cluecells = self.classifier_cluecells(pooled_cluecells)  # (batch_size, 1)

        # Combine logits: (batch_size, 3)
        logits = torch.cat([logit_nablonki, logit_leukocyty, logit_cluecells], dim=1)

        attention_weights = {
            "nablonki": attn_weights_nablonki,
            "leukocyty": attn_weights_leukocyty,
            "cluecells": attn_weights_cluecells,
        }

        return logits, attention_weights

    def training_step(self, batch, batch_idx):
        bags, labels, _, bag_sizes, mask_nablonki, mask_leukocyty = batch

        # Forward pass
        logits, _ = self(bags, bag_sizes, mask_nablonki, mask_leukocyty)
        loss = self.criterion(logits, labels)

        # Log training loss
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=len(bags))

        return loss

    def validation_step(self, batch, batch_idx):
        bags, labels, image_ids, bag_sizes, mask_nablonki, mask_leukocyty = batch

        # Forward pass
        logits, attention_weights = self(bags, bag_sizes, mask_nablonki, mask_leukocyty)
        loss = self.criterion(logits, labels)

        # Get predictions (apply sigmoid and threshold at 0.5)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long()

        # Store for epoch-end metrics
        self.val_predictions.extend(preds.cpu().tolist())
        self.val_labels.extend(labels.cpu().tolist())
        self.val_image_ids.extend(image_ids)
        self.val_attention_weights_nablonki.extend(
            attention_weights["nablonki"].cpu().tolist()
        )
        self.val_attention_weights_leukocyty.extend(
            attention_weights["leukocyty"].cpu().tolist()
        )
        self.val_attention_weights_cluecells.extend(
            attention_weights["cluecells"].cpu().tolist()
        )

        # Update confusion matrices
        self.val_image_cm_nablonki.update(preds[:, 0], labels[:, 0].long())
        self.val_image_cm_leukocyty.update(preds[:, 1], labels[:, 1].long())
        self.val_image_cm_cluecells.update(preds[:, 2], labels[:, 2].long())

        # Log validation loss
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(bags))

        return loss

    def on_validation_epoch_end(self):
        """Compute and log image-level metrics for each label."""

        # ===== Image-level metrics for Nablonki =====
        image_cm_nablonki = self.val_image_cm_nablonki.compute()
        image_accuracy_nablonki = self._compute_balanced_accuracy(image_cm_nablonki)
        self.log("val/image_accuracy_nablonki", image_accuracy_nablonki, prog_bar=True)
        self._log_confusion_matrix(image_cm_nablonki, "val/image_confusion_matrix_nablonki")
        self.val_image_cm_nablonki.reset()

        # ===== Image-level metrics for Leukocyty =====
        image_cm_leukocyty = self.val_image_cm_leukocyty.compute()
        image_accuracy_leukocyty = self._compute_balanced_accuracy(image_cm_leukocyty)
        self.log("val/image_accuracy_leukocyty", image_accuracy_leukocyty, prog_bar=True)
        self._log_confusion_matrix(image_cm_leukocyty, "val/image_confusion_matrix_leukocyty")
        self.val_image_cm_leukocyty.reset()

        # ===== Image-level metrics for Cluecells =====
        image_cm_cluecells = self.val_image_cm_cluecells.compute()
        image_accuracy_cluecells = self._compute_balanced_accuracy(image_cm_cluecells)
        self.log("val/image_accuracy_cluecells", image_accuracy_cluecells, prog_bar=True)
        self._log_confusion_matrix(image_cm_cluecells, "val/image_confusion_matrix_cluecells")
        self.val_image_cm_cluecells.reset()

        # Clear validation storage
        self.val_predictions = []
        self.val_labels = []
        self.val_image_ids = []
        self.val_attention_weights_nablonki = []
        self.val_attention_weights_leukocyty = []
        self.val_attention_weights_cluecells = []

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
        # Skip if no logger available (e.g., during testing)
        if self.logger is None:
            return

        cm_numpy = cm.cpu().numpy()

        # Calculate row sums (True counts per class)
        row_sums = cm_numpy.sum(axis=1)[:, None]
        # Avoid division by zero
        row_sums[row_sums == 0] = 1

        # Normalize to get percentages (0.0 to 1.0)
        cm_norm = cm_numpy.astype("float") / row_sums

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
                "interval": "step",
            },
        }
