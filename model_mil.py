"""
Attention-based Multiple Instance Learning (MIL) classifier.

Uses label-specific attention pooling for end-to-end training on bags of patches.
ResNet18-based feature extractor with attention-weighted aggregation.
"""

import logging
from collections import Counter, defaultdict

import lightning as L
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import (
    AUROC,
    ConfusionMatrix,
    F1Score,
    MeanAbsoluteError,
    MeanSquaredError,
    Precision,
    Recall,
)
from torchvision import models

logger = logging.getLogger(__name__)

LEUKOCYTY_LEVEL_NAMES = ["brak", "pojedyncze", "nieliczne", "liczne"]


def count_to_level(count: int) -> int:
    """Map leukocyte count to 4-level category: 0=brak, 1=pojedyncze, 2=nieliczne, 3=liczne."""
    if count <= 0:
        return 0
    elif count <= 3:
        return 1
    elif count <= 10:
        return 2
    else:
        return 3


def count_to_level_tensor(counts: torch.Tensor) -> torch.Tensor:
    """Vectorized count-to-level mapping for batch processing."""
    levels = torch.zeros_like(counts, dtype=torch.long, device=counts.device)
    levels[(counts >= 1) & (counts <= 3)] = 1
    levels[(counts >= 4) & (counts <= 10)] = 2
    levels[counts > 10] = 3
    return levels


class AttentionPooling(nn.Module):
    """
    Attention-based pooling for Multiple Instance Learning.

    Uses a learnable query vector to compute attention weights over
    instance features, then aggregates them using weighted sum.
    """

    def __init__(
        self,
        input_dim: int,
        feature_dim: int,
        attention_dim: int = 128,
        dropout: float = 0.0,
        adapter: bool = False,
    ):
        """
        Args:
            feature_dim: Dimension of input features
            attention_dim: Dimension of attention projection (default: 128)
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.attention_dim = attention_dim

        if adapter:
            self.feature_adapter = nn.Sequential(
                nn.Linear(input_dim, feature_dim),
                nn.ReLU(),
                nn.Dropout(p=dropout),
                # nn.Linear(feature_dim, feature_dim),
                # nn.ReLU(),
                # nn.Dropout(p=dropout),
            )
        else:
            assert input_dim == feature_dim, (
                "Input dimension must match feature dimension if adapter is False"
            )
            self.feature_adapter = nn.Identity()

        # Attention mechanism: project features and query to same space
        self.feature_proj = nn.Linear(feature_dim, attention_dim)
        self.query = nn.Parameter(torch.randn(attention_dim))

        # Initialize parameters
        nn.init.xavier_uniform_(self.feature_proj.weight)
        nn.init.zeros_(self.feature_proj.bias)
        nn.init.normal_(self.query, mean=0.0, std=0.01)
        if adapter:
            for layer in self.feature_adapter:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def forward(
        self,
        features: torch.Tensor,
        padding_mask: torch.Tensor = None,
        class_mask: torch.Tensor = None,
    ) -> tuple:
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

        features = self.feature_adapter(features)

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
            attention_scores = attention_scores.masked_fill(
                ~combined_mask, float("-inf")
            )

        # Compute attention weights using softmax: (B, N)
        attention_weights = F.softmax(attention_scores, dim=1)

        # Handle case where entire bag is masked (shouldn't happen in practice)
        attention_weights = torch.nan_to_num(attention_weights, nan=0.0)

        # Aggregate features using attention weights: (B, feature_dim)
        # attention_weights: (B, N) -> (B, N, 1)
        # features: (B, N, feature_dim)
        pooled_features = torch.sum(attention_weights.unsqueeze(-1) * features, dim=1)

        return pooled_features, attention_weights


class MILAttentionClassifier(L.LightningModule):
    """
    Attention-based Multiple Instance Learning classifier.

    Three labels: nablonki and cluecells use attention pooling; leukocyty uses
    patch-level prediction + sum aggregation for count regression.

    Architecture:
    1. ResNet18 feature extractor (pretrained, optionally frozen)
    2. Nablonki, cluecells: label-specific attention pooling + classification head
    3. Leukocyty: patch-level predictor (Linear per patch) + sum(exp(logit)) aggregation

    Computes metrics at image-level. Optionally computes patient-level metrics by aggregating
    image predictions per patient (using majority vote and max label aggregation).
    """

    def __init__(
        self,
        learning_rate: float = 1e-4,
        feature_dim: int = 512,
        attention_dim: int = 128,
        freeze_backbone: bool = False,
        dropout: float = 0.0,
        use_precomputed_embeddings: bool = False,
        embedding_dim: int = 1152,
        compute_patient_metrics: bool = False,
        patient_id_extractor_fn=None,
    ):
        """
        Args:
            learning_rate: Learning rate for optimizer
            feature_dim: Feature dimension from ResNet18 (512), or embedding dim when use_precomputed_embeddings
            attention_dim: Dimension for attention projection
            freeze_backbone: Whether to freeze ResNet18 backbone initially (ignored if use_precomputed_embeddings)
            dropout: Dropout probability for classification heads (default: 0.0)
            use_precomputed_embeddings: If True, input bags are (B, N, embedding_dim); no backbone used
            embedding_dim: Dimension of pre-computed embeddings, e.g. MedSigLIP 1152 (used when use_precomputed_embeddings)
            compute_patient_metrics: If True, compute patient-level metrics in addition to image-level
            patient_id_extractor_fn: Function to extract patient ID from image ID (required if compute_patient_metrics=True)
        """
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.freeze_backbone = freeze_backbone
        self.dropout = dropout
        self.feature_dim = feature_dim
        self.use_precomputed_embeddings = use_precomputed_embeddings
        self.compute_patient_metrics = compute_patient_metrics
        self.patient_id_extractor_fn = patient_id_extractor_fn
        
        if compute_patient_metrics and patient_id_extractor_fn is None:
            raise ValueError("patient_id_extractor_fn is required when compute_patient_metrics=True")

        if use_precomputed_embeddings:
            self.feature_extractor = nn.Identity()
            att_input_dim = embedding_dim
            logger.info(
                f"Using pre-computed embeddings (dim={embedding_dim}), no backbone"
            )
        else:
            att_input_dim = feature_dim
            resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
            if freeze_backbone:
                for param in self.feature_extractor.parameters():
                    param.requires_grad = False
                logger.info("Froze ResNet18 backbone")

        # Label-specific attention pooling (nablonki, cluecells)
        self.attention_nablonki = AttentionPooling(
            att_input_dim,
            feature_dim,
            attention_dim,
            dropout,
            adapter=use_precomputed_embeddings,
        )
        self.attention_cluecells = AttentionPooling(
            att_input_dim,
            feature_dim,
            attention_dim,
            dropout,
            adapter=use_precomputed_embeddings,
        )

        # Leukocyty: patch-level prediction + sum aggregation (no attention)
        if use_precomputed_embeddings:
            self.patch_feature_adapter_leukocyty = nn.Sequential(
                nn.Linear(embedding_dim, feature_dim),
                nn.ReLU(),
                nn.Dropout(p=dropout),
            )
            for layer in self.patch_feature_adapter_leukocyty:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        else:
            self.patch_feature_adapter_leukocyty = nn.Identity()
        self.patch_count_leukocyty = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, 1),
        )
        for layer in self.patch_count_leukocyty:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        # Dropout layer (applied before classification)
        self.dropout_layer = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        # Classification heads (nablonki, cluecells; leukocyty uses patch-level)
        self.classifier_nablonki = nn.Linear(feature_dim, 1)
        self.classifier_cluecells = nn.Linear(feature_dim, 1)

        # Initialize classification heads
        nn.init.xavier_uniform_(self.classifier_nablonki.weight)
        nn.init.zeros_(self.classifier_nablonki.bias)
        nn.init.xavier_uniform_(self.classifier_cluecells.weight)
        nn.init.zeros_(self.classifier_cluecells.bias)

        # Metrics - image level
        self.val_image_cm_nablonki = ConfusionMatrix(task="binary", num_classes=2)
        self.val_image_cm_cluecells = ConfusionMatrix(task="binary", num_classes=2)

        self.val_precision_nablonki = Precision(task="binary")
        self.val_precision_cluecells = Precision(task="binary")
        self.val_recall_nablonki = Recall(task="binary")
        self.val_recall_cluecells = Recall(task="binary")
        self.val_f1_nablonki = F1Score(task="binary")
        self.val_f1_cluecells = F1Score(task="binary")
        self.val_auroc_nablonki = AUROC(task="binary")
        self.val_auroc_cluecells = AUROC(task="binary")

        # Leukocyty: regression + 4-level classification
        self.val_image_mae_leukocyty = MeanAbsoluteError()
        self.val_image_mse_leukocyty = MeanSquaredError()
        self.val_image_cm_leukocyty_4level = ConfusionMatrix(
            task="multiclass", num_classes=4
        )
        self.val_image_f1_leukocyty_4level = F1Score(
            task="multiclass", num_classes=4, average="weighted"
        )

        # Patient-level metrics (only if compute_patient_metrics=True)
        if self.compute_patient_metrics:
            self.val_patient_cm_nablonki = ConfusionMatrix(task="binary", num_classes=2)
            self.val_patient_cm_cluecells = ConfusionMatrix(task="binary", num_classes=2)
            self.val_patient_precision_nablonki = Precision(task="binary")
            self.val_patient_precision_cluecells = Precision(task="binary")
            self.val_patient_recall_nablonki = Recall(task="binary")
            self.val_patient_recall_cluecells = Recall(task="binary")
            self.val_patient_f1_nablonki = F1Score(task="binary")
            self.val_patient_f1_cluecells = F1Score(task="binary")
            self.val_patient_auroc_nablonki = AUROC(task="binary")
            self.val_patient_auroc_cluecells = AUROC(task="binary")

            self.val_patient_mae_leukocyty = MeanAbsoluteError()
            self.val_patient_mse_leukocyty = MeanSquaredError()
            self.val_patient_cm_leukocyty_4level = ConfusionMatrix(
                task="multiclass", num_classes=4
            )
            self.val_patient_f1_leukocyty_4level = F1Score(
                task="multiclass", num_classes=4, average="weighted"
            )

        # Storage for validation predictions and attention weights
        self.val_predictions = []
        self.val_labels = []
        self.val_image_ids = []
        self.val_attention_weights_nablonki = []
        self.val_attention_weights_leukocyty = []
        self.val_attention_weights_cluecells = []

    def forward(
        self,
        bags: torch.Tensor,
        bag_sizes: torch.Tensor = None,
        mask_nablonki: torch.Tensor = None,
        mask_leukocyty: torch.Tensor = None,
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
            logits: Tensor of shape (batch_size, 3). [nablonki, cluecells] are binary logits;
                    leukocyty is log(predicted_count) for Poisson loss.
            attention_weights: Dict with weights per label. For leukocyty, normalized
                              patch contributions (exp(logit_i) / sum) for visualization.
        """
        if self.use_precomputed_embeddings:
            # bags: (batch_size, max_bag_size, embedding_dim)
            features = bags
            batch_size, max_bag_size, _ = bags.shape
            features = self.feature_extractor(bags)
        else:
            batch_size, max_bag_size, C, H, W = bags.shape
            bags_flat = bags.view(-1, C, H, W)
            features_flat = self.feature_extractor(bags_flat)
            features_flat = features_flat.squeeze(-1).squeeze(-1)
            features = features_flat.view(batch_size, max_bag_size, self.feature_dim)

        # Create padding mask if bag_sizes provided
        padding_mask = None
        if bag_sizes is not None:
            # Create mask: True for valid patches, False for padding
            padding_mask = torch.arange(max_bag_size, device=bags.device).unsqueeze(
                0
            ) < bag_sizes.unsqueeze(1)

        # Apply attention pooling for nablonki and cluecells
        pooled_nablonki, attn_weights_nablonki = self.attention_nablonki(
            features, padding_mask=padding_mask, class_mask=mask_nablonki
        )
        pooled_cluecells, attn_weights_cluecells = self.attention_cluecells(
            features, padding_mask=padding_mask, class_mask=None
        )

        # Leukocyty: patch-level prediction + sum aggregation
        features_leu = self.patch_feature_adapter_leukocyty(features)
        patch_logits_leu = self.patch_count_leukocyty(features_leu).squeeze(-1)
        combined_mask_leu = padding_mask
        if mask_leukocyty is not None and padding_mask is not None:
            combined_mask_leu = padding_mask & mask_leukocyty
        elif padding_mask is None and mask_leukocyty is not None:
            combined_mask_leu = mask_leukocyty
        elif padding_mask is None:
            combined_mask_leu = torch.ones(
                batch_size, max_bag_size, dtype=torch.bool, device=features.device
            )
        patch_logits_masked = patch_logits_leu.masked_fill(
            ~combined_mask_leu, -1e9
        )
        pred_count_leu = torch.exp(patch_logits_masked).sum(dim=1)
        logit_leukocyty = torch.log(pred_count_leu + 1e-6).unsqueeze(1)
        with torch.no_grad():
            contrib = torch.exp(patch_logits_masked)
            attn_weights_leukocyty = contrib / (contrib.sum(dim=1, keepdim=True) + 1e-9)

        # Apply dropout (only during training)
        pooled_nablonki = self.dropout_layer(pooled_nablonki)
        pooled_cluecells = self.dropout_layer(pooled_cluecells)

        # Classification
        logit_nablonki = self.classifier_nablonki(pooled_nablonki)  # (batch_size, 1)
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
        loss = self._hybrid_loss(logits, labels)

        # Log training loss
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(bags),
        )

        return loss

    def validation_step(self, batch, batch_idx):
        bags, labels, image_ids, bag_sizes, mask_nablonki, mask_leukocyty = batch

        # Forward pass
        logits, attention_weights = self(bags, bag_sizes, mask_nablonki, mask_leukocyty)
        loss = self._hybrid_loss(logits, labels)

        # Nablonki and cluecells: binary (sigmoid + threshold)
        probs = torch.sigmoid(logits[:, [0, 2]])
        preds_nab = (probs[:, 0] > 0.5).long()
        preds_clue = (probs[:, 1] > 0.5).long()

        # Leukocyty: regression (pred_count = exp(logits))
        pred_count_leu = torch.exp(logits[:, 1])
        pred_level_leu = count_to_level_tensor(pred_count_leu)
        true_level_leu = count_to_level_tensor(labels[:, 1].clamp(min=0))

        # Store for epoch-end metrics: [nab_pred, leu_count, clue_pred]
        preds_combined = [
            [int(preds_nab[i]), float(pred_count_leu[i]), int(preds_clue[i])]
            for i in range(len(preds_nab))
        ]
        self.val_predictions.extend(preds_combined)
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

        # Update metrics per class, skipping samples with unknown labels (-1)
        valid_nab = labels[:, 0] != -1
        valid_leu = labels[:, 1] != -1
        valid_clue = labels[:, 2] != -1

        if valid_nab.any():
            self.val_image_cm_nablonki.update(
                preds_nab[valid_nab], labels[valid_nab, 0].long()
            )
            self.val_precision_nablonki.update(
                preds_nab[valid_nab], labels[valid_nab, 0].long()
            )
            self.val_recall_nablonki.update(
                preds_nab[valid_nab], labels[valid_nab, 0].long()
            )
            self.val_f1_nablonki.update(
                preds_nab[valid_nab], labels[valid_nab, 0].long()
            )
            self.val_auroc_nablonki.update(
                probs[valid_nab, 0], labels[valid_nab, 0].long()
            )

        if valid_leu.any():
            self.val_image_mae_leukocyty.update(
                pred_count_leu[valid_leu], labels[valid_leu, 1]
            )
            self.val_image_mse_leukocyty.update(
                pred_count_leu[valid_leu], labels[valid_leu, 1]
            )
            self.val_image_cm_leukocyty_4level.update(
                pred_level_leu[valid_leu], true_level_leu[valid_leu]
            )
            self.val_image_f1_leukocyty_4level.update(
                pred_level_leu[valid_leu], true_level_leu[valid_leu]
            )

        if valid_clue.any():
            self.val_image_cm_cluecells.update(
                preds_clue[valid_clue], labels[valid_clue, 2].long()
            )
            self.val_precision_cluecells.update(
                preds_clue[valid_clue], labels[valid_clue, 2].long()
            )
            self.val_recall_cluecells.update(
                preds_clue[valid_clue], labels[valid_clue, 2].long()
            )
            self.val_f1_cluecells.update(
                preds_clue[valid_clue], labels[valid_clue, 2].long()
            )
            self.val_auroc_cluecells.update(
                probs[valid_clue, 1], labels[valid_clue, 2].long()
            )

        # Log validation loss
        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(bags),
        )

        return loss

    def on_validation_epoch_end(self):
        """Compute and log image-level metrics for each label."""

        # ===== Image-level metrics for Nablonki =====
        image_cm_nablonki = self.val_image_cm_nablonki.compute()
        image_accuracy_nablonki = self._compute_balanced_accuracy(image_cm_nablonki)
        precision_nablonki = self.val_precision_nablonki.compute()
        recall_nablonki = self.val_recall_nablonki.compute()
        f1_nablonki = self.val_f1_nablonki.compute()
        auroc_nablonki = self.val_auroc_nablonki.compute()

        self.log("val/image_accuracy_nablonki", image_accuracy_nablonki, prog_bar=True)
        self.log("val/image_precision_nablonki", precision_nablonki, prog_bar=False)
        self.log("val/image_recall_nablonki", recall_nablonki, prog_bar=False)
        self.log("val/image_f1_nablonki", f1_nablonki, prog_bar=False)
        self.log("val/image_auroc_nablonki", auroc_nablonki, prog_bar=False)

        self._log_confusion_matrix(
            image_cm_nablonki, "val/image_confusion_matrix_nablonki"
        )
        self.val_image_cm_nablonki.reset()
        self.val_precision_nablonki.reset()
        self.val_recall_nablonki.reset()
        self.val_f1_nablonki.reset()
        self.val_auroc_nablonki.reset()

        # ===== Image-level metrics for Leukocyty (regression + 4-level) =====
        mae_leukocyty = self.val_image_mae_leukocyty.compute()
        mse_leukocyty = self.val_image_mse_leukocyty.compute()
        rmse_leukocyty = torch.sqrt(mse_leukocyty)
        image_cm_leukocyty_4level = self.val_image_cm_leukocyty_4level.compute()
        image_accuracy_leukocyty_4level = self._compute_balanced_accuracy(
            image_cm_leukocyty_4level
        )
        f1_leukocyty_4level = self.val_image_f1_leukocyty_4level.compute()

        self.log("val/image_mae_leukocyty", mae_leukocyty, prog_bar=True)
        self.log("val/image_rmse_leukocyty", rmse_leukocyty, prog_bar=False)
        self.log(
            "val/image_accuracy_leukocyty_4level",
            image_accuracy_leukocyty_4level,
            prog_bar=True,
        )
        self.log(
            "val/image_f1_leukocyty_4level", f1_leukocyty_4level, prog_bar=False
        )
        self._log_confusion_matrix(
            image_cm_leukocyty_4level,
            "val/image_confusion_matrix_leukocyty_4level",
            class_names=LEUKOCYTY_LEVEL_NAMES,
        )
        self.val_image_mae_leukocyty.reset()
        self.val_image_mse_leukocyty.reset()
        self.val_image_cm_leukocyty_4level.reset()
        self.val_image_f1_leukocyty_4level.reset()

        # ===== Image-level metrics for Cluecells =====
        image_cm_cluecells = self.val_image_cm_cluecells.compute()
        image_accuracy_cluecells = self._compute_balanced_accuracy(image_cm_cluecells)
        precision_cluecells = self.val_precision_cluecells.compute()
        recall_cluecells = self.val_recall_cluecells.compute()
        f1_cluecells = self.val_f1_cluecells.compute()
        auroc_cluecells = self.val_auroc_cluecells.compute()

        self.log(
            "val/image_accuracy_cluecells", image_accuracy_cluecells, prog_bar=True
        )
        self.log("val/image_precision_cluecells", precision_cluecells, prog_bar=False)
        self.log("val/image_recall_cluecells", recall_cluecells, prog_bar=False)
        self.log("val/image_f1_cluecells", f1_cluecells, prog_bar=False)
        self.log("val/image_auroc_cluecells", auroc_cluecells, prog_bar=False)

        self._log_confusion_matrix(
            image_cm_cluecells, "val/image_confusion_matrix_cluecells"
        )
        self.val_image_cm_cluecells.reset()
        self.val_precision_cluecells.reset()
        self.val_recall_cluecells.reset()
        self.val_f1_cluecells.reset()
        self.val_auroc_cluecells.reset()

        # ===== Patient-level metrics (if enabled) =====
        if self.compute_patient_metrics:
            self._compute_and_log_patient_metrics()

        # Clear validation storage
        self.val_predictions = []
        self.val_labels = []
        self.val_image_ids = []
        self.val_attention_weights_nablonki = []
        self.val_attention_weights_leukocyty = []
        self.val_attention_weights_cluecells = []

    def _compute_and_log_patient_metrics(self):
        """
        Aggregate image-level predictions to patient-level and compute metrics.
        
        Uses majority vote for predictions and max aggregation for labels.
        For AUROC, uses mean probability across all images for each patient.
        """
        # Group predictions and labels by patient.
        # All image predictions are collected for every class (used for the patient
        # prediction score).  Labels are collected only when known (not -1); the
        # patient label is the max of those known labels, or -1 if none are known
        # (in which case the patient is excluded from metrics for that class).
        patient_to_images = defaultdict(list)
        # Per class: patient_id -> {"preds": [...], "known_labels": [...]}
        patient_class_data: list[dict] = [{}, {}, {}]

        for img_id, pred, label in zip(
            self.val_image_ids, self.val_predictions, self.val_labels
        ):
            patient_id = self.patient_id_extractor_fn(img_id)
            patient_to_images[patient_id].append(img_id)

            for class_idx in range(3):
                if patient_id not in patient_class_data[class_idx]:
                    patient_class_data[class_idx][patient_id] = {
                        "preds": [],
                        "known_labels": [],
                    }
                entry = patient_class_data[class_idx][patient_id]
                entry["preds"].append(pred[class_idx])
                if label[class_idx] != -1:
                    entry["known_labels"].append(
                        float(label[class_idx])
                        if class_idx == 1
                        else int(label[class_idx])
                    )

        def _aggregate_patient_binary(entry):
            preds = entry["preds"]
            known_labels = entry["known_labels"]
            pred_agg = 1 if sum(preds) >= len(preds) * 0.1 else 0
            prob_agg = sum(preds) / len(preds)
            label_agg = max(known_labels) if known_labels else -1
            return pred_agg, label_agg, prob_agg

        def _aggregate_patient_leukocyty(entry):
            preds = entry["preds"]  # counts per image
            known_labels = entry["known_labels"]  # counts per image
            if not known_labels:
                return 0.0, -1, 0, -1
            # For 4-level: use mode (most common) for both pred and target
            pred_levels = [count_to_level(int(round(p))) for p in preds]
            label_levels = [count_to_level(int(lab)) for lab in known_labels]
            pred_level = Counter(pred_levels).most_common(1)[0][0]
            label_level = Counter(label_levels).most_common(1)[0][0]
            # For regression (MAE/MSE): keep max for consistency with clinical "worst case"
            pred_count = max(preds) if preds else 0.0
            label_count = max(known_labels)
            return pred_count, label_count, pred_level, label_level

        def _update_patient_binary_metrics(cm, prec, rec, f1, auroc, class_data):
            agg_preds, agg_labels, agg_probs = [], [], []
            for patient_id in sorted(class_data.keys()):
                p, lbl, pr = _aggregate_patient_binary(class_data[patient_id])
                if lbl == -1:
                    continue
                agg_preds.append(p)
                agg_labels.append(lbl)
                agg_probs.append(pr)
            if not agg_preds:
                return
            p_t = torch.tensor(agg_preds, dtype=torch.long, device=self.device)
            l_t = torch.tensor(agg_labels, dtype=torch.long, device=self.device)
            pr_t = torch.tensor(agg_probs, dtype=torch.float32, device=self.device)
            cm.update(p_t, l_t)
            prec.update(p_t, l_t)
            rec.update(p_t, l_t)
            f1.update(p_t, l_t)
            auroc.update(pr_t, l_t)

        def _update_patient_leukocyty_metrics(
            mae, mse, cm_4level, f1_4level, class_data
        ):
            agg_counts_pred, agg_counts_true, agg_levels_pred, agg_levels_true = (
                [],
                [],
                [],
                [],
            )
            for patient_id in sorted(class_data.keys()):
                pc, lc, pl, ll = _aggregate_patient_leukocyty(class_data[patient_id])
                if lc < 0:
                    continue
                agg_counts_pred.append(pc)
                agg_counts_true.append(lc)
                agg_levels_pred.append(pl)
                agg_levels_true.append(ll)
            if not agg_counts_pred:
                return
            c_pred = torch.tensor(agg_counts_pred, dtype=torch.float32, device=self.device)
            c_true = torch.tensor(agg_counts_true, dtype=torch.float32, device=self.device)
            l_pred = torch.tensor(agg_levels_pred, dtype=torch.long, device=self.device)
            l_true = torch.tensor(agg_levels_true, dtype=torch.long, device=self.device)
            mae.update(c_pred, c_true)
            mse.update(c_pred, c_true)
            cm_4level.update(l_pred, l_true)
            f1_4level.update(l_pred, l_true)

        _update_patient_binary_metrics(
            self.val_patient_cm_nablonki,
            self.val_patient_precision_nablonki,
            self.val_patient_recall_nablonki,
            self.val_patient_f1_nablonki,
            self.val_patient_auroc_nablonki,
            patient_class_data[0],
        )
        _update_patient_leukocyty_metrics(
            self.val_patient_mae_leukocyty,
            self.val_patient_mse_leukocyty,
            self.val_patient_cm_leukocyty_4level,
            self.val_patient_f1_leukocyty_4level,
            patient_class_data[1],
        )
        _update_patient_binary_metrics(
            self.val_patient_cm_cluecells,
            self.val_patient_precision_cluecells,
            self.val_patient_recall_cluecells,
            self.val_patient_f1_cluecells,
            self.val_patient_auroc_cluecells,
            patient_class_data[2],
        )
        
        # Compute and log patient-level metrics
        # Nablonki
        patient_cm_nablonki = self.val_patient_cm_nablonki.compute()
        patient_accuracy_nablonki = self._compute_balanced_accuracy(patient_cm_nablonki)
        patient_precision_nablonki = self.val_patient_precision_nablonki.compute()
        patient_recall_nablonki = self.val_patient_recall_nablonki.compute()
        patient_f1_nablonki = self.val_patient_f1_nablonki.compute()
        patient_auroc_nablonki = self.val_patient_auroc_nablonki.compute()
        
        self.log("val/patient_accuracy_nablonki", patient_accuracy_nablonki, prog_bar=True)
        self.log("val/patient_precision_nablonki", patient_precision_nablonki, prog_bar=False)
        self.log("val/patient_recall_nablonki", patient_recall_nablonki, prog_bar=False)
        self.log("val/patient_f1_nablonki", patient_f1_nablonki, prog_bar=False)
        self.log("val/patient_auroc_nablonki", patient_auroc_nablonki, prog_bar=False)
        
        self._log_confusion_matrix(
            patient_cm_nablonki, "val/patient_confusion_matrix_nablonki"
        )
        self.val_patient_cm_nablonki.reset()
        self.val_patient_precision_nablonki.reset()
        self.val_patient_recall_nablonki.reset()
        self.val_patient_f1_nablonki.reset()
        self.val_patient_auroc_nablonki.reset()
        
        # Leukocyty (regression + 4-level)
        patient_mae_leukocyty = self.val_patient_mae_leukocyty.compute()
        patient_mse_leukocyty = self.val_patient_mse_leukocyty.compute()
        patient_rmse_leukocyty = torch.sqrt(patient_mse_leukocyty)
        patient_cm_leukocyty_4level = self.val_patient_cm_leukocyty_4level.compute()
        patient_accuracy_leukocyty_4level = self._compute_balanced_accuracy(
            patient_cm_leukocyty_4level
        )
        patient_f1_leukocyty_4level = self.val_patient_f1_leukocyty_4level.compute()

        self.log("val/patient_mae_leukocyty", patient_mae_leukocyty, prog_bar=True)
        self.log("val/patient_rmse_leukocyty", patient_rmse_leukocyty, prog_bar=False)
        self.log(
            "val/patient_accuracy_leukocyty_4level",
            patient_accuracy_leukocyty_4level,
            prog_bar=True,
        )
        self.log(
            "val/patient_f1_leukocyty_4level",
            patient_f1_leukocyty_4level,
            prog_bar=False,
        )
        self._log_confusion_matrix(
            patient_cm_leukocyty_4level,
            "val/patient_confusion_matrix_leukocyty_4level",
            class_names=LEUKOCYTY_LEVEL_NAMES,
        )
        self.val_patient_mae_leukocyty.reset()
        self.val_patient_mse_leukocyty.reset()
        self.val_patient_cm_leukocyty_4level.reset()
        self.val_patient_f1_leukocyty_4level.reset()
        
        # Cluecells
        patient_cm_cluecells = self.val_patient_cm_cluecells.compute()
        patient_accuracy_cluecells = self._compute_balanced_accuracy(patient_cm_cluecells)
        patient_precision_cluecells = self.val_patient_precision_cluecells.compute()
        patient_recall_cluecells = self.val_patient_recall_cluecells.compute()
        patient_f1_cluecells = self.val_patient_f1_cluecells.compute()
        patient_auroc_cluecells = self.val_patient_auroc_cluecells.compute()
        
        self.log("val/patient_accuracy_cluecells", patient_accuracy_cluecells, prog_bar=True)
        self.log("val/patient_precision_cluecells", patient_precision_cluecells, prog_bar=False)
        self.log("val/patient_recall_cluecells", patient_recall_cluecells, prog_bar=False)
        self.log("val/patient_f1_cluecells", patient_f1_cluecells, prog_bar=False)
        self.log("val/patient_auroc_cluecells", patient_auroc_cluecells, prog_bar=False)
        
        self._log_confusion_matrix(
            patient_cm_cluecells, "val/patient_confusion_matrix_cluecells"
        )
        self.val_patient_cm_cluecells.reset()
        self.val_patient_precision_cluecells.reset()
        self.val_patient_recall_cluecells.reset()
        self.val_patient_f1_cluecells.reset()
        self.val_patient_auroc_cluecells.reset()
        
        # Log number of unique patients
        logger.info(f"Patient-level metrics computed for {len(patient_to_images)} unique patients")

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

    def _log_confusion_matrix(
        self,
        cm: torch.Tensor,
        name: str,
        class_names: list[str] | None = None,
    ):
        """
        Log confusion matrix as an image to TensorBoard.
        Normalized by True Label (Rows) to show Recall percentage.
        """
        # Skip if no logger available (e.g., during testing)
        if self.logger is None:
            return

        cm_numpy = cm.cpu().numpy()
        n_classes = cm_numpy.shape[0]

        # Calculate row sums (True counts per class)
        row_sums = cm_numpy.sum(axis=1)[:, None]
        row_sums[row_sums == 0] = 1
        cm_norm = cm_numpy.astype("float") / row_sums

        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        plt.colorbar(im, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name.replace("val/", "").replace("_", " ").title())

        if class_names is None:
            class_names = (
                ["Negative", "Positive"] if n_classes == 2 else [str(i) for i in range(n_classes)]
            )
        ax.set_xticks(range(n_classes))
        ax.set_yticks(range(n_classes))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)

        for i in range(n_classes):
            for j in range(n_classes):
                val = cm_norm[i, j]
                ax.text(
                    j,
                    i,
                    f"{val:.1%}",
                    ha="center",
                    va="center",
                    color="white" if val > 0.5 else "black",
                )

        self.logger.experiment.add_figure(name, fig, self.current_epoch)
        plt.close(fig)

    def _hybrid_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Hybrid loss: BCE for nablonki/cluecells, Poisson NLL for leukocyty (count regression).
        Ignores entries where label == -1.
        """
        valid_nab = labels[:, 0] != -1
        valid_leu = labels[:, 1] != -1
        valid_clue = labels[:, 2] != -1

        loss = torch.tensor(0.0, device=logits.device, requires_grad=True)
        n_valid = 0

        if valid_nab.any():
            loss_nab = F.binary_cross_entropy_with_logits(
                logits[valid_nab, 0], labels[valid_nab, 0], reduction="mean"
            )
            loss = loss + loss_nab
            n_valid += 1

        if valid_leu.any():
            # logits[:, 1] = log(lambda); Poisson NLL for count regression
            loss_leu = F.poisson_nll_loss(
                logits[valid_leu, 1],
                labels[valid_leu, 1],
                log_input=True,
                full=False,
                reduction="mean",
            )
            loss = loss + loss_leu
            n_valid += 1

        if valid_clue.any():
            loss_clue = F.binary_cross_entropy_with_logits(
                logits[valid_clue, 2], labels[valid_clue, 2], reduction="mean"
            )
            loss = loss + loss_clue
            n_valid += 1

        return loss / max(n_valid, 1)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.learning_rate, weight_decay=1e-2
        )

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
