"""
Attention-based Multiple Instance Learning (MIL) classifier.

Uses label-specific attention pooling for end-to-end training on bags of patches.
ResNet18-based feature extractor with attention-weighted aggregation.
"""

import logging
from collections import defaultdict

import lightning as L
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import AUROC, ConfusionMatrix, F1Score, Precision, Recall
from torchvision import models

logger = logging.getLogger(__name__)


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

    Three independent binary labels with label-specific attention: nablonki, leukocyty, and cluecells.

    Architecture:
    1. ResNet18 feature extractor (pretrained, optionally frozen)
    2. Label-specific attention pooling modules (one per label)
    3. Separate classification heads per label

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

        # Label-specific attention pooling
        self.attention_nablonki = AttentionPooling(
            att_input_dim,
            feature_dim,
            attention_dim,
            dropout,
            adapter=use_precomputed_embeddings,
        )
        self.attention_leukocyty = AttentionPooling(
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

        # Additional metrics per class
        self.val_precision_nablonki = Precision(task="binary")
        self.val_precision_leukocyty = Precision(task="binary")
        self.val_precision_cluecells = Precision(task="binary")

        self.val_recall_nablonki = Recall(task="binary")
        self.val_recall_leukocyty = Recall(task="binary")
        self.val_recall_cluecells = Recall(task="binary")

        self.val_f1_nablonki = F1Score(task="binary")
        self.val_f1_leukocyty = F1Score(task="binary")
        self.val_f1_cluecells = F1Score(task="binary")

        self.val_auroc_nablonki = AUROC(task="binary")
        self.val_auroc_leukocyty = AUROC(task="binary")
        self.val_auroc_cluecells = AUROC(task="binary")

        # Patient-level metrics (only if compute_patient_metrics=True)
        if self.compute_patient_metrics:
            self.val_patient_cm_nablonki = ConfusionMatrix(task="binary", num_classes=2)
            self.val_patient_cm_leukocyty = ConfusionMatrix(task="binary", num_classes=2)
            self.val_patient_cm_cluecells = ConfusionMatrix(task="binary", num_classes=2)
            
            self.val_patient_precision_nablonki = Precision(task="binary")
            self.val_patient_precision_leukocyty = Precision(task="binary")
            self.val_patient_precision_cluecells = Precision(task="binary")
            
            self.val_patient_recall_nablonki = Recall(task="binary")
            self.val_patient_recall_leukocyty = Recall(task="binary")
            self.val_patient_recall_cluecells = Recall(task="binary")
            
            self.val_patient_f1_nablonki = F1Score(task="binary")
            self.val_patient_f1_leukocyty = F1Score(task="binary")
            self.val_patient_f1_cluecells = F1Score(task="binary")
            
            self.val_patient_auroc_nablonki = AUROC(task="binary")
            self.val_patient_auroc_leukocyty = AUROC(task="binary")
            self.val_patient_auroc_cluecells = AUROC(task="binary")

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
            logits: Tensor of shape (batch_size, 3) with [nablonki, leukocyty, cluecells] logits
            attention_weights: Dictionary with attention weights for each label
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
        loss = self._masked_loss(logits, labels)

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
        loss = self._masked_loss(logits, labels)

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

        # Update metrics per class, skipping samples with unknown labels (-1)
        valid_nab = labels[:, 0] != -1
        valid_leu = labels[:, 1] != -1
        valid_clue = labels[:, 2] != -1

        if valid_nab.any():
            self.val_image_cm_nablonki.update(preds[valid_nab, 0], labels[valid_nab, 0].long())
            self.val_precision_nablonki.update(preds[valid_nab, 0], labels[valid_nab, 0].long())
            self.val_recall_nablonki.update(preds[valid_nab, 0], labels[valid_nab, 0].long())
            self.val_f1_nablonki.update(preds[valid_nab, 0], labels[valid_nab, 0].long())
            self.val_auroc_nablonki.update(probs[valid_nab, 0], labels[valid_nab, 0].long())

        if valid_leu.any():
            self.val_image_cm_leukocyty.update(preds[valid_leu, 1], labels[valid_leu, 1].long())
            self.val_precision_leukocyty.update(preds[valid_leu, 1], labels[valid_leu, 1].long())
            self.val_recall_leukocyty.update(preds[valid_leu, 1], labels[valid_leu, 1].long())
            self.val_f1_leukocyty.update(preds[valid_leu, 1], labels[valid_leu, 1].long())
            self.val_auroc_leukocyty.update(probs[valid_leu, 1], labels[valid_leu, 1].long())

        if valid_clue.any():
            self.val_image_cm_cluecells.update(preds[valid_clue, 2], labels[valid_clue, 2].long())
            self.val_precision_cluecells.update(preds[valid_clue, 2], labels[valid_clue, 2].long())
            self.val_recall_cluecells.update(preds[valid_clue, 2], labels[valid_clue, 2].long())
            self.val_f1_cluecells.update(preds[valid_clue, 2], labels[valid_clue, 2].long())
            self.val_auroc_cluecells.update(probs[valid_clue, 2], labels[valid_clue, 2].long())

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

        # ===== Image-level metrics for Leukocyty =====
        image_cm_leukocyty = self.val_image_cm_leukocyty.compute()
        image_accuracy_leukocyty = self._compute_balanced_accuracy(image_cm_leukocyty)
        precision_leukocyty = self.val_precision_leukocyty.compute()
        recall_leukocyty = self.val_recall_leukocyty.compute()
        f1_leukocyty = self.val_f1_leukocyty.compute()
        auroc_leukocyty = self.val_auroc_leukocyty.compute()

        self.log(
            "val/image_accuracy_leukocyty", image_accuracy_leukocyty, prog_bar=True
        )
        self.log("val/image_precision_leukocyty", precision_leukocyty, prog_bar=False)
        self.log("val/image_recall_leukocyty", recall_leukocyty, prog_bar=False)
        self.log("val/image_f1_leukocyty", f1_leukocyty, prog_bar=False)
        self.log("val/image_auroc_leukocyty", auroc_leukocyty, prog_bar=False)

        self._log_confusion_matrix(
            image_cm_leukocyty, "val/image_confusion_matrix_leukocyty"
        )
        self.val_image_cm_leukocyty.reset()
        self.val_precision_leukocyty.reset()
        self.val_recall_leukocyty.reset()
        self.val_f1_leukocyty.reset()
        self.val_auroc_leukocyty.reset()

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

        for img_id, pred, label in zip(self.val_image_ids, self.val_predictions, self.val_labels):
            patient_id = self.patient_id_extractor_fn(img_id)
            patient_to_images[patient_id].append(img_id)

            for class_idx in range(3):
                if patient_id not in patient_class_data[class_idx]:
                    patient_class_data[class_idx][patient_id] = {"preds": [], "known_labels": []}
                entry = patient_class_data[class_idx][patient_id]
                entry["preds"].append(pred[class_idx])
                if label[class_idx] != -1:
                    entry["known_labels"].append(int(label[class_idx]))

        def _aggregate_patient_class(entry):
            """
            Aggregate all image predictions and known labels for one patient/class.

            Predictions use all images; label is max of known labels (-1 if none known).
            Returns (pred_agg, label_agg, prob_agg).
            """
            preds = entry["preds"]
            known_labels = entry["known_labels"]
            pred_agg = 1 if sum(preds) >= len(preds) * 0.1 else 0
            prob_agg = sum(preds) / len(preds)
            label_agg = max(known_labels) if known_labels else -1
            return pred_agg, label_agg, prob_agg

        def _update_patient_class_metrics(cm, prec, rec, f1, auroc, class_data):
            """Update torchmetrics objects for one class, skipping patients with unknown labels."""
            agg_preds, agg_labels, agg_probs = [], [], []
            for patient_id in sorted(class_data.keys()):
                p, lbl, pr = _aggregate_patient_class(class_data[patient_id])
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

        _update_patient_class_metrics(
            self.val_patient_cm_nablonki,
            self.val_patient_precision_nablonki,
            self.val_patient_recall_nablonki,
            self.val_patient_f1_nablonki,
            self.val_patient_auroc_nablonki,
            patient_class_data[0],
        )
        _update_patient_class_metrics(
            self.val_patient_cm_leukocyty,
            self.val_patient_precision_leukocyty,
            self.val_patient_recall_leukocyty,
            self.val_patient_f1_leukocyty,
            self.val_patient_auroc_leukocyty,
            patient_class_data[1],
        )
        _update_patient_class_metrics(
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
        
        # Leukocyty
        patient_cm_leukocyty = self.val_patient_cm_leukocyty.compute()
        patient_accuracy_leukocyty = self._compute_balanced_accuracy(patient_cm_leukocyty)
        patient_precision_leukocyty = self.val_patient_precision_leukocyty.compute()
        patient_recall_leukocyty = self.val_patient_recall_leukocyty.compute()
        patient_f1_leukocyty = self.val_patient_f1_leukocyty.compute()
        patient_auroc_leukocyty = self.val_patient_auroc_leukocyty.compute()
        
        self.log("val/patient_accuracy_leukocyty", patient_accuracy_leukocyty, prog_bar=True)
        self.log("val/patient_precision_leukocyty", patient_precision_leukocyty, prog_bar=False)
        self.log("val/patient_recall_leukocyty", patient_recall_leukocyty, prog_bar=False)
        self.log("val/patient_f1_leukocyty", patient_f1_leukocyty, prog_bar=False)
        self.log("val/patient_auroc_leukocyty", patient_auroc_leukocyty, prog_bar=False)
        
        self._log_confusion_matrix(
            patient_cm_leukocyty, "val/patient_confusion_matrix_leukocyty"
        )
        self.val_patient_cm_leukocyty.reset()
        self.val_patient_precision_leukocyty.reset()
        self.val_patient_recall_leukocyty.reset()
        self.val_patient_f1_leukocyty.reset()
        self.val_patient_auroc_leukocyty.reset()
        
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

    def _masked_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Binary cross-entropy loss that ignores entries where label == -1.

        Each class is handled independently: an item contributes to the loss of
        class k only when labels[:, k] != -1.  The result is the mean over all
        valid (sample, class) pairs.
        """
        valid_mask = labels != -1  # (B, 3)
        if not valid_mask.any():
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        safe_labels = labels.clone()
        safe_labels[~valid_mask] = 0.0  # placeholder; contribution is zeroed below

        element_loss = F.binary_cross_entropy_with_logits(
            logits, safe_labels, reduction="none"
        )  # (B, 3)
        masked_loss = element_loss * valid_mask.float()
        return masked_loss.sum() / valid_mask.float().sum()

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
