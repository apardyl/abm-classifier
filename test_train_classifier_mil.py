"""Tests for MIL classifier components."""

import numpy as np
import pytest
import torch
from pathlib import Path
from PIL import Image

from collate_mil import collate_bags
from dataset_mil import BagDataset
from model_mil import AttentionPooling, MILAttentionClassifier
from train_classifier_mil import create_data_splits


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def sample_patches_dir(tmp_path: Path) -> Path:
    """Create a sample directory with patch images for MIL."""
    patches_dir = tmp_path / "patches"

    # Create nested structure
    (patches_dir / "batch1").mkdir(parents=True)
    (patches_dir / "batch2").mkdir(parents=True)

    # Create sample images with correct naming: {stem}_{x}_{y}_{class_A}_{class_B}.png
    # Image 1: 3 patches with mixed labels
    for x, y, cls_a, cls_b in [(0, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1)]:
        img = Image.fromarray(
            np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        )
        img.save(patches_dir / "batch1" / f"image_001_{x}_{y}_{cls_a}_{cls_b}.png")

    # Image 2: 2 patches, all (0, 0)
    for x, y, cls_a, cls_b in [(0, 0, 0, 0), (1, 0, 0, 0)]:
        img = Image.fromarray(
            np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        )
        img.save(patches_dir / "batch1" / f"image_002_{x}_{y}_{cls_a}_{cls_b}.png")

    # Image 3: 3 patches, all (1, 1)
    for x, y, cls_a, cls_b in [(0, 0, 1, 1), (1, 0, 1, 1), (2, 0, 1, 1)]:
        img = Image.fromarray(
            np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        )
        img.save(patches_dir / "batch2" / f"image_003_{x}_{y}_{cls_a}_{cls_b}.png")

    # Image 4: single patch (0, 1)
    img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    img.save(patches_dir / "batch2" / f"image_004_0_0_0_1.png")

    # Create cluecells.txt file with some entries
    # Mark batch1 and batch2 subdirs as cluecells positive
    cluecells_file = tmp_path / "cluecells.txt"
    with open(cluecells_file, 'w') as f:
        # Add relative paths to batch1 and batch2 (these are the parent dirs of patches)
        f.write("batch1\n")
        f.write("batch2\n")

    return patches_dir


# ============================================================================
# Tests for BagDataset
# ============================================================================


class TestBagDataset:
    def test_loads_all_bags(self, sample_patches_dir: Path):
        """Should load all images as bags."""
        dataset = BagDataset(sample_patches_dir)

        # Should have 4 bags (images)
        assert len(dataset) == 4

    def test_bag_grouping(self, sample_patches_dir: Path):
        """Should correctly group patches into bags."""
        dataset = BagDataset(sample_patches_dir)

        # Get bag sizes
        bag_sizes = dataset.get_bag_sizes()

        # Expected sizes: 3, 2, 3, 1
        assert sorted(bag_sizes) == [1, 2, 3, 3]

    def test_image_level_labels(self, sample_patches_dir: Path):
        """Should compute image-level labels using max aggregation."""
        # Need to pass cluecells file location
        cluecells_file = sample_patches_dir.parent / "cluecells.txt"
        dataset = BagDataset(sample_patches_dir, cluecells_file=cluecells_file)

        labels_nablonki = dataset.get_labels_nablonki()
        labels_leukocyty = dataset.get_labels_leukocyty()
        labels_cluecells = dataset.get_labels_cluecells()

        # Image 1: max(0,1,0) = 1 for nablonki, max(0,0,1) = 1 for leukocyty
        # Image 2: max(0,0) = 0 for both
        # Image 3: max(1,1,1) = 1 for both
        # Image 4: (0, 1)
        # So: nablonki = [1, 0, 1, 0] -> 2 positive
        #     leukocyty = [1, 0, 1, 1] -> 3 positive
        # All bags are in batch1 or batch2, both marked as cluecells=1 -> 4 positive

        assert sum(labels_nablonki) == 2
        assert sum(labels_leukocyty) == 3
        assert sum(labels_cluecells) == 4

    def test_getitem_returns_bag(self, sample_patches_dir: Path):
        """Should return a list of patches for each bag with patch-level labels."""
        import torchvision.transforms as transforms

        transform = transforms.Compose(
            [transforms.Resize((224, 224)), transforms.ToTensor()]
        )

        cluecells_file = sample_patches_dir.parent / "cluecells.txt"
        dataset = BagDataset(sample_patches_dir, transform=transform, cluecells_file=cluecells_file)

        patches, labels, image_id, patch_labels_nab, patch_labels_leu, patch_labels_clue = dataset[0]

        # Check types
        assert isinstance(patches, list)
        assert isinstance(labels, torch.Tensor)
        assert isinstance(image_id, str)
        assert isinstance(patch_labels_nab, list)
        assert isinstance(patch_labels_leu, list)
        assert isinstance(patch_labels_clue, list)

        # Check shapes and consistency
        assert labels.shape == (3,)
        assert all(isinstance(p, torch.Tensor) for p in patches)
        assert all(p.shape == (3, 224, 224) for p in patches)
        assert len(patches) == len(patch_labels_nab) == len(patch_labels_leu) == len(patch_labels_clue)
        
        # Check that image-level labels are max of patch-level labels
        assert labels[0].item() == max(patch_labels_nab)
        assert labels[1].item() == max(patch_labels_leu)
        assert labels[2].item() == max(patch_labels_clue)

    def test_empty_directory(self, tmp_path: Path):
        """Should handle empty directory gracefully."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        dataset = BagDataset(empty_dir)
        assert len(dataset) == 0


# ============================================================================
# Tests for collate_bags
# ============================================================================


class TestCollateBags:
    def test_collate_same_size_bags(self):
        """Should collate bags of the same size."""
        # Create sample bags with patch-level labels
        bag1 = [torch.randn(3, 224, 224) for _ in range(5)]
        bag2 = [torch.randn(3, 224, 224) for _ in range(5)]

        labels1 = torch.tensor([1.0, 0.0, 1.0])
        labels2 = torch.tensor([0.0, 1.0, 0.0])
        
        patch_labels_nab1 = [1, 1, 0, 0, 0]
        patch_labels_leu1 = [0, 0, 0, 0, 0]
        patch_labels_clue1 = [1, 1, 0, 0, 0]
        patch_labels_nab2 = [0, 0, 0, 0, 0]
        patch_labels_leu2 = [1, 0, 0, 0, 0]
        patch_labels_clue2 = [0, 0, 0, 0, 0]

        batch = [
            (bag1, labels1, "img1", patch_labels_nab1, patch_labels_leu1, patch_labels_clue1),
            (bag2, labels2, "img2", patch_labels_nab2, patch_labels_leu2, patch_labels_clue2)
        ]

        bags, labels, image_ids, bag_sizes = collate_bags(batch)

        assert bags.shape == (2, 5, 3, 224, 224)
        assert labels.shape == (2, 3)
        assert len(image_ids) == 2
        assert bag_sizes.tolist() == [5, 5]

    def test_collate_different_size_bags(self):
        """Should pad bags to the maximum size in batch."""
        # Create bags of different sizes with patch-level labels
        bag1 = [torch.randn(3, 224, 224) for _ in range(3)]
        bag2 = [torch.randn(3, 224, 224) for _ in range(5)]

        labels1 = torch.tensor([1.0, 0.0, 0.0])
        labels2 = torch.tensor([0.0, 1.0, 1.0])
        
        patch_labels_nab1 = [1, 0, 0]
        patch_labels_leu1 = [0, 0, 0]
        patch_labels_clue1 = [0, 0, 0]
        patch_labels_nab2 = [0, 0, 0, 0, 0]
        patch_labels_leu2 = [1, 0, 0, 0, 0]
        patch_labels_clue2 = [1, 1, 0, 0, 0]

        batch = [
            (bag1, labels1, "img1", patch_labels_nab1, patch_labels_leu1, patch_labels_clue1),
            (bag2, labels2, "img2", patch_labels_nab2, patch_labels_leu2, patch_labels_clue2)
        ]

        bags, labels, image_ids, bag_sizes = collate_bags(batch)

        # Should pad to max size (5)
        assert bags.shape == (2, 5, 3, 224, 224)
        assert labels.shape == (2, 3)
        assert bag_sizes.tolist() == [3, 5]

        # Padding should be zeros
        assert torch.all(bags[0, 3:] == 0)  # First bag padded from index 3

    def test_collate_single_bag(self):
        """Should handle single bag in batch."""
        bag = [torch.randn(3, 224, 224) for _ in range(4)]
        labels = torch.tensor([1.0, 1.0, 0.0])
        patch_labels_nab = [1, 1, 0, 0]
        patch_labels_leu = [1, 0, 1, 0]
        patch_labels_clue = [0, 0, 0, 0]

        batch = [(bag, labels, "img1", patch_labels_nab, patch_labels_leu, patch_labels_clue)]

        bags, labels_out, image_ids, bag_sizes = collate_bags(batch)

        assert bags.shape == (1, 4, 3, 224, 224)
        assert labels_out.shape == (1, 3)
        assert len(image_ids) == 1
        assert bag_sizes.tolist() == [4]
    
    def test_collate_with_patch_dropout_updates_labels(self):
        """Should update labels when patch dropout removes all positive patches."""
        # Create a bag where all positive patches might be dropped
        bag = [torch.randn(3, 224, 224) for _ in range(4)]
        labels = torch.tensor([1.0, 1.0, 1.0])
        patch_labels_nab = [1, 0, 0, 0]  # Only 1 positive patch for nablonki
        patch_labels_leu = [1, 0, 0, 0]  # Only 1 positive patch for leukocyty
        patch_labels_clue = [1, 0, 0, 0]  # Only 1 positive patch for cluecells

        batch = [(bag, labels, "img1", patch_labels_nab, patch_labels_leu, patch_labels_clue)]

        # With high dropout, we might drop the positive patch
        # Run multiple times to catch the case where positive patch is dropped
        label_changed = False
        for _ in range(50):
            bags, labels_out, image_ids, bag_sizes = collate_bags(batch, patch_dropout=0.5)
            # If the positive patch was dropped, label should be 0
            if labels_out[0, 0].item() == 0.0 or labels_out[0, 1].item() == 0.0 or labels_out[0, 2].item() == 0.0:
                label_changed = True
                break
        
        # Should have seen at least one case where label was updated
        assert label_changed, "Patch dropout should occasionally drop positive patches and update labels"


# ============================================================================
# Tests for AttentionPooling
# ============================================================================


class TestAttentionPooling:
    def test_forward_no_mask(self):
        """Should compute attention pooling without mask."""
        attention = AttentionPooling(feature_dim=512, attention_dim=128)

        # Create dummy features: (batch_size=2, num_instances=10, feature_dim=512)
        features = torch.randn(2, 10, 512)

        pooled, weights = attention(features)

        # Check output shapes
        assert pooled.shape == (2, 512)
        assert weights.shape == (2, 10)

        # Attention weights should sum to 1
        assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-6)

    def test_forward_with_mask(self):
        """Should apply mask correctly in attention computation."""
        attention = AttentionPooling(feature_dim=512, attention_dim=128)

        # Create dummy features
        features = torch.randn(2, 10, 512)

        # Create mask: first bag has 5 valid, second has 7 valid
        mask = torch.zeros(2, 10, dtype=torch.bool)
        mask[0, :5] = True
        mask[1, :7] = True

        pooled, weights = attention(features, mask)

        # Check output shapes
        assert pooled.shape == (2, 512)
        assert weights.shape == (2, 10)

        # Masked positions should have zero weight
        assert torch.all(weights[0, 5:] == 0)
        assert torch.all(weights[1, 7:] == 0)

        # Valid positions should sum to 1
        assert torch.allclose(weights[0, :5].sum(), torch.tensor(1.0), atol=1e-6)
        assert torch.allclose(weights[1, :7].sum(), torch.tensor(1.0), atol=1e-6)


# ============================================================================
# Tests for MILAttentionClassifier
# ============================================================================


class TestMILAttentionClassifier:
    def test_model_initialization(self):
        """Should initialize model with correct architecture."""
        model = MILAttentionClassifier(
            learning_rate=1e-4, attention_dim=128, freeze_backbone=False
        )

        # Check that model has expected components
        assert hasattr(model, "feature_extractor")
        assert hasattr(model, "attention_nablonki")
        assert hasattr(model, "attention_leukocyty")
        assert hasattr(model, "attention_cluecells")
        assert hasattr(model, "classifier_nablonki")
        assert hasattr(model, "classifier_leukocyty")
        assert hasattr(model, "classifier_cluecells")

    def test_forward_pass(self):
        """Should perform forward pass correctly."""
        model = MILAttentionClassifier()

        # Create dummy batch: 2 bags with 5 and 3 patches
        bags = torch.randn(2, 5, 3, 224, 224)
        bag_sizes = torch.tensor([5, 3])

        # Forward pass
        logits, attention_weights = model(bags, bag_sizes)

        # Check output shapes
        assert logits.shape == (2, 3)  # (batch_size, 3 labels)
        assert "nablonki" in attention_weights
        assert "leukocyty" in attention_weights
        assert "cluecells" in attention_weights
        assert attention_weights["nablonki"].shape == (2, 5)
        assert attention_weights["leukocyty"].shape == (2, 5)
        assert attention_weights["cluecells"].shape == (2, 5)

    def test_training_step(self):
        """Should perform training step without errors."""
        model = MILAttentionClassifier()

        # Create dummy batch
        bags = torch.randn(2, 4, 3, 224, 224)
        labels = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        image_ids = ["img1", "img2"]
        bag_sizes = torch.tensor([4, 3])

        batch = (bags, labels, image_ids, bag_sizes)

        # Training step
        loss = model.training_step(batch, 0)

        # Check that loss is a scalar tensor
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_validation_step(self):
        """Should perform validation step and store predictions."""
        model = MILAttentionClassifier()

        # Create dummy batch
        bags = torch.randn(2, 4, 3, 224, 224)
        labels = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        image_ids = ["img1", "img2"]
        bag_sizes = torch.tensor([4, 3])

        batch = (bags, labels, image_ids, bag_sizes)

        # Validation step
        loss = model.validation_step(batch, 0)

        # Check that predictions are stored
        assert len(model.val_predictions) == 2
        assert len(model.val_labels) == 2
        assert len(model.val_image_ids) == 2
        assert len(model.val_attention_weights_nablonki) == 2
        assert len(model.val_attention_weights_leukocyty) == 2
        assert len(model.val_attention_weights_cluecells) == 2

        # Check loss
        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0


# ============================================================================
# Tests for create_data_splits
# ============================================================================


class TestCreateDataSplits:
    def test_creates_train_val_splits(self, sample_patches_dir: Path):
        """Should create non-overlapping train/val splits."""
        cluecells_file = sample_patches_dir.parent / "cluecells.txt"
        dataset = BagDataset(sample_patches_dir, cluecells_file=cluecells_file)

        train_dataset, val_dataset = create_data_splits(dataset, fold_idx=0, n_splits=2)

        # Should have samples in both sets
        assert len(train_dataset) > 0
        assert len(val_dataset) > 0

        # Total should equal original
        assert len(train_dataset) + len(val_dataset) == len(dataset)

    def test_no_overlap_between_splits(self, sample_patches_dir: Path):
        """Should have no overlap between train and val sets."""
        cluecells_file = sample_patches_dir.parent / "cluecells.txt"
        dataset = BagDataset(sample_patches_dir, cluecells_file=cluecells_file)

        train_dataset, val_dataset = create_data_splits(dataset, fold_idx=0, n_splits=2)

        # Check no overlap in indices
        train_indices = set(train_dataset.indices)
        val_indices = set(val_dataset.indices)

        assert len(train_indices & val_indices) == 0

    def test_different_folds_give_different_splits(self, sample_patches_dir: Path):
        """Different fold indices should give different splits."""
        cluecells_file = sample_patches_dir.parent / "cluecells.txt"
        dataset = BagDataset(sample_patches_dir, cluecells_file=cluecells_file)

        train_0, val_0 = create_data_splits(dataset, fold_idx=0, n_splits=2)
        train_1, val_1 = create_data_splits(dataset, fold_idx=1, n_splits=2)

        # Validation sets should be different
        val_0_indices = set(val_0.indices)
        val_1_indices = set(val_1.indices)

        assert val_0_indices != val_1_indices


# ============================================================================
# Integration Tests
# ============================================================================


class TestIntegration:
    def test_end_to_end_single_batch(self, sample_patches_dir: Path):
        """Test full pipeline with a single training batch."""
        import torchvision.transforms as transforms

        # Create dataset with transform
        transform = transforms.Compose(
            [transforms.Resize((224, 224)), transforms.ToTensor()]
        )

        cluecells_file = sample_patches_dir.parent / "cluecells.txt"
        dataset = BagDataset(sample_patches_dir, transform=transform, cluecells_file=cluecells_file)

        # Create splits
        train_dataset, val_dataset = create_data_splits(dataset, fold_idx=0, n_splits=2)

        # Create data loaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=2, shuffle=False, collate_fn=collate_bags
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=2, shuffle=False, collate_fn=collate_bags
        )

        # Create model
        model = MILAttentionClassifier(learning_rate=1e-4)

        # Get one batch
        train_batch = next(iter(train_loader))

        # Training step
        loss = model.training_step(train_batch, 0)
        assert loss.item() > 0

        # Validation batch
        if len(val_loader) > 0:
            val_batch = next(iter(val_loader))
            val_loss = model.validation_step(val_batch, 0)
            assert val_loss.item() > 0
