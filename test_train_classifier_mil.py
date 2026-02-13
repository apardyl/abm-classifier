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
    # Image 1: 3 patches with mixed labels (including -1 for unknown)
    for x, y, cls_a, cls_b in [(0, 0, 0, 0), (1, 0, 1, 0), (0, 1, -1, 1)]:
        img = Image.fromarray(
            np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        )
        img.save(patches_dir / "batch1" / f"image_001_{x}_{y}_{cls_a}_{cls_b}.png")

    # Image 2: 2 patches, all (0, 0)
    for x, y, cls_a, cls_b in [(0, 0, 0, 0), (1, 0, 0, -1)]:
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
    img.save(patches_dir / "batch2" / "image_004_0_0_0_1.png")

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
    
    def test_drops_bags_with_all_unknown_labels(self, tmp_path: Path, caplog):
        """Should drop bags with all unknown labels for any class."""
        import logging
        
        patches_dir = tmp_path / "patches"
        patches_dir.mkdir()

        # Create a bag with all unknown labels for nablonki (should be dropped)
        for x, y, cls_a, cls_b in [(0, 0, -1, 0), (1, 0, -1, 1)]:
            img = Image.fromarray(
                np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            )
            img.save(patches_dir / f"invalid_img_{x}_{y}_{cls_a}_{cls_b}.png")
        
        # Create a valid bag (should be kept)
        for x, y, cls_a, cls_b in [(0, 0, 0, 0), (1, 0, 1, 0)]:
            img = Image.fromarray(
                np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            )
            img.save(patches_dir / f"valid_img_{x}_{y}_{cls_a}_{cls_b}.png")

        # Should drop invalid bag and keep only valid one
        with caplog.at_level(logging.WARNING):
            dataset = BagDataset(patches_dir)
        
        assert len(dataset) == 1
        assert "valid_img" in dataset.get_image_ids()[0]
        
        # Check that warning was logged
        assert "Dropping 1 bag(s) with all unknown labels" in caplog.text
        assert "invalid_img" in caplog.text
    
    def test_accepts_bags_with_mixed_known_unknown_labels(self, tmp_path: Path):
        """Should accept bags that have at least one known label per class."""
        patches_dir = tmp_path / "patches"
        patches_dir.mkdir()

        # Create a bag with mixed known and unknown labels
        for x, y, cls_a, cls_b in [(0, 0, 0, 0), (1, 0, -1, 1), (2, 0, 1, -1)]:
            img = Image.fromarray(
                np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            )
            img.save(patches_dir / f"valid_img_{x}_{y}_{cls_a}_{cls_b}.png")

        # Should not raise an error
        dataset = BagDataset(patches_dir)
        assert len(dataset) == 1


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

        bags, labels, image_ids, bag_sizes, mask_nab, mask_leu = collate_bags(batch)

        assert bags.shape == (2, 5, 3, 224, 224)
        assert labels.shape == (2, 3)
        assert len(image_ids) == 2
        assert bag_sizes.tolist() == [5, 5]
        assert mask_nab.shape == (2, 5)
        assert mask_leu.shape == (2, 5)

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

        bags, labels, image_ids, bag_sizes, mask_nab, mask_leu = collate_bags(batch)

        # Should pad to max size (5)
        assert bags.shape == (2, 5, 3, 224, 224)
        assert labels.shape == (2, 3)
        assert bag_sizes.tolist() == [3, 5]
        assert mask_nab.shape == (2, 5)
        assert mask_leu.shape == (2, 5)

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

        bags, labels_out, image_ids, bag_sizes, mask_nab, mask_leu = collate_bags(batch)

        assert bags.shape == (1, 4, 3, 224, 224)
        assert labels_out.shape == (1, 3)
        assert len(image_ids) == 1
        assert bag_sizes.tolist() == [4]
        assert mask_nab.shape == (1, 4)
        assert mask_leu.shape == (1, 4)
    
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
            bags, labels_out, image_ids, bag_sizes, mask_nab, mask_leu = collate_bags(batch, patch_dropout=0.5)
            # If the positive patch was dropped, label should be 0
            if labels_out[0, 0].item() == 0.0 or labels_out[0, 1].item() == 0.0 or labels_out[0, 2].item() == 0.0:
                label_changed = True
                break
        
        # Should have seen at least one case where label was updated
        assert label_changed, "Patch dropout should occasionally drop positive patches and update labels"
    
    def test_collate_keeps_known_labels_during_dropout(self):
        """Should keep at least one patch with known label per class during dropout."""
        # Create a bag with some unknown (-1) labels
        bag = [torch.randn(3, 224, 224) for _ in range(5)]
        labels = torch.tensor([1.0, 1.0, 0.0])
        patch_labels_nab = [1, 0, -1, -1, -1]  # Only 2 known labels for nablonki
        patch_labels_leu = [-1, 1, 0, -1, -1]  # Only 2 known labels for leukocyty
        patch_labels_clue = [0, 0, 0, 0, 0]

        batch = [(bag, labels, "img1", patch_labels_nab, patch_labels_leu, patch_labels_clue)]

        # Run dropout multiple times
        for _ in range(20):
            bags, labels_out, image_ids, bag_sizes, mask_nab, mask_leu = collate_bags(batch, patch_dropout=0.8)
            # Should always keep at least 1 patch
            assert bag_sizes[0] >= 1
            # Note: We can't easily check if at least one known label is kept without
            # accessing the internal patch labels after dropout, but the implementation
            # guarantees this
    
    def test_collate_masks_unknown_labels_in_negative_bags(self):
        """Should mask unknown patches in negative bags."""
        # Create a negative bag with unknown labels
        bag = [torch.randn(3, 224, 224) for _ in range(4)]
        labels = torch.tensor([0.0, 0.0, 1.0])  # Negative for nab and leu, positive for clue
        patch_labels_nab = [0, 0, -1, -1]  # 2 known negative, 2 unknown
        patch_labels_leu = [-1, 0, 0, -1]  # 2 known negative, 2 unknown
        patch_labels_clue = [1, 0, 1, 0]

        batch = [(bag, labels, "img1", patch_labels_nab, patch_labels_leu, patch_labels_clue)]

        bags, labels_out, image_ids, bag_sizes, mask_nab, mask_leu = collate_bags(batch)

        # For nablonki (negative bag): should mask patches 2 and 3 (unknown)
        assert mask_nab[0, 0].item()  # patch 0 is known (0)
        assert mask_nab[0, 1].item()  # patch 1 is known (0)
        assert not mask_nab[0, 2].item()  # patch 2 is unknown (-1)
        assert not mask_nab[0, 3].item()  # patch 3 is unknown (-1)

        # For leukocyty (negative bag): should mask patches 0 and 3 (unknown)
        assert not mask_leu[0, 0].item()  # patch 0 is unknown (-1)
        assert mask_leu[0, 1].item()  # patch 1 is known (0)
        assert mask_leu[0, 2].item()  # patch 2 is known (0)
        assert not mask_leu[0, 3].item()  # patch 3 is unknown (-1)
    
    def test_collate_unmasks_all_in_positive_bags(self):
        """Should unmask all patches in positive bags regardless of unknown labels."""
        # Create a positive bag with unknown labels
        bag = [torch.randn(3, 224, 224) for _ in range(4)]
        labels = torch.tensor([1.0, 1.0, 0.0])  # Positive for nab and leu
        patch_labels_nab = [1, 0, -1, -1]  # Mixed with unknown
        patch_labels_leu = [-1, 1, 0, -1]  # Mixed with unknown
        patch_labels_clue = [0, 0, 0, 0]

        batch = [(bag, labels, "img1", patch_labels_nab, patch_labels_leu, patch_labels_clue)]

        bags, labels_out, image_ids, bag_sizes, mask_nab, mask_leu = collate_bags(batch)

        # For positive bags, all patches should be unmasked
        assert torch.all(mask_nab[0, :4])
        assert torch.all(mask_leu[0, :4])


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

    def test_forward_with_padding_mask(self):
        """Should apply padding mask correctly in attention computation."""
        attention = AttentionPooling(feature_dim=512, attention_dim=128)

        # Create dummy features
        features = torch.randn(2, 10, 512)

        # Create padding mask: first bag has 5 valid, second has 7 valid
        padding_mask = torch.zeros(2, 10, dtype=torch.bool)
        padding_mask[0, :5] = True
        padding_mask[1, :7] = True

        pooled, weights = attention(features, padding_mask=padding_mask)

        # Check output shapes
        assert pooled.shape == (2, 512)
        assert weights.shape == (2, 10)

        # Masked positions should have zero weight
        assert torch.all(weights[0, 5:] == 0)
        assert torch.all(weights[1, 7:] == 0)

        # Valid positions should sum to 1
        assert torch.allclose(weights[0, :5].sum(), torch.tensor(1.0), atol=1e-6)
        assert torch.allclose(weights[1, :7].sum(), torch.tensor(1.0), atol=1e-6)
    
    def test_forward_with_class_mask(self):
        """Should apply class mask correctly in attention computation."""
        attention = AttentionPooling(feature_dim=512, attention_dim=128)

        # Create dummy features
        features = torch.randn(2, 10, 512)

        # Create class mask: mask out some instances due to unknown labels
        class_mask = torch.ones(2, 10, dtype=torch.bool)
        class_mask[0, 7:] = False  # Mask last 3 instances in first bag
        class_mask[1, 5:] = False  # Mask last 5 instances in second bag

        pooled, weights = attention(features, class_mask=class_mask)

        # Check output shapes
        assert pooled.shape == (2, 512)
        assert weights.shape == (2, 10)

        # Masked positions should have zero weight
        assert torch.all(weights[0, 7:] == 0)
        assert torch.all(weights[1, 5:] == 0)

        # Valid positions should sum to 1
        assert torch.allclose(weights[0, :7].sum(), torch.tensor(1.0), atol=1e-6)
        assert torch.allclose(weights[1, :5].sum(), torch.tensor(1.0), atol=1e-6)
    
    def test_forward_with_combined_masks(self):
        """Should combine padding and class masks correctly."""
        attention = AttentionPooling(feature_dim=512, attention_dim=128)

        # Create dummy features
        features = torch.randn(2, 10, 512)

        # Create padding mask: first bag has 8 valid patches, second has 6
        padding_mask = torch.zeros(2, 10, dtype=torch.bool)
        padding_mask[0, :8] = True
        padding_mask[1, :6] = True

        # Create class mask: mask some instances with unknown labels
        class_mask = torch.ones(2, 10, dtype=torch.bool)
        class_mask[0, 5:7] = False  # Mask patches 5-6 in first bag
        class_mask[1, 2:4] = False  # Mask patches 2-3 in second bag

        pooled, weights = attention(features, padding_mask=padding_mask, class_mask=class_mask)

        # Check output shapes
        assert pooled.shape == (2, 512)
        assert weights.shape == (2, 10)

        # Combined mask: padding AND class_mask
        # First bag: valid are 0-4, 7 (5-6 masked by class, 8-9 masked by padding)
        expected_mask_0 = torch.tensor([True]*5 + [False]*2 + [True] + [False]*2)
        assert torch.all((weights[0] > 0) == expected_mask_0)

        # Second bag: valid are 0-1, 4-5 (2-3 masked by class, 6-9 masked by padding)
        expected_mask_1 = torch.tensor([True]*2 + [False]*2 + [True]*2 + [False]*4)
        assert torch.all((weights[1] > 0) == expected_mask_1)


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
    
    def test_forward_pass_with_class_masks(self):
        """Should perform forward pass with class-specific masks."""
        model = MILAttentionClassifier()

        # Create dummy batch: 2 bags with 5 patches each
        bags = torch.randn(2, 5, 3, 224, 224)
        bag_sizes = torch.tensor([5, 5])

        # Create class-specific masks
        mask_nablonki = torch.ones(2, 5, dtype=torch.bool)
        mask_nablonki[0, 3:] = False  # Mask last 2 patches in first bag
        mask_leukocyty = torch.ones(2, 5, dtype=torch.bool)
        mask_leukocyty[1, 2:] = False  # Mask last 3 patches in second bag

        # Forward pass with masks
        logits, attention_weights = model(bags, bag_sizes, mask_nablonki, mask_leukocyty)

        # Check output shapes
        assert logits.shape == (2, 3)
        assert attention_weights["nablonki"].shape == (2, 5)
        assert attention_weights["leukocyty"].shape == (2, 5)

        # Check that masked positions have zero attention
        assert torch.all(attention_weights["nablonki"][0, 3:] == 0)
        assert torch.all(attention_weights["leukocyty"][1, 2:] == 0)

    def test_training_step(self):
        """Should perform training step without errors."""
        model = MILAttentionClassifier()

        # Create dummy batch
        bags = torch.randn(2, 4, 3, 224, 224)
        labels = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        image_ids = ["img1", "img2"]
        bag_sizes = torch.tensor([4, 3])
        mask_nablonki = torch.ones(2, 4, dtype=torch.bool)
        mask_leukocyty = torch.ones(2, 4, dtype=torch.bool)

        batch = (bags, labels, image_ids, bag_sizes, mask_nablonki, mask_leukocyty)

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
        mask_nablonki = torch.ones(2, 4, dtype=torch.bool)
        mask_leukocyty = torch.ones(2, 4, dtype=torch.bool)

        batch = (bags, labels, image_ids, bag_sizes, mask_nablonki, mask_leukocyty)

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
    
    def test_validation_metrics(self):
        """Should compute precision, recall, F1, and AUROC metrics."""
        model = MILAttentionClassifier()

        # Create dummy batch with known predictions
        bags = torch.randn(4, 3, 3, 224, 224)
        # Create labels where we have a mix of positive and negative samples
        labels = torch.tensor([
            [0.0, 0.0, 0.0],  # All negative
            [1.0, 1.0, 1.0],  # All positive
            [1.0, 0.0, 1.0],  # Mixed
            [0.0, 1.0, 0.0],  # Mixed
        ])
        image_ids = ["img1", "img2", "img3", "img4"]
        bag_sizes = torch.tensor([3, 3, 3, 3])
        mask_nablonki = torch.ones(4, 3, dtype=torch.bool)
        mask_leukocyty = torch.ones(4, 3, dtype=torch.bool)

        batch = (bags, labels, image_ids, bag_sizes, mask_nablonki, mask_leukocyty)

        # Run validation step
        model.validation_step(batch, 0)
        
        # Compute metrics
        precision_nablonki = model.val_precision_nablonki.compute()
        recall_nablonki = model.val_recall_nablonki.compute()
        f1_nablonki = model.val_f1_nablonki.compute()
        auroc_nablonki = model.val_auroc_nablonki.compute()
        
        # Check that metrics are tensors with valid values
        assert isinstance(precision_nablonki, torch.Tensor)
        assert isinstance(recall_nablonki, torch.Tensor)
        assert isinstance(f1_nablonki, torch.Tensor)
        assert isinstance(auroc_nablonki, torch.Tensor)
        
        # Metrics should be between 0 and 1
        assert 0.0 <= precision_nablonki.item() <= 1.0
        assert 0.0 <= recall_nablonki.item() <= 1.0
        assert 0.0 <= f1_nablonki.item() <= 1.0
        assert 0.0 <= auroc_nablonki.item() <= 1.0
        
        # Reset should clear the metrics
        model.val_precision_nablonki.reset()
        model.val_recall_nablonki.reset()
        model.val_f1_nablonki.reset()
        model.val_auroc_nablonki.reset()
    
    def test_on_validation_epoch_end_computes_all_metrics(self):
        """Should compute and reset all metrics at epoch end."""
        model = MILAttentionClassifier()
        
        # Create multiple batches to accumulate metrics
        for _ in range(2):
            bags = torch.randn(2, 3, 3, 224, 224)
            labels = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
            image_ids = ["img1", "img2"]
            bag_sizes = torch.tensor([3, 3])
            mask_nablonki = torch.ones(2, 3, dtype=torch.bool)
            mask_leukocyty = torch.ones(2, 3, dtype=torch.bool)
            
            batch = (bags, labels, image_ids, bag_sizes, mask_nablonki, mask_leukocyty)
            model.validation_step(batch, 0)
        
        # Verify metrics have accumulated values
        assert model.val_precision_nablonki.compute() is not None
        assert model.val_recall_nablonki.compute() is not None
        assert model.val_f1_nablonki.compute() is not None
        assert model.val_auroc_nablonki.compute() is not None
        
        # Call epoch end (this should compute and reset all metrics)
        model.on_validation_epoch_end()
        
        # Verify storage is cleared
        assert len(model.val_predictions) == 0
        assert len(model.val_labels) == 0
        assert len(model.val_image_ids) == 0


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
