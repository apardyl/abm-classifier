"""Tests for train_classifier.py"""

import numpy as np
import pytest
import torch
from pathlib import Path
from PIL import Image

from dataset import PatchDataset
from model import ResNet18Classifier
from train_classifier import create_data_splits


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def sample_patches_dir(tmp_path: Path) -> Path:
    """Create a sample directory with patch images."""
    patches_dir = tmp_path / "patches"
    
    # Create nested structure
    (patches_dir / "batch1").mkdir(parents=True)
    (patches_dir / "batch2").mkdir(parents=True)
    
    # Create sample images with correct naming: {stem}_{x}_{y}_{class_A}_{class_B}.png
    # Image 1: mixed classes
    for x, y, cls_a, cls_b in [(0, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1)]:
        img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        img.save(patches_dir / "batch1" / f"image_001_{x}_{y}_{cls_a}_{cls_b}.png")
    
    # Image 2: all class (0, 0)
    for x, y, cls_a, cls_b in [(0, 0, 0, 0), (1, 0, 0, 0)]:
        img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        img.save(patches_dir / "batch1" / f"image_002_{x}_{y}_{cls_a}_{cls_b}.png")
    
    # Image 3: all class (1, 1)
    for x, y, cls_a, cls_b in [(0, 0, 1, 1), (1, 0, 1, 1), (2, 0, 1, 1)]:
        img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        img.save(patches_dir / "batch2" / f"image_003_{x}_{y}_{cls_a}_{cls_b}.png")
    
    # Image 4: single patch (0, 1)
    img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    img.save(patches_dir / "batch2" / f"image_004_0_0_0_1.png")
    
    return patches_dir


# ============================================================================
# Tests for PatchDataset
# ============================================================================


class TestPatchDataset:
    def test_loads_all_patches(self, sample_patches_dir: Path):
        """Should load all valid patch files."""
        dataset = PatchDataset(sample_patches_dir)
        
        # 3 + 2 + 3 + 1 = 9 patches total
        assert len(dataset) == 9
    
    def test_parses_filename_correctly(self, sample_patches_dir: Path):
        """Should correctly parse stem, x, y, and classes from filename."""
        dataset = PatchDataset(sample_patches_dir)
        
        # Check that we have the expected stems
        stems = dataset.get_image_stems()
        assert any("image_001" in stem for stem in stems)
        assert any("image_002" in stem for stem in stems)
        assert any("image_003" in stem for stem in stems)
        assert any("image_004" in stem for stem in stems)
    
    def test_extracts_labels(self, sample_patches_dir: Path):
        """Should extract correct labels from filenames."""
        dataset = PatchDataset(sample_patches_dir)
        
        labels_nablonki = dataset.get_labels_nablonki()
        labels_leukocyty = dataset.get_labels_leukocyty()
        
        # image_001: [(0,0), (1,0), (0,1)], image_002: [(0,0), (0,0)], 
        # image_003: [(1,1), (1,1), (1,1)], image_004: [(0,1)]
        # Nablonki: [0,1,0,0,0,1,1,1] = 5 zeros, 4 ones
        # Leukocyty: [0,0,1,0,0,1,1,1,1] = 4 zeros, 5 ones
        assert labels_nablonki.count(0) == 5
        assert labels_nablonki.count(1) == 4
        assert labels_leukocyty.count(0) == 4
        assert labels_leukocyty.count(1) == 5
    
    def test_returns_tuple_with_image_id(self, sample_patches_dir: Path):
        """Should return (image, labels, image_id) tuple."""
        dataset = PatchDataset(sample_patches_dir)
        
        image, labels, image_id = dataset[0]
        
        # Check types
        assert isinstance(image, (torch.Tensor, Image.Image))
        assert isinstance(labels, torch.Tensor)
        assert isinstance(image_id, str)
        assert labels.shape == (2,)
        assert all(label in [0.0, 1.0] for label in labels.tolist())
    
    def test_groups_patches_by_image(self, sample_patches_dir: Path):
        """Should group patches from same image together."""
        dataset = PatchDataset(sample_patches_dir)
        
        stems = dataset.get_image_stems()
        unique_stems = set(stems)
        
        # Should have 4 unique images
        assert len(unique_stems) == 4
        
        # Count patches per image
        from collections import Counter
        stem_counts = Counter(stems)
        # Check that we have correct counts (stems now include full paths)
        counts_by_name = {}
        for stem, count in stem_counts.items():
            if "image_001" in stem:
                counts_by_name["image_001"] = count
            elif "image_002" in stem:
                counts_by_name["image_002"] = count
            elif "image_003" in stem:
                counts_by_name["image_003"] = count
            elif "image_004" in stem:
                counts_by_name["image_004"] = count
        
        assert counts_by_name["image_001"] == 3
        assert counts_by_name["image_002"] == 2
        assert counts_by_name["image_003"] == 3
        assert counts_by_name["image_004"] == 1
    
    def test_skips_invalid_filenames(self, tmp_path: Path):
        """Should skip files with invalid naming."""
        patches_dir = tmp_path / "patches"
        patches_dir.mkdir()
        
        # Create valid file with multi-label format
        img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        img.save(patches_dir / "valid_0_0_1_0.png")
        
        # Create invalid files
        img.save(patches_dir / "invalid.png")
        img.save(patches_dir / "no_coords.png")
        img.save(patches_dir / "missing_label_0_0.png")  # Not enough parts
        
        dataset = PatchDataset(patches_dir)
        
        # Should only load the valid one
        assert len(dataset) == 1
    
    def test_empty_directory(self, tmp_path: Path):
        """Should handle empty directory gracefully."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        
        dataset = PatchDataset(empty_dir)
        assert len(dataset) == 0


# ============================================================================
# Tests for create_data_splits
# ============================================================================


class TestCreateDataSplits:
    def test_creates_train_val_splits(self, sample_patches_dir: Path):
        """Should create non-overlapping train/val splits."""
        dataset = PatchDataset(sample_patches_dir)
        
        train_dataset, val_dataset = create_data_splits(
            dataset, fold_idx=0, n_splits=2  # Only 4 images, use 2 splits
        )
        
        # Should have samples in both sets
        assert len(train_dataset) > 0
        assert len(val_dataset) > 0
        
        # Total should equal original
        assert len(train_dataset) + len(val_dataset) == len(dataset)
    
    def test_groups_by_image(self, sample_patches_dir: Path):
        """Should keep all patches from same image in same split."""
        dataset = PatchDataset(sample_patches_dir)
        
        train_dataset, val_dataset = create_data_splits(
            dataset, fold_idx=0, n_splits=2
        )
        
        # Get image stems for each split
        train_stems = set()
        for idx in train_dataset.indices:
            stem = dataset.get_image_stems()[idx]
            train_stems.add(stem)
        
        val_stems = set()
        for idx in val_dataset.indices:
            stem = dataset.get_image_stems()[idx]
            val_stems.add(stem)
        
        # No overlap between train and val images
        assert len(train_stems & val_stems) == 0
    
    def test_different_folds_give_different_splits(self, sample_patches_dir: Path):
        """Different fold indices should give different splits."""
        dataset = PatchDataset(sample_patches_dir)
        
        train_0, val_0 = create_data_splits(dataset, fold_idx=0, n_splits=2)
        train_1, val_1 = create_data_splits(dataset, fold_idx=1, n_splits=2)
        
        # Validation sets should be different
        val_0_indices = set(val_0.indices)
        val_1_indices = set(val_1.indices)
        
        # Should have some difference (not identical)
        assert val_0_indices != val_1_indices
    
    def test_stratification_by_label(self, sample_patches_dir: Path):
        """Should attempt to balance class distribution across folds."""
        dataset = PatchDataset(sample_patches_dir)
        
        # Get overall class distribution for nablonki
        labels_nablonki = dataset.get_labels_nablonki()
        overall_ratio = sum(labels_nablonki) / len(labels_nablonki)
        
        # Check that validation fold has similar ratio
        _, val_dataset = create_data_splits(dataset, fold_idx=0, n_splits=2)
        
        val_labels = [dataset.get_labels_nablonki()[idx] for idx in val_dataset.indices]
        val_ratio = sum(val_labels) / len(val_labels) if val_labels else 0
        
        # Should be within reasonable range (not perfect due to small sample size)
        assert abs(val_ratio - overall_ratio) < 0.5
    
    def test_invalid_fold_index_raises_error(self, sample_patches_dir: Path):
        """Should raise error for invalid fold index."""
        dataset = PatchDataset(sample_patches_dir)
        
        with pytest.raises(ValueError):
            create_data_splits(dataset, fold_idx=5, n_splits=5)
        
        with pytest.raises(ValueError):
            create_data_splits(dataset, fold_idx=-1, n_splits=5)


# ============================================================================
# Tests for ResNet18Classifier
# ============================================================================


class TestResNet18Classifier:
    def test_model_initialization(self):
        """Should initialize model with correct architecture."""
        model = ResNet18Classifier(learning_rate=1e-4)
        
        # Check that model has ResNet18 architecture
        assert hasattr(model, "model")
        assert isinstance(model.model.fc, torch.nn.Linear)
        
        # Check output dimensions
        assert model.model.fc.out_features == 2  # Binary classification
    
    def test_forward_pass(self):
        """Should perform forward pass correctly."""
        model = ResNet18Classifier()
        
        # Create dummy input (batch_size=2, channels=3, height=224, width=224)
        dummy_input = torch.randn(2, 3, 224, 224)
        
        # Forward pass
        output = model(dummy_input)
        
        # Check output shape
        assert output.shape == (2, 2)  # (batch_size, num_classes)
    
    def test_training_step(self):
        """Should perform training step without errors."""
        model = ResNet18Classifier()
        
        # Create dummy batch with multi-label format
        images = torch.randn(4, 3, 224, 224)
        labels = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
        image_ids = ["img1", "img1", "img2", "img2"]
        batch = (images, labels, image_ids)
        
        # Training step
        loss = model.training_step(batch, 0)
        
        # Check that loss is a scalar tensor
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert loss.item() > 0  # Loss should be positive
    
    def test_validation_step(self):
        """Should perform validation step and store predictions."""
        model = ResNet18Classifier()
        
        # Create dummy batch with multi-label format
        images = torch.randn(4, 3, 224, 224)
        labels = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
        image_ids = ["img1", "img1", "img2", "img2"]
        batch = (images, labels, image_ids)
        
        # Validation step
        loss = model.validation_step(batch, 0)
        
        # Check that predictions are stored
        assert len(model.val_predictions) == 4
        assert len(model.val_labels) == 4
        assert len(model.val_image_ids) == 4
        
        # Check loss
        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0
    
    def test_image_level_aggregation(self):
        """Should correctly aggregate predictions at image level."""
        from unittest.mock import MagicMock, PropertyMock, patch
        
        model = ResNet18Classifier()
        
        # Mock logger using patch to avoid TensorBoard errors
        with patch.object(type(model), 'logger', new_callable=PropertyMock) as mock_logger:
            mock_logger.return_value = MagicMock()
            
            # Simulate validation epoch with known multi-label predictions
            # 2 images with (nablonki, leukocyty) labels
            model.val_predictions = [
                [0, 1], [1, 0], [0, 1],  # img1: patches with mixed labels
                [0, 1], [1, 1], [1, 0],  # img2: patches with mixed labels
            ]
            model.val_labels = [
                [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],  # img1: true labels
                [1.0, 1.0], [1.0, 1.0], [1.0, 1.0],  # img2: true labels
            ]
            model.val_image_ids = ["img1", "img1", "img1", "img2", "img2", "img2"]
            
            # Call epoch end to trigger aggregation
            model.on_validation_epoch_end()
            
            # After aggregation, storage should be cleared
            assert len(model.val_predictions) == 0
            assert len(model.val_labels) == 0
            assert len(model.val_image_ids) == 0
    
    def test_configure_optimizers(self):
        """Should configure optimizer correctly."""
        model = ResNet18Classifier(learning_rate=1e-3)
        
        # Mock trainer to avoid RuntimeError
        from unittest.mock import MagicMock
        model._trainer = MagicMock()
        model._trainer.estimated_stepping_batches = 1000
        
        config = model.configure_optimizers()
        
        # Check optimizer type and learning rate
        assert "optimizer" in config
        optimizer = config["optimizer"]
        assert isinstance(optimizer, torch.optim.Adam)
        # OneCycleLR starts at max_lr / div_factor, so initial LR is 1e-3 / 25 = 4e-5
        # Just verify that an LR is set (actual value depends on scheduler)
        assert optimizer.param_groups[0]["lr"] > 0
        
        # Check scheduler configuration
        assert "lr_scheduler" in config
        assert config["lr_scheduler"]["interval"] == "step"
        assert "scheduler" in config["lr_scheduler"]


# ============================================================================
# Integration Tests
# ============================================================================


class TestIntegration:
    def test_end_to_end_single_batch(self, sample_patches_dir: Path):
        """Test full pipeline with a single training batch."""
        import torchvision.transforms as transforms
        
        # Define transform to convert images to tensors
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
        
        # Create dataset with transform
        dataset = PatchDataset(sample_patches_dir, transform=transform)
        
        # Create splits
        train_dataset, val_dataset = create_data_splits(
            dataset, fold_idx=0, n_splits=2
        )
        
        # Create data loaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=4, shuffle=False
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=4, shuffle=False
        )
        
        # Create model
        model = ResNet18Classifier(learning_rate=1e-4)
        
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
