# MIL Augmentation Guide for Reducing Overfitting

## Overview
Added multiple augmentation strategies specifically designed for Multiple Instance Learning on histology patches.

## What's New

### 1. **Stronger Patch-Level Augmentations** (in `train_classifier_mil.py`)

#### Added Augmentations:
- **Gaussian Blur** (30% probability): Simulates focus variations
  - Kernel size: 3, sigma: 0.1-2.0
- **Random Erasing** (20% probability): Forces model to use multiple regions
  - Scale: 2-15% of patch area
  - Ratio: 0.3-3.3 aspect ratio

#### Enhanced Augmentations:
- **ColorJitter**: Increased from (0.1, 0.1, 0.1, 0.01) to **(0.2, 0.2, 0.2, 0.02)**
  - Better robustness to staining variations

### 2. **Bag-Level Patch Dropout** (NEW in `collate_mil.py`)
- Randomly drops patches from bags during training
- MIL-specific: Forces attention mechanism to be robust to missing patches
- Always keeps at least 1 patch per bag
- Applied only during training, not validation
- **Smart Label Updates**: If all positive patches for a class are dropped, the image-level label is automatically updated to 0
  - Example: If a bag has 3 patches with nablonki labels [1, 1, 0] and dropout removes both positive patches, the image label changes from 1→0
  - Ensures training labels accurately reflect the remaining patches in each bag

### 3. **Model-Level Dropout** (NEW in `model_mil.py`)
- Dropout layer before classification heads
- Applied to pooled features from attention mechanism
- Standard regularization technique

## Recommended Configurations

### Configuration 1: Light Regularization (Start Here)
```bash
uv run train_classifier_mil.py \
  --data-dir /home/adam/datasets/abmpatches \
  --fold 0 \
  --epochs 25 \
  --batch-size 4 \
  --dropout 0.2 \
  --patch-dropout 0.1
```

**When to use**: First attempt at reducing overfitting

### Configuration 2: Moderate Regularization
```bash
uv run train_classifier_mil.py \
  --data-dir /home/adam/datasets/abmpatches \
  --fold 0 \
  --epochs 25 \
  --batch-size 4 \
  --dropout 0.3 \
  --patch-dropout 0.2
```

**When to use**: If light regularization isn't enough

### Configuration 3: Heavy Regularization
```bash
uv run train_classifier_mil.py \
  --data-dir /home/adam/datasets/abmpatches \
  --fold 0 \
  --epochs 25 \
  --batch-size 4 \
  --dropout 0.4 \
  --patch-dropout 0.3 \
  --freeze-backbone  # Also freeze ResNet18
```

**When to use**: Severe overfitting, limited training data

## Hyperparameter Ranges

| Parameter | Range | Recommended Start | Notes |
|-----------|-------|-------------------|-------|
| `--dropout` | 0.0-0.5 | 0.2-0.3 | Model-level dropout in classifier |
| `--patch-dropout` | 0.0-0.5 | 0.1-0.2 | Bag-level patch dropout |
| `--freeze-backbone` | flag | Don't freeze | Only freeze if severely overfitting |

## What Each Augmentation Does

### Patch-Level Augmentations (Applied to Each Patch)
1. **Geometric**: Flips, rotation, affine → spatial invariance
2. **Color**: Jitter, brightness, contrast → staining robustness
3. **Blur**: Gaussian blur → focus variations
4. **Erasing**: Random patches removed → forces redundancy

### Bag-Level Augmentations (Applied to Bags)
1. **Patch Dropout**: Randomly removes patches → robust attention
   - Simulates: Missing regions, incomplete sampling
   - Forces: Model to make decisions with partial information

### Model-Level Regularization
1. **Dropout**: Standard neural network regularization
   - Applied after attention pooling
   - Before final classification

## Monitoring Training

### Signs of Overfitting:
- Training accuracy >> Validation accuracy
- Training loss << Validation loss
- Validation metrics plateau or degrade while training improves

### What to Watch:
```bash
# Look at TensorBoard logs
tensorboard --logdir lightning_logs/mil_attention_fold0
```

Key metrics:
- `train/loss` vs `val/loss`
- `val/image_accuracy_nablonki`
- `val/image_accuracy_leukocyty`

## Progressive Approach

1. **Baseline**: Run without augmentation changes (your current results)
2. **Step 1**: Add just the stronger patch augmentations (already included)
3. **Step 2**: Add `--dropout 0.2`
4. **Step 3**: Add `--patch-dropout 0.1`
5. **Step 4**: Increase if needed: `--dropout 0.3 --patch-dropout 0.2`

## Additional Tips

### If Still Overfitting:
1. **Reduce model capacity**: Use `--freeze-backbone`
2. **Early stopping**: Stop when validation metrics plateau
3. **Reduce epochs**: Try `--epochs 15` instead of 25
4. **Increase batch size**: If memory allows, `--batch-size 8`

### If Underfitting (unlikely):
1. Reduce regularization: `--dropout 0.1 --patch-dropout 0.05`
2. Train longer: `--epochs 50`
3. Ensure backbone is trainable (don't use `--freeze-backbone`)

## Implementation Details

### Files Modified:
- `train_classifier_mil.py`: Added augmentations, command-line args
- `collate_mil.py`: Added patch dropout functionality
- `model_mil.py`: Added dropout in classification heads

### Backward Compatibility:
- All changes are backward compatible
- Default values: `--dropout 0.0 --patch-dropout 0.0`
- Existing training scripts work without modification

## Example: Full Training Run

```bash
# Run 5-fold cross-validation with regularization
for fold in {0..4}; do
  uv run train_classifier_mil.py \
    --data-dir /home/adam/datasets/abmpatches \
    --fold $fold \
    --epochs 25 \
    --batch-size 4 \
    --dropout 0.3 \
    --patch-dropout 0.2 \
    --num-workers 4
done
```

## Smart Label Updates During Patch Dropout

### How It Works
When patch dropout is applied, the system automatically recomputes image-level labels based on remaining patches:

1. **Before Dropout**: Image has patches with labels [(1,0), (1,0), (0,0)] → Image label is (1,0)
2. **After Dropout**: If both positive patches are dropped, remaining patches: [(0,0)] → Image label updates to (0,0)
3. **Partial Dropout**: If some positive patches remain, label stays positive

### Why This Matters
- **Correctness**: Training labels match what the model actually sees
- **No False Positives**: Model won't be penalized for predicting 0 when all positive patches were dropped
- **Better Training**: More accurate supervision signal during augmentation

### Implementation Details
- Uses max aggregation: `label = max(remaining_patch_labels)`
- Applied independently per class (nablonki and leukocyty)
- Only affects training; validation uses full bags without dropout

## Validation

All changes have been tested:
- ✅ Augmentations apply correctly
- ✅ Patch dropout works with variable bag sizes
- ✅ Label updates work correctly when positive patches are dropped
- ✅ Model dropout activates during training
- ✅ All 19 tests pass (including new label update test)
- ✅ Backward compatible with existing code
