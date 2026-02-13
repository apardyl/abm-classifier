#!/usr/bin/env python3
"""
Extract MedSigLIP embeddings from microscopic image patches.

Processes PNG files in subdirectories, generates embeddings using the MedSigLIP
model, and saves them as compressed NPZ files (one per subdirectory).
"""

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_model(device: str = None):
    """
    Load MedSigLIP model and processor.
    
    Args:
        device: Device to load model on ('cuda' or 'cpu'). Auto-detected if None.
    
    Returns:
        Tuple of (model, processor, device)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    logger.info(f"Loading MedSigLIP model on device: {device}")
    
    try:
        model = AutoModel.from_pretrained("google/medsiglip-448").to(device)
        model = torch.compile(model, mode="reduce-overhead")
        processor = AutoProcessor.from_pretrained("google/medsiglip-448", use_fast=True)
        model.eval()  # Set to evaluation mode
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.error("Make sure you have accepted the Health AI Developer Foundations terms on Hugging Face")
        raise
    
    return model, processor, device


def create_augmentation_transform():
    """
    Create augmentation transform for generating augmented versions of images.
    
    Returns:
        torchvision.transforms.Compose for augmentation
    """
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomApply([
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.01)
        ], p=0.8),
        T.RandomApply([
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
        ], p=0.3),
        # Random rotation by 0, 90, 180, or 270 degrees
        T.RandomApply([
            T.Lambda(lambda img: img.rotate(random.choice([0, 90, 180, 270]), expand=False))
        ], p=0.75),
    ])


def find_png_files_by_directory(input_dir: Path) -> dict[Path, list[Path]]:
    """
    Find all PNG files and group them by parent directory.
    
    Args:
        input_dir: Root directory to search
    
    Returns:
        Dictionary mapping directory paths to lists of PNG file paths
    """
    logger.info(f"Scanning for PNG files in {input_dir}")
    
    dir_to_files = {}
    for png_file in input_dir.rglob("*.png"):
        parent_dir = png_file.parent
        if parent_dir not in dir_to_files:
            dir_to_files[parent_dir] = []
        dir_to_files[parent_dir].append(png_file)
    
    total_files = sum(len(files) for files in dir_to_files.values())
    logger.info(f"Found {total_files} PNG files in {len(dir_to_files)} directories")
    
    return dir_to_files


def load_existing_embeddings(npz_path: Path) -> dict:
    """
    Load existing embeddings from NPZ file.
    
    Args:
        npz_path: Path to NPZ file
    
    Returns:
        Dictionary mapping filenames to embeddings
    """
    if not npz_path.exists():
        return {}
    
    try:
        data = np.load(npz_path)
        # Convert NpzFile to regular dict
        return {key: data[key] for key in data.files}
    except Exception as e:
        logger.warning(f"Failed to load existing embeddings from {npz_path}: {e}")
        return {}


def save_embeddings(embeddings: dict, npz_path: Path):
    """
    Save embeddings to NPZ file.
    
    Args:
        embeddings: Dictionary mapping filenames to embedding arrays
        npz_path: Path to save NPZ file
    """
    try:
        np.savez_compressed(npz_path, **embeddings)
    except Exception as e:
        logger.error(f"Failed to save embeddings to {npz_path}: {e}")
        raise


def process_images_batch(
    image_paths: list[Path],
    model,
    processor,
    device: str,
    gen_augmented: int = 0,
    augmentation_transform = None,
) -> dict[str, np.ndarray]:
    """
    Process a batch of images and extract embeddings, optionally with augmentations.
    
    Args:
        image_paths: List of image file paths
        model: MedSigLIP model
        processor: MedSigLIP processor
        device: Device to run inference on
        gen_augmented: Number of augmented versions to generate per image (0 = no augmentation)
        augmentation_transform: Transform to apply for augmentations
    
    Returns:
        Dictionary mapping filenames to embedding arrays
        Keys: "image.png" for base, "image.png_aug0", "image.png_aug1", etc. for augmented
    """
    embeddings = {}
    
    # Load images
    images_data = []  # List of (PIL.Image, Path) tuples
    
    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert("RGB")
            images_data.append((img, img_path))
        except Exception as e:
            logger.warning(f"Failed to load image {img_path}: {e}")
            continue
    
    if not images_data:
        return embeddings
    
    # Prepare all images (base + augmented) for batch processing
    all_images = []
    image_keys = []  # Track which key each image should map to
    
    for img, img_path in images_data:
        filename = img_path.name
        
        # Base version (no augmentation)
        all_images.append(img)
        image_keys.append(filename)
        
        # Augmented versions
        if gen_augmented > 0 and augmentation_transform is not None:
            for aug_idx in range(gen_augmented):
                aug_img = augmentation_transform(img)
                all_images.append(aug_img)
                image_keys.append(f"{filename}_aug{aug_idx}")
    
    # Process all images in batches (to avoid memory issues)
    internal_batch_size = 32  # Process 32 at a time
    all_embeds = []
    
    try:
        for i in range(0, len(all_images), internal_batch_size):
            batch_imgs = all_images[i:i + internal_batch_size]
            inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
            
            with torch.inference_mode():
                outputs = model.get_image_features(**inputs)
                image_embeds = outputs
            
            all_embeds.append(image_embeds.cpu().numpy())
        
        # Concatenate all batches
        all_embeds_np = np.concatenate(all_embeds, axis=0)
        
        # Map to filenames
        for idx, key in enumerate(image_keys):
            embeddings[key] = all_embeds_np[idx]
    
    except RuntimeError as e:
        if "out of memory" in str(e):
            logger.error("CUDA out of memory! Try reducing batch size or gen_augmented.")
            raise
        else:
            logger.error(f"Error processing batch: {e}")
            raise
    except Exception as e:
        logger.error(f"Error processing batch: {e}")
        raise
    
    return embeddings


def process_directory(
    directory: Path,
    files: list[Path],
    model,
    processor,
    device: str,
    batch_size: int,
    output_name: str,
    skip_existing: bool,
    gen_augmented: int = 0,
    augmentation_transform = None,
) -> tuple[int, int]:
    """
    Process all PNG files in a directory and save embeddings.
    
    Args:
        directory: Directory containing PNG files
        files: List of PNG file paths in this directory
        model: MedSigLIP model
        processor: MedSigLIP processor
        device: Device to run inference on
        batch_size: Number of images to process at once
        output_name: Name of output NPZ file
        skip_existing: Whether to skip images with existing embeddings
        gen_augmented: Number of augmented versions per image
        augmentation_transform: Transform to apply for augmentations
    
    Returns:
        Tuple of (total_processed, skipped_count)
    """
    npz_path = directory / output_name
    
    # Load existing embeddings if skip_existing is enabled
    existing_embeddings = {}
    if skip_existing:
        existing_embeddings = load_existing_embeddings(npz_path)
    
    # Determine which files need processing
    files_to_process = []
    for file_path in files:
        if skip_existing and file_path.name in existing_embeddings:
            continue
        files_to_process.append(file_path)
    
    skipped_count = len(files) - len(files_to_process)
    
    if not files_to_process:
        logger.debug(f"Skipping {directory} - all embeddings exist")
        return 0, skipped_count
    
    # Process in batches
    all_embeddings = existing_embeddings.copy()
    
    for i in tqdm(
        range(0, len(files_to_process), batch_size),
        desc=f"  Batches in {directory.name}",
        leave=False,
    ):
        batch = files_to_process[i:i + batch_size]
        batch_embeddings = process_images_batch(
            batch, model, processor, device, gen_augmented, augmentation_transform
        )
        all_embeddings.update(batch_embeddings)
    
    # Save all embeddings
    save_embeddings(all_embeddings, npz_path)
    
    return len(files_to_process), skipped_count


def main():
    parser = argparse.ArgumentParser(
        description="Extract MedSigLIP embeddings from microscopic image patches."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Root directory containing PNG files in subdirectories",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of images to process at once (default: 32)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip images that already have embeddings computed",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="embeddings.npz",
        help="Name for output embedding files (default: embeddings.npz)",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        default=None,
        help="Device to run inference on (default: auto-detect)",
    )
    parser.add_argument(
        "--gen-augmented",
        type=int,
        default=0,
        help="Number of augmented versions to generate per image (default: 0, no augmentation)",
    )
    args = parser.parse_args()
    
    # Validate input directory
    if not args.input_dir.exists():
        logger.error(f"Input directory does not exist: {args.input_dir}")
        return
    
    if not args.input_dir.is_dir():
        logger.error(f"Input path is not a directory: {args.input_dir}")
        return
    
    logger.info(f"Input directory: {args.input_dir}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Skip existing: {args.skip_existing}")
    logger.info(f"Output filename: {args.output_name}")
    logger.info(f"Generate augmented: {args.gen_augmented} per image")
    
    # Load model
    model, processor, device = load_model(args.device)
    
    # Create augmentation transform if needed
    augmentation_transform = None
    if args.gen_augmented > 0:
        augmentation_transform = create_augmentation_transform()
        logger.info(f"Augmentation enabled: will generate {args.gen_augmented} augmented versions per image")
    
    # Find all PNG files grouped by directory
    dir_to_files = find_png_files_by_directory(args.input_dir)
    
    if not dir_to_files:
        logger.error("No PNG files found in input directory")
        return
    
    # Process each directory
    total_processed = 0
    total_skipped = 0
    
    for directory, files in tqdm(
        sorted(dir_to_files.items()),
        desc="Processing directories",
    ):
        try:
            processed, skipped = process_directory(
                directory=directory,
                files=files,
                model=model,
                processor=processor,
                device=device,
                batch_size=args.batch_size,
                output_name=args.output_name,
                skip_existing=args.skip_existing,
                gen_augmented=args.gen_augmented,
                augmentation_transform=augmentation_transform,
            )
            total_processed += processed
            total_skipped += skipped
        except Exception as e:
            logger.error(f"Failed to process directory {directory}: {e}")
            raise e
            continue
    
    # Summary statistics
    logger.info("=" * 60)
    logger.info("Processing complete!")
    logger.info(f"Total directories processed: {len(dir_to_files)}")
    logger.info(f"Total embeddings generated: {total_processed}")
    if total_skipped > 0:
        logger.info(f"Total embeddings skipped: {total_skipped}")
    logger.info(f"Output files: {args.output_name} (one per directory)")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
