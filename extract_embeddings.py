#!/usr/bin/env python3
"""
Extract MedSigLIP embeddings from microscopic image patches.

Processes PNG files in subdirectories, generates embeddings using the MedSigLIP
model, and saves them as compressed NPZ files (one per subdirectory).
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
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
        processor = AutoProcessor.from_pretrained("google/medsiglip-448")
        model.eval()  # Set to evaluation mode
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.error("Make sure you have accepted the Health AI Developer Foundations terms on Hugging Face")
        raise
    
    return model, processor, device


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
) -> dict[str, np.ndarray]:
    """
    Process a batch of images and extract embeddings.
    
    Args:
        image_paths: List of image file paths
        model: MedSigLIP model
        processor: MedSigLIP processor
        device: Device to run inference on
    
    Returns:
        Dictionary mapping filenames to embedding arrays
    """
    embeddings = {}
    
    # Load and preprocess images
    images = []
    valid_paths = []
    
    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert("RGB")
            images.append(img)
            valid_paths.append(img_path)
        except Exception as e:
            logger.warning(f"Failed to load image {img_path}: {e}")
            continue
    
    if not images:
        return embeddings
    
    # Process batch
    try:
        inputs = processor(images=images, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            image_embeds = outputs.image_embeds
        
        # Convert to numpy and store
        image_embeds_np = image_embeds.cpu().numpy()
        
        for idx, img_path in enumerate(valid_paths):
            filename = img_path.name
            embeddings[filename] = image_embeds_np[idx]
    
    except RuntimeError as e:
        if "out of memory" in str(e):
            logger.error(f"CUDA out of memory! Try reducing batch size.")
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
        batch_embeddings = process_images_batch(batch, model, processor, device)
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
    
    # Load model
    try:
        model, processor, device = load_model(args.device)
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        return
    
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
            )
            total_processed += processed
            total_skipped += skipped
        except Exception as e:
            logger.error(f"Failed to process directory {directory}: {e}")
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
