#!/usr/bin/env python3
"""
Extract patches from images with segmentation masks.

Matches images with their corresponding segmentation masks, splits them into
a 5x4 grid of patches, trims margins, and classifies each patch based on
the presence of "nabłonki" (epithelial cells) in the mask.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# Configuration constants
IMAGES_DIR = Path("/zfs/work/datasets/microalvag/images")
SEGMENTATION_DIR = Path("/zfs/work/datasets/microalvag/segmentation-active_learning")
GRID_W, GRID_H = 5, 4  # Number of patches in width and height
MARGIN = 16  # Pixels to cut from each side of each patch
THRESHOLD = 0.01  # 1% threshold for positive class
NO_SEGMENTATION_VALUE = -1  # Mask value indicating no segmentation
NIEOSTRE_THRESHOLD = 0.05  # 5% threshold to skip patches with out-of-focus regions

# Class mappings - Q value determined by segmentation subdirectory
OLD_MAPPING = {
    "brak segmentacji": -1,
    "nabłonki": 2**15 - 4,  # = 32764
    "leukocyty": 2**15 - 3,
    "nieostre/nieznane": 2**15 - 2,
    "zbitki komórek": 2**15 - 1,
    "bakterie/grzyby": (1, 2**15 - 10),
    "tło": 0,
}

NEW_MAPPING = {
    "brak segmentacji": -1,
    "nabłonki": 2**15 - 2,  # = 32766
    "leukocyty": 2**15 - 4,
    "nieostre/nieznane": 2**15 - 1,
    "zbitki komórek": 2**15 - 3,
    "bakterie/grzyby": (1, 2**15 - 10),
    "tło": 0,
}

DIR_CLASS_MAPPING = {
    "references_official": None,
    "references_official_v2": None,
    "results_3_tura": OLD_MAPPING,
    "results_4_tura": OLD_MAPPING,
    "results_4_tura_II": None,
    "results_12_08_2025": OLD_MAPPING,
    "results_12_08_2025_v10": OLD_MAPPING,
    "results_12_08_2025_v10-2": OLD_MAPPING,
    "results_N4_N6_25_09": OLD_MAPPING,
    "results_N4_N6_25_09-2": OLD_MAPPING,
    "results_13_10_2025": OLD_MAPPING,
    "results_22_10_2025_v14": NEW_MAPPING,
    "results_22_10_2025_v14-4": NEW_MAPPING,
    "results_18_11_2025": None,
    "results_18_11_2025-1": NEW_MAPPING,
    "results_3_12_2025": NEW_MAPPING,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def find_all_images(images_dir: Path) -> dict[str, list[Path]]:
    """
    Find all .tif images and create a lookup by basename.

    Returns:
        Dict mapping image basename to list of full paths (in case of duplicates).
    """
    image_lookup: dict[str, list[Path]] = {}
    for img_path in images_dir.rglob("*.tif"):
        basename = img_path.name
        if basename not in image_lookup:
            image_lookup[basename] = []
        image_lookup[basename].append(img_path)
    return image_lookup


def get_top_level_subdir(mask_path: Path, segmentation_dir: Path) -> str:
    """Extract the top-level subdirectory name from a mask path."""
    relative = mask_path.relative_to(segmentation_dir)
    return relative.parts[0]


def build_image_mask_pairs(
    images_dir: Path, segmentation_dir: Path
) -> list[tuple[Path, Path, int, int, int]]:
    """
    Build list of (image_path, mask_path, nablonki_value, leukocyty_value, nieostre_value) tuples.

    Matches images with segmentation masks by basename.
    Skips masks from directories with None mapping.
    Warns if multiple images match the same mask basename.
    """
    logger.info("Scanning for images...")
    image_lookup = find_all_images(images_dir)
    logger.info(f"Found {sum(len(v) for v in image_lookup.values())} images")

    logger.info("Scanning for masks...")
    mask_files = list(segmentation_dir.rglob("mask.npy"))
    logger.info(f"Found {len(mask_files)} mask files")

    pairs: list[tuple[Path, Path, int, int, int]] = []
    skipped_none_mapping = 0
    skipped_no_image = 0
    duplicate_warnings = 0

    for mask_path in mask_files:
        # Get the image basename from parent directory (e.g., "Image_8457CX43.tif")
        image_basename = mask_path.parent.name

        # Determine the top-level subdir and get the mapping
        top_level_subdir = get_top_level_subdir(mask_path, segmentation_dir)
        mapping = DIR_CLASS_MAPPING.get(top_level_subdir)

        if mapping is None:
            skipped_none_mapping += 1
            continue

        # Get values for "nabłonki", "leukocyty", and "nieostre/nieznane"
        nablonki_value = mapping["nabłonki"]
        leukocyty_value = mapping["leukocyty"]
        nieostre_value = mapping["nieostre/nieznane"]

        # Find matching image(s)
        if image_basename not in image_lookup:
            skipped_no_image += 1
            continue

        matching_images = image_lookup[image_basename]
        if len(matching_images) > 1:
            matching_images = [m for m in matching_images if m.parent.name == mask_path.parent.parent.name and m.parent.parent.name == mask_path.parent.parent.parent.name]
            if len(matching_images) == 0:
                # logger.warning(f"No matching image after filtering for {image_basename}")
                raise ValueError(f"No matching image after filtering for {mask_path}")
        if len(matching_images) > 1:
            duplicate_warnings += 1
            logger.warning(
                f"Multiple images match '{image_basename}': {[str(p) for p in matching_images]}. "
                f"Using first one: {matching_images[0]}"
            )

        pairs.append((matching_images[0], mask_path, nablonki_value, leukocyty_value, nieostre_value))

    logger.info(f"Built {len(pairs)} image-mask pairs")
    if skipped_none_mapping > 0:
        logger.info(f"Skipped {skipped_none_mapping} masks from directories with no mapping")
    if skipped_no_image > 0:
        logger.info(f"Skipped {skipped_no_image} masks with no matching image")
    if duplicate_warnings > 0:
        logger.warning(f"Found {duplicate_warnings} cases with duplicate image basenames")

    return pairs


def is_already_processed(
    image_path: Path,
    output_dir: Path,
    images_base_dir: Path,
) -> bool:
    """
    Check if an image has already been processed.

    Returns True if any output files exist for this image.
    """
    # Determine output directory structure (same logic as extract_and_save_patches)
    try:
        relative_dir = image_path.relative_to(images_base_dir)
    except ValueError:
        relative_dir = Path(image_path.name)

    output_subdir = output_dir / relative_dir
    stem = image_path.stem

    # Check if any output files with this stem exist
    if output_subdir.exists():
        existing_files = list(output_subdir.glob(f"{stem}_*.png"))
        return len(existing_files) > 0

    return False


def extract_and_save_patches(
    image_path: Path,
    mask_path: Path,
    nablonki_value: int,
    leukocyty_value: int,
    nieostre_value: int,
    output_dir: Path,
    images_base_dir: Path,
) -> int:
    """
    Extract patches from an image-mask pair and save them.

    Args:
        image_path: Path to the source image.
        mask_path: Path to the segmentation mask.
        nablonki_value: Mask value for "nabłonki" (epithelial cells) class.
        leukocyty_value: Mask value for "leukocyty" (white blood cells) class.
        nieostre_value: Mask value for "nieostre/nieznane" (out-of-focus) class.
        output_dir: Output directory for patches.
        images_base_dir: Base directory for images (to compute relative paths).

    Returns:
        Number of patches saved.
    """
    # Load image and mask
    img = Image.open(image_path)
    img_array = np.array(img)
    mask = np.load(mask_path)

    # Get dimensions (PIL gives W, H; numpy mask is H, W)
    img_w, img_h = img.size
    mask_h, mask_w = mask.shape

    # Validate dimensions
    if img_w != mask_w or img_h != mask_h:
        logger.warning(
            f"Dimension mismatch for {image_path.name}: "
            f"image ({img_w}x{img_h}) vs mask ({mask_w}x{mask_h}). Skipping."
        )
        return 0

    # Calculate patch sizes
    patch_w = img_w // GRID_W
    patch_h = img_h // GRID_H

    # Determine output directory structure (preserve relative path from images dir)
    relative_dir = image_path.relative_to(images_base_dir)

    output_subdir = output_dir / relative_dir
    output_subdir.mkdir(parents=True, exist_ok=True)

    # Original filename stem (without extension)
    stem = image_path.stem

    patches_saved = 0
    for x in range(GRID_W):
        for y in range(GRID_H):
            # Calculate raw patch boundaries
            x_start = x * patch_w
            x_end = x_start + patch_w
            y_start = y * patch_h
            y_end = y_start + patch_h

            # Extract raw patches
            # img_array is (H, W, C), mask is (H, W)
            img_patch = img_array[y_start:y_end, x_start:x_end]
            mask_patch = mask[y_start:y_end, x_start:x_end]

            # Trim margins (16px from each side)
            img_patch = img_patch[MARGIN:-MARGIN, MARGIN:-MARGIN]
            mask_patch = mask_patch[MARGIN:-MARGIN, MARGIN:-MARGIN]

            # Skip patches containing any "no segmentation" (-1) values
            if (mask_patch == NO_SEGMENTATION_VALUE).any():
                continue

            # Skip patches with >= 5% "nieostre/nieznane" (out-of-focus) pixels
            nieostre_ratio = (mask_patch == nieostre_value).sum() / mask_patch.size
            if nieostre_ratio >= NIEOSTRE_THRESHOLD:
                continue

            # Classify: 1 if at least 1% of pixels have the respective value
            nablonki_ratio = (mask_patch == nablonki_value).sum() / mask_patch.size
            have_nablonki = 1 if nablonki_ratio >= THRESHOLD else 0
            
            leukocyty_ratio = (mask_patch == leukocyty_value).sum() / mask_patch.size
            have_leukocyty = 1 if leukocyty_ratio >= THRESHOLD else 0

            # Save the patch
            output_filename = f"{stem}_{x}_{y}_{have_nablonki}_{have_leukocyty}.png"
            output_path = output_subdir / output_filename

            patch_img = Image.fromarray(img_patch)
            patch_img.save(output_path)
            patches_saved += 1

    return patches_saved


def main():
    parser = argparse.ArgumentParser(
        description="Extract patches from images with segmentation masks."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=IMAGES_DIR,
        help=f"Directory containing source images (default: {IMAGES_DIR})",
    )
    parser.add_argument(
        "--segmentation-dir",
        type=Path,
        default=SEGMENTATION_DIR,
        help=f"Directory containing segmentation masks (default: {SEGMENTATION_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for extracted patches",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip images that have already been processed (any output files exist)",
    )
    args = parser.parse_args()

    logger.info(f"Images directory: {args.images_dir}")
    logger.info(f"Segmentation directory: {args.segmentation_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    if args.skip_existing:
        logger.info("Skip existing: enabled")

    # Build image-mask pairs
    pairs = build_image_mask_pairs(args.images_dir, args.segmentation_dir)

    if not pairs:
        logger.error("No image-mask pairs found. Exiting.")
        return

    # Process each pair
    total_patches = 0
    skipped_existing = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for image_path, mask_path, nablonki_value, leukocyty_value, nieostre_value in tqdm(pairs, desc="Processing pairs"):
        # Skip if already processed and flag is set
        if args.skip_existing and is_already_processed(
            image_path, args.output_dir, args.images_dir
        ):
            skipped_existing += 1
            continue

        try:
            patches_saved = extract_and_save_patches(
                image_path=image_path,
                mask_path=mask_path,
                nablonki_value=nablonki_value,
                leukocyty_value=leukocyty_value,
                nieostre_value=nieostre_value,
                output_dir=args.output_dir,
                images_base_dir=args.images_dir,
            )
            total_patches += patches_saved
        except PermissionError as e:
            logger.warning(f"Permission error processing {image_path}: {e}")
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")

    logger.info(f"Done! Extracted {total_patches} patches total.")
    if skipped_existing > 0:
        logger.info(f"Skipped {skipped_existing} already processed images.")


if __name__ == "__main__":
    main()
