#!/usr/bin/env python3
"""
Export original image paths where the image-level leukocyty label == 1.

Scans a patches directory for PNG files with the naming convention:
    {original_stem}_{x}_{y}_{class_A}_{class_B}.png
where class_B is the leukocyty label (0 or 1).

Image-level leukocyty label is computed via max aggregation:
a bag is positive if at least one patch has leukocyty == 1.

The patch directory structure mirrors the original images directory
(as produced by extract_patches.py):
    data_dir   / <relative_path> / {stem}_{x}_{y}_{nab}_{leu}.png
    images_dir / <relative_path> / {stem}.tif

Each output line is the path to the original .tif image.
"""

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

IMAGES_DIR = Path("/zfs/work/datasets/microalvag/images")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def collect_leukocyty_positive_images(data_dir: Path, images_dir: Path) -> list[Path]:
    """
    Return sorted list of original .tif image paths whose bag has leukocyty label == 1.

    extract_patches.py writes patches to:
        output_dir / image_path.relative_to(images_base_dir) / {stem}_{x}_{y}_{nab}_{leu}.png
    so the reverse mapping is:
        original image = images_dir / patch_dir.relative_to(data_dir) / (stem + ".tif")
    """
    bag_leukocyty_labels: dict[tuple[Path, str], list[int]] = defaultdict(list)

    for patch_file in sorted(data_dir.rglob("*.png")):
        parts = patch_file.stem.rsplit("_", 4)
        if len(parts) != 5:
            logger.debug("Skipping invalid filename: %s", patch_file)
            continue

        stem, _x, _y, class_a_str, class_b_str = parts
        try:
            label_leukocyty = int(class_b_str)
        except ValueError:
            logger.debug("Cannot parse leukocyty label from: %s", patch_file)
            continue

        if label_leukocyty not in (-1, 0, 1):
            logger.debug("Unexpected leukocyty label %d in: %s", label_leukocyty, patch_file)
            continue

        bag_leukocyty_labels[(patch_file.parent, stem)].append(label_leukocyty)

    total = len(bag_leukocyty_labels)

    positive_images: list[Path] = []
    for (patch_dir, stem), labels in sorted(bag_leukocyty_labels.items()):
        if max(labels) != 1:
            continue
        try:
            relative_dir = patch_dir.relative_to(data_dir)
        except ValueError:
            logger.warning("Cannot make %s relative to %s, skipping", patch_dir, data_dir)
            continue
        positive_images.append(images_dir / relative_dir / (stem + ".tif"))

    logger.info("Total bags found: %d", total)
    logger.info("Leukocyty-positive bags (label=1): %d", len(positive_images))

    return positive_images


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export original image paths where image-level leukocyty label == 1."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/home/adam/datasets/abmpatches-new"),
        help="Directory containing patch PNG files (default: %(default)s)",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=IMAGES_DIR,
        help="Directory containing the original .tif images (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path. If not given, prints to stdout.",
    )
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        logger.error("Data directory not found: %s", args.data_dir)
        sys.exit(1)

    positive_images = collect_leukocyty_positive_images(args.data_dir, args.images_dir)

    lines = "\n".join(str(p) for p in positive_images) + ("\n" if positive_images else "")

    if args.output is None:
        sys.stdout.write(lines)
    else:
        args.output.write_text(lines)
        logger.info("Written to %s", args.output)


if __name__ == "__main__":
    main()
