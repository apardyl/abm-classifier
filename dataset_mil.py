"""
Bag-based dataset for Multiple Instance Learning (MIL).

Groups patches from the same image into bags for attention-based pooling.
Filename format: {original_stem}_{x}_{y}_{class_A}_{class_B}.png
Supports either raw PNG patches (with optional transform) or pre-computed
embeddings from NPZ files (e.g. MedSigLIP from extract_embeddings.py).
"""

import csv
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import tqdm
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class BagDataset(Dataset):
    """
    Bag-based dataset for MIL with multi-label classification.

    Groups patches from the same image into a bag. Image-level labels are
    derived using max aggregation (if any patch has label=1, image has label=1)
    for nablonki and leukocyty. Cluecells label is determined by checking if
    the bag's directory path exists in cluecells.txt file.

    Filename format: {original_stem}_{x}_{y}_{class_A}_{class_B}.png
    where class_A is nablonki and class_B is leukocyty.

    When use_embeddings=True, loads pre-computed embeddings from NPZ files
    (one per directory, keyed by PNG filename) instead of loading images.
    Returns: (list_of_patches_or_embeddings, image_labels, image_id, patch_labels)
    """

    _npz_cache: dict[Path, dict[str, np.ndarray]] = {}

    def __init__(
        self,
        data_dir: Path,
        transform=None,
        cluecells_file: Path = None,
        leukocyty_csv: Path = None,
        use_embeddings: bool = False,
        embeddings_name: str = "embeddings.npz",
        load_augmented: bool = True,
    ):
        """
        Args:
            data_dir: Directory containing patch PNG files
            transform: Optional transform to apply to each patch (ignored if use_embeddings=True)
            cluecells_file: Path to cluecells.txt file (default: cluecells.txt in repo root)
            leukocyty_csv: Path to CSV with leukocyte counts (default: leukocyty.csv in repo root)
            use_embeddings: If True, load pre-computed embeddings from NPZ files instead of images
            embeddings_name: Filename of NPZ embedding file in each subdirectory (default: embeddings.npz)
            load_augmented: If True, randomly sample from augmented versions when available;
                           if False, always use base embedding (only applies when use_embeddings=True)
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.use_embeddings = use_embeddings
        self.embeddings_name = embeddings_name
        self.load_augmented = load_augmented

        # Load cluecells set
        self.cluecells_set = self._load_cluecells(cluecells_file)

        # Load leukocyty count CSV
        self.leukocyty_csv_lookup = self._load_leukocyty_csv(leukocyty_csv)

        # Group patches by image
        image_to_patches = defaultdict(list)
        image_to_labels_nablonki = defaultdict(list)
        image_to_labels_leukocyty = defaultdict(list)
        image_to_labels_cluecells = defaultdict(list)

        # Find all PNG files and group by image stem
        for patch_file in sorted(self.data_dir.rglob("*.png")):
            # Parse filename: {stem}_{x}_{y}_{class_A}_{class_B}.png
            filename = patch_file.stem  # Remove .png
            parent_path = str(patch_file.parent)
            parts = filename.rsplit("_", 4)  # Split from right to get last 4 parts

            if len(parts) != 5:
                logger.warning(f"Skipping invalid filename: {patch_file}")
                continue

            stem, x, y, class_a_str, class_b_str = parts

            try:
                label_nablonki = int(class_a_str)
                label_leukocyty = int(class_b_str)
                # Accept -1 (unknown), 0 (negative), 1 (positive)
                if label_nablonki not in [-1, 0, 1] or label_leukocyty not in [
                    -1,
                    0,
                    1,
                ]:
                    logger.warning(f"Invalid classes in {patch_file}")
                    continue
            except ValueError:
                logger.warning(f"Cannot parse classes from {patch_file}")
                continue

            # Determine cluecells label based on directory path
            try:
                relative_path = str(patch_file.parent.relative_to(self.data_dir))
                label_cluecells = 1 if relative_path in self.cluecells_set else 0
            except ValueError:
                # If patch_file is not relative to data_dir, default to 0
                label_cluecells = 0

            # Group by image stem
            image_id = parent_path + "/" + stem
            image_to_patches[image_id].append(patch_file)
            image_to_labels_nablonki[image_id].append(label_nablonki)
            image_to_labels_leukocyty[image_id].append(label_leukocyty)
            image_to_labels_cluecells[image_id].append(label_cluecells)

        # If using pre-computed embeddings, filter to patches that have an embedding in NPZ
        if self.use_embeddings:
            (
                image_to_patches,
                image_to_labels_nablonki,
                image_to_labels_leukocyty,
                image_to_labels_cluecells,
            ) = self._filter_bags_to_embeddings(
                image_to_patches,
                image_to_labels_nablonki,
                image_to_labels_leukocyty,
                image_to_labels_cluecells,
            )

        # Convert to lists for indexing
        self.image_ids = sorted(image_to_patches.keys())
        self.bags = [image_to_patches[img_id] for img_id in self.image_ids]

        # Store patch-level labels for each bag
        self.bags_labels_nablonki = [
            image_to_labels_nablonki[img_id] for img_id in self.image_ids
        ]
        self.bags_labels_leukocyty = [
            image_to_labels_leukocyty[img_id] for img_id in self.image_ids
        ]
        self.bags_labels_cluecells = [
            image_to_labels_cluecells[img_id] for img_id in self.image_ids
        ]

        # Compute image-level labels using max aggregation
        self.image_labels_nablonki = [
            max(image_to_labels_nablonki[img_id]) for img_id in self.image_ids
        ]
        self.image_labels_leukocyty = [
            max(image_to_labels_leukocyty[img_id]) for img_id in self.image_ids
        ]
        self.image_labels_cluecells = [
            max(image_to_labels_cluecells[img_id]) for img_id in self.image_ids
        ]

        # Override leukocyty labels from CSV where available
        self._apply_leukocyty_csv()

        # Compute statistics
        total_patches = sum(len(bag) for bag in self.bags)
        bag_sizes = [len(bag) for bag in self.bags]

        mode = "embeddings" if self.use_embeddings else "images"
        logger.info(
            f"Loaded {len(self.bags)} bags with {total_patches} total patches (mode: {mode})"
        )

        if bag_sizes:  # Only log statistics if there are bags
            logger.info(
                f"Bag sizes: min={min(bag_sizes)}, max={max(bag_sizes)}, "
                f"mean={sum(bag_sizes) / len(bag_sizes):.1f}"
            )
            logger.info(
                f"Image-level Nablonki distribution: {sum(self.image_labels_nablonki)} positive, "
                f"{len(self.image_labels_nablonki) - sum(self.image_labels_nablonki)} negative"
            )
            # Leukocyty: log 4-level distribution (brak, pojedyncze, nieliczne, liczne)
            leu_counts = [0, 0, 0, 0]  # 0, 1-3, 4-10, 11+
            for lab in self.image_labels_leukocyty:
                if lab == -1:
                    continue
                c = int(lab)
                if c <= 0:
                    leu_counts[0] += 1
                elif c <= 3:
                    leu_counts[1] += 1
                elif c <= 10:
                    leu_counts[2] += 1
                else:
                    leu_counts[3] += 1
            logger.info(
                f"Image-level Leukocyty distribution: brak={leu_counts[0]}, "
                f"pojedyncze={leu_counts[1]}, nieliczne={leu_counts[2]}, liczne={leu_counts[3]}"
            )
            logger.info(
                f"Image-level Cluecells distribution: {sum(self.image_labels_cluecells)} positive, "
                f"{len(self.image_labels_cluecells) - sum(self.image_labels_cluecells)} negative"
            )

        # Filter out bags with all unknown labels
        self._filter_invalid_bags()

    def _filter_invalid_bags(self):
        """
        Filter out bags where ALL labels are unknown (-1) across every class.

        A bag is kept as long as at least one class has known labels (i.e. it is
        fine for nablonki to be all-unknown as long as leukocyty or cluecells is
        known, and vice versa).  Issues warnings for dropped bags and removes
        them from the dataset.
        """
        valid_indices = []
        dropped_bags = []

        for idx, image_id in enumerate(self.image_ids):
            patch_labels_nab = self.bags_labels_nablonki[idx]
            patch_labels_leu = self.bags_labels_leukocyty[idx]
            patch_labels_clue = self.bags_labels_cluecells[idx]

            # Check if all labels are -1 for each class
            all_unknown_nab = all(label == -1 for label in patch_labels_nab)
            all_unknown_leu = all(label == -1 for label in patch_labels_leu)
            all_unknown_clue = all(label == -1 for label in patch_labels_clue)

            if all_unknown_nab and all_unknown_leu and all_unknown_clue:
                classes = []
                if all_unknown_nab:
                    classes.append("nablonki")
                if all_unknown_leu:
                    classes.append("leukocyty")
                if all_unknown_clue:
                    classes.append("cluecells")
                dropped_bags.append((image_id, classes))
            else:
                valid_indices.append(idx)

        # Log warnings for dropped bags
        if dropped_bags:
            logger.warning(
                f"Dropping {len(dropped_bags)} bag(s) with all unknown labels:"
            )
            for bag_path, classes in dropped_bags:
                logger.warning(f"  - {bag_path} (classes: {', '.join(classes)})")

        # Filter all data structures to keep only valid bags
        if len(valid_indices) < len(self.image_ids):
            self.image_ids = [self.image_ids[i] for i in valid_indices]
            self.bags = [self.bags[i] for i in valid_indices]
            self.bags_labels_nablonki = [
                self.bags_labels_nablonki[i] for i in valid_indices
            ]
            self.bags_labels_leukocyty = [
                self.bags_labels_leukocyty[i] for i in valid_indices
            ]
            self.bags_labels_cluecells = [
                self.bags_labels_cluecells[i] for i in valid_indices
            ]
            self.image_labels_nablonki = [
                self.image_labels_nablonki[i] for i in valid_indices
            ]
            self.image_labels_leukocyty = [
                self.image_labels_leukocyty[i] for i in valid_indices
            ]
            self.image_labels_cluecells = [
                self.image_labels_cluecells[i] for i in valid_indices
            ]

            logger.info(f"Kept {len(self.image_ids)} valid bags after filtering")

    def _load_npz_for_dir(self, directory: Path) -> Optional[dict[str, np.ndarray]]:
        """Load embeddings NPZ for a directory; cache result."""
        if directory in self._npz_cache:
            return self._npz_cache[directory]
        npz_path = directory / self.embeddings_name
        if not npz_path.exists():
            self._npz_cache[directory] = None
            return None
        try:
            data = np.load(npz_path)
            out = {key: data[key] for key in data.files}
            self._npz_cache[directory] = out
            return out
        except Exception as e:
            logger.warning(f"Failed to load {npz_path}: {e}")
            self._npz_cache[directory] = None
            return None

    def _filter_bags_to_embeddings(
        self,
        image_to_patches: dict,
        image_to_labels_nablonki: dict,
        image_to_labels_leukocyty: dict,
        image_to_labels_cluecells: dict,
    ) -> tuple:
        """Keep only patches that have an embedding in the directory NPZ; drop empty bags."""
        new_patches = defaultdict(list)
        new_nablonki = defaultdict(list)
        new_leukocyty = defaultdict(list)
        new_cluecells = defaultdict(list)
        dropped_bags = 0
        for image_id, patch_list in tqdm.tqdm(
            image_to_patches.items(), leave=False, desc="Filtering bags to embeddings"
        ):
            if not patch_list:
                continue
            directory = patch_list[0].parent
            npz_embeddings = self._load_npz_for_dir(directory)
            if npz_embeddings is None:
                dropped_bags += 1
                continue
            for i, patch_path in enumerate(patch_list):
                name = patch_path.name
                if name not in npz_embeddings:
                    continue
                new_patches[image_id].append(patch_path)
                new_nablonki[image_id].append(image_to_labels_nablonki[image_id][i])
                new_leukocyty[image_id].append(image_to_labels_leukocyty[image_id][i])
                new_cluecells[image_id].append(image_to_labels_cluecells[image_id][i])
            if not new_patches[image_id]:
                dropped_bags += 1
        if dropped_bags:
            logger.warning(
                f"Dropped {dropped_bags} bags with no embeddings (missing or empty NPZ)"
            )
        return new_patches, new_nablonki, new_leukocyty, new_cluecells

    def _load_cluecells(self, cluecells_file: Path = None) -> Set[str]:
        """
        Load cluecells paths from file.

        Args:
            cluecells_file: Path to cluecells.txt file. If None, looks for cluecells.txt
                           in the repository root (parent of dataset_mil.py)

        Returns:
            Set of relative paths that should have cluecells label = 1
        """
        if cluecells_file is None:
            # Default to cluecells.txt in repo root
            repo_root = Path(__file__).parent
            cluecells_file = repo_root / "cluecells.txt"
        else:
            cluecells_file = Path(cluecells_file)

        if not cluecells_file.exists():
            logger.warning(
                f"Cluecells file not found: {cluecells_file}. All cluecells labels will be 0."
            )
            return set()

        try:
            with open(cluecells_file, "r") as f:
                # Read lines, strip whitespace, and filter out empty lines
                paths = {line.strip() for line in f if line.strip()}
            logger.info(f"Loaded {len(paths)} cluecells paths from {cluecells_file}")
            return paths
        except Exception as e:
            logger.error(f"Error reading cluecells file {cluecells_file}: {e}")
            return set()

    def _load_leukocyty_csv(self, leukocyty_csv: Path = None) -> Dict[str, int]:
        """
        Load leukocyte counts from CSV file.

        Args:
            leukocyty_csv: Path to CSV file. If None, looks for leukocyty.csv
                           in the repository root.

        Returns:
            Dict mapping path_sans_tif -> count (integer)
        """
        if leukocyty_csv is None:
            repo_root = Path(__file__).parent
            leukocyty_csv = repo_root / "leukocyty.csv"
        else:
            leukocyty_csv = Path(leukocyty_csv)

        if not leukocyty_csv.exists():
            logger.warning(
                f"Leukocyty CSV not found: {leukocyty_csv}. Using patch-level labels only."
            )
            return {}

        lookup = {}
        try:
            with open(leukocyty_csv, "r", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter=";", quotechar='"')
                _ = next(reader, None)  # skip header
                for row in reader:
                    if len(row) < 2:
                        continue
                    path_str = row[0].strip()
                    count_str = row[1].strip()
                    # Store path with .tif - it matches the patch directory name (e.g. .../A/szkolenie_74222.tif)
                    path_normalized = path_str.replace("\\", "/")
                    try:
                        lookup[path_normalized] = int(count_str)
                    except ValueError:
                        logger.warning(f"Invalid leukocyte count in CSV: {count_str}")
            logger.info(f"Loaded {len(lookup)} leukocyte counts from {leukocyty_csv}")
        except Exception as e:
            logger.error(f"Error reading leukocyty CSV {leukocyty_csv}: {e}")
            return {}
        return lookup

    def _apply_leukocyty_csv(self):
        """
        Override leukocyty labels from CSV where available.
        For bags in CSV: use count, set all patch labels to 1.
        For bags NOT in CSV with positive patches: warn and set to -1.

        CSV paths are to the original .tif (e.g. .../A/szkolenie_74222.tif), which
        equals the patch directory name. image_id is .../A/szkolenie_74222.tif/stem,
        so we match using the parent of relative_id.
        """
        for idx, image_id in enumerate(self.image_ids):
            try:
                relative_id = str(Path(image_id).relative_to(self.data_dir)).replace(
                    "\\", "/"
                )
                # CSV path = parent dir of image_id (patch dir named after .tif)
                relative_dir = str(Path(relative_id).parent).replace("\\", "/")
            except ValueError:
                continue
            if relative_dir in self.leukocyty_csv_lookup:
                count = self.leukocyty_csv_lookup[relative_dir]
                self.image_labels_leukocyty[idx] = count
                self.bags_labels_leukocyty[idx] = [1] * len(self.bags[idx])
            else:
                if self.image_labels_leukocyty[idx] == 1:
                    logger.warning(
                        f"Bag {image_id} has positive leukocyty patches but is NOT in CSV"
                    )
                    self.image_labels_leukocyty[idx] = -1

    def __len__(self) -> int:
        """Returns number of bags (images)."""
        return len(self.bags)

    def __getitem__(
        self, idx: int
    ) -> Tuple[List[torch.Tensor], torch.Tensor, str, List[int], List[int], List[int]]:
        """
        Returns:
            patches: List of patch tensors, each of shape (C, H, W)
            labels: Tensor of shape (3,) with [nablonki_label, leukocyty_label, cluecells_label] (image-level)
            image_id: Image identifier for grouping
            patch_labels_nablonki: List of nablonki labels for each patch
            patch_labels_leukocyty: List of leukocyty labels for each patch
            patch_labels_cluecells: List of cluecells labels for each patch
        """
        bag = self.bags[idx]
        image_id = self.image_ids[idx]
        label_nablonki = self.image_labels_nablonki[idx]
        label_leukocyty = self.image_labels_leukocyty[idx]
        label_cluecells = self.image_labels_cluecells[idx]

        # Get patch-level labels
        patch_labels_nablonki = self.bags_labels_nablonki[idx]
        patch_labels_leukocyty = self.bags_labels_leukocyty[idx]
        patch_labels_cluecells = self.bags_labels_cluecells[idx]

        # Load patches (images or embeddings)
        if self.use_embeddings:
            directory = bag[0].parent
            npz_data = self._load_npz_for_dir(directory)
            if npz_data is None:
                raise FileNotFoundError(f"No embeddings found for {directory}")
            patches = []

            for i, patch_file in enumerate(bag):
                filename = patch_file.name

                # Check base embedding exists
                if filename not in npz_data:
                    raise KeyError(f"Embedding for {filename} not found in {directory}")

                # Collect all available versions for this patch
                available_keys = [filename]  # Start with base

                if self.load_augmented:
                    # Find all augmented versions
                    aug_idx = 0
                    while True:
                        aug_key = f"{filename}_aug{aug_idx}"
                        if aug_key not in npz_data:
                            break
                        available_keys.append(aug_key)
                        aug_idx += 1

                # Randomly sample ONE version from available versions
                selected_key = random.choice(available_keys)
                emb = npz_data[selected_key]
                patches.append(torch.from_numpy(emb).float())

            # Patch labels remain unchanged (one per patch)
        else:
            patches = []
            for patch_file in bag:
                try:
                    image = Image.open(patch_file).convert("RGB")
                except Exception as e:
                    logger.error(f"Error loading image {patch_file}: {e}")
                    raise e
                if self.transform:
                    image = self.transform(image)
                patches.append(image)

        # Create image-level label tensor
        labels = torch.tensor(
            [label_nablonki, label_leukocyty, label_cluecells], dtype=torch.float32
        )

        return (
            patches,
            labels,
            image_id,
            patch_labels_nablonki,
            patch_labels_leukocyty,
            patch_labels_cluecells,
        )

    def get_image_ids(self) -> List[str]:
        """Get list of image IDs."""
        return self.image_ids

    def get_labels_nablonki(self) -> List[int]:
        """Get list of image-level nablonki labels."""
        return self.image_labels_nablonki

    def get_labels_leukocyty(self) -> List[int]:
        """Get list of image-level leukocyty labels."""
        return self.image_labels_leukocyty

    def get_labels_cluecells(self) -> List[int]:
        """Get list of image-level cluecells labels."""
        return self.image_labels_cluecells

    def get_bag_sizes(self) -> List[int]:
        """Get list of bag sizes (number of patches per image)."""
        return [len(bag) for bag in self.bags]
