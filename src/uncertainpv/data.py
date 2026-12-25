"""ELPV loading, label mapping, splits, transforms and Dataset (SPEC Sections 4, 5, 7)."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import albumentations as A
import cv2
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ELPV_ROOT = PROJECT_ROOT / "data" / "elpv-dataset"
SPLITS_DIR = PROJECT_ROOT / "results" / "splits"
FINAL_SPLIT = SPLITS_DIR / "final.json"  # split of the final app model

# The spec says utils/elpv_reader.py; upstream has since moved the loader here.
ELPV_LOADER = Path("src") / "elpv_dataset" / "utils.py"

NUM_LEVELS = 4
LEVEL_NAMES = (
    "functional",
    "possibly functional",
    "possibly defective",
    "defective",
)

# Largest accepted |3p - k|. Allows rounded inputs such as 0.33 or 0.66, but
# rejects values that are not one of the four expert probabilities (e.g. 0.5).
LEVEL_TOLERANCE = 0.05


@dataclass(frozen=True)
class ElpvData:
    """The whole dataset in memory. Row i is the same cell in every array."""

    images: np.ndarray  # (N, 300, 300), uint8
    probs: np.ndarray  # (N,), float, expert defect probability
    levels: np.ndarray  # (N,), int64, ordinal level 0..3
    types: np.ndarray  # (N,), str, "mono" or "poly"

    def __len__(self) -> int:
        return len(self.levels)


def prob_to_level(probs: np.ndarray | float) -> np.ndarray:
    """Map expert probabilities {0, 1/3, 2/3, 1} to ordinal levels {0, 1, 2, 3}.

    Uses rounding, never float equality. Raises ValueError for any other value
    so that a corrupted label file cannot be mapped silently.
    """
    scaled = 3.0 * np.asarray(probs, dtype=float)
    levels = np.rint(scaled)
    valid = (
        (np.abs(scaled - levels) <= LEVEL_TOLERANCE)
        & (levels >= 0)
        & (levels < NUM_LEVELS)
    )
    if not np.all(valid):
        bad = np.unique(np.asarray(probs, dtype=float)[~valid])
        raise ValueError(f"Unexpected defect probabilities: {bad}")
    return levels.astype(np.int64)


def level_to_prob(levels: np.ndarray | int) -> np.ndarray:
    """Inverse of prob_to_level: level k becomes k / 3."""
    return np.asarray(levels, dtype=float) / (NUM_LEVELS - 1)


def _import_elpv_loader(elpv_root: Path) -> ModuleType:
    """Import the dataset's own loader directly from the git clone."""
    path = elpv_root / ELPV_LOADER
    if not path.is_file():
        raise FileNotFoundError(
            f"ELPV loader not found at {path}. "
            "Clone the dataset first (see README.md, Install)."
        )
    spec = importlib.util.spec_from_file_location("elpv_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_elpv(elpv_root: Path = ELPV_ROOT) -> ElpvData:
    """Load all ELPV cells with the official loader and add ordinal levels."""
    images, probs, types = _import_elpv_loader(elpv_root).load_dataset()
    if images.dtype != np.uint8 or images.shape[1:] != (300, 300):
        raise ValueError(f"Unexpected images: {images.dtype}, {images.shape}")
    if not set(np.unique(types)) <= {"mono", "poly"}:
        raise ValueError(f"Unexpected cell types: {np.unique(types)}")
    return ElpvData(images, probs, prob_to_level(probs), types)


# --------------------------------------------------------------------------
# Splits (SPEC Section 5)
# --------------------------------------------------------------------------

NUM_FOLDS = 5
SPLIT_SEEDS = (0, 1, 2)
SPLIT_PARTS = ("train", "val", "calib", "test")
HOLDOUT_SHARE = 0.10  # size of val and of calib, as a share of the whole dataset

Split = dict[str, np.ndarray]  # part name -> sorted row indices


def check_split(split: Split, num_cells: int) -> None:
    """Raise unless the four parts are disjoint and together cover every cell."""
    if set(split) != set(SPLIT_PARTS):
        raise ValueError(f"Expected parts {SPLIT_PARTS}, got {sorted(split)}")
    combined = np.concatenate([split[part] for part in SPLIT_PARTS])
    if len(np.unique(combined)) != len(combined):
        raise ValueError("Leakage: a cell appears more than once in the split")
    if not np.array_equal(np.sort(combined), np.arange(num_cells)):
        raise ValueError("The split does not cover exactly the whole dataset")


def make_split(levels: np.ndarray, seed: int, fold: int) -> Split:
    """Create one outer fold, stratified on level: ~60/10/10/20 % of the cells."""
    folds = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=seed)
    rest, test = list(folds.split(np.zeros(len(levels)), levels))[fold]

    holdout = round(HOLDOUT_SHARE * len(levels))
    rest, calib = train_test_split(
        rest, test_size=holdout, stratify=levels[rest], random_state=seed
    )
    train, val = train_test_split(
        rest, test_size=holdout, stratify=levels[rest], random_state=seed
    )
    parts = {"train": train, "val": val, "calib": calib, "test": test}
    split = {name: np.sort(indices) for name, indices in parts.items()}
    check_split(split, len(levels))
    return split


def make_final_split(levels: np.ndarray, seed: int = 0) -> Split:
    """Split for the final app model: 70/10/10/10 %, stratified on level (SPEC Section 15)."""
    holdout = round(HOLDOUT_SHARE * len(levels))
    rest, split = np.arange(len(levels)), {}
    for part in ("test", "calib", "val"):
        rest, part_rows = train_test_split(
            rest, test_size=holdout, stratify=levels[rest], random_state=seed
        )
        split[part] = np.sort(part_rows)
    split["train"] = np.sort(rest)
    check_split(split, len(levels))
    return split


def split_path(seed: int, fold: int, splits_dir: Path = SPLITS_DIR) -> Path:
    return splits_dir / f"seed{seed}_fold{fold}.json"


def save_split(split: Split, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {part: split[part].tolist() for part in SPLIT_PARTS}
    path.write_text(json.dumps(content), encoding="utf-8")


def load_split(path: Path, num_cells: int) -> Split:
    """Load a saved split and re-check it for leakage."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run scripts/make_splits.py first.")
    content = json.loads(path.read_text(encoding="utf-8"))
    split = {part: np.array(indices, dtype=np.int64) for part, indices in content.items()}
    check_split(split, num_cells)
    return split


# --------------------------------------------------------------------------
# Transforms and Dataset (SPEC Section 7)
# --------------------------------------------------------------------------


def resize_images(images: np.ndarray, size: int) -> np.ndarray:
    """Resize (N, H, W) uint8 images to (N, size, size)."""
    return np.stack(
        [cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in images]
    )


def normalisation_stats(train_images: np.ndarray) -> tuple[float, float]:
    """Pixel mean and std on the 0..1 scale. Pass TRAINING images only."""
    scaled = train_images.astype(np.float32) / 255.0
    return float(scaled.mean(dtype=np.float64)), float(scaled.std(dtype=np.float64))


def train_augmentation(seed: int) -> A.Compose:
    """Label-preserving augmentation only: no crops and no elastic warps."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=1.0),  # uniform over 0, 90, 180, 270 degrees
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        ],
        seed=seed,
    )


class CellDataset(Dataset):
    """Normalised cell images with their ordinal level."""

    def __init__(
        self,
        images: np.ndarray,
        levels: np.ndarray,
        mean: float,
        std: float,
        augment: A.Compose | None = None,
    ) -> None:
        self.images = images
        self.levels = levels
        self.mean = mean
        self.std = std
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = self.images[index]
        if self.augment is not None:
            image = self.augment(image=image[..., None])["image"][..., 0]
        scaled = (image.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(scaled)[None], int(self.levels[index])
