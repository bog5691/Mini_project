"""Print and save ELPV statistics plus a figure of sample cells (Phase 0).

Usage: python scripts/dataset_stats.py [--seed 0]

Writes:
    reports/dataset_stats.csv, reports/dataset_stats.md
    reports/figures/samples.png
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uncertainpv.data import (
    LEVEL_NAMES,
    NUM_LEVELS,
    PROJECT_ROOT,
    ElpvData,
    load_elpv,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
SAMPLES_PER_TYPE = 3


def count_table(data: ElpvData) -> pd.DataFrame:
    """Count cells per level (rows) and cell type (columns), with totals."""
    rows = []
    for level in range(NUM_LEVELS):
        types = data.types[data.levels == level]
        rows.append(
            {
                "level": str(level),
                "meaning": LEVEL_NAMES[level],
                "mono": int((types == "mono").sum()),
                "poly": int((types == "poly").sum()),
                "total": len(types),
            }
        )
    table = pd.DataFrame(rows)
    totals = table[["mono", "poly", "total"]].sum()
    table.loc[len(table)] = ["all", "", *totals]
    table["share_%"] = (100 * table["total"] / len(data)).round(1)
    return table


def duplicate_groups(images: np.ndarray) -> list[list[int]]:
    """Return groups of row indices whose images are pixel-identical.

    Identical images in both train and test would be leakage, so we check.
    This does not detect near-duplicates.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for index, image in enumerate(images):
        groups[hashlib.sha256(image.tobytes()).hexdigest()].append(index)
    return [group for group in groups.values() if len(group) > 1]


def save_samples_figure(data: ElpvData, path: Path, seed: int) -> None:
    """Save random cells: one row per level, mono on the left, poly on the right."""
    rng = np.random.default_rng(seed)
    columns = ["mono"] * SAMPLES_PER_TYPE + ["poly"] * SAMPLES_PER_TYPE
    fig, axes = plt.subplots(
        NUM_LEVELS, len(columns), figsize=(10, 7.6), layout="constrained"
    )
    for level in range(NUM_LEVELS):
        chosen: list[int] = []
        for cell_type in ("mono", "poly"):
            pool = np.flatnonzero((data.levels == level) & (data.types == cell_type))
            chosen.extend(rng.choice(pool, size=SAMPLES_PER_TYPE, replace=False))
        for ax, index in zip(axes[level], chosen):
            ax.imshow(data.images[index], cmap="gray", vmin=0, vmax=255)
            ax.set(xticks=[], yticks=[])
        axes[level, 0].set_ylabel(f"level {level}\n{LEVEL_NAMES[level]}")
    for ax, cell_type in zip(axes[0], columns):
        ax.set_title(cell_type)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="seed for sample choice")
    args = parser.parse_args()

    data = load_elpv()
    table = count_table(data)
    duplicates = duplicate_groups(data.images)

    print(f"Images: {data.images.shape}, {data.images.dtype}")
    print(table.to_string(index=False))
    print(f"Groups of pixel-identical images: {len(duplicates)}")
    for group in duplicates:
        print(f"  rows {group}, levels {data.levels[group].tolist()}")

    REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(REPORTS_DIR / "dataset_stats.csv", index=False)
    (REPORTS_DIR / "dataset_stats.md").write_text(
        table.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    figure_path = REPORTS_DIR / "figures" / "samples.png"
    save_samples_figure(data, figure_path, args.seed)
    print(f"Saved dataset_stats.csv, dataset_stats.md and {figure_path.name}")


if __name__ == "__main__":
    main()
