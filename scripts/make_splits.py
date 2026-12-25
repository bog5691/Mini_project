"""Create the fixed split files: 3 seeds x 5 folds, and one for the final app model.

Usage: python scripts/make_splits.py

Existing files are never overwritten. If a regenerated split differs from the
saved one (for example after a scikit-learn upgrade), the script stops.
"""

from __future__ import annotations

import numpy as np

from uncertainpv.data import (
    FINAL_SPLIT,
    NUM_FOLDS,
    SPLIT_PARTS,
    SPLIT_SEEDS,
    load_elpv,
    load_split,
    make_final_split,
    make_split,
    save_split,
    split_path,
)


def main() -> None:
    levels = load_elpv().levels
    jobs = [
        (split_path(seed, fold), make_split(levels, seed, fold))
        for seed in SPLIT_SEEDS
        for fold in range(NUM_FOLDS)
    ]
    for path, split in [*jobs, (FINAL_SPLIT, make_final_split(levels))]:
        if path.exists():
            saved = load_split(path, len(levels))
            if not all(np.array_equal(split[p], saved[p]) for p in SPLIT_PARTS):
                raise SystemExit(f"{path} differs from the regenerated split")
            status = "unchanged"
        else:
            save_split(split, path)
            status = "saved"
        counts = "  ".join(
            f"{p} {len(split[p])} {np.bincount(levels[split[p]], minlength=4).tolist()}"
            for p in SPLIT_PARTS
        )
        print(f"{path.stem} {status}: {counts}")


if __name__ == "__main__":
    main()
