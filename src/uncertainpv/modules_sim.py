"""Simulated modules and the rules that flag a module for review (SPEC Section 12).

ELPV has no module images, so modules are put together from independent cells. They have
no real spatial structure: this tests the flag rules, not real modules.
"""

from __future__ import annotations

import numpy as np

from uncertainpv.metrics import DEFECTIVE_FROM

ROWS, COLS = 6, 10
CELLS_PER_MODULE = ROWS * COLS
# Number of cells with level >= 2 in a module; one entry is drawn at random (SPEC).
SEVERE_COUNTS = (0, 0, 0, 1, 2, 3, 6)


def simulate_modules(levels: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Pick the cells of `count` modules. Returns row numbers, shape (count, 60).

    `levels` are the true levels of one split part, so that no other cells can get in.
    Severe cells are drawn from levels 2 and 3 together, and the rest from levels 0 and
    1 together, so each pair keeps its natural proportions. No cell appears twice in a
    module, but modules share cells.
    """
    severe = np.flatnonzero(levels >= DEFECTIVE_FROM)
    healthy = np.flatnonzero(levels < DEFECTIVE_FROM)
    modules = np.empty((count, CELLS_PER_MODULE), dtype=np.int64)
    for module in modules:
        n_severe = rng.choice(SEVERE_COUNTS)
        cells = np.concatenate(
            [
                rng.choice(severe, n_severe, replace=False),
                rng.choice(healthy, CELLS_PER_MODULE - n_severe, replace=False),
            ]
        )
        module[:] = rng.permutation(cells)
    return modules


def needs_review(levels: np.ndarray, modules: np.ndarray) -> np.ndarray:
    """Ground truth: the module has at least one cell with true level >= 2."""
    return (levels[modules] >= DEFECTIVE_FROM).any(axis=1)


def rule_r1(sets: np.ndarray, modules: np.ndarray) -> np.ndarray:
    """R1 (conservative): some cell's prediction set contains a level >= 2."""
    return sets[:, DEFECTIVE_FROM:].any(axis=1)[modules].any(axis=1)


def uncertain_share(sets: np.ndarray, modules: np.ndarray) -> np.ndarray:
    """Share of the module's cells with more than one level in the prediction set."""
    return (sets.sum(axis=1) > 1)[modules].mean(axis=1)


def rule_r2(sets: np.ndarray, modules: np.ndarray, tau: float) -> np.ndarray:
    """R2 (uncertainty share): more than `tau` of the cells are uncertain."""
    return uncertain_share(sets, modules) > tau


def rule_r3(grades: np.ndarray, modules: np.ndarray) -> np.ndarray:
    """R3 (baseline without uncertainty): some cell is graded >= 2."""
    return (grades >= DEFECTIVE_FROM)[modules].any(axis=1)


def severe_score(probs: np.ndarray, modules: np.ndarray) -> np.ndarray:
    """P(level >= 2) of the module's most suspicious cell."""
    return probs[:, DEFECTIVE_FROM:].sum(axis=1)[modules].max(axis=1)


def rule_r4(probs: np.ndarray, modules: np.ndarray, threshold: float) -> np.ndarray:
    """R4 (not in SPEC.md): the most suspicious cell reaches a tuned probability."""
    return severe_score(probs, modules) >= threshold


def tune_threshold(score: np.ndarray, truth: np.ndarray, max_missed: float) -> float:
    """Highest R4 threshold that misses at most `max_missed` of the modules needing review.

    Use modules made of VALIDATION cells only.
    """
    needed = np.sort(score[truth])
    return float(needed[int(np.floor(max_missed * len(needed) + 1e-9))])


def tune_tau(share: np.ndarray, truth: np.ndarray, max_missed: float) -> float:
    """Largest tau that misses at most `max_missed` of the modules that need review.

    Use modules made of VALIDATION cells only. Returns -1 (flag everything) if no tau
    is good enough.
    """
    for k in range(CELLS_PER_MODULE, -1, -1):
        tau = k / CELLS_PER_MODULE
        if np.mean(share[truth] <= tau) <= max_missed:
            return tau
    return -1.0


def flag_metrics(flagged: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """How good the flags are. false_alarm is the share of healthy modules flagged."""
    return {
        "review_rate": float(flagged.mean()),
        "missed_severe": float(np.mean(~flagged[truth])),
        "recall": float(np.mean(flagged[truth])),
        "precision": float(np.mean(truth[flagged])) if flagged.any() else np.nan,
        "false_alarm": float(np.mean(flagged[~truth])),
    }


def make_mosaic(cells: np.ndarray, rows: int = ROWS, cols: int = COLS) -> np.ndarray:
    """Tile (rows * cols, H, W) cell images into one module image, row by row."""
    if len(cells) != rows * cols:
        raise ValueError(f"{rows} x {cols} needs {rows * cols} cells, got {len(cells)}")
    _, height, width = cells.shape
    grid = cells.reshape(rows, cols, height, width)
    return grid.transpose(0, 2, 1, 3).reshape(rows * height, cols * width)
