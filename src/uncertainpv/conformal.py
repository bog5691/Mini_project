"""Split conformal prediction sets for ordered levels (SPEC Section 9).

Methods:
    lac           levels with a high enough probability
    aps           most likely levels first, until enough probability is collected
    ordinal       like aps, but only neighbouring levels are added (main method)
    aps_spec      aps exactly as SPEC.md writes it
    ordinal_spec  ordinal sets exactly as SPEC.md writes them

Difference to the spec: aps and ordinal add levels one at a time. SPEC.md scores a
calibration cell by the probability collected INCLUDING its true level. The set then
also includes the level that crosses the threshold, so one level too many is allowed
for, and coverage is close to 100% whatever the target. Here the score is the
probability collected BEFORE the true level is added, which gives the intended coverage.
The *_spec versions are kept only to show this.

No randomisation is used. Sets are boolean arrays (N, 4): True = level is in the set.
"""

from __future__ import annotations

import numpy as np

from uncertainpv.data import NUM_LEVELS

METHODS = ["lac", "aps", "ordinal", "aps_spec", "ordinal_spec"]


def aps_order(probs: np.ndarray) -> np.ndarray:
    """Levels of each cell from most to least likely, shape (N, 4)."""
    return np.argsort(-probs, axis=1, kind="stable")


def ordinal_order(probs: np.ndarray) -> np.ndarray:
    """Start at the most likely level, then keep adding the likelier neighbour."""
    order = np.empty(probs.shape, dtype=np.int64)
    for row, p in enumerate(probs):
        low = high = int(np.argmax(p))
        order[row, 0] = low
        for step in range(1, NUM_LEVELS):
            left = p[low - 1] if low > 0 else -1.0
            right = p[high + 1] if high < NUM_LEVELS - 1 else -1.0
            if left >= right:
                low -= 1
                order[row, step] = low
            else:
                high += 1
                order[row, step] = high
    return order


def collected_mass(probs: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Probability collected before and after adding each level, both (N, 4) by level."""
    after_sorted = np.take_along_axis(probs, order, axis=1).cumsum(axis=1)
    before_sorted = np.hstack([np.zeros((len(probs), 1)), after_sorted[:, :-1]])
    before, after = np.empty_like(probs), np.empty_like(probs)
    np.put_along_axis(before, order, before_sorted, axis=1)
    np.put_along_axis(after, order, after_sorted, axis=1)
    return before, after


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score, or infinity if n is too small."""
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))
    return float(np.sort(scores)[rank - 1]) if rank <= n else np.inf


def conformal_sets(
    method: str,
    calib_probs: np.ndarray,
    calib_levels: np.ndarray,
    test_probs: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, float]:
    """Prediction sets for the test cells, and the threshold q.

    Test labels are not an argument, so they cannot influence the sets.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}, expected one of {METHODS}")
    rows = np.arange(len(calib_levels))
    if method == "lac":
        q = conformal_quantile(1 - calib_probs[rows, calib_levels], alpha)
        return 1 - test_probs <= q, q
    find_order = aps_order if method.startswith("aps") else ordinal_order
    calib_before, calib_after = collected_mass(calib_probs, find_order(calib_probs))
    test_before, _ = collected_mass(test_probs, find_order(test_probs))
    if method.endswith("_spec"):
        q = conformal_quantile(calib_after[rows, calib_levels], alpha)
        # Smallest set with mass >= q: a level is added while less than q is collected.
        return test_before < q, q
    q = conformal_quantile(calib_before[rows, calib_levels], alpha)
    return test_before <= q, q


def ordinal_sets(probs: np.ndarray, q: float) -> np.ndarray:
    """Ordinal sets for a threshold that was computed earlier, as in the app."""
    before, _ = collected_mass(probs, ordinal_order(probs))
    return before <= q


def is_contiguous(sets: np.ndarray) -> np.ndarray:
    """True for sets without a gap, such as {1, 2} but not {0, 3}. Empty sets are True."""
    padded = np.hstack([np.zeros((len(sets), 1), dtype=bool), sets])
    starts = (~padded[:, :-1] & padded[:, 1:]).sum(axis=1)  # number of separate blocks
    return starts <= 1


def set_metrics(sets: np.ndarray, levels: np.ndarray) -> dict[str, float]:
    """Coverage overall and per true level, and the size and shape of the sets."""
    covered, size = sets[np.arange(len(levels)), levels], sets.sum(axis=1)
    return {
        "coverage": float(covered.mean()),
        "set_size": float(size.mean()),
        "singletons": float(np.mean(size == 1)),
        "empty": float(np.mean(size == 0)),
        "with_gap": float(np.mean(~is_contiguous(sets))),
        **{f"coverage_level{k}": float(covered[levels == k].mean()) for k in range(NUM_LEVELS)},
    }
