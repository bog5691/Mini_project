"""Prediction sets: worked example, coverage on synthetic data, contiguity, nesting."""

import numpy as np
import pytest

from uncertainpv.conformal import (
    collected_mass,
    conformal_quantile,
    conformal_sets,
    is_contiguous,
    ordinal_order,
    set_metrics,
)

EXAMPLE = np.array([[0.10, 0.60, 0.25, 0.05]])  # worked example of SPEC Section 9
MAIN = ["lac", "aps", "ordinal"]


def synthetic(cells: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random probabilities, and levels drawn from exactly these probabilities."""
    probs = rng.dirichlet(np.ones(4), cells)
    levels = (rng.random((cells, 1)) > probs.cumsum(axis=1)[:, :3]).sum(axis=1)
    return probs, levels


def mean_coverage(method: str, alpha: float, trials: int = 300) -> float:
    rng, results = np.random.default_rng(0), []
    for _ in range(trials):
        calib_probs, calib_levels = synthetic(262, rng)
        test_probs, test_levels = synthetic(525, rng)
        sets, _ = conformal_sets(method, calib_probs, calib_levels, test_probs, alpha)
        results.append(set_metrics(sets, test_levels)["coverage"])
    return float(np.mean(results))


def test_nested_sets_of_the_spec_example() -> None:
    order = ordinal_order(EXAMPLE)
    assert order.tolist() == [[1, 2, 0, 3]]
    before, after = collected_mass(EXAMPLE, order)
    np.testing.assert_allclose(after[0], [0.95, 0.60, 0.85, 1.00])
    np.testing.assert_allclose(before[0], [0.85, 0.00, 0.60, 0.95])


def test_spec_example_set() -> None:
    """With q = 0.80 the spec's rule gives {1, 2}."""
    calib = np.tile([0.80, 0.20, 0.0, 0.0], (99, 1))  # every spec score is 0.80
    sets, q = conformal_sets("ordinal_spec", calib, np.zeros(99, int), EXAMPLE, 0.10)
    assert q == pytest.approx(0.80)
    assert sets.tolist() == [[False, True, True, False]]


def test_quantile_hand_computed() -> None:
    scores = np.arange(1, 100)  # n = 99: rank is ceil(100 * 0.9) = 90
    assert conformal_quantile(scores, 0.10) == 90
    assert conformal_quantile(scores, 0.05) == 95
    assert conformal_quantile(np.arange(5), 0.10) == np.inf  # too few cells


@pytest.mark.parametrize("alpha", [0.10, 0.05])
@pytest.mark.parametrize("method", MAIN)
def test_coverage_matches_target(method: str, alpha: float) -> None:
    assert mean_coverage(method, alpha) == pytest.approx(1 - alpha, abs=0.015)


@pytest.mark.parametrize("method", ["aps_spec", "ordinal_spec"])
def test_rule_as_written_in_the_spec_covers_far_too_much(method: str) -> None:
    assert mean_coverage(method, 0.10, trials=50) > 0.98


def test_ordinal_sets_are_contiguous_nested_and_never_empty() -> None:
    rng = np.random.default_rng(1)
    calib_probs, calib_levels = synthetic(262, rng)
    test_probs, _ = synthetic(2000, rng)
    previous = np.zeros((2000, 4), dtype=bool)
    for alpha in (0.5, 0.3, 0.2, 0.1, 0.05, 0.01):
        sets, _ = conformal_sets("ordinal", calib_probs, calib_levels, test_probs, alpha)
        assert is_contiguous(sets).all()
        assert sets.any(axis=1).all()
        assert (sets | ~previous).all()  # contains the set of the larger alpha
        previous = sets


def test_contiguity_and_metrics_hand_computed() -> None:
    sets = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1]], dtype=bool)
    assert is_contiguous(sets).tolist() == [False, True, True, True]
    result = set_metrics(sets, np.array([0, 1, 2, 3]))
    assert (result["coverage"], result["set_size"]) == (0.75, 1.25)
    assert (result["singletons"], result["empty"], result["with_gap"]) == (0.25, 0.25, 0.25)
    assert result["coverage_level2"] == 0


def test_reviewing_large_ordinal_sets_is_a_max_probability_threshold() -> None:
    """More than one level in the set means exactly: highest probability <= q."""
    rng = np.random.default_rng(2)
    calib_probs, calib_levels = synthetic(262, rng)
    test_probs, _ = synthetic(2000, rng)
    sets, q = conformal_sets("ordinal", calib_probs, calib_levels, test_probs, 0.10)
    np.testing.assert_array_equal(sets.sum(axis=1) > 1, test_probs.max(axis=1) <= q)
