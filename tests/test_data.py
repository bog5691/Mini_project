"""Tests for label mapping and ELPV loading (SPEC Sections 4 and 16)."""

import numpy as np
import pytest

from uncertainpv.data import ELPV_ROOT, level_to_prob, load_elpv, prob_to_level


@pytest.mark.parametrize(
    ("prob", "level"),
    [(0.0, 0), (0.3333, 1), (1 / 3, 1), (0.66, 2), (0.6667, 2), (2 / 3, 2), (1.0, 3)],
)
def test_prob_to_level(prob: float, level: int) -> None:
    assert prob_to_level(prob) == level


def test_round_trip_for_the_four_values() -> None:
    probs = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    np.testing.assert_allclose(level_to_prob(prob_to_level(probs)), probs)


@pytest.mark.parametrize("bad", [0.5, -1 / 3, 4 / 3, float("nan")])
def test_unexpected_probability_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        prob_to_level(np.array([0.0, bad]))


@pytest.mark.skipif(not ELPV_ROOT.exists(), reason="ELPV is not cloned")
def test_dataset_matches_spec() -> None:
    data = load_elpv()
    assert data.images.shape == (2624, 300, 300)
    assert data.images.dtype == np.uint8
    assert len(data.probs) == len(data.types) == len(data) == 2624
    # Counts given in SPEC Section 4.
    assert np.bincount(data.levels).tolist() == [1508, 295, 106, 715]
