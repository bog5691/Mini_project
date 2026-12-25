"""Split tests (SPEC Section 16): no leakage, proportions kept, reproducible."""

from pathlib import Path

import numpy as np
import pytest

from uncertainpv.data import (
    NUM_FOLDS,
    SPLIT_PARTS,
    check_split,
    load_split,
    make_split,
    save_split,
)

# Same class counts as ELPV, so this test does not need the images.
LEVELS = np.random.default_rng(0).permutation(np.repeat([0, 1, 2, 3], [1508, 295, 106, 715]))


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("fold", range(NUM_FOLDS))
def test_split_is_disjoint_and_stratified(seed: int, fold: int) -> None:
    split = make_split(LEVELS, seed, fold)
    for i, a in enumerate(SPLIT_PARTS):
        for b in SPLIT_PARTS[i + 1 :]:
            assert not set(split[a]) & set(split[b])
    overall = np.bincount(LEVELS) / len(LEVELS)
    for part, share in zip(SPLIT_PARTS, (0.6, 0.1, 0.1, 0.2)):
        assert abs(len(split[part]) / len(LEVELS) - share) < 0.005
        actual = np.bincount(LEVELS[split[part]], minlength=4) / len(split[part])
        np.testing.assert_allclose(actual, overall, atol=0.01)


def test_test_folds_cover_every_cell_once() -> None:
    tests = np.concatenate([make_split(LEVELS, 0, f)["test"] for f in range(NUM_FOLDS)])
    assert sorted(tests) == list(range(len(LEVELS)))


def test_same_seed_same_split_and_file_round_trip(tmp_path: Path) -> None:
    split = make_split(LEVELS, 1, 2)
    save_split(split, tmp_path / "s.json")
    loaded = load_split(tmp_path / "s.json", len(LEVELS))
    again = make_split(LEVELS, 1, 2)
    for part in SPLIT_PARTS:
        assert np.array_equal(loaded[part], split[part])
        assert np.array_equal(again[part], split[part])


def test_leaking_split_is_rejected() -> None:
    split = make_split(LEVELS, 0, 0)
    split["train"] = np.append(split["train"], split["test"][0])
    with pytest.raises(ValueError, match="Leakage"):
        check_split(split, len(LEVELS))
