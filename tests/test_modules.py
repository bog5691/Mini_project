"""Simulated modules, flag rules and tau tuning."""

import numpy as np
import pytest

from uncertainpv.modules_sim import (
    SEVERE_COUNTS,
    flag_metrics,
    make_mosaic,
    needs_review,
    rule_r1,
    rule_r2,
    rule_r3,
    rule_r4,
    severe_score,
    simulate_modules,
    tune_tau,
    tune_threshold,
)

LEVELS = np.repeat([0, 1, 2, 3], [300, 59, 21, 143])  # like one test fold


def test_simulated_modules() -> None:
    modules = simulate_modules(LEVELS, 3000, np.random.default_rng(0))
    assert modules.shape == (3000, 60)
    assert all(len(set(module)) == 60 for module in modules)
    severe = (LEVELS[modules] >= 2).sum(axis=1)
    assert set(severe) == set(SEVERE_COUNTS)
    assert np.mean(severe == 0) == pytest.approx(3 / 7, abs=0.03)
    np.testing.assert_array_equal(needs_review(LEVELS, modules), severe > 0)
    level1_share = np.mean(LEVELS[modules][LEVELS[modules] < 2] == 1)
    assert level1_share == pytest.approx(59 / 359, abs=0.01)
    again = simulate_modules(LEVELS, 3000, np.random.default_rng(0))
    np.testing.assert_array_equal(modules, again)


def test_flag_rules_hand_computed() -> None:
    sets = np.array(
        [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]], dtype=bool
    )
    grades = np.array([0, 0, 1, 3])
    modules = np.array([[0, 0, 0, 1], [0, 0, 2, 1], [0, 0, 0, 3]])
    assert rule_r1(sets, modules).tolist() == [False, True, True]
    assert rule_r2(sets, modules, 0.25).tolist() == [False, True, False]
    assert rule_r3(grades, modules).tolist() == [False, False, True]


def test_tune_tau() -> None:
    share = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.9])
    truth = np.array([True, True, True, True, False, False])
    assert tune_tau(share, truth, 0.0) == pytest.approx(5 / 60)  # below 0.1
    assert tune_tau(share, truth, 0.25) == pytest.approx(11 / 60)  # may miss 0.1
    assert tune_tau(np.zeros(4), np.ones(4, bool), 0.0) == -1


def test_flag_metrics_hand_computed() -> None:
    flagged = np.array([True, True, False, False, True])
    truth = np.array([True, True, True, False, False])
    result = flag_metrics(flagged, truth)
    assert result["review_rate"] == pytest.approx(0.6)
    assert result["missed_severe"] == pytest.approx(1 / 3)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["false_alarm"] == pytest.approx(0.5)


def test_mosaic_rejects_wrong_number_of_cells() -> None:
    with pytest.raises(ValueError, match="needs 60 cells"):
        make_mosaic(np.zeros((59, 300, 300), np.uint8))


def test_r4_hand_computed() -> None:
    probs = np.array([[0.9, 0.1, 0, 0], [0.5, 0.2, 0.2, 0.1], [0.1, 0.1, 0.2, 0.6]])
    modules = np.array([[0, 0], [0, 1], [1, 2]])
    np.testing.assert_allclose(severe_score(probs, modules), [0.0, 0.3, 0.8])
    assert rule_r4(probs, modules, 0.3).tolist() == [False, True, True]
    assert rule_r4(probs, modules, 0.31).tolist() == [False, False, True]


def test_tune_threshold_is_the_highest_allowed() -> None:
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.95])
    truth = np.array([True, True, True, True, True, False])
    assert tune_threshold(score, truth, 0.0) == 0.1
    assert tune_threshold(score, truth, 0.20) == 0.2  # misses exactly 1 of 5
    assert tune_threshold(score, truth, 0.39) == 0.2
    assert tune_threshold(score, truth, 0.40) == 0.3
