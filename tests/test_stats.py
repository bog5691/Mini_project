"""Statistics and head selection."""

import numpy as np
import pytest
from scipy import stats as scipy_stats

from uncertainpv import experiments
from uncertainpv.stats import corrected_t_test, holm, mcnemar


def test_corrected_t_test_reduces_to_paired_t_test_without_correction() -> None:
    differences = np.array([0.02, 0.01, 0.03, -0.01, 0.02])
    ordinary = scipy_stats.ttest_1samp(differences, 0).pvalue
    assert corrected_t_test(differences, 0.0) == pytest.approx(ordinary)
    assert corrected_t_test(differences, 1 / 3) > ordinary
    assert corrected_t_test(np.zeros(5), 1 / 3) == 1.0


def test_mcnemar_hand_computed() -> None:
    a = np.array([True] * 5 + [True] * 3)
    b = np.array([False] * 5 + [True] * 3)
    assert mcnemar(a, b) == pytest.approx(2 * 0.5**5)
    assert mcnemar(a, a) == 1.0


def test_holm_hand_computed() -> None:
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_selection_uses_validation_and_skips_reg_and_control(monkeypatch) -> None:
    val = {"reg": 0.9, "ce_ls": 0.8, "ce": 0.7, "soft": 0.5, "coral": 0.6}

    def fake_metrics(name: str, seed: int, fold: int) -> dict:
        head = experiments.config_by_name(name).head
        return {"val": {"qwk": val[head]}, "test": {"qwk": 1 - val[head]}}

    monkeypatch.setattr(experiments, "load_metrics", fake_metrics)
    selection = experiments.select_heads()
    assert selection["selected_heads"] == ["ce", "coral"]
    assert list(selection["mean_val_qwk"]) == ["reg", "ce_ls", "ce", "coral", "soft"]
