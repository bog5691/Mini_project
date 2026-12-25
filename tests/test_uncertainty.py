"""Temperature scaling, calibration metrics, entropy and the ensemble."""

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, softmax

from uncertainpv import experiments, uncertainty
from uncertainpv.calibrate import averaged_probs, fit_temperature
from uncertainpv.metrics import brier, ece, ece_floor
from uncertainpv.models import outputs_to_level

RNG = np.random.default_rng(0)


def sample_levels(probs: np.ndarray) -> np.ndarray:
    """Draw labels from the stated probabilities, so that these are exactly right."""
    return (RNG.random((len(probs), 1)) > probs.cumsum(axis=1)[:, :3]).sum(axis=1)


def test_temperature_spec_example() -> None:
    logits = np.array([[[2.0, 1.0, 0.0, -1.0]]])
    np.testing.assert_allclose(
        averaged_probs("ce", logits, 2.0)[0], softmax([1.0, 0.5, 0.0, -0.5])
    )


@pytest.mark.parametrize("head", ["ce", "coral"])
def test_fit_temperature_recovers_known_value(head: str) -> None:
    outputs = 3 if head == "coral" else 4
    logits = RNG.normal(0, 2, (1, 20000, outputs))
    if head == "coral":
        logits = -np.sort(-logits, axis=-1)  # thresholds in order
    levels = sample_levels(averaged_probs(head, logits))
    assert fit_temperature(head, 3 * logits, levels) == pytest.approx(3, rel=0.05)


def test_coral_is_scaled_before_the_sigmoid() -> None:
    probs = averaged_probs("coral", np.array([[[2.0, 0.0, -2.0]]]), 2.0)
    g = expit([1.0, 0.0, -1.0])
    np.testing.assert_allclose(probs[0], [1 - g[0], g[0] - g[1], g[1] - g[2], g[2]])


def test_averaging_is_over_probabilities_not_logits() -> None:
    logits = RNG.normal(size=(5, 7, 4))
    expected = np.mean([softmax(m, axis=1) for m in logits], axis=0)
    np.testing.assert_allclose(averaged_probs("soft", logits), expected)


def test_ece_calibrated_and_overconfident() -> None:
    probs = RNG.dirichlet(np.ones(4), 50000)
    levels = sample_levels(probs)
    assert ece(levels, probs) < 0.02
    overconfident = probs**4 / (probs**4).sum(axis=1, keepdims=True)
    assert ece(levels, overconfident) > 0.1


def test_ece_hand_computed() -> None:
    """Confidence 0.9 and accuracy 0.8 in the only used bin gives 0.1."""
    probs = np.tile([0.9, 0.1, 0.0, 0.0], (10, 1))
    assert ece(np.array([0] * 8 + [1] * 2), probs) == pytest.approx(0.1)


def test_ece_floor_matches_simulated_calibrated_labels() -> None:
    probs = RNG.dirichlet(np.ones(4), 500)
    simulated = np.mean([ece(sample_levels(probs), probs) for _ in range(300)])
    assert ece_floor(probs) == pytest.approx(simulated, rel=0.1)


def test_brier_and_entropy_hand_computed() -> None:
    probs = np.array([[0.5, 0.5, 0, 0], [1.0, 0, 0, 0]])
    np.testing.assert_allclose(uncertainty.entropy(probs), [np.log(2), 0], atol=1e-9)
    assert brier(np.array([0, 0]), probs) == pytest.approx(0.25)
    np.testing.assert_allclose(uncertainty.one_minus_max(probs), [0.5, 0])


@pytest.mark.parametrize("head", ["ce", "coral"])
def test_level_from_probs_matches_training_rule(head: str) -> None:
    logits = RNG.normal(0, 2, (500, 3 if head == "coral" else 4))
    if head == "coral":
        logits = -np.sort(-logits, axis=-1)
    probs = averaged_probs(head, logits[None])
    np.testing.assert_array_equal(
        uncertainty.probs_to_level(head, probs), outputs_to_level(head, logits)
    )


def write_runs(folder: Path, name: str) -> None:
    """Fake preds.npz files of a complete ensemble for seed 0, fold 0."""
    for member in range(experiments.ENSEMBLE_SIZE):
        out = folder / experiments.member_name(name, member) / "seed0_fold0"
        out.mkdir(parents=True)
        arrays = {}
        for part in ("val", "calib", "test"):
            arrays[f"{part}_ids"] = np.arange(50)
            arrays[f"{part}_level"] = np.arange(50) % 4
            arrays[f"{part}_logits"] = RNG.normal(size=(50, 4)) + member
            arrays[f"{part}_mc_logits"] = RNG.normal(size=(20, 50, 4))
        np.savez(out / "preds.npz", **arrays)


def test_methods_and_temperature_uses_validation_only(monkeypatch, tmp_path: Path) -> None:
    name = "resnet18_ce"
    write_runs(tmp_path, name)
    monkeypatch.setattr(uncertainty, "run_dir", lambda n, s, f: tmp_path / n / f"seed{s}_fold{f}")
    shapes = {
        method: uncertainty.load_logits(name, method, 0, 0, "test")[2].shape
        for method in uncertainty.METHODS
    }
    assert shapes == {
        "single": (1, 50, 4), "mc_dropout": (20, 50, 4), "ensemble": (5, 50, 4)
    }  # fmt: skip

    before = [uncertainty.temperature.__wrapped__(name, m, 0, 0) for m in uncertainty.METHODS]
    for path in tmp_path.rglob("preds.npz"):  # destroy everything except validation
        arrays = dict(np.load(path))
        for key in arrays:
            if not key.startswith("val"):
                arrays[key] = np.zeros_like(arrays[key])
        np.savez(path, **arrays)
    after = [uncertainty.temperature.__wrapped__(name, m, 0, 0) for m in uncertainty.METHODS]
    assert before == after


def test_training_seeds_are_all_different() -> None:
    seeds = {
        experiments.member_train_seed(s, m)
        for s in experiments.STAGE_B_SEEDS
        for m in range(experiments.ENSEMBLE_SIZE)
    }
    assert len(seeds) == 15
    assert experiments.member_train_seed(2, 0) == 2  # member 0 is the Stage B run


def test_final_choice_uses_validation(monkeypatch) -> None:
    def fake_metrics(name: str, seed: int, fold: int) -> dict:
        best = name in ("mobilenetv3_small_100_soft", "resnet18_soft", "resnet18_coral")
        score = 0.9 if name == "mobilenetv3_small_100_soft" else 0.7 if best else 0.5
        return {"val": {"qwk": score}, "test": {"qwk": 1 - score}}

    monkeypatch.setattr(experiments, "load_metrics", fake_metrics)
    assert experiments.select_final()["selected"] == "mobilenetv3_small_100_soft"
