"""Training tests on small synthetic images (no download, no dataset needed)."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from uncertainpv.data import (
    CellDataset,
    ElpvData,
    make_split,
    normalisation_stats,
    train_augmentation,
)
from uncertainpv.train import MC_PASSES, Config, run_fold, training_loader

CONFIG = Config(
    name="smoke", backbone="resnet18", head="reg", pretrained=False, image_size=64,
    dropout=0.3, lr=3e-4, weight_decay=1e-4, epochs=1, batch_size=16, patience=7,
    seeds=[0], folds=[0],
)  # fmt: skip


@pytest.fixture
def data() -> ElpvData:
    levels = np.arange(64) % 4
    images = np.random.default_rng(0).integers(0, 256, (64, 300, 300), dtype=np.uint8)
    return ElpvData(images, levels / 3, levels, np.array(["mono"] * 64))


def test_smoke_run_writes_expected_files_and_is_repeatable(
    data: ElpvData, tmp_path: Path
) -> None:
    split = make_split(data.levels, 0, 0)
    for name in ("a", "b"):
        run_fold(CONFIG, data, split, 0, 0, tmp_path / name)
    files = {p.name for p in (tmp_path / "a").iterdir()}
    assert files == {"config.yaml", "metrics.json", "preds.npz"}

    metrics = json.loads((tmp_path / "a" / "metrics.json").read_text())
    assert "calib" not in metrics  # the calibration split must never be scored
    first = np.load(tmp_path / "a" / "preds.npz")
    second = np.load(tmp_path / "b" / "preds.npz")
    for part in ("val", "calib", "test"):
        assert np.array_equal(first[f"{part}_ids"], split[part])
        assert first[f"{part}_logits"].shape == (len(split[part]), 1)
        np.testing.assert_allclose(first[f"{part}_logits"], second[f"{part}_logits"], atol=1e-5)


def test_held_out_images_cannot_influence_training(data: ElpvData, tmp_path: Path) -> None:
    """Destroying the calib and test images must not change the val predictions."""
    split = make_split(data.levels, 0, 0)
    run_fold(CONFIG, data, split, 0, 0, tmp_path / "a")
    data.images[np.concatenate([split["calib"], split["test"]])] = 0
    run_fold(CONFIG, data, split, 0, 0, tmp_path / "b")
    a, b = (np.load(tmp_path / n / "preds.npz") for n in ("a", "b"))
    np.testing.assert_allclose(a["val_logits"], b["val_logits"], atol=1e-5)
    assert not np.allclose(a["test_logits"], b["test_logits"])


def test_balanced_sampler_only_changes_which_training_cells_are_drawn() -> None:
    levels = np.repeat([0, 1, 2, 3], [570, 110, 40, 280])
    train_set = CellDataset(np.zeros((1000, 8, 8), dtype=np.uint8), levels, 0.5, 0.2)

    def drawn(balanced: bool) -> np.ndarray:
        loader = training_loader(train_set, replace(CONFIG, balanced_sampler=balanced), seed=0)
        return np.bincount(np.concatenate([batch.numpy() for _, batch in loader]), minlength=4)

    assert drawn(False).tolist() == [570, 110, 40, 280]  # default: every cell once
    assert drawn(True).sum() == 1000
    np.testing.assert_allclose(drawn(True) / 1000, 0.25, atol=0.05)


def test_only_augmented_dataset_varies(data: ElpvData) -> None:
    mean, std = normalisation_stats(data.images)
    plain = CellDataset(data.images, data.levels, mean, std)
    augmented = CellDataset(data.images, data.levels, mean, std, train_augmentation(0))
    assert plain[0][0].shape == augmented[0][0].shape == (1, 300, 300)
    assert plain[0][0].equal(plain[0][0])
    assert any(not augmented[0][0].equal(plain[0][0]) for _ in range(5))


@pytest.mark.parametrize("head", ["soft", "coral"])
def test_probability_heads_save_probs_and_mc_dropout(
    data: ElpvData, tmp_path: Path, head: str
) -> None:
    split = make_split(data.levels, 0, 0)
    result = run_fold(replace(CONFIG, head=head), data, split, 0, 0, tmp_path)
    preds = np.load(tmp_path / "preds.npz")
    for part in ("val", "calib", "test"):
        logits = preds[f"{part}_logits"]
        np.testing.assert_allclose(preds[f"{part}_probs"].sum(axis=1), 1)
        assert preds[f"{part}_mc_logits"].shape == (MC_PASSES, *logits.shape)
    assert "val_nll" in result["history"][0]
    assert ("coral_clip_rate" in result["test"]) == (head == "coral")


def test_train_seed_changes_training_but_not_the_split(data: ElpvData, tmp_path: Path) -> None:
    split = make_split(data.levels, 0, 0)
    run_fold(CONFIG, data, split, 0, 0, tmp_path / "default")
    run_fold(CONFIG, data, split, 0, 0, tmp_path / "same", train_seed=0)
    result = run_fold(CONFIG, data, split, 0, 0, tmp_path / "other", train_seed=100)
    default, same, other = (
        np.load(tmp_path / n / "preds.npz") for n in ("default", "same", "other")
    )
    assert (result["seed"], result["train_seed"]) == (0, 100)
    assert np.array_equal(default["test_ids"], other["test_ids"])
    np.testing.assert_allclose(default["test_logits"], same["test_logits"], atol=1e-5)
    assert not np.allclose(default["test_logits"], other["test_logits"])
