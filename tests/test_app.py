"""Bundle, heat maps, review logic and the app, with a tiny untrained model."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from uncertainpv.data import (
    LEVEL_NAMES,
    PROJECT_ROOT,
    SPLIT_PARTS,
    CellDataset,
    make_final_split,
    resize_images,
)
from uncertainpv.explain import grad_cam, overlay
from uncertainpv.export import calibrate_bundle, write_bundle
from uncertainpv.inference import CellResults, load_bundle
from uncertainpv.models import build_model
from uncertainpv.modules_sim import make_mosaic
from uncertainpv.review import annotate_module, module_flag, review_queue, set_text

RNG = np.random.default_rng(0)
CELLS = RNG.integers(0, 256, (60, 300, 300), dtype=np.uint8)
APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")


@pytest.fixture(scope="module")
def bundle_root(tmp_path_factory) -> Path:
    """Folder with one complete bundle of two untrained models and a demo module."""
    root = tmp_path_factory.mktemp("bundles")
    torch.manual_seed(0)
    weights = [
        build_model("mobilenetv3_small_100", "coral", 0.3, False).state_dict() for _ in range(2)
    ]
    config = {
        "members": 2, "backbone": "mobilenetv3_small_100", "head": "coral", "dropout": 0.3,
        "image_size": 64, "mean": 0.5, "std": 0.2, "class_names": list(LEVEL_NAMES),
    }  # fmt: skip
    levels = np.repeat([0, 1, 2, 3], [150, 30, 10, 72])
    logits = -np.sort(-RNG.normal(0, 2, (2, 262, 3)) - levels[None, :, None] + 1.5, axis=-1)
    write_bundle(root / "bundle", weights, config,
                 calibrate_bundle("coral", logits, levels, logits, levels))  # fmt: skip
    demo = root / "bundle" / "demo"
    demo.mkdir()
    Image.fromarray(make_mosaic(CELLS)).save(demo / "demo module A.png")
    (demo / "demo module A.json").write_text(json.dumps({"levels": [0] * 60}))
    return root


def results(probs: list[list[float]], sets: list[list[int]], grades: list[int]) -> CellResults:
    return CellResults(np.array(probs), np.array(grades), np.array(sets, dtype=bool))


EXAMPLE = results(
    [[0.9, 0.1, 0, 0], [0.1, 0.5, 0.3, 0.1], [0, 0, 0.1, 0.9], [0.3, 0.3, 0.2, 0.2]],
    [[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1], [1, 1, 1, 1]],
    [0, 1, 3, 1],
)


def test_final_split_shares() -> None:
    levels = RNG.permutation(np.repeat([0, 1, 2, 3], [1508, 295, 106, 715]))
    split = make_final_split(levels)
    for part, share in zip(SPLIT_PARTS, (0.7, 0.1, 0.1, 0.1)):
        assert len(split[part]) / len(levels) == pytest.approx(share, abs=0.005)


def test_bundle_preprocesses_like_training(bundle_root: Path) -> None:
    bundle = load_bundle(bundle_root / "bundle")
    dataset = CellDataset(resize_images(CELLS, 64), np.zeros(60, int), 0.5, 0.2)
    expected = torch.stack([dataset[i][0] for i in range(60)])
    torch.testing.assert_close(bundle.to_input(CELLS).float(), expected)
    probs = bundle.probabilities(CELLS)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    wide, narrow = bundle.interpret(probs, "0.05").sets, bundle.interpret(probs, "0.10").sets
    assert (wide | ~narrow).all()  # 95% sets contain the 90% sets


def test_calibration_uses_the_right_split() -> None:
    """Changing calib may only change qhat (and tau, which needs the sets)."""
    levels = np.repeat([0, 1, 2, 3], [150, 30, 10, 72])
    val, calib, other = (
        -np.sort(-RNG.normal(0, 2, (2, 262, 3)), axis=-1) for _ in range(3)
    )
    a = calibrate_bundle("coral", val, levels, calib, levels)
    b = calibrate_bundle("coral", val, levels, other, levels)
    assert a["temperature"] == b["temperature"]
    assert a["r4_threshold"] == b["r4_threshold"]
    assert a["qhat"] != b["qhat"]


def test_heat_map_differs_between_models(bundle_root: Path) -> None:
    bundle = load_bundle(bundle_root / "bundle")
    image = bundle.to_input(CELLS[:1]).float()
    maps = [grad_cam([m], "mobilenetv3_small_100", "coral", image) for m in bundle.models]
    for heat in maps:
        assert heat.shape == (64, 64)
        assert heat.min() >= 0 and heat.max() <= 1
    assert not np.allclose(maps[0], maps[1])
    picture = overlay(CELLS[0], maps[0])
    assert picture.shape == (300, 300, 3) and picture.dtype == np.uint8
    no_heat = overlay(CELLS[0], np.zeros((64, 64)))
    np.testing.assert_array_equal(no_heat[..., 0], CELLS[0])


def test_review_queue_order_and_text() -> None:
    queue = review_queue(EXAMPLE, np.array([[0, 0], [0, 1], [1, 0], [1, 1]]))
    assert queue["predicted level"].tolist() == [3, 1, 1, 0]
    assert queue["set"].tolist() == ["3", "0-3", "1-2", "0"]  # entropy breaks the tie
    assert queue.loc[0, ["row", "col"]].tolist() == [2, 1]  # counted from 1
    assert set_text(np.array([False, True, True, False])) == "1-2"


def test_module_flags() -> None:
    assert module_flag(EXAMPLE, "R1") and module_flag(EXAMPLE, "R3")
    assert module_flag(EXAMPLE, "R2", 0.4) and not module_flag(EXAMPLE, "R2", 0.5)
    assert module_flag(EXAMPLE, "R4", 0.99) and not module_flag(EXAMPLE, "R4", 1.01)


def test_annotated_image_size() -> None:
    assert annotate_module(CELLS[:4], EXAMPLE, 2, 2, selected=1).shape == (220, 220, 3)


def run_app(root: Path, monkeypatch) -> AppTest:
    monkeypatch.setenv("UNCERTAINPV_BUNDLES", str(root))
    return AppTest.from_file(APP, default_timeout=60).run()


def png(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "PNG")
    return buffer.getvalue()


def test_app_demo_module_end_to_end(bundle_root: Path, monkeypatch) -> None:
    app = run_app(bundle_root, monkeypatch)
    assert not app.exception
    assert app.sidebar.radio[0].options[0] == "Demo module A"
    assert len(app.error) + len(app.success) == 1  # exactly one decision banner
    assert len(app.dataframe[0].value) == 60
    for rule in ("R1", "R2", "R3", "R4"):
        app.sidebar.selectbox[0].set_value(rule).run()
        assert not app.exception
    app.selectbox[1].set_value(3).run()  # another cell in the inspector
    assert not app.exception


def test_app_upload_and_bad_input(bundle_root: Path, monkeypatch) -> None:
    app = run_app(bundle_root, monkeypatch)
    app.sidebar.radio[0].set_value("Upload an image").run()
    assert not app.exception and "Upload an EL image" in app.info[0].value

    app.file_uploader[0].upload("module.png", png(make_mosaic(CELLS)), "image/png").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 60

    app.file_uploader[0].upload("small.png", png(CELLS[0][:40, :40]), "image/png").run()
    assert not app.exception and "too small" in app.error[0].value

    app.file_uploader[0].upload("text.png", b"not an image", "image/png").run()
    assert not app.exception and "could not be read" in app.error[0].value


def test_app_without_bundle(tmp_path: Path, monkeypatch) -> None:
    app = run_app(tmp_path, monkeypatch)
    assert not app.exception and "No model found" in app.error[0].value
