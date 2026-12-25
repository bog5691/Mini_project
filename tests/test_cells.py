"""Mosaic round trip (SPEC Section 12c) and input checks for the cell extraction."""

import cv2
import numpy as np
import pytest

from uncertainpv.cells import extract_cells, rectify, to_grayscale
from uncertainpv.data import ELPV_ROOT, load_elpv
from uncertainpv.modules_sim import make_mosaic


@pytest.fixture(scope="module")
def cells() -> np.ndarray:
    """60 ELPV cells, or smooth synthetic ones if the dataset is missing."""
    rng = np.random.default_rng(0)
    if ELPV_ROOT.exists():
        images = load_elpv().images
        return images[rng.choice(len(images), 60, replace=False)]
    noise = rng.integers(60, 256, (60, 12, 12), dtype=np.uint8)
    return np.stack([cv2.resize(n, (300, 300), interpolation=cv2.INTER_CUBIC) for n in noise])


def difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(float) - b.astype(float)).mean())


def test_round_trip_is_exact(cells: np.ndarray) -> None:
    crops, positions = extract_cells(make_mosaic(cells), 6, 10)
    np.testing.assert_array_equal(crops, cells)
    assert positions[0].tolist() == [0, 0]
    assert positions[13].tolist() == [1, 3]
    assert positions[-1].tolist() == [5, 9]


def test_round_trip_with_dark_border(cells: np.ndarray) -> None:
    image = cv2.copyMakeBorder(make_mosaic(cells), 80, 130, 200, 90, cv2.BORDER_CONSTANT, value=2)
    crops, _ = extract_cells(image, 6, 10, crop=True)
    assert difference(crops, cells) < 6
    without, _ = extract_cells(image, 6, 10)
    assert difference(without, cells) > 2 * difference(crops, cells)


def test_round_trip_with_tilted_module(cells: np.ndarray) -> None:
    mosaic = make_mosaic(cells)
    height, width = mosaic.shape
    corners = np.float32([[150, 90], [3080, 200], [3010, 1950], [70, 1820]])
    outline = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(outline, corners)
    photo = cv2.warpPerspective(mosaic, matrix, (3200, 2050))
    crops, _ = extract_cells(photo, 6, 10, corners=corners)
    assert difference(crops, cells) < 6


def test_colour_and_16_bit_give_the_same_gray(cells: np.ndarray) -> None:
    gray = cells[0]
    np.testing.assert_array_equal(to_grayscale(np.dstack([gray] * 3)), gray)
    np.testing.assert_array_equal(to_grayscale(np.dstack([gray] * 4)), gray)
    np.testing.assert_array_equal(to_grayscale(gray.astype(np.uint16) * 257), gray)


def test_bad_input_gives_clear_errors() -> None:
    image = np.full((600, 1000), 100, np.uint8)
    with pytest.raises(ValueError, match="at least 1"):
        extract_cells(image, 0, 10)
    with pytest.raises(ValueError, match="too small"):
        extract_cells(image, 6, 500)
    with pytest.raises(ValueError, match="8-bit or 16-bit"):
        extract_cells(image.astype(float))
    with pytest.raises(ValueError, match="No module found"):
        extract_cells(np.zeros((600, 1000), np.uint8), crop=True)
    with pytest.raises(ValueError, match="top left"):  # wrong order of the corners
        rectify(image, np.array([[0, 0], [0, 500], [900, 500], [900, 0]]))
