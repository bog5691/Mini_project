"""Cut a module image into its cells, v1: the user gives the grid size (SPEC 12c)."""

from __future__ import annotations

import cv2
import numpy as np

CELL_SIZE = 300  # pixels, as in ELPV


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """8-bit grayscale from a gray, RGB or RGBA image with 8 or 16 bits."""
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError(f"Not an image: array of shape {image.shape}")
    if image.dtype == np.uint16:
        image = np.round(image / 257).astype(np.uint8)  # 65535 / 257 = 255
    if image.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit or 16-bit image, got {image.dtype}")
    if image.ndim == 2:
        return image
    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0]
    if channels in (3, 4):
        return cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Expected 1, 3 or 4 colour channels, got {channels}")


def crop_to_module(gray: np.ndarray) -> np.ndarray:
    """Remove a dark background: bounding box of the largest bright region (Otsu).

    Needs a module that is clearly brighter than its surroundings and not tilted.
    """
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Bridge the dark gaps between cells and dark defects, so that the module is one piece.
    size = max(3, min(gray.shape) // 20)
    pad = size  # without a margin, closing would distort the image border
    mask = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    mask = mask[pad:-pad, pad:-pad]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No module found: the image has no bright region")
    x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return gray[y : y + height, x : x + width]


def rectify(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Straighten a tilted module.

    corners: (x, y) of the module's outer corners in the order top left, top right,
    bottom right, bottom left. The result has the size of the longest opposite sides.
    """
    corners = np.asarray(corners, dtype=np.float32)
    if corners.shape != (4, 2):
        raise ValueError("Exactly 4 corner points (x, y) are needed")
    if not cv2.isContourConvex(corners) or cv2.contourArea(corners, oriented=True) <= 0:
        raise ValueError("Give the corners as top left, top right, bottom right, bottom left")
    top_left, top_right, bottom_right, bottom_left = corners
    width = max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    height = max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
    width, height = round(float(width)), round(float(height))
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(gray, matrix, (width, height), flags=cv2.INTER_LINEAR)


def split_grid(gray: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Equal crops, row by row: images (rows * cols, 300, 300) and their (row, col)."""
    if rows < 1 or cols < 1:
        raise ValueError("Rows and columns must be at least 1")
    height, width = gray.shape
    if height < 10 * rows or width < 10 * cols:
        raise ValueError(f"A {width} x {height} image is too small for {rows} x {cols} cells")
    y_edges = np.round(np.linspace(0, height, rows + 1)).astype(int)
    x_edges = np.round(np.linspace(0, width, cols + 1)).astype(int)
    crops, positions = [], []
    for row in range(rows):
        for col in range(cols):
            crop = gray[y_edges[row] : y_edges[row + 1], x_edges[col] : x_edges[col + 1]]
            shrinking = min(crop.shape) > CELL_SIZE
            method = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
            crops.append(cv2.resize(crop, (CELL_SIZE, CELL_SIZE), interpolation=method))
            positions.append((row, col))
    return np.stack(crops), np.array(positions)


def extract_cells(
    image: np.ndarray,
    rows: int = 6,
    cols: int = 10,
    crop: bool = False,
    corners: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Module image to cell images and their (row, col).

    With `corners` the module is straightened; otherwise `crop` can remove a dark border.
    """
    gray = to_grayscale(image)
    if corners is not None:
        gray = rectify(gray, corners)
    elif crop:
        gray = crop_to_module(gray)
    return split_grid(gray, rows, cols)
