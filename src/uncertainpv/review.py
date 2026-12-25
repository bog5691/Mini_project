"""Module decision, annotated module image and review queue for the app (SPEC Section 14)."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from uncertainpv.inference import CellResults
from uncertainpv.metrics import DEFECTIVE_FROM
from uncertainpv.modules_sim import make_mosaic, rule_r1, rule_r2, rule_r3, rule_r4

LEVEL_COLOURS = ("#2e9e5b", "#e0b400", "#f07818", "#d03030")  # level 0 green to 3 red
TILE = 110  # pixels per cell in the annotated image


def set_text(levels_in_set: np.ndarray) -> str:
    """[False, True, True, False] -> "1-2"."""
    levels = np.flatnonzero(levels_in_set)
    return str(levels[0]) if len(levels) == 1 else f"{levels[0]}-{levels[-1]}"


def module_flag(results: CellResults, rule: str, cutoff: float | None = None) -> bool:
    """Apply one of the rules R1 to R4. `cutoff` is needed for R2 and R4."""
    module = np.arange(len(results.grades))[None]  # all cells belong to one module
    flags = {
        "R1": lambda: rule_r1(results.sets, module),
        "R2": lambda: rule_r2(results.sets, module, cutoff),
        "R3": lambda: rule_r3(results.grades, module),
        "R4": lambda: rule_r4(results.probs, module, cutoff),
    }
    return bool(flags[rule]()[0])


def count_text(count: int, what: str) -> str:
    return f"{count} cell{'' if count == 1 else 's'} {what}"


def reason(results: CellResults) -> str:
    """Short explanation next to the module decision."""
    severe = int((results.grades >= DEFECTIVE_FROM).sum())
    return (
        f"{count_text(severe, 'graded level 2 or 3')}, "
        f"{count_text(int(results.uncertain.sum()), 'uncertain')}, "
        f"highest probability of level 2 or 3: {results.severe_prob.max():.0%}"
    )


def review_queue(results: CellResults, positions: np.ndarray) -> pd.DataFrame:
    """All cells, worst first: by predicted level, then by entropy. Rows count from 1."""
    table = pd.DataFrame(
        {
            "row": positions[:, 0] + 1,
            "col": positions[:, 1] + 1,
            "predicted level": results.grades,
            "set": [set_text(s) for s in results.sets],
            "entropy": results.entropy.round(3),
            "max prob": results.max_prob.round(3),
            "P(level 2 or 3)": results.severe_prob.round(3),
        }
    )
    order = np.lexsort((-results.entropy, -results.grades))
    return table.iloc[order].reset_index(drop=True)


def _rgb(hex_colour: str) -> tuple[int, int, int]:
    return tuple(int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))


def _tag(image: np.ndarray, text: str, corner: tuple[int, int], colour, text_colour) -> None:
    """Small filled label with its top left at `corner` (x, y)."""
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    x, y = corner
    cv2.rectangle(image, (x, y), (x + width + 8, y + height + 10), colour, -1)
    cv2.putText(image, text, (x + 4, y + height + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                text_colour, 2, cv2.LINE_AA)  # fmt: skip


def annotate_module(
    cells: np.ndarray, results: CellResults, rows: int, cols: int, selected: int | None = None
) -> np.ndarray:
    """Module image (RGB): frame and number = predicted level, white badge = uncertain set."""
    small = np.stack([cv2.resize(c, (TILE, TILE), interpolation=cv2.INTER_AREA) for c in cells])
    image = np.repeat(make_mosaic(small, rows, cols)[..., None], 3, axis=2)
    for index, grade in enumerate(results.grades):
        y, x = (index // cols) * TILE, (index % cols) * TILE
        colour = _rgb(LEVEL_COLOURS[grade])
        cv2.rectangle(image, (x + 3, y + 3), (x + TILE - 4, y + TILE - 4), colour, 4)
        _tag(image, str(grade), (x + 3, y + 3), colour, (0, 0, 0) if grade == 1 else (255,) * 3)
        if results.uncertain[index]:
            _tag(image, set_text(results.sets[index]), (x + TILE - 50, y + TILE - 29),
                 (255, 255, 255), (0, 0, 0))  # fmt: skip
        if index == selected:
            cv2.rectangle(image, (x, y), (x + TILE - 1, y + TILE - 1), (60, 160, 255), 3)
    return image
