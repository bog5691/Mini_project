"""UncertainPV app: grade the cells of a module EL image and show what to check first.

Usage: streamlit run app/streamlit_app.py      (needs bundle/, see README.md)
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from uncertainpv.cells import extract_cells
from uncertainpv.data import LEVEL_NAMES, PROJECT_ROOT
from uncertainpv.explain import grad_cam, overlay
from uncertainpv.inference import Bundle, CellResults, load_bundle
from uncertainpv.review import (
    LEVEL_COLOURS,
    annotate_module,
    module_flag,
    reason,
    review_queue,
    set_text,
)

BUNDLES_ROOT = Path(os.environ.get("UNCERTAINPV_BUNDLES", PROJECT_ROOT))
UPLOAD = "Upload an image"
RULES = {
    "R4": "R4: most suspicious cell",
    "R1": "R1: any prediction set with level 2 or 3",
    "R2": "R2: share of uncertain cells",
    "R3": "R3: any cell graded 2 or 3",
}


@st.cache_resource(show_spinner="Loading the model ...")
def get_bundle(folder: str) -> Bundle:
    return load_bundle(Path(folder))


@st.cache_data(show_spinner="Grading the cells ...", max_entries=5)
def get_probabilities(folder: str, cells: np.ndarray) -> np.ndarray:
    return get_bundle(folder).probabilities(cells)


@st.cache_data(show_spinner="Computing the heat map ...", max_entries=100)
def get_heat_map(folder: str, cell: np.ndarray) -> np.ndarray:
    bundle = get_bundle(folder)
    image = bundle.to_input(cell[None]).float()
    return grad_cam(bundle.models, bundle.config["backbone"], bundle.config["head"], image)


def read_image(content: bytes) -> np.ndarray:
    """Image file to an 8-bit gray, 8-bit RGB or 16-bit gray array."""
    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except Exception as error:  # PIL raises many different types for broken files
        raise ValueError("This file could not be read as an image.") from error
    if image.mode.startswith("I"):  # 16-bit gray, which PIL may open as 32-bit
        pixels = np.asarray(image)
        if pixels.min() < 0 or pixels.max() > 65535:
            raise ValueError("Only 8-bit and 16-bit images are supported.")
        return pixels.astype(np.uint16)
    if image.mode == "F":
        raise ValueError("Only 8-bit and 16-bit images are supported.")
    return np.asarray(image if image.mode == "L" else image.convert("RGB"))


def choose_bundle() -> str:
    """Folder of the model. Stops with instructions if there is none."""
    folders = sorted(p.parent for p in BUNDLES_ROOT.glob("bundle*/model_config.yaml"))
    if not folders:
        st.error("No model found. Create `bundle/` first: see 'The app' in README.md.")
        st.stop()
    if len(folders) == 1:
        return str(folders[0])
    return str(st.sidebar.selectbox("Model", folders, format_func=lambda p: p.name))


def choose_image(folder: str) -> tuple[np.ndarray, list[int] | None]:
    """The module image, and the experts' levels if it is a demo module."""
    demos = {p.stem[0].upper() + p.stem[1:]: p for p in sorted(Path(folder, "demo").glob("*.png"))}
    choice = st.sidebar.radio("Module image", [*demos, UPLOAD])
    if choice in demos:
        path = demos[choice]
        st.sidebar.caption("Simulated from ELPV cells the model has never seen. 6 x 10 cells.")
        truth = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return read_image(path.read_bytes()), truth["levels"]
    file = st.sidebar.file_uploader(
        "EL image of one module", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
    )
    if file is None:
        st.info("Upload an EL image of one module in the sidebar, or choose a demo module.")
        st.stop()
    return read_image(file.getvalue()), None


def choose_corners(image: np.ndarray) -> np.ndarray | None:
    """Optional corner points for a tilted module."""
    with st.sidebar.expander("Straighten a tilted module"):
        if not st.checkbox("Use 4 corner points"):
            return None
        st.caption("Pixel positions of the module's outer corners, from the top left.")
        height, width = image.shape[:2]
        defaults = {"Top left": (0, 0), "Top right": (width, 0),
                    "Bottom right": (width, height), "Bottom left": (0, height)}  # fmt: skip
        corners = []
        for name, (x, y) in defaults.items():
            left, right = st.columns(2)
            corners.append((left.number_input(f"{name} x", 0, width, x),
                            right.number_input(f"{name} y", 0, height, y)))  # fmt: skip
        return np.array(corners, dtype=np.float32)


def choose_rule(calibration: dict, alpha: str) -> tuple[str, float | None]:
    """Module rule and its cut-off."""
    rule = st.sidebar.selectbox("Rule for the module", list(RULES), format_func=RULES.get)
    if rule == "R4":
        thresholds = calibration["r4_threshold"]
        missed = st.sidebar.select_slider(
            "Damaged modules it may miss (tuning target)", list(thresholds), value="0.10",
            format_func=lambda m: f"{float(m):.0%}",
            help="Fewer misses mean more false alarms. The real rates can differ.",
        )  # fmt: skip
        return rule, thresholds[missed]
    st.sidebar.caption("In our tests this rule flagged nearly every module.")
    if rule == "R2":
        tuned = float(np.clip(calibration["r2_tau"][alpha], 0, 1))
        return rule, st.sidebar.slider("Allowed share of uncertain cells", 0.0, 1.0, tuned)
    return rule, None


def probability_chart(probs: np.ndarray) -> go.Figure:
    names = [f"{level} {name}" for level, name in enumerate(LEVEL_NAMES)]
    figure = go.Figure(
        go.Bar(x=probs, y=names, orientation="h", marker_color=LEVEL_COLOURS,
               text=[f"{p:.0%}" for p in probs], textposition="outside", cliponaxis=False,
               hovertemplate="%{y}: %{x:.1%}<extra></extra>")
    )  # fmt: skip
    figure.update_layout(height=210, margin={"l": 0, "r": 40, "t": 10, "b": 0}, bargap=0.35)
    figure.update_xaxes(range=[0, 1], visible=False)
    figure.update_yaxes(autorange="reversed")
    return figure


def show_banner(results: CellResults, rule: str, cutoff: float | None) -> None:
    if module_flag(results, rule, cutoff):
        st.error(f"**Needs human review.** {reason(results)}.", icon="🔴")
    else:
        st.success(f"**Not flagged by this rule.** {reason(results)}.", icon="🟢")


def choose_cell(queue: pd.DataFrame, rows: int, cols: int) -> int:
    """Row and column selectors. Starts at the first cell of the review queue."""
    left, right = st.columns(2)
    row = left.selectbox("Row", range(1, rows + 1), index=int(queue.at[0, "row"]) - 1)
    col = right.selectbox("Column", range(1, cols + 1), index=int(queue.at[0, "col"]) - 1)
    return (row - 1) * cols + (col - 1)


def show_cell(folder: str, cell: np.ndarray, results: CellResults, index: int) -> None:
    grade = int(results.grades[index])
    levels = set_text(results.sets[index])
    st.markdown(f"**Level {grade}: {LEVEL_NAMES[grade]}**")
    st.markdown(
        f"Prediction set: **{levels}** &nbsp;·&nbsp; Entropy: **{results.entropy[index]:.2f}** "
        "(0 = certain, 1.39 = no idea)"
    )
    left, right = st.columns(2)
    left.image(cell, caption="Cell", width="stretch")
    heat = get_heat_map(folder, cell)
    caption = "Heat map (Grad-CAM)" if heat.any() else "Heat map: no region raised the grade"
    right.image(overlay(cell, heat), caption=caption, width="stretch")
    st.plotly_chart(probability_chart(results.probs[index]), width="stretch",
                    config={"displayModeBar": False})  # fmt: skip


def show_help() -> None:
    with st.expander("How to read this"):
        st.markdown(
            """
- **Levels:** 0 functional, 1 possibly functional, 2 possibly defective, 3 defective.
- **Predicted level:** the middle of the probabilities, not always the longest bar. With
  45% for level 0 and 55% spread over the higher levels, the prediction is not level 0.
- **Colours:** the frame and the number in the corner show the predicted level.
- **White badge:** the model is not sure. "1-2" means the level is probably 1 or 2.
- **Prediction set:** contains the true level for about 90% (or 95%) of all cells on
  average. For levels 1 and 2 it is right less often.
- **Review list:** highest level first, then the least certain cells.
- **Heat map:** bright regions pushed the grade up. Every cell has its own colour scale,
  so a healthy cell can have bright regions too. It does not prove where a defect is.
            """
        )


def main() -> None:
    st.set_page_config(page_title="UncertainPV", page_icon="🔆", layout="wide")
    st.title("UncertainPV: solar cell review")
    st.caption(
        "Decision-support tool trained on one public dataset (ELPV); "
        "not validated for production use."
    )
    folder = choose_bundle()
    bundle = get_bundle(folder)
    try:
        image, truth = choose_image(folder)
        if truth is None:
            left, right = st.sidebar.columns(2)
            rows = left.number_input("Cell rows", 1, 30, 6)
            cols = right.number_input("Cell columns", 1, 30, 10)
            crop = st.sidebar.checkbox("Remove a dark border")
            corners = choose_corners(image)
        else:
            rows, cols, crop, corners = 6, 10, False, None
        cells, positions = extract_cells(image, rows, cols, crop, corners)
    except ValueError as error:
        st.error(f"This image cannot be used. {error}")
        st.stop()

    alpha = st.sidebar.radio(
        "Prediction sets", list(bundle.calibration["qhat"]), horizontal=True,
        format_func=lambda a: f"{1 - float(a):.0%}",
        help="How often the set should contain the true level, on average over all cells.",
    )  # fmt: skip
    rule, cutoff = choose_rule(bundle.calibration, alpha)

    results = bundle.interpret(get_probabilities(folder, cells), alpha)
    queue = review_queue(results, positions)
    if truth is not None:  # demo modules only
        queue["expert level"] = [
            truth[(r - 1) * cols + (c - 1)] for r, c in zip(queue["row"], queue["col"])
        ]
    show_banner(results, rule, cutoff)

    left, right = st.columns([3, 2], gap="large")
    with right:
        st.subheader("Cell inspector")
        selected = choose_cell(queue, rows, cols)
        show_cell(folder, cells[selected], results, selected)
    with left:
        st.subheader("Module")
        st.image(annotate_module(cells, results, rows, cols, selected), width="stretch")
        st.caption("Number = predicted level. White badge = uncertain, with the possible levels. "
                   "Blue frame = cell in the inspector.")  # fmt: skip
        show_help()

    st.subheader("Cells to check first")
    st.dataframe(queue, width="stretch", hide_index=True)
    st.download_button("Download as CSV", queue.to_csv(index=False), "review_queue.csv", "text/csv")


main()
