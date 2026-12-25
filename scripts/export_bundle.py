"""Build bundle/ for the app from the final ensemble (SPEC Section 15). Runs on the CPU.

Usage: python scripts/export_bundle.py       (needs scripts/train_final.py)

Also checks that the bundle gives the same predictions on this computer as after
training, and compares Grad-CAM of the trained and of an untrained model.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from aggregate import INK, save_figure, write_table
from summarise_results import headline_numbers
from uncertainpv.conformal import set_metrics
from uncertainpv.data import (
    FINAL_SPLIT,
    LEVEL_NAMES,
    PROJECT_ROOT,
    load_elpv,
    load_split,
)
from uncertainpv.experiments import (
    ENSEMBLE_SIZE,
    final_run_dir,
    select_final,
)
from uncertainpv.explain import grad_cam, overlay
from uncertainpv.export import calibrate_bundle, write_bundle
from uncertainpv.inference import Bundle, load_bundle
from uncertainpv.metrics import brier, ece, grading_metrics, nll
from uncertainpv.models import build_model
from uncertainpv.modules_sim import COLS, ROWS, make_mosaic

BUNDLE_DIR = PROJECT_ROOT / "bundle"
NUMBERS_FILE = PROJECT_ROOT / "results" / "model_card.json"
# Severe cells in the demo modules. The cells are drawn at random, whatever the model says.
DEMOS = {"demo module A": 3, "demo module B": 0}


def load_members() -> tuple[list[dict], list[dict], list[dict]]:
    """Predictions, weights and metrics of the final models."""
    preds, weights, metrics = [], [], []
    for member in range(ENSEMBLE_SIZE):
        folder = final_run_dir(member)
        if not (folder / "metrics.json").exists():
            raise SystemExit(f"{folder} is missing. Run scripts/train_final.py on a GPU first.")
        with np.load(folder / "preds.npz") as file:
            preds.append(dict(file))
        weights.append(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
        metrics.append(json.loads((folder / "metrics.json").read_text(encoding="utf-8")))
    return preds, weights, metrics


def held_out_check(bundle: Bundle, images: np.ndarray, levels: np.ndarray,
                   saved_logits: np.ndarray) -> dict:  # fmt: skip
    """Grade the held-out cells with the bundle, on this computer."""
    probs = bundle.probabilities(images)
    gap = float(np.abs(bundle.logits(images[:64]) - saved_logits[:, :64]).max())
    results = bundle.interpret(probs, "0.10")
    metrics = {
        "cells": len(levels),
        "largest_logit_difference_to_training": gap,
        **grading_metrics(levels, results.grades, results.severe_prob),
        "nll": nll(levels, probs),
        "brier": brier(levels, probs),
        "ece": ece(levels, probs),
    }
    for alpha in bundle.calibration["qhat"]:
        sets = set_metrics(bundle.interpret(probs, alpha).sets, levels)
        metrics |= {f"coverage_{alpha}": sets["coverage"], f"set_size_{alpha}": sets["set_size"]}
    return metrics


def write_demos(images: np.ndarray, levels: np.ndarray, cell_ids: np.ndarray) -> None:
    """Simulated modules from held-out test cells, which the model never saw."""
    folder, rng = BUNDLE_DIR / "demo", np.random.default_rng(0)
    folder.mkdir(exist_ok=True)
    for name, severe in DEMOS.items():
        chosen = np.concatenate(
            [
                rng.choice(np.flatnonzero(levels >= 2), severe, replace=False),
                rng.choice(np.flatnonzero(levels < 2), ROWS * COLS - severe, replace=False),
            ]
        )
        chosen = rng.permutation(chosen)
        Image.fromarray(make_mosaic(images[chosen])).save(folder / f"{name}.png")
        truth = {"rows": ROWS, "cols": COLS, "levels": levels[chosen].tolist(),
                 "elpv_cells": cell_ids[chosen].tolist()}  # fmt: skip
        (folder / f"{name}.json").write_text(json.dumps(truth), encoding="utf-8")


def gradcam_check(bundle: Bundle, images: np.ndarray, levels: np.ndarray) -> None:
    """Heat maps of the trained ensemble against an untrained network (SPEC Section 13)."""
    config = bundle.config
    torch.manual_seed(0)
    untrained = build_model(config["backbone"], config["head"], config["dropout"], False).eval()
    rng = np.random.default_rng(0)
    chosen = np.concatenate(
        [rng.choice(np.flatnonzero(levels == k), 5, replace=False) for k in range(4)]
    )
    correlations, examples = [], {}
    for index in chosen:
        image = bundle.to_input(images[index][None]).float()
        trained_map = grad_cam(bundle.models, config["backbone"], config["head"], image)
        random_map = grad_cam([untrained], config["backbone"], config["head"], image)
        if trained_map.std() > 0 and random_map.std() > 0:
            correlations.append(np.corrcoef(trained_map.ravel(), random_map.ravel())[0, 1])
        examples.setdefault(int(levels[index]), (images[index], trained_map, random_map))
    table = pd.DataFrame(
        [{"cells": len(chosen), "cells with a map": len(correlations),
          "mean correlation trained vs untrained": np.mean(correlations),
          "highest": np.max(correlations)}]
    )  # fmt: skip
    write_table(table, "gradcam_check", floatfmt=".3f")

    fig, axes = plt.subplots(3, 4, figsize=(7.5, 6), layout="constrained")
    titles = ("cell", "trained ensemble", "untrained network")
    for column, (level, (cell, trained_map, random_map)) in enumerate(examples.items()):
        pictures = (cell, overlay(cell, trained_map), overlay(cell, random_map))
        for row, picture in enumerate(pictures):
            axes[row, column].imshow(picture, cmap="gray", vmin=0, vmax=255)
            axes[row, column].set(xticks=[], yticks=[])
            axes[row, column].spines[:].set_visible(False)
            if column == 0:
                axes[row, 0].set_ylabel(titles[row], color=INK, fontsize=9)
        axes[0, column].set_title(f"true level {level}", color=INK, fontsize=9)
    save_figure(fig, "gradcam.png")


def collect_numbers(config: dict, held_out: dict, split_sizes: dict) -> dict:
    """Everything the model card reports. Saved as results/model_card.json."""
    return {
        "config": config,
        "split_sizes": split_sizes,
        "held_out_cells": held_out["cells"],
        "metrics": [
            {"name": name, "cross_validation": cv, "held_out": held_out[key] if key else None}
            for name, cv, key in headline_numbers()
        ],
    }


def model_card(numbers: dict) -> str:
    """The text of the card. Every result comes from results/model_card.json."""
    config = numbers["config"]
    table = "\n".join(
        "| {} | {mean:.3f} +/- {std:.3f} | {} |".format(
            row["name"],
            "-" if row["held_out"] is None else f"{row['held_out']:.3f}",
            **row["cross_validation"],
        )
        for row in numbers["metrics"]
    )
    parts = ", ".join(f"{size} {part}" for part, size in numbers["split_sizes"].items())
    return f"""# Model card: UncertainPV

**Not for production use.** A student research tool that supports an inspector. It does
not replace one.

- **Model:** ensemble of {config['members']} {config['backbone']} networks with a
  `{config['head']}` head, input {config['image_size']} x {config['image_size']} pixels.
- **Use:** grade solar cells in electroluminescence (EL) images from level 0 (functional)
  to 3 (defective), show how certain the grade is, and suggest which cells to look at.
- **Data:** ELPV, 2,624 cells, licence CC BY-NC-SA 4.0 (non-commercial, share-alike).
- **Training:** cells per part: {parts}.
  The temperature and the module cut-offs use val only, the set thresholds use calib only.
  The settings were chosen on validation scores.

## Results

The cross-validation column (5 folds x 3 seeds, mean +/- std) is the result to quote. It
comes from models trained in the same way on less data. The last column checks this exact
model once, on {numbers['held_out_cells']} held-out cells, and is therefore noisy.

| Metric | Cross-validation | This model, held-out cells |
|---|---|---|
{table}

All numbers, with their sources, are in `results/model_card.json`.

## Known limitations

- ELPV has no module IDs. Cells of one module can be in training and test, so the results
  may be optimistic.
- The coverage guarantee is an average over all cells. Levels 1 and 2 are covered less
  often, as the table shows.
- Levels 1 and 2 are rare and rarely predicted correctly. Use the prediction set and the
  probability of level 2 or 3, not only the predicted level.
- Module flags were only tested on simulated modules of independent cells.
- Only one dataset: mono- and polycrystalline cells, photographed in a laboratory setting.
- Heat maps show what influenced the model. They do not prove where a defect is.
"""


def main() -> None:
    preds, weights, metrics = load_members()
    data = load_elpv()
    split = load_split(FINAL_SPLIT, len(data))
    for pred in preds:
        for part in ("val", "calib", "test"):
            if not np.array_equal(pred[f"{part}_ids"], split[part]):
                raise SystemExit("The final models were trained on a different split")

    run_config = yaml.safe_load((final_run_dir(0) / "config.yaml").read_text(encoding="utf-8"))
    config = {
        "experiment": select_final()["selected"],
        "members": len(weights),
        **{key: run_config[key] for key in ("backbone", "head", "dropout", "image_size")},
        "mean": metrics[0]["norm_mean"],
        "std": metrics[0]["norm_std"],
        "class_names": list(LEVEL_NAMES),
    }
    logits = {part: np.stack([p[f"{part}_logits"] for p in preds]) for part in
              ("val", "calib", "test")}  # fmt: skip
    calibration = calibrate_bundle(
        config["head"], logits["val"], data.levels[split["val"]],
        logits["calib"], data.levels[split["calib"]],
    )  # fmt: skip
    write_bundle(BUNDLE_DIR, weights, config, calibration)
    print(json.dumps(calibration, indent=2))

    bundle = load_bundle(BUNDLE_DIR)
    test_images, test_levels = data.images[split["test"]], data.levels[split["test"]]
    held_out = held_out_check(bundle, test_images, test_levels, logits["test"])
    print(json.dumps(held_out, indent=2))
    (BUNDLE_DIR / "metrics.json").write_text(json.dumps(held_out, indent=2), encoding="utf-8")
    write_demos(test_images, test_levels, split["test"])
    gradcam_check(bundle, test_images, test_levels)
    numbers = collect_numbers(config, held_out, metrics[0]["split_sizes"])
    NUMBERS_FILE.write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    card = model_card(json.loads(NUMBERS_FILE.read_text(encoding="utf-8")))
    Path(BUNDLE_DIR / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"Wrote {BUNDLE_DIR}. Start the app: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
