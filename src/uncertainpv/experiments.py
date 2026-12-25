"""Which runs belong to Stages A, B and C, and how they are found on disk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from uncertainpv.data import PROJECT_ROOT
from uncertainpv.train import Config, load_config

CONFIGS_DIR = PROJECT_ROOT / "configs"
RUNS_DIR = PROJECT_ROOT / "results" / "runs"
SELECTION_FILE = PROJECT_ROOT / "results" / "stage_a_selection.json"

# Stage A (E1): every head on ResNet-18, 5 folds x 1 seed. The first is E0.
STAGE_A = ["e0_resnet18_reg", "resnet18_ce", "resnet18_ce_ls", "resnet18_soft", "resnet18_coral"]
STAGE_A_SEEDS = [0]

# Stage B (E2): the best two heads on every backbone, 5 folds x 3 seeds.
BACKBONES = ["resnet18", "efficientnet_b0", "mobilenetv3_small_100"]
STAGE_B_SEEDS = [0, 1, 2]
# `reg` has no probabilities, so it cannot be calibrated or conformalised later.
# `ce_ls` is only the control for `soft`. Neither can go on to Stage B.
SELECTABLE_HEADS = ["ce", "soft", "coral"]
NUM_SELECTED = 2

# Stage C (E3): the best Stage B experiment becomes an ensemble of 5 models per split.
# Member 0 is the Stage B run itself, so only 4 more are trained.
FINAL_SELECTION_FILE = PROJECT_ROOT / "results" / "stage_b_selection.json"
ENSEMBLE_SIZE = 5

# Stage D (E8): the selected experiment with one setting changed, as single models on the
# same splits. For comparison only: the final model stays the one selected above.
ABLATIONS = ["balanced", "160"]


def config_by_name(name: str) -> Config:
    return load_config(CONFIGS_DIR / f"exp_{name}.yaml")


def run_dir(name: str, seed: int, fold: int) -> Path:
    return RUNS_DIR / name / f"seed{seed}_fold{fold}"


def load_metrics(name: str, seed: int, fold: int) -> dict:
    """metrics.json of a finished run. Stops if the run is missing."""
    path = run_dir(name, seed, fold) / "metrics.json"
    if not path.exists():
        raise SystemExit(f"Missing run: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def select_heads() -> dict:
    """Rank Stage A by mean VALIDATION QWK and pick the best selectable heads.

    Test metrics are deliberately not looked at here.
    """
    ranking = {}
    for name in STAGE_A:
        config = config_by_name(name)
        scores = [
            load_metrics(name, seed, fold)["val"]["qwk"]
            for seed in STAGE_A_SEEDS
            for fold in config.folds
        ]
        ranking[config.head] = float(np.mean(scores))
    ranking = dict(sorted(ranking.items(), key=lambda item: -item[1]))
    selected = [head for head in ranking if head in SELECTABLE_HEADS][:NUM_SELECTED]
    return {"mean_val_qwk": ranking, "selected_heads": selected}


def stage_b_names(selected_heads: list[str]) -> list[str]:
    return [f"{backbone}_{head}" for head in selected_heads for backbone in BACKBONES]


def select_final() -> dict:
    """Pick the Stage B experiment with the best mean VALIDATION QWK.

    Test metrics are deliberately not looked at here.
    """
    ranking = {
        name: float(
            np.mean(
                [
                    load_metrics(name, seed, fold)["val"]["qwk"]
                    for seed in STAGE_B_SEEDS
                    for fold in config_by_name(name).folds
                ]
            )
        )
        for name in stage_b_names(select_heads()["selected_heads"])
    }
    ranking = dict(sorted(ranking.items(), key=lambda item: -item[1]))
    return {"mean_val_qwk": ranking, "selected": next(iter(ranking))}


def ablation_names() -> list[str]:
    selected = select_final()["selected"]
    return [f"{selected}_{ablation}" for ablation in ABLATIONS]


def final_run_dir(member: int) -> Path:
    """Folder of one model of the final ensemble, which the app uses."""
    return RUNS_DIR / "final" / f"member{member}"


def member_name(name: str, member: int) -> str:
    """Folder name of an ensemble member. Member 0 is the original run."""
    return name if member == 0 else f"{name}_member{member}"


def member_train_seed(split_seed: int, member: int) -> int:
    """Training seed of a member: different for every member and split seed."""
    return split_seed + 100 * member
