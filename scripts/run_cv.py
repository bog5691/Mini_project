"""Train every seed x fold of one experiment, or of a whole stage.

Usage:
    python scripts/run_cv.py --stage a
    python scripts/run_cv.py --stage b        (needs all of Stage A)
    python scripts/run_cv.py --stage c        (needs all of Stage B)
    python scripts/run_cv.py --stage d        (needs all of Stage B)
    python scripts/run_cv.py --config configs/exp_resnet18_ce.yaml

Finished runs are skipped, so the command can be repeated after a disconnect.
Output: results/runs/<name>/seed<S>_fold<F>/
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import yaml

from uncertainpv.data import ElpvData, load_elpv, load_split, split_path
from uncertainpv.experiments import (
    ENSEMBLE_SIZE,
    FINAL_SELECTION_FILE,
    SELECTION_FILE,
    STAGE_A,
    STAGE_A_SEEDS,
    STAGE_B_SEEDS,
    ablation_names,
    config_by_name,
    member_name,
    member_train_seed,
    run_dir,
    select_final,
    select_heads,
    stage_b_names,
)
from uncertainpv.train import Config, load_config, run_fold


def is_finished(config: Config, out_dir: Path) -> bool:
    """True if this run is complete. Stops if it was made with other settings."""
    if not (out_dir / "metrics.json").exists():
        return False
    saved = Config(**yaml.safe_load((out_dir / "config.yaml").read_text(encoding="utf-8")))
    ignore = {"seeds", "folds"}  # adding seeds later must not invalidate old runs
    changed = [
        key
        for key in vars(config)
        if key not in ignore and getattr(config, key) != getattr(saved, key)
    ]
    if changed:
        raise SystemExit(f"{out_dir} used different settings for {changed}. Use a new name.")
    return True


def run_experiment(config: Config, seeds: list[int], data: ElpvData, member: int = 0) -> None:
    """Train all missing seed x fold runs of one experiment or ensemble member."""
    for seed in seeds:
        for fold in config.folds:
            run = f"{config.name} seed{seed} fold{fold}"
            out_dir = run_dir(config.name, seed, fold)
            if is_finished(config, out_dir):
                print(f"{run}: already finished, skipped")
                continue
            print(f"{run}: training", flush=True)
            split = load_split(split_path(seed, fold), len(data))
            result = run_fold(
                config, data, split, seed, fold, out_dir, member_train_seed(seed, member)
            )
            print(
                f"{run}: done in {result['seconds']:.0f} s on {result['device']}, "
                f"best epoch {result['best_epoch']}",
                flush=True,
            )


def choose_stage_b() -> list[str]:
    """Select the Stage B heads on validation QWK and record the decision."""
    selection = select_heads()
    for head, score in selection["mean_val_qwk"].items():
        mark = "  <- selected" if head in selection["selected_heads"] else ""
        print(f"  {head:6s} mean val QWK {score:.4f}{mark}")
    SELECTION_FILE.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return stage_b_names(selection["selected_heads"])


def run_stage_c(data: ElpvData) -> None:
    """Train the extra ensemble members of the experiment with the best validation QWK."""
    selection = select_final()
    for name, score in selection["mean_val_qwk"].items():
        mark = "  <- selected" if name == selection["selected"] else ""
        print(f"  {name:28s} mean val QWK {score:.4f}{mark}")
    FINAL_SELECTION_FILE.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    config = config_by_name(selection["selected"])
    # One split seed at a time, so an interrupted session leaves complete ensembles.
    for seed in STAGE_B_SEEDS:
        for member in range(1, ENSEMBLE_SIZE):
            member_config = replace(config, name=member_name(config.name, member))
            run_experiment(member_config, [seed], data, member)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", choices=["a", "b", "c", "d"])
    group.add_argument("--config", type=Path)
    args = parser.parse_args()

    if args.stage == "c":
        run_stage_c(load_elpv())
        return
    if args.config:
        config = load_config(args.config)
        jobs = [(config, config.seeds)]
    elif args.stage == "d":
        # One split seed at a time, so an interrupted session leaves complete seeds.
        jobs = [(config_by_name(n), [seed]) for seed in STAGE_B_SEEDS for n in ablation_names()]
    elif args.stage == "a":
        jobs = [(config_by_name(name), STAGE_A_SEEDS) for name in STAGE_A]
    else:
        jobs = [(config_by_name(name), STAGE_B_SEEDS) for name in choose_stage_b()]

    data = load_elpv()
    for config, seeds in jobs:
        run_experiment(config, seeds, data)


if __name__ == "__main__":
    main()
