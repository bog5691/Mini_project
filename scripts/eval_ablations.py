"""E8: what changes if one choice of the pipeline is changed? Uses saved predictions.

Usage: python scripts/eval_ablations.py --part temperature|training

temperature  conformal sets with and without temperature scaling (needs Stage C)
training     balanced sampler and 160 x 160 input against the default (needs Stage D)

Ablations are for comparison only. The final model is not changed because of them.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from aggregate import REPORTS_DIR, label, write_table
from eval_conformal import ALPHAS, HEAD, NAME, RUNS, conformal_runs, paired_test, summary
from uncertainpv.conformal import conformal_sets, set_metrics
from uncertainpv.experiments import ablation_names
from uncertainpv.metrics import ece, grading_metrics, nll
from uncertainpv.stats import holm
from uncertainpv.uncertainty import predictions, probs_to_level

LEVEL_COVERAGE = ["coverage_level0", "coverage_level1", "coverage_level2", "coverage_level3"]
TESTED = ["qwk", "macro_f1", "recall_level1", "recall_level2", "binary_auc", "nll", "set_size"]


def temperature_ablation() -> None:
    """Ordinal sets, alpha 0.10 and 0.05, for the ensemble and for single models."""
    methods = ["ensemble", "single"]
    jobs = [((method, scaled), "ordinal") for method in methods for scaled in (True, False)]
    rows = conformal_runs(jobs, ALPHAS)
    runs = pd.DataFrame(rows).drop(columns=["method", "with_gap", "empty"])
    runs.to_csv(REPORTS_DIR / "e8_temperature_runs.csv", index=False)
    columns = ["alpha", "model", "runs", "coverage", "set_size", "singletons", *LEVEL_COVERAGE]
    table = summary(runs.to_dict("records"), ["alpha", "model"])
    write_table(table[columns], "e8_temperature", as_text=True)

    indexed, tests = runs.set_index(["model", "alpha"]).sort_index(), []
    for alpha in ALPHAS:
        for method in methods:
            a, b = label(method, True), label(method, False)
            for metric in ("coverage", "set_size"):
                first, second = (indexed.loc[(m, alpha), metric].to_numpy() for m in (a, b))
                tests.append({"alpha": alpha, "metric": metric, "A": a, "B": b}
                             | paired_test(first, second))  # fmt: skip
    write_tests(tests, "e8_temperature_tests")


def single_model_row(name: str, seed: int, fold: int) -> dict[str, float]:
    """Test scores of one trained model after temperature scaling."""
    calib, test = (predictions(name, "single", seed, fold, p, True) for p in ("calib", "test"))
    grades = probs_to_level(HEAD, test.probs)
    graded = grading_metrics(test.levels, grades, test.probs[:, 2:].sum(axis=1))
    sets = conformal_sets("ordinal", calib.probs, calib.levels, test.probs, 0.10)[0]
    in_sets = set_metrics(sets, test.levels)
    return {
        **{key: graded[key] for key in ("qwk", "accuracy", "macro_f1", "binary_auc")},
        **{f"recall_level{k}": graded[f"recall_level{k}"] for k in range(4)},
        "nll": nll(test.levels, test.probs),
        "ece": ece(test.levels, test.probs),
        "coverage": in_sets["coverage"],
        "set_size": in_sets["set_size"],
        "coverage_level2": in_sets["coverage_level2"],
    }


def training_ablation() -> None:
    """Single models on identical splits: the default against each ablation."""
    rows = [
        {"model": name, "seed": seed, "fold": fold, **single_model_row(name, seed, fold)}
        for name in [NAME, *ablation_names()]
        for seed, fold in RUNS
    ]
    runs = pd.DataFrame(rows)
    runs.to_csv(REPORTS_DIR / "e8_training_runs.csv", index=False)
    write_table(summary(rows, ["model"]), "e8_training", as_text=True)

    indexed = runs.set_index("model")
    tests = [
        {"metric": metric, "A": name, "B": NAME}
        | paired_test(indexed.loc[name, metric].to_numpy(), indexed.loc[NAME, metric].to_numpy())
        for name in ablation_names()
        for metric in TESTED
    ]
    write_tests(tests, "e8_training_tests")


def write_tests(tests: list[dict], stem: str) -> None:
    table = pd.DataFrame(tests)
    table["p (Holm)"] = holm(np.array(table["p"]))
    write_table(table, stem)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parts = {"temperature": temperature_ablation, "training": training_ablation}
    parser.add_argument("--part", choices=parts, required=True)
    parts[parser.parse_args().part]()


if __name__ == "__main__":
    main()
