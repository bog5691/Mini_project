"""Conformal prediction sets and the review queue, from the saved predictions.

Usage: python scripts/eval_conformal.py --experiment e4|e5|e6

e4  coverage, set size and shape per method: tables, paired tests, figure
e5  set size per true level (completes the ambiguity analysis of aggregate.py)
e6  which cells to send to a human: accuracy and QWK of the cells that are kept

The thresholds are computed on the calibration split only. Needs Stage C.
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aggregate import (
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    REPORTS_DIR,
    label,
    save_figure,
    summarise,
    write_table,
)
from uncertainpv.conformal import METHODS, conformal_sets, set_metrics
from uncertainpv.data import NUM_FOLDS, NUM_LEVELS
from uncertainpv.experiments import STAGE_B_SEEDS, config_by_name, load_metrics, select_final
from uncertainpv.metrics import qwk
from uncertainpv.stats import corrected_t_test, holm
from uncertainpv.uncertainty import (
    Predictions,
    entropy,
    one_minus_max,
    predictions,
    probs_to_level,
    select_method,
)

ALPHAS = [0.10, 0.05]
ALPHA_GRID = [0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.075, 0.05, 0.03, 0.02]
REVIEW_RATES = [0.10, 0.20, 0.30]
BASELINE = ("single", True)  # one model with temperature scaling, for comparison
RUNS = [(seed, fold) for seed in STAGE_B_SEEDS for fold in range(NUM_FOLDS)]
GREEN = "#00b894"
METHOD_STYLE = {"lac": (ORANGE, "s"), "aps": (GREEN, "^"), "ordinal": (BLUE, "o")}
Model = tuple[str, bool]  # (method of uncertainty.py, temperature scaled?)

NAME = select_final()["selected"]
HEAD = config_by_name(NAME).head


@lru_cache(maxsize=None)
def load(model: Model, seed: int, fold: int, part: str) -> Predictions:
    return predictions(NAME, model[0], seed, fold, part, model[1])


def test_sets(model: Model, method: str, seed: int, fold: int, alpha: float) -> np.ndarray:
    """Prediction sets of the test cells of one run."""
    calib, test = load(model, seed, fold, "calib"), load(model, seed, fold, "test")
    return conformal_sets(method, calib.probs, calib.levels, test.probs, alpha)[0]


def summary(rows: list[dict], keys: list[str]) -> pd.DataFrame:
    """Mean +/- std over the runs for each combination of the key columns."""
    runs = pd.DataFrame(rows)
    runs.insert(0, "experiment", runs[keys].astype(str).agg("|".join, axis=1))
    table = summarise(runs.drop(columns=keys).assign(train_cells=0, test_cells=0))
    parts = table.pop("experiment").str.split("|", expand=True)
    for position, key in enumerate(keys):
        table.insert(position, key, parts[position])
    return table


def paired_test(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    sizes = load_metrics(NAME, 0, 0)["split_sizes"]
    difference = np.asarray(a) - np.asarray(b)
    return {
        "A-B": difference.mean(),
        "p": corrected_t_test(difference, sizes["test"] / sizes["train"]),
    }


def style(ax: plt.Axes, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)


# ------------------------------------------------------------ E4


def conformal_runs(jobs: list[tuple[Model, str]], alphas: list[float]) -> list[dict]:
    """One row per model, method, alpha, seed and fold."""
    rows = []
    for model, method in jobs:
        for alpha in alphas:
            for seed, fold in RUNS:
                test = load(model, seed, fold, "test")
                sets = test_sets(model, method, seed, fold, alpha)
                grade = probs_to_level(HEAD, test.probs)
                rows.append(
                    {
                        "alpha": alpha,
                        "model": label(*model),
                        "method": method,
                        "seed": seed,
                        "fold": fold,
                        **set_metrics(sets, test.levels),
                        "grade_in_set": sets[np.arange(len(grade)), grade].mean(),
                    }
                )
    return rows


def conformal_tests(runs: pd.DataFrame, chosen: str) -> pd.DataFrame:
    """Is the set size of the ordinal method, and of the chosen model, different?"""
    pairs = [((chosen, "ordinal"), (chosen, "lac")), ((chosen, "ordinal"), (chosen, "aps"))]
    pairs.append(((chosen, "ordinal"), (label(*BASELINE), "ordinal")))
    indexed, rows = runs.set_index(["model", "method", "alpha"]).sort_index(), []
    for alpha in ALPHAS:
        for a, b in pairs:
            for metric in ("set_size", "coverage"):
                first, second = (indexed.loc[(*key, alpha), metric] for key in (a, b))
                rows.append(
                    {"alpha": alpha, "metric": metric, "A": " ".join(a), "B": " ".join(b)}
                    | paired_test(first.to_numpy(), second.to_numpy())
                )
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm(table["p"])
    return table


def plot_conformal(chosen: Model) -> None:
    """Left: coverage against set size over many alphas. Right: coverage per true level."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    grid = pd.DataFrame(conformal_runs([(chosen, m) for m in METHOD_STYLE], ALPHA_GRID))
    for method, (color, marker) in METHOD_STYLE.items():
        curve = grid[grid["method"] == method].groupby("alpha")[["set_size", "coverage"]].mean()
        left.plot(curve["set_size"], curve["coverage"], color=color, marker=marker,
                  markersize=6, markeredgecolor="white", linewidth=2, label=method)  # fmt: skip
    style(left, "mean set size (levels)", "coverage of the true level")

    offsets = dict(zip(METHOD_STYLE, (-0.2, 0, 0.2)))
    for method, (color, marker) in METHOD_STYLE.items():
        part = grid[(grid["method"] == method) & (grid["alpha"] == 0.10)]
        values = part[[f"coverage_level{k}" for k in range(NUM_LEVELS)]]
        right.errorbar(np.arange(NUM_LEVELS) + offsets[method], values.mean(),
                       yerr=values.std(ddof=1), fmt=marker, color=color, markersize=8,
                       markeredgecolor="white", linewidth=1.5)  # fmt: skip
    right.axhline(0.90, color=INK, linewidth=1, linestyle="--")
    right.text(-0.45, 0.905, "target 90%", color=INK, fontsize=8, va="bottom")
    right.set(xticks=range(NUM_LEVELS), xlim=(-0.5, 3.5), ylim=(0, 1.05))
    style(right, "true level", "coverage (mean +/- std, 15 runs)")
    fig.legend(loc="outside upper center", ncols=3, frameon=False, labelcolor=INK)
    save_figure(fig, "e4_conformal.png")


def run_e4(chosen: Model) -> None:
    jobs = [(chosen, method) for method in METHODS]
    jobs += [(BASELINE, method) for method in METHOD_STYLE]
    rows = conformal_runs(jobs, ALPHAS)
    runs = pd.DataFrame(rows)
    runs.to_csv(REPORTS_DIR / "e4_runs.csv", index=False)
    table = summary(rows, ["alpha", "model", "method"])
    per_level = [f"coverage_level{k}" for k in range(NUM_LEVELS)]
    keys = ["alpha", "model", "method"]
    write_table(table.drop(columns=per_level), "e4_conformal", as_text=True)
    write_table(table[[*keys, "runs", "coverage", *per_level]], "e4_coverage_by_level",
                as_text=True)  # fmt: skip
    write_table(conformal_tests(runs, label(*chosen)), "e4_tests")
    plot_conformal(chosen)


# ------------------------------------------------ E5: set size per level


def run_e5(chosen: Model) -> None:
    """Are the ordinal sets larger for the ambiguous levels 1 and 2?"""
    rows = []
    for model in (chosen, BASELINE):
        for alpha in ALPHAS:
            for seed, fold in RUNS:
                true = load(model, seed, fold, "test").levels
                size = test_sets(model, "ordinal", seed, fold, alpha).sum(axis=1)
                row = {"alpha": alpha, "model": label(*model), "seed": seed, "fold": fold}
                row |= {f"size_level{k}": size[true == k].mean() for k in range(NUM_LEVELS)}
                row["auroc_set_size"] = roc_auc_score(np.isin(true, (1, 2)), size)
                rows.append(row)
    write_table(summary(rows, ["alpha", "model"]), "e5_set_size", as_text=True)


# ------------------------------------------------------ E6: review queue


def kept_metrics(true: np.ndarray, grade: np.ndarray, review: np.ndarray) -> dict[str, float]:
    """How good the automatic grades are once the `review` cells went to a human."""
    keep, wrong = ~review, grade != true
    missed = (true >= 2) & (grade < 2)  # defective cell graded as fine
    return {
        "reviewed": review.mean(),
        "kept_accuracy": 1 - wrong[keep].mean(),
        "kept_qwk": qwk(true[keep], grade[keep]),
        "wrong_grades_caught": review[wrong].mean(),
        "missed_defects_caught": review[missed].mean(),
    }


def most_uncertain(score: np.ndarray, count: int) -> np.ndarray:
    """Mark the `count` cells with the highest uncertainty."""
    review = np.zeros(len(score), dtype=bool)
    review[np.argsort(-score, kind="stable")[:count]] = True
    return review


SCORES = {"max_prob": one_minus_max, "entropy": entropy}


def same_rate_runs(model: Model) -> list[dict]:
    """Conformal rule (review if the set is not a single level) against ranking rules.

    The ranking rules review exactly as many cells as the ordinal rule does.
    """
    rows = []
    for alpha in ALPHAS:
        for seed, fold in RUNS:
            test = load(model, seed, fold, "test")
            grade = probs_to_level(HEAD, test.probs)
            size = test_sets(model, "ordinal", seed, fold, alpha).sum(axis=1)
            reviews = {"ordinal set size": size != 1}
            count = int(reviews["ordinal set size"].sum())
            for rule, score in SCORES.items():
                reviews[rule] = most_uncertain(score(test.probs), count)
            for rule, review in reviews.items():
                rows.append(
                    {"alpha": alpha, "rule": rule, "seed": seed, "fold": fold}
                    | kept_metrics(test.levels, grade, review)
                )
    return rows


def fixed_rate_runs(models: list[Model], rates: list[float]) -> list[dict]:
    """Ranking rules at fixed review rates, 0% being no review at all."""
    rows = []
    for model in models:
        for rule, score in SCORES.items():
            for rate in rates:
                for seed, fold in RUNS:
                    test = load(model, seed, fold, "test")
                    review = most_uncertain(score(test.probs), round(rate * len(test.levels)))
                    rows.append(
                        {"review_rate": rate, "model": label(*model), "rule": rule}
                        | {"seed": seed, "fold": fold}
                        | kept_metrics(test.levels, probs_to_level(HEAD, test.probs), review)
                    )
    return rows


def review_tests(rows: list[dict], chosen: str) -> pd.DataFrame:
    """Entropy against max-prob, and the chosen model against the single model."""
    pairs = [((chosen, "entropy"), (chosen, "max_prob"))]
    pairs.append(((chosen, "max_prob"), (label(*BASELINE), "max_prob")))
    indexed, tests = pd.DataFrame(rows).set_index(["model", "rule", "review_rate"]), []
    indexed = indexed.sort_index()
    for rate in REVIEW_RATES:
        for a, b in pairs:
            for metric in ("kept_accuracy", "kept_qwk"):
                first, second = (indexed.loc[(*key, rate), metric] for key in (a, b))
                tests.append(
                    {"review_rate": rate, "metric": metric, "A": " ".join(a), "B": " ".join(b)}
                    | paired_test(first.to_numpy(), second.to_numpy())
                )
    table = pd.DataFrame(tests)
    table["p (Holm)"] = holm(table["p"])
    return table


def plot_review(chosen: Model, same_rate: list[dict]) -> None:
    """Accuracy and QWK of the kept cells against the share of cells kept."""
    rates = list(np.round(np.arange(0, 0.71, 0.05), 2))
    curves = pd.DataFrame(fixed_rate_runs([chosen, BASELINE], rates))
    curves["kept"] = 1 - curves["review_rate"]
    lines = [
        (label(*chosen), "max_prob", BLUE, "-"),
        (label(*chosen), "entropy", ORANGE, "-"),
        (label(*BASELINE), "max_prob", MUTED, "--"),
    ]
    points = pd.DataFrame(same_rate)
    points = points[points["rule"] == "ordinal set size"].groupby("alpha").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    for ax, metric, name in zip(axes, ("kept_accuracy", "kept_qwk"), ("accuracy", "QWK")):
        for model, rule, color, dash in lines:
            part = curves[(curves["model"] == model) & (curves["rule"] == rule)]
            mean = part.groupby("kept")[metric].mean()
            ax.plot(mean.index, mean, color=color, linestyle=dash, linewidth=2,
                    label=f"{model}: {rule}")  # fmt: skip
        ax.plot(1 - points["reviewed"], points[metric], "D", color=INK, markersize=8,
                markeredgecolor="white", label=f"{label(*chosen)}: ordinal set size")  # fmt: skip
        for alpha, point in points.iterrows():
            ax.annotate(f"alpha {alpha:.2f}", (1 - point["reviewed"], point[metric]),
                        xytext=(8, 6), textcoords="offset points", ha="left",
                        fontsize=8, color=INK)  # fmt: skip
        style(ax, "share of cells kept (not sent to a human)", f"{name} on the kept cells")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=4, frameon=False,
               labelcolor=INK, fontsize=9)  # fmt: skip
    save_figure(fig, "e6_review.png")


def run_e6(chosen: Model) -> None:
    same_rate = same_rate_runs(chosen)
    write_table(summary(same_rate, ["alpha", "rule"]), "e6_same_rate", as_text=True)
    fixed = fixed_rate_runs([chosen, BASELINE], [0.0, *REVIEW_RATES])
    pd.DataFrame(fixed).to_csv(REPORTS_DIR / "e6_runs.csv", index=False)
    write_table(summary(fixed, ["review_rate", "model", "rule"]), "e6_fixed_rate", as_text=True)
    write_table(review_tests(fixed, label(*chosen)), "e6_tests")
    plot_review(chosen, same_rate)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", choices=["e4", "e5", "e6"], required=True)
    args = parser.parse_args()
    chosen = select_method(NAME)
    print(f"Model: {NAME}, {label(*chosen)} (lowest validation NLL)")
    {"e4": run_e4, "e5": run_e5, "e6": run_e6}[args.experiment](chosen)


if __name__ == "__main__":
    main()
