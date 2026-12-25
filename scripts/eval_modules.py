"""E7: which simulated modules are flagged for review, and how well are cells cut out?

Usage: python scripts/eval_modules.py

Modules for the results are made of test cells only. tau of rule R2 is tuned on modules
made of validation cells, and so is the threshold of rule R4. Writes e7_* and
cell_extraction to reports/. Needs Stage C.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aggregate import BLUE, INK, MUTED, ORANGE, REPORTS_DIR, label, save_figure, write_table
from eval_conformal import HEAD, NAME, RUNS, Model, load, paired_test, style, summary
from uncertainpv.cells import extract_cells
from uncertainpv.conformal import conformal_sets
from uncertainpv.data import load_elpv
from uncertainpv.modules_sim import (
    CELLS_PER_MODULE,
    flag_metrics,
    make_mosaic,
    needs_review,
    rule_r1,
    rule_r2,
    rule_r3,
    rule_r4,
    severe_score,
    simulate_modules,
    tune_tau,
    tune_threshold,
    uncertain_share,
)
from uncertainpv.stats import holm
from uncertainpv.uncertainty import probs_to_level, select_method

MODULES_PER_RUN = 500
ALPHAS = [0.10, 0.05]
ALPHA_GRID = [0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]
MAX_MISSED = 0.05  # tau of R2 may miss at most this share on validation modules
R4_MAX_MISSED = [0.05, 0.10, 0.20]  # the same for R4, as a choice of settings
GREEN = "#00b894"
R1, R2, R3, R4 = (
    "R1 any severe set",
    "R2 uncertain share",
    "R3 predicted level",
    "R4 most suspicious cell",
)


@lru_cache(maxsize=None)
def modules_of(model: Model, seed: int, fold: int, part: str) -> tuple[np.ndarray, np.ndarray]:
    """Simulated modules of one split part and whether they need review."""
    levels = load(model, seed, fold, part).levels
    rng = np.random.default_rng([seed, fold, {"val": 0, "test": 1}[part]])
    modules = simulate_modules(levels, MODULES_PER_RUN, rng)
    return modules, needs_review(levels, modules)


@lru_cache(maxsize=None)
def sets_of(model: Model, seed: int, fold: int, part: str, alpha: float) -> np.ndarray:
    """Ordinal prediction sets, with the threshold from the calibration split."""
    calib, cells = load(model, seed, fold, "calib"), load(model, seed, fold, part)
    return conformal_sets("ordinal", calib.probs, calib.levels, cells.probs, alpha)[0]


def tau_of(model: Model, seed: int, fold: int, alpha: float) -> float:
    """tau of R2, tuned on modules made of validation cells."""
    modules, truth = modules_of(model, seed, fold, "val")
    share = uncertain_share(sets_of(model, seed, fold, "val", alpha), modules)
    return tune_tau(share, truth, MAX_MISSED)


def r4_threshold(model: Model, seed: int, fold: int, max_missed: float) -> float:
    """Threshold of R4, tuned on modules made of validation cells."""
    modules, truth = modules_of(model, seed, fold, "val")
    return tune_threshold(
        severe_score(load(model, seed, fold, "val").probs, modules), truth, max_missed
    )


def flags(
    model: Model, seed: int, fold: int
) -> dict[tuple[str, str], tuple[np.ndarray, float]]:
    """Flags of the test modules and the tuned cut-off, for every (rule, setting)."""
    modules, _ = modules_of(model, seed, fold, "test")
    probs = load(model, seed, fold, "test").probs
    result = {(R3, "-"): (rule_r3(probs_to_level(HEAD, probs), modules), np.nan)}
    for alpha in ALPHAS:
        sets = sets_of(model, seed, fold, "test", alpha)
        tau = tau_of(model, seed, fold, alpha)
        result[R1, f"alpha {alpha:.2f}"] = rule_r1(sets, modules), np.nan
        result[R2, f"alpha {alpha:.2f}"] = rule_r2(sets, modules, tau), tau
    for max_missed in R4_MAX_MISSED:
        threshold = r4_threshold(model, seed, fold, max_missed)
        result[R4, f"miss {max_missed:.0%}"] = rule_r4(probs, modules, threshold), threshold
    return result


def rule_rows(model: Model) -> tuple[list[dict], list[dict]]:
    """Flag metrics per run, and the missed share by number of severe cells."""
    rows, by_count = [], []
    for seed, fold in RUNS:
        modules, truth = modules_of(model, seed, fold, "test")
        severe = (load(model, seed, fold, "test").levels[modules] >= 2).sum(axis=1)
        for (rule, setting), (flagged, cutoff) in flags(model, seed, fold).items():
            key = {"rule": rule, "setting": setting, "seed": seed, "fold": fold}
            rows.append(key | flag_metrics(flagged, truth) | {"cutoff": cutoff})
            by_count.append(
                key | {f"flagged_{n}_severe": flagged[severe == n].mean() for n in (0, 1, 2, 3, 6)}
            )
    return rows, by_count


def rule_tests(rows: list[dict]) -> pd.DataFrame:
    """Every other rule against the baseline R3."""
    runs, tests = pd.DataFrame(rows).set_index(["rule", "setting"]).sort_index(), []
    base = runs.loc[(R3, "-")]
    for rule, setting in runs.index.unique():
        if rule == R3:
            continue
        for metric in ("missed_severe", "false_alarm"):
            values = runs.loc[(rule, setting), metric].to_numpy()
            tests.append(
                {"metric": metric, "A": f"{rule}, {setting}", "B": R3}
                | paired_test(values, base[metric].to_numpy())
            )
    table = pd.DataFrame(tests)
    table["p (Holm)"] = holm(table["p"])
    return table


def ranking_rows(model: Model) -> list[dict]:
    """AUROC of the scores behind R2 and R4: 0.5 = chance, whatever cut-off is used."""
    rows = []
    for seed, fold in RUNS:
        modules, truth = modules_of(model, seed, fold, "test")
        share = uncertain_share(sets_of(model, seed, fold, "test", 0.10), modules)
        score = severe_score(load(model, seed, fold, "test").probs, modules)
        for rule, values in ((R2, share), (R4, score)):
            rows.append({"score": rule, "seed": seed, "fold": fold,
                         "auroc": roc_auc_score(truth, values)})  # fmt: skip
    return rows


def plot_rules(model: Model, rows: list[dict]) -> None:
    """Review rate against missed-severe rate, mean of all runs."""
    r1, r2, r4 = [], [], []
    for seed, fold in RUNS:
        modules, truth = modules_of(model, seed, fold, "test")
        for alpha in ALPHA_GRID:
            sets = sets_of(model, seed, fold, "test", alpha)
            r1.append({"x": alpha} | flag_metrics(rule_r1(sets, modules), truth))
        share = uncertain_share(sets_of(model, seed, fold, "test", 0.10), modules)
        for k in range(CELLS_PER_MODULE + 1):
            r2.append({"x": k} | flag_metrics(share > k / CELLS_PER_MODULE, truth))
        score = severe_score(load(model, seed, fold, "test").probs, modules)
        for count in range(0, MODULES_PER_RUN + 1, 10):  # flag the highest scores first
            flagged = np.zeros(MODULES_PER_RUN, dtype=bool)
            flagged[np.argsort(-score, kind="stable")[:count]] = True
            r4.append({"x": count} | flag_metrics(flagged, truth))
    fig, ax = plt.subplots(figsize=(7.2, 5.0), layout="constrained")
    curves = [(r1, BLUE, "o", "R1 any severe set (alpha 0.40 to 0.05)"),
              (r2, ORANGE, "", "R2 uncertain share (alpha 0.10, all tau)"),
              (r4, GREEN, "", "R4 most suspicious cell (all thresholds)")]  # fmt: skip
    for data, color, marker, name in curves:
        mean = pd.DataFrame(data).groupby("x").mean()
        ax.plot(mean["review_rate"], mean["missed_severe"], color=color, marker=marker,
                markersize=7, markeredgecolor="white", linewidth=2, label=name)  # fmt: skip
    tuned = pd.DataFrame(rows).query("rule == @R4").groupby("setting")
    tuned = tuned[["review_rate", "missed_severe"]].mean()
    ax.plot(tuned["review_rate"], tuned["missed_severe"], "^", color=GREEN, markersize=9,
            markeredgecolor="white", label="R4 tuned on validation")  # fmt: skip
    for setting, point in tuned.iterrows():
        ax.annotate(setting, point, xytext=(8, 5), textcoords="offset points", fontsize=8,
                    color=INK)  # fmt: skip
    base = pd.DataFrame(rows).query("rule == @R3")
    ax.plot(base["review_rate"].mean(), base["missed_severe"].mean(), "D", color=INK,
            markersize=9, markeredgecolor="white", label=R3)  # fmt: skip
    truth = np.mean([modules_of(model, *run, "test")[1].mean() for run in RUNS])
    ax.plot([0, 1], [1, 0], color=MUTED, linewidth=1, linestyle=":", label="flagging at random")
    ax.axvline(truth, color=MUTED, linewidth=1, linestyle="--")
    ax.text(truth - 0.01, 0.97, "modules that really\nneed review", color=MUTED, fontsize=8,
            ha="right", va="top")  # fmt: skip
    ax.set(xlim=(0, 1.04), ylim=(-0.02, 1.02))
    style(ax, "review rate (share of modules flagged)", "missed-severe rate")
    fig.legend(loc="outside upper center", ncols=2, frameon=False, labelcolor=INK, fontsize=9)
    save_figure(fig, "e7_rules.png")


def extraction_table(mosaics: int = 20) -> None:
    """Mean absolute pixel difference between original and extracted ELPV cells (0-255)."""
    images, rng = load_elpv().images, np.random.default_rng(0)
    results: dict[str, list[float]] = {}
    corners = np.float32([[150, 90], [3080, 200], [3010, 1950], [70, 1820]])
    for _ in range(mosaics):
        cells = images[rng.choice(len(images), CELLS_PER_MODULE, replace=False)]
        mosaic = make_mosaic(cells)
        h, w = mosaic.shape
        border = cv2.copyMakeBorder(mosaic, 80, 130, 200, 90, cv2.BORDER_CONSTANT, value=2)
        matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), corners)
        tilted = cv2.warpPerspective(mosaic, matrix, (3200, 2050))
        cases = {
            "plain mosaic": extract_cells(mosaic),
            "dark border, automatic crop": extract_cells(border, crop=True),
            "dark border, no crop": extract_cells(border),
            "tilted, 4 corners given": extract_cells(tilted, corners=corners),
        }
        for case, (crops, _) in cases.items():
            error = np.abs(crops.astype(float) - cells.astype(float)).mean()
            results.setdefault(case, []).append(error)
    table = pd.DataFrame(
        [{"case": c, "mosaics": len(e), "mean difference": np.mean(e), "worst mosaic": max(e)}
         for c, e in results.items()]
    )  # fmt: skip
    write_table(table, "cell_extraction", floatfmt=".2f")


def main() -> None:
    model = select_method(NAME)
    print(f"Model: {NAME}, {label(*model)} (lowest validation NLL)")
    rows, by_count = rule_rows(model)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "e7_runs.csv", index=False)
    keys = ["rule", "setting"]
    write_table(summary(rows, keys), "e7_rules", as_text=True)
    write_table(summary(by_count, keys), "e7_by_severe_cells", as_text=True)
    write_table(rule_tests(rows), "e7_tests")
    write_table(summary(ranking_rows(model), ["score"]), "e7_ranking", as_text=True)
    plot_rules(model, rows)
    extraction_table()


if __name__ == "__main__":
    main()
