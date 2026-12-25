"""Turn finished runs into tables, paired tests and figures.

Usage:
    python scripts/aggregate.py --all                          (every table and figure)
    python scripts/aggregate.py --experiment e0|e1|e2|e3|e5

e0  baseline table
e1  head comparison (Stage A): table, paired tests, confusion matrices
e2  backbone comparison (Stage B): table, paired tests, Pareto plot
e3  temperature scaling, MC-Dropout and ensemble: tables, paired tests, reliability plot
e5  does uncertainty track expert ambiguity: tables, entropy plot

Everything is written to reports/. Stops if any seed x fold is missing.

--all also runs the other table scripts and writes reports/RESULTS.md. It needs no GPU. It
does not measure latency again (that depends on the computer) or retake app screenshots.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import confusion_matrix, roc_auc_score

from uncertainpv.data import NUM_FOLDS, NUM_LEVELS, PROJECT_ROOT
from uncertainpv.experiments import (
    BACKBONES,
    ENSEMBLE_SIZE,
    SELECTION_FILE,
    STAGE_A,
    STAGE_A_SEEDS,
    STAGE_B_SEEDS,
    config_by_name,
    load_metrics,
    member_name,
    run_dir,
    final_run_dir,
    select_final,
    select_heads,
    stage_b_names,
)
from uncertainpv.metrics import (
    ECE_BINS,
    brier,
    ece,
    ece_floor,
    grading_metrics,
    nll,
    reliability_bins,
)
from uncertainpv.models import outputs_to_level
from uncertainpv.stats import corrected_t_test, holm, mcnemar
from uncertainpv.uncertainty import (
    entropy,
    one_minus_max,
    predictions,
    probs_to_level,
    temperature,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#0e3d7e"])
BACKBONE_COLORS = dict(zip(BACKBONES, ["#257de0", "#f47230", "#00b894"]))
BLUE, ORANGE = "#257de0", "#f47230"
HEAD_MARKERS = {"ce": "o", "soft": "s", "coral": "^"}


# ---------------------------------------------------------------- tables


def collect_runs(names: list[str], seeds: list[int]) -> pd.DataFrame:
    """One row per experiment x seed x fold: test metrics plus validation QWK."""
    rows = []
    for name in names:
        for seed in seeds:
            for fold in range(NUM_FOLDS):
                result = load_metrics(name, seed, fold)
                rows.append(
                    {
                        "experiment": name,
                        "seed": seed,
                        "fold": fold,
                        "val_qwk": result["val"]["qwk"],
                        **result["test"],
                        "train_cells": result["split_sizes"]["train"],
                        "test_cells": result["split_sizes"]["test"],
                    }
                )
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per experiment: "mean +/- sample std" over its runs."""
    metrics = runs.drop(columns=["seed", "fold", "train_cells", "test_cells"])
    grouped = metrics.groupby("experiment", sort=False)
    mean, std = grouped.mean(), grouped.std(ddof=1)
    table = mean.copy().astype(object)
    for column in mean:
        table[column] = [
            "" if np.isnan(m) else f"{m:.3f} +/- {s:.3f}"
            for m, s in zip(mean[column], std[column])
        ]
    table.insert(0, "runs", grouped.size())
    return table.reset_index()


def pooled_test_levels(name: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """True and predicted levels of all cells; each cell is tested once per seed."""
    head = config_by_name(name).head
    ids, true, pred = [], [], []
    for fold in range(NUM_FOLDS):
        with np.load(run_dir(name, seed, fold) / "preds.npz") as preds:
            ids.append(preds["test_ids"])
            true.append(preds["test_level"])
            pred.append(outputs_to_level(head, preds["test_logits"]))
    order = np.argsort(np.concatenate(ids))
    return np.concatenate(true)[order], np.concatenate(pred)[order]


def paired_tests(runs: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Compare every pair of experiments on identical folds.

    QWK: Nadeau-Bengio corrected t-test over the runs. Accuracy: McNemar on the
    pooled test cells of seed 0 only, so that each cell counts once.
    """
    ratio = runs["test_cells"].mean() / runs["train_cells"].mean()
    qwk = runs.pivot(index=["seed", "fold"], columns="experiment", values="qwk")
    correct = {}
    for name in names:
        true, pred = pooled_test_levels(name, seed=0)
        correct[name] = true == pred
    rows = []
    for a, b in combinations(names, 2):
        difference = (qwk[a] - qwk[b]).to_numpy()
        rows.append(
            {
                "A": a,
                "B": b,
                "QWK A-B": difference.mean(),
                "p QWK": corrected_t_test(difference, ratio),
                "accuracy A-B (seed 0)": correct[a].mean() - correct[b].mean(),
                "p accuracy": mcnemar(correct[a], correct[b]),
            }
        )
    table = pd.DataFrame(rows)
    table["p QWK (Holm)"] = holm(table["p QWK"])
    table["p accuracy (Holm)"] = holm(table["p accuracy"])
    return table


def write_table(
    table: pd.DataFrame, stem: str, floatfmt: str = ".4f", as_text: bool = False
) -> None:
    """Save as CSV and Markdown, and print. as_text keeps ready-made strings like 1.2e-30."""
    markdown = table.to_markdown(index=False, floatfmt=floatfmt, disable_numparse=as_text)
    table.to_csv(REPORTS_DIR / f"{stem}.csv", index=False, encoding="utf-8")
    (REPORTS_DIR / f"{stem}.md").write_text(markdown + "\n", encoding="utf-8")
    print(f"\nreports/{stem}.md\n{markdown}")


# --------------------------------------------------------------- figures


def plot_confusions(names: list[str]) -> None:
    """Row-normalised confusion matrices of the pooled seed 0 test folds."""
    fig, axes = plt.subplots(
        1, len(names), figsize=(2.6 * len(names), 3.7), sharey=True, layout="constrained"
    )
    for ax, name in zip(axes, names):
        true, pred = pooled_test_levels(name, seed=0)
        counts = confusion_matrix(true, pred, labels=range(NUM_LEVELS))
        shares = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap=BLUES, vmin=0, vmax=1)
        for i, j in np.ndindex(counts.shape):
            color = "white" if shares[i, j] > 0.55 else INK
            ax.text(j, i, f"{shares[i, j]:.0%}\n({counts[i, j]})", ha="center",
                    va="center", fontsize=7, color=color)  # fmt: skip
        ax.set_title(config_by_name(name).head, color=INK, fontsize=9)
        ax.set(xticks=range(NUM_LEVELS), yticks=range(NUM_LEVELS))
        ax.set_xlabel("predicted level", color=MUTED)
        ax.tick_params(length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("true level", color=MUTED)
    fig.suptitle("ResNet-18, test cells of 5 folds (seed 0): share of each true level (count)",
                 color=INK, fontsize=10)  # fmt: skip
    save_figure(fig, "e1_confusion.png")


def plot_pareto(runs: pd.DataFrame, latency: pd.DataFrame) -> None:
    """Test QWK against CPU latency and against model size."""
    summary = runs.groupby("experiment", sort=False)["qwk"].agg(["mean", "std", "size"])
    costs = latency.set_index("backbone")
    panels = {
        "batch1_median_ms": "CPU latency, 1 cell (ms, median)",
        "params_millions": "parameters (millions)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    heads = list(dict.fromkeys(config_by_name(name).head for name in summary.index))
    for ax, (column, label) in zip(axes, panels.items()):
        nudge = 0.012 * costs[column].max()  # keeps the error bars of two heads apart
        for name, row in summary.iterrows():
            config = config_by_name(name)
            x = costs.loc[config.backbone, column]
            x += nudge * (2 * heads.index(config.head) - 1)
            ax.errorbar(x, row["mean"], yerr=row["std"], fmt=HEAD_MARKERS[config.head],
                        color=BACKBONE_COLORS[config.backbone], markersize=9,
                        markeredgecolor="white", linewidth=1.5)  # fmt: skip
        ax.set_xlim(0, 1.15 * costs[column].max())
        ax.set_xlabel(label, color=MUTED)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel(f"test QWK (mean +/- std, {int(summary['size'].iloc[0])} runs)", color=MUTED)
    handles = [Line2D([], [], marker="o", ls="", color=c, label=b, markersize=8)
               for b, c in BACKBONE_COLORS.items()]  # fmt: skip
    handles += [Line2D([], [], marker=HEAD_MARKERS[h], ls="", color=MUTED,
                       label=f"{h} head", markersize=8) for h in heads]  # fmt: skip
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles),
               frameon=False, labelcolor=INK, fontsize=9)  # fmt: skip
    save_figure(fig, "e2_pareto.png")


def save_figure(fig: plt.Figure, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, dpi=200)
    plt.close(fig)
    print(f"\nreports/figures/{filename}")


# ----------------------------------------------------------- experiments


def aggregate_e0() -> None:
    write_table(summarise(collect_runs(STAGE_A[:1], STAGE_A_SEEDS)), "e0_baseline")


def aggregate_e1() -> None:
    runs = collect_runs(STAGE_A, STAGE_A_SEEDS)
    runs.to_csv(REPORTS_DIR / "e1_runs.csv", index=False)
    write_table(summarise(runs), "e1_heads")
    write_table(paired_tests(runs, STAGE_A), "e1_tests")
    plot_confusions(STAGE_A)


def aggregate_e2() -> None:
    if not SELECTION_FILE.exists():
        raise SystemExit(f"{SELECTION_FILE} not found. Run Stage B first.")
    selected = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))["selected_heads"]
    names = stage_b_names(selected)
    runs = collect_runs(names, STAGE_B_SEEDS)
    runs.to_csv(REPORTS_DIR / "e2_runs.csv", index=False)

    latency_file = REPORTS_DIR / "latency.csv"
    if not latency_file.exists():
        raise SystemExit("Run scripts/latency.py on the laptop first.")
    latency = pd.read_csv(latency_file)
    table = summarise(runs)
    costs = latency.set_index("backbone")
    backbones = [config_by_name(name).backbone for name in table["experiment"]]
    for column in ("params_millions", "batch1_median_ms", "batch32_median_ms"):
        table[column] = costs.loc[backbones, column].round(2).to_numpy()
    write_table(table, "e2_backbones", floatfmt=".2f")
    write_table(paired_tests(runs, names), "e2_tests")
    plot_pareto(runs, latency)


# --------------------------------------- E3: calibration and uncertainty


def available_methods(name: str) -> list[str]:
    """All methods, or without the ensemble if Stage C has not been started."""
    done = [
        (run_dir(member_name(name, member), seed, fold) / "metrics.json").exists()
        for member in range(1, ENSEMBLE_SIZE)
        for seed in STAGE_B_SEEDS
        for fold in range(NUM_FOLDS)
    ]
    if not any(done):
        print("\nNOTE: no ensemble runs found, so the ensemble is left out. Run Stage C first.")
        return ["single", "mc_dropout"]
    if not all(done):
        raise SystemExit(f"Stage C is incomplete: {sum(done)} of {len(done)} runs finished.")
    return ["single", "mc_dropout", "ensemble"]


def label(method: str, scaled: bool) -> str:
    return f"{method} + T" if scaled else method


def calibration_runs(name: str, methods: list[str]) -> pd.DataFrame:
    """Test metrics per seed x fold, for each method with and without temperature scaling."""
    head, rows = config_by_name(name).head, []
    for method in methods:
        for scaled in (False, True):
            for seed in STAGE_B_SEEDS:
                for fold in range(NUM_FOLDS):
                    val = predictions(name, method, seed, fold, "val", scaled)
                    test = predictions(name, method, seed, fold, "test", scaled)
                    graded = grading_metrics(
                        test.levels, probs_to_level(head, test.probs), test.probs[:, 2:].sum(axis=1)
                    )
                    rows.append(
                        {
                            "experiment": label(method, scaled),
                            "seed": seed,
                            "fold": fold,
                            "T": temperature(name, method, seed, fold) if scaled else np.nan,
                            "val_nll": nll(val.levels, val.probs),
                            "nll": nll(test.levels, test.probs),
                            "brier": brier(test.levels, test.probs),
                            "ece": ece(test.levels, test.probs),
                            "ece_floor": ece_floor(test.probs),
                            "qwk": graded["qwk"],
                            "accuracy": graded["accuracy"],
                            "binary_auc": graded["binary_auc"],
                        }
                    )
    return pd.DataFrame(rows)


def calibration_tests(runs: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Paired tests: scaling against no scaling, and each method against the single model."""
    pairs = [(label(m, True), label(m, False)) for m in methods]
    pairs += [(label(m, s), label("single", s)) for m in methods[1:] for s in (False, True)]
    sizes = load_metrics(select_final()["selected"], 0, 0)["split_sizes"]
    rows = []
    for metric in ("nll", "brier", "ece", "qwk"):
        wide = runs.pivot(index=["seed", "fold"], columns="experiment", values=metric)
        for a, b in pairs:
            difference = (wide[a] - wide[b]).to_numpy()
            p = corrected_t_test(difference, sizes["test"] / sizes["train"])
            if metric == "qwk" and a == f"{b} + T":
                continue  # scaling is a calibration step, compared on calibration metrics
            rows.append({"metric": metric, "A": a, "B": b, "A-B": difference.mean(), "p": p})
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm(table["p"])
    return table


def temperature_effect(names: list[str]) -> pd.DataFrame:
    """Before/after temperature scaling for the single models of every experiment.

    Also measures two things that scaling is often said to leave unchanged: the most
    likely level, and the order of the cells by entropy.
    """
    rows = []
    for name in names:
        for seed in STAGE_B_SEEDS:
            for fold in range(NUM_FOLDS):
                before = predictions(name, "single", seed, fold, "test", False)
                after = predictions(name, "single", seed, fold, "test", True)
                row = {
                    "experiment": name,
                    "seed": seed,
                    "fold": fold,
                    "T": temperature(name, "single", seed, fold),
                }
                for metric in (nll, brier, ece):
                    row[f"{metric.__name__}_before"] = metric(before.levels, before.probs)
                    row[f"{metric.__name__}_after"] = metric(after.levels, after.probs)
                changed = before.probs.argmax(axis=1) != after.probs.argmax(axis=1)
                row["top_level_changed"] = changed.mean()
                row["entropy_rank_corr"] = spearmanr(
                    entropy(before.probs), entropy(after.probs)
                ).statistic
                rows.append(row)
    return pd.DataFrame(rows)


def pooled_predictions(name: str, method: str, scaled: bool) -> tuple[np.ndarray, np.ndarray]:
    """True levels and probabilities of all cells, each tested once (seed 0)."""
    folds = [predictions(name, method, 0, fold, "test", scaled) for fold in range(NUM_FOLDS)]
    return np.concatenate([f.levels for f in folds]), np.concatenate([f.probs for f in folds])


def plot_reliability(name: str, methods: list[str]) -> None:
    """Accuracy against confidence per bin, with the number of cells below."""
    fig, axes = plt.subplots(
        2, 2 * len(methods), figsize=(5 * len(methods), 3.9), sharex=True, sharey="row",
        height_ratios=[3, 1], layout="constrained", squeeze=False,
    )  # fmt: skip
    centres, width = (np.arange(ECE_BINS) + 0.5) / ECE_BINS, 0.85 / ECE_BINS
    panels = [(m, s) for m in methods for s in (False, True)]
    for column, (method, scaled) in enumerate(panels):
        true, probs = pooled_predictions(name, method, scaled)
        bins = reliability_bins(true, probs)
        top, bottom = axes[:, column]
        top.bar(centres, bins["accuracy"], width, color=BLUE)
        top.plot([0, 1], [0, 1], color=INK, linewidth=1, linestyle="--")
        top.set_title(f"{label(method, scaled)}\nECE {ece(true, probs):.3f}", color=INK, fontsize=9)
        bottom.bar(centres, bins["count"], width, color=MUTED)
        bottom.set_xlabel("confidence", color=MUTED)
        top.set(xlim=(0, 1), ylim=(0, 1))
        for ax in (top, bottom):
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors=MUTED, labelsize=8)
            ax.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("accuracy", color=MUTED)
    axes[1, 0].set_ylabel("cells", color=MUTED)
    fig.suptitle(f"{name}, test cells of 5 folds (seed 0). Dashed line: perfect calibration",
                 color=INK, fontsize=10)  # fmt: skip
    save_figure(fig, "e3_reliability.png")


def aggregate_e3() -> None:
    name = select_final()["selected"]
    methods = available_methods(name)
    runs = calibration_runs(name, methods)
    runs.to_csv(REPORTS_DIR / "e3_runs.csv", index=False)
    print(f"\nModel: {name} (best validation QWK in Stage B)")
    table = summarise(runs.assign(train_cells=0, test_cells=0))
    write_table(table, "e3_methods")
    write_table(calibration_tests(runs, methods), "e3_tests")
    effect = temperature_effect(stage_b_names(select_heads()["selected_heads"]))
    write_table(summarise(effect.assign(train_cells=0, test_cells=0)), "e3_temperature")
    plot_reliability(name, methods)


# ------------------------------------------------------- E5: ambiguity


def ambiguity_runs(name: str, method: str, row_name: str, seeds: list[int]) -> pd.DataFrame:
    """Per seed x fold: does entropy separate ambiguous (1, 2) from clear (0, 3) cells?

    Uses temperature-scaled probabilities. All AUROCs are 0.5 for a useless score.
    """
    head, rows = config_by_name(name).head, []
    for seed in seeds:
        for fold in range(NUM_FOLDS):
            test = predictions(name, method, seed, fold, "test", True)
            true, h = test.levels, entropy(test.probs)
            ambiguous = np.isin(true, (1, 2))
            row = {"experiment": row_name, "seed": seed, "fold": fold}
            row |= {f"entropy_level{k}": h[true == k].mean() for k in range(NUM_LEVELS)}
            row["auroc_entropy"] = roc_auc_score(ambiguous, h)
            row["auroc_1-max"] = roc_auc_score(ambiguous, one_minus_max(test.probs))
            for clear in (0, 3):  # against each kind of clear cell separately
                keep = ambiguous | (true == clear)
                row[f"auroc_vs_level{clear}"] = roc_auc_score(ambiguous[keep], h[keep])
            row["spearman"] = spearmanr(h, ambiguous).statistic
            row["auroc_wrong_grade"] = roc_auc_score(probs_to_level(head, test.probs) != true, h)
            rows.append(row)
    return pd.DataFrame(rows)


def mann_whitney_p(name: str, method: str) -> float:
    """Two-sided test, clear against ambiguous entropy, each cell once (seed 0)."""
    true, probs = pooled_predictions(name, method, scaled=True)
    h, ambiguous = entropy(probs), np.isin(true, (1, 2))
    return float(mannwhitneyu(h[ambiguous], h[~ambiguous]).pvalue)


def write_ambiguity(jobs: list[tuple[str, str, str]], seeds: list[int], stem: str) -> None:
    """One table row per (experiment, method, row name)."""
    runs = pd.concat([ambiguity_runs(*job, seeds) for job in jobs])
    runs.to_csv(REPORTS_DIR / f"{stem}_runs.csv", index=False)
    table = summarise(runs.assign(train_cells=0, test_cells=0))
    table["Mann-Whitney p (seed 0)"] = [f"{mann_whitney_p(*job[:2]):.1e}" for job in jobs]
    write_table(table, stem, as_text=True)


def plot_entropy(name: str, methods: list[str]) -> None:
    """Entropy of the test cells by true level."""
    fig, axes = plt.subplots(
        1, len(methods), figsize=(3.4 * len(methods), 3.6), sharey=True,
        layout="constrained", squeeze=False,
    )  # fmt: skip
    for ax, method in zip(axes[0], methods):
        true, probs = pooled_predictions(name, method, scaled=True)
        h = entropy(probs)
        boxes = ax.boxplot([h[true == k] for k in range(NUM_LEVELS)], widths=0.55,
                           patch_artist=True, showfliers=False,
                           medianprops={"color": INK, "linewidth": 1.5})  # fmt: skip
        for level, box in enumerate(boxes["boxes"]):
            box.set(facecolor=ORANGE if level in (1, 2) else BLUE, edgecolor="none")
        for line in boxes["whiskers"] + boxes["caps"]:
            line.set_color(MUTED)
        counts = np.bincount(true, minlength=NUM_LEVELS)
        ax.set_xticks(range(1, NUM_LEVELS + 1), [f"{k}\n(n={n})" for k, n in enumerate(counts)])
        ax.set_title(label(method, True), color=INK, fontsize=9)
        ax.set_xlabel("true level", color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("entropy (nats)", color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE, label="clear (0, 3)"),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="ambiguous (1, 2)")]  # fmt: skip
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False,
               labelcolor=INK, fontsize=9)  # fmt: skip
    save_figure(fig, "e5_entropy.png")


def aggregate_e5() -> None:
    name = select_final()["selected"]
    methods = available_methods(name)
    print(f"\nModel: {name} (best validation QWK in Stage B)")
    write_ambiguity([(name, m, label(m, True)) for m in methods], STAGE_B_SEEDS, "e5_methods")
    # `soft` and `coral` are built to be less certain about the middle levels. `ce` is
    # not, so it shows how much of the effect comes from the images alone.
    heads = [name for name in STAGE_A if config_by_name(name).head != "reg"]
    write_ambiguity([(n, "single", n) for n in heads], STAGE_A_SEEDS, "e5_heads")
    plot_entropy(name, methods)


EXPERIMENTS = {
    "e0": aggregate_e0,
    "e1": aggregate_e1,
    "e2": aggregate_e2,
    "e3": aggregate_e3,
    "e5": aggregate_e5,
}


# ------------------------------------------------------ everything at once

# These do not depend on each other. The slowest comes first, so that it is not left over.
INDEPENDENT = [
    "eval_modules.py",
    *[f"aggregate.py --experiment {experiment}" for experiment in EXPERIMENTS],
    *[f"eval_conformal.py --experiment {experiment}" for experiment in ("e4", "e5", "e6")],
    *[f"eval_ablations.py --part {part}" for part in ("temperature", "training")],
    "dataset_stats.py",
]
AT_ONCE = 4  # scripts running at the same time; each needs roughly 1 GB of memory


def run_script(command: str) -> str:
    """Run one script of this folder in its own process. Returns its error output if it fails."""
    script, *options = command.split()
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script), *options],
        cwd=PROJECT_ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True, text=True, encoding="utf-8",
    )  # fmt: skip
    status = "ok" if result.returncode == 0 else "FAILED"
    print(f"{status:6} {time.perf_counter() - start:4.0f} s  {command}", flush=True)
    return "" if result.returncode == 0 else f"\n{command}\n{result.stderr or result.stdout}"


def run_all() -> None:
    """Every table and figure, then the summaries that are built from them."""
    with ThreadPoolExecutor(AT_ONCE) as pool:
        errors = list(pool.map(run_script, INDEPENDENT))
    if any(errors):
        raise SystemExit("".join(errors))
    last = ["summarise_results.py"]
    if all((final_run_dir(m) / "weights.pt").exists() for m in range(ENSEMBLE_SIZE)):
        last.append("export_bundle.py")
    else:
        print("NOTE: weights of the final model not found, so the app bundle, the model card and\n"
              "      the Grad-CAM figure are not rebuilt. See 'Train again' in README.md.")  # fmt: skip
    for command in last:
        if error := run_script(command):
            raise SystemExit(error)
    print("Done. Start with reports/RESULTS.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--experiment", choices=sorted(EXPERIMENTS))
    group.add_argument("--all", action="store_true", help="every table and figure")
    args = parser.parse_args()
    REPORTS_DIR.mkdir(exist_ok=True)
    if args.all:
        run_all()
    else:
        EXPERIMENTS[args.experiment]()


if __name__ == "__main__":
    main()
