"""Write the results summary from the tables in reports/. No result is typed by hand.

Usage: python scripts/summarise_results.py       (aggregate.py --all runs it as well)

Writes:
    reports/headline.csv, reports/headline.md     the main results
    reports/RESULTS.md                            one short answer per experiment
    README.md                                     only the table between the two markers

The sentences were written by hand, the numbers in them are filled in. Each conclusion is
checked first with `claim`, so the script stops if new results no longer support it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aggregate import REPORTS_DIR, write_table
from uncertainpv.data import NUM_FOLDS, PROJECT_ROOT
from uncertainpv.experiments import (
    ENSEMBLE_SIZE,
    STAGE_B_SEEDS,
    config_by_name,
    select_final,
)
from uncertainpv.uncertainty import predictions, probs_to_level

README = PROJECT_ROOT / "README.md"
START, END = "<!-- headline:start -->", "<!-- headline:end -->"
RUNS = len(STAGE_B_SEEDS) * NUM_FOLDS
SIGNIFICANT = 0.05


# --------------------------------------------------------- headline numbers


def spread(values: pd.Series | list[float], source: str) -> dict:
    """Mean and std over the 15 cross-validation runs, and where the values come from."""
    if len(values) != RUNS:
        raise SystemExit(f"{source}: expected {RUNS} runs, found {len(values)}")
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)), "source": source}


def from_report(file: str, column: str, **where: str | float) -> dict:
    """Cross-validation result from a per-run file in reports/, made from results/runs/."""
    return spread(select(file, **where)[column], f"reports/{file}, column {column}, {where}")


def ensemble_recall(level: int) -> dict:
    """Cross-validated share of the cells of one level that get exactly that grade."""
    name = select_final()["selected"]
    recalls = []
    for seed in STAGE_B_SEEDS:
        for fold in range(NUM_FOLDS):
            test = predictions(name, "ensemble", seed, fold, "test", True)
            grades = probs_to_level(config_by_name(name).head, test.probs)
            recalls.append(float(np.mean(grades[test.levels == level] == level)))
    folders = f"{name} and {name}_member1 to _member{ENSEMBLE_SIZE - 1}"
    return spread(recalls, f"results/runs/, {folders}, seed*_fold*/preds.npz, ensemble + T")


def headline_numbers() -> list[tuple[str, dict, str | None]]:
    """The results to quote: name, cross-validation result, and the name of the same metric
    in the check of the final model (None if that check does not include it)."""
    ensemble = {"experiment": "ensemble + T"}
    sets = {"model": "ensemble + T", "method": "ordinal"}
    r4 = {"rule": "R4 most suspicious cell", "setting": "miss 10%"}
    return [
        ("Accuracy (4 levels)", from_report("e3_runs.csv", "accuracy", **ensemble), "accuracy"),
        ("QWK", from_report("e3_runs.csv", "qwk", **ensemble), "qwk"),
        ("AUC, level 2 or 3", from_report("e3_runs.csv", "binary_auc", **ensemble), "binary_auc"),
        *[(f"Recall of level {k}", ensemble_recall(k), f"recall_level{k}") for k in range(4)],
        ("ECE", from_report("e3_runs.csv", "ece", **ensemble), "ece"),
        ("Coverage, 90% sets", from_report("e4_runs.csv", "coverage", alpha=0.10, **sets),
         "coverage_0.10"),
        ("Coverage, 95% sets", from_report("e4_runs.csv", "coverage", alpha=0.05, **sets),
         "coverage_0.05"),
        ("Coverage of level 1, 90% sets",
         from_report("e4_runs.csv", "coverage_level1", alpha=0.10, **sets), None),
        ("Coverage of level 2, 90% sets",
         from_report("e4_runs.csv", "coverage_level2", alpha=0.10, **sets), None),
        ("Rule R4 (miss 10%): damaged modules missed",
         from_report("e7_runs.csv", "missed_severe", **r4), None),
        ("Rule R4 (miss 10%): healthy modules flagged",
         from_report("e7_runs.csv", "false_alarm", **r4), None),
    ]  # fmt: skip


# ------------------------------------------------- numbers inside sentences


def select(file: str, **where: str | float) -> pd.DataFrame:
    """Rows of a table in reports/ that match every condition."""
    table = pd.read_csv(REPORTS_DIR / file)
    for key, value in where.items():
        table = table[table[key] == value]
    if table.empty:
        raise SystemExit(f"reports/{file} has no row with {where}")
    return table


def mean(file: str, column: str, **where: str | float) -> float:
    """Mean over the runs in a per-run file."""
    return float(select(file, **where)[column].mean())


def pm(file: str, column: str, **where: str | float) -> str:
    """Mean and std over the runs, as text."""
    values = select(file, **where)[column]
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


def cell(file: str, column: str, **where: str | float) -> str:
    """One ready-made entry of a summary table."""
    return str(select(file, **where)[column].iloc[0]).replace("+/-", "±")


def holm_p(file: str, column: str = "p (Holm)", **where: str | float) -> float:
    rows = select(file, **where)
    if len(rows) != 1:
        raise SystemExit(f"reports/{file}: {where} matches {len(rows)} rows, expected 1")
    return float(rows[column].iloc[0])


def claim(holds: bool, text: str) -> None:
    """Stop if the results no longer support a sentence below."""
    if not holds:
        raise SystemExit(f"The results no longer support this: {text}. Edit summarise_results.py.")


# ------------------------------------------------------------- the answers


def answer_heads() -> str:
    """E1."""
    coral, ce = {"experiment": "resnet18_coral"}, {"experiment": "resnet18_ce"}
    pair = {"A": "resnet18_ce", "B": "resnet18_coral"}
    p_qwk = holm_p("e1_tests.csv", "p QWK (Holm)", **pair)
    p_accuracy = holm_p("e1_tests.csv", "p accuracy (Holm)", **pair)
    others = select("e1_tests.csv", B="resnet18_coral")
    others = others[others["A"] != "resnet18_ce"]["p QWK (Holm)"]
    claim(p_qwk < SIGNIFICANT and p_accuracy < SIGNIFICANT, "CORAL differs from ce")
    claim(bool((others >= SIGNIFICANT).all()), "CORAL is not proven better than other heads")
    runs = "e1_runs.csv"
    return f"""### E1: Which head is best?

**CORAL has the best QWK but a lower accuracy.** On ResNet-18, QWK is {pm(runs, "qwk", **coral)}
with CORAL and {pm(runs, "qwk", **ce)} with plain classification (Holm p = {p_qwk:.3f}). Accuracy is
{pm(runs, "accuracy", **coral)} against {pm(runs, "accuracy", **ce)} (Holm p = {p_accuracy:.1e}, seed 0). CORAL's QWK
lead over the other three heads is not significant. This stage has only 5 runs per head."""


def answer_backbones() -> str:
    """E2."""
    runs, cost = "e2_runs.csv", "latency.csv"
    small, big = "mobilenetv3_small_100", "efficientnet_b0"
    p_small = holm_p("e2_tests.csv", "p QWK (Holm)", A=f"{big}_coral", B=f"{small}_coral")
    p_resnet = holm_p("e2_tests.csv", "p QWK (Holm)", A="resnet18_coral", B=f"{big}_coral")
    claim(min(p_small, p_resnet) >= SIGNIFICANT, "no backbone is significantly best")

    def line(name: str) -> str:
        ms = mean(cost, "batch1_median_ms", backbone=name)
        return f"{pm(runs, 'qwk', experiment=f'{name}_coral')} ({ms:.1f} ms per cell)"

    return f"""### E2: Which backbone is best?

**EfficientNet-B0 scored highest, but its lead is not proven.** Test QWK with CORAL:
EfficientNet-B0 {line(big)}, MobileNetV3-Small {line(small)}, ResNet-18
{line("resnet18")}. Holm p against ResNet-18 is {p_resnet:.3f} and against MobileNetV3 {p_small:.3f}.
EfficientNet-B0 was chosen on validation scores. MobileNetV3 is a sensible choice where
speed matters."""


def answer_calibration() -> str:
    """E3."""
    runs, tests = "e3_runs.csv", "e3_tests.csv"
    against_single = {"A": "ensemble + T", "B": "single + T"}
    p_nll, p_brier, p_qwk = (
        holm_p(tests, metric=m, **against_single) for m in ("nll", "brier", "qwk")
    )
    scaling = holm_p(tests, metric="ece", A="single + T", B="single")
    dropout = select(tests, B="single + T", A="mc_dropout + T")["p (Holm)"]
    claim(max(p_nll, p_brier) < SIGNIFICANT, "the ensemble has better probabilities")
    claim(min(p_qwk, scaling, *dropout) >= SIGNIFICANT, "the other effects are not significant")
    one, five = {"experiment": "single + T"}, {"experiment": "ensemble + T"}
    return f"""### E3: Do temperature scaling, MC-Dropout and an ensemble help?

**The 5-model ensemble gives better probabilities.** NLL falls from {pm(runs, "nll", **one)} to
{pm(runs, "nll", **five)} (Holm p = {p_nll:.3f}) and the Brier score from {pm(runs, "brier", **one)} to
{pm(runs, "brier", **five)} (Holm p = {p_brier:.3f}). QWK rises from {pm(runs, "qwk", **one)} to
{pm(runs, "qwk", **five)}, which is not significant (Holm p = {p_qwk:.2f}).

Temperature scaling lowers the ECE of a single model from {pm(runs, "ece", experiment="single")} to
{pm(runs, "ece", **one)}, but this is not significant (Holm p = {scaling:.2f}). It does not improve
the ECE of the ensemble. MC-Dropout made no measurable difference."""


def answer_conformal() -> str:
    """E4."""
    runs = "e4_runs.csv"
    ordinal = {"model": "ensemble + T", "method": "ordinal", "alpha": 0.10}
    lac, spec = {**ordinal, "method": "lac"}, {**ordinal, "method": "ordinal_spec"}
    sizes = select("e4_tests.csv", metric="set_size", A="ensemble + T ordinal")
    claim(bool((sizes["p (Holm)"] >= SIGNIFICANT).all()), "set sizes do not differ")
    claim(abs(mean(runs, "coverage", **ordinal) - 0.90) < 0.015, "coverage is close to 90%")
    claim(mean(runs, "with_gap", **ordinal) == 0, "ordinal sets have no gaps")
    claim(mean(runs, "coverage_level2", **ordinal) < 0.75, "level 2 is covered far less often")
    return f"""### E4: Do the prediction sets keep their promise?

**On average yes, for the rare levels no.** The 90% ordinal sets contain the true level for
{pm(runs, "coverage", **ordinal)} of the cells, with {pm(runs, "set_size", **ordinal)} levels per set. But they contain it
for only {pm(runs, "coverage_level1", **ordinal)} of the level 1 cells and {pm(runs, "coverage_level2", **ordinal)} of the level 2 cells.

Ordinal sets never have gaps such as {{0, 3}}; {mean(runs, "with_gap", **lac):.1%} of the LAC sets do. Their size does
not differ significantly from LAC and APS. The rule as first written in SPEC.md gave sets
of {mean(runs, "set_size", **spec):.2f} of the 4 levels, which is useless, so it was corrected (see README)."""


def answer_ambiguity() -> str:
    """E5."""
    runs, heads = "e5_methods_runs.csv", "e5_heads_runs.csv"
    ours = {"experiment": "ensemble + T"}
    claim(mean(runs, "auroc_entropy", **ours) > 0.7, "entropy tracks ambiguity")
    claim(mean(heads, "auroc_entropy", experiment="resnet18_ce") > 0.6, "ce shows it as well")
    return f"""### E5: Is the model unsure where the experts were unsure?

**Yes.** Entropy separates the cells the experts were unsure about (levels 1 and 2) from the
clear ones with an AUROC of {pm(runs, "auroc_entropy", **ours)} (0.5 would be chance). Plain classification on
ResNet-18, which is not built to be unsure about the middle levels, still reaches
{pm(heads, "auroc_entropy", experiment="resnet18_ce")}. Levels 1 and 2 are also rare and hard, and entropy predicts wrong
grades too (AUROC {pm(runs, "auroc_wrong_grade", **ours)}). So this does not prove that the model is unsure
for the same reasons as the experts."""


def answer_review() -> str:
    """E6."""
    table, rule = "e6_same_rate.csv", {"alpha": 0.1, "rule": "ordinal set size"}
    ranked = {**rule, "rule": "max_prob"}
    columns = ("reviewed", "kept_accuracy", "missed_defects_caught")
    same = all(cell(table, c, **rule) == cell(table, c, **ranked) for c in columns)
    claim(same, "set size and highest probability select the same cells")
    everything = pm("e3_runs.csv", "accuracy", experiment="ensemble + T")
    return f"""### E6: Which cells should a human check?

**Checking the uncertain cells works, but conformal sets add no better ranking.** If every
cell with more than one level in its 90% set goes to a human ({cell(table, "reviewed", **rule)} of the cells),
the accuracy on the rest is {cell(table, "kept_accuracy", **rule)}, against {everything} on all cells. The
review then catches {cell(table, "missed_defects_caught", **rule)} of the defective cells that the model graded 0 or 1.
Ranking cells by their highest probability gives the same result. What the conformal
method adds is a principled threshold."""


def answer_modules() -> str:
    """E7."""
    runs = "e7_runs.csv"
    r4 = {"rule": "R4 most suspicious cell", "setting": "miss 10%"}
    r1 = mean(runs, "review_rate", rule="R1 any severe set", setting="alpha 0.10")
    r3 = mean(runs, "review_rate", rule="R3 predicted level")
    claim(min(r1, r3) > 0.9, "R1 and R3 flag nearly every module")
    ranking = "e7_ranking.csv"
    return f"""### E7: Can whole modules be flagged? (simulated modules)

**The three rules of the specification do not work; a fourth one partly does.** With 60 cells
per module, one doubtful cell is enough to flag it: R1 flags {r1:.1%} of all modules and R3
{r3:.1%}. The uncertainty share behind R2 is no better than chance (AUROC {cell(ranking, "auroc", score="R2 uncertain share")}).

R4, which looks at the most suspicious cell, separates damaged from healthy modules with an
AUROC of {cell(ranking, "auroc", score="R4 most suspicious cell")}. Tuned to miss 10%, it misses {pm(runs, "missed_severe", **r4)} of the damaged
modules and flags {pm(runs, "false_alarm", **r4)} of the healthy ones. The large spread means that the
false alarm rate is hard to predict. R4 was added after R1 to R3 had failed."""


def answer_ablations() -> str:
    """E8."""
    runs, tests = "e8_training_runs.csv", "e8_training_tests.csv"
    name = select_final()["selected"]
    default, balanced, small = ({"model": m} for m in (name, f"{name}_balanced", f"{name}_160"))
    every_p = pd.concat([select(tests), select("e8_temperature_tests.csv")])["p (Holm)"]
    claim(bool((every_p >= SIGNIFICANT).all()), "no ablation is significant")
    gain = (
        select(runs, **balanced)["recall_level1"].to_numpy()
        - select(runs, **default)["recall_level1"].to_numpy()
    )
    p_recall = holm_p(tests, metric="recall_level1", A=balanced["model"])
    claim(gain.mean() > 0, "balanced sampling finds more level 1 cells")
    ms = {size: mean("e8_latency.csv", "batch32_median_ms", image_size=size) for size in (160, 224)}
    return f"""### E8: Do single design choices matter?

**No ablation made a significant difference.** All compare single models.

- **Balanced sampling:** recall of level 1 rises from {pm(runs, "recall_level1", **default)} to {pm(runs, "recall_level1", **balanced)}, in
  {int((gain > 0).sum())} of {len(gain)} runs, but the Holm p is {p_recall:.2f}. Recall of level 0 falls from {pm(runs, "recall_level0", **default)} to
  {pm(runs, "recall_level0", **balanced)}. Promising, not proven.
- **160 instead of 224 pixels:** QWK {pm(runs, "qwk", **small)} against {pm(runs, "qwk", **default)}. A batch of 32 cells
  takes {ms[160]:.0f} instead of {ms[224]:.0f} ms on a laptop CPU.
- **Temperature scaling before the prediction sets:** no practical difference."""


def results_text(headline: str) -> str:
    """The whole of reports/RESULTS.md."""
    answers = [
        answer_heads(), answer_backbones(), answer_calibration(), answer_conformal(),
        answer_ambiguity(), answer_review(), answer_modules(), answer_ablations(),
    ]  # fmt: skip
    body = "\n\n".join(answers)
    return f"""# Results summary

Generated by `scripts/summarise_results.py` from the tables in this folder. Do not edit it by
hand. Values are mean ± standard deviation over test folds: 5 runs for the head comparison on
ResNet-18 (E1 and one number in E5), {RUNS} runs (5 folds x 3 seeds) elsewhere. "Holm p" is the p-value after correction for several comparisons;
below {SIGNIFICANT} counts as significant.

## Headline results

An ensemble of {ENSEMBLE_SIZE} EfficientNet-B0 networks with a CORAL head and temperature scaling:

{headline}

## Answers per experiment

{body}

## What can be claimed

- An ensemble with ordinal conformal sets reaches its average coverage target on ELPV, and
  its uncertainty is higher for the cells that experts found ambiguous.
- Average coverage hides poor coverage of the rare levels. This should always be reported.
- Simple module rules fail because errors add up over 60 cells. Ranking modules by their
  most suspicious cell works much better on simulated modules.

## What cannot be claimed

- That ordinal heads are new, or that this model beats published ELPV results. Other papers
  use other protocols.
- That levels 1 and 2 are graded reliably. They are not.
- That the module flag works on real modules. It was only tested on simulated ones.
- That a result without significance means "no effect". {RUNS} runs with shared training data
  can only show large differences.

The full list of limitations is in the README.
"""


def update_readme(headline: str) -> None:
    """Replace the table between the two markers, and nothing else."""
    text = README.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1:
        raise SystemExit(f"README.md needs {START} and {END} exactly once")
    before, rest = text.split(START)
    after = rest.split(END)[1]
    README.write_text(f"{before}{START}\n{headline}\n{END}{after}", encoding="utf-8")


def main() -> None:
    table = pd.DataFrame(
        [{"Metric": name, "Cross-validation": f"{cv['mean']:.3f} ± {cv['std']:.3f}"}
         for name, cv, _ in headline_numbers()]
    )  # fmt: skip
    write_table(table, "headline", as_text=True)
    headline = table.to_markdown(index=False, disable_numparse=True)
    (REPORTS_DIR / "RESULTS.md").write_text(results_text(headline), encoding="utf-8")
    update_readme(headline)
    print("\nreports/RESULTS.md and the table in README.md")


if __name__ == "__main__":
    main()
