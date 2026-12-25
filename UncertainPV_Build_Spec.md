# UncertainPV: Build Specification

Uncertainty-aware ordinal severity grading of solar cells from electroluminescence (EL) images, with a module-level "needs human review" flag and a Streamlit app.

---

## 0. How to use this file

**With a coding assistant (Claude Code, Cursor, Copilot, etc.):** save this file as `SPEC.md` in an empty project folder, then paste the kickoff prompt below.

**With a chat AI:** paste the kickoff prompt, then attach or paste this whole file. Work one phase at a time (Section 17).

### Kickoff prompt (copy this)

> You are my senior ML engineer. Build the project described in SPEC.md, one phase at a time (Section 17).
> Rules: (1) Start with Phase 0 only. After each phase, stop, tell me exactly which commands to run, what output to expect, and what you verified. Do not start the next phase until I say "go". (2) Never invent results. Every number in any table, README or report must be produced by code that I can re-run. If something fails or a result is weak, say so plainly. (3) Follow the leakage rules in Section 2 exactly. (4) Prefer simple, readable code with comments, type hints, and small functions. (5) If SPEC.md is ambiguous or something looks wrong (for example a dataset file format differs from what the spec says), stop and ask me instead of guessing.
> My constraints: undergraduate student, laptop CPU only for inference, free Google Colab or Kaggle GPU for training, no paid APIs.

---

## 1. Project summary

**One-sentence goal:** train a lightweight CNN that grades each solar cell's defect severity (4 ordered levels) from an EL image, tells us how sure it is (calibrated probabilities plus conformal prediction sets with a coverage guarantee), and rolls cell results up into a module-level "needs human review" decision, delivered as a web app.

**Why this is worth doing (the gap, stated honestly):**

- Existing ELPV classifiers are judged mostly on accuracy and treat the ordered levels as flat classes or plain regression.
- Conformal prediction has been used on EL defect *types* (Thomsen et al., IEEE PVSC 2023) but on a different, small dataset and without ordered severity.
- Ordinal heads on ELPV already exist in recent work (an Aug 2026 paper uses CORAL). **So ordinal heads are a baseline here, not the novelty.** The contribution is: calibration + ordinal conformal sets + a test of whether uncertainty tracks the experts' own label ambiguity + a module-level review rule + a fixed evaluation protocol + a working tool.

**Three objectives (these map to the build phases):**

1. Build and benchmark lightweight CPU-friendly cell graders on ELPV with several heads (regression, soft-label, CORAL ordinal) under one fixed, repeated, stratified protocol.
2. Add calibration (temperature scaling), uncertainty (MC-Dropout, ensemble) and ordinal conformal prediction sets; test whether uncertainty tracks label ambiguity (the 0.33 and 0.66 cells).
3. Integrate into a working app: module EL image to cell grid to per-cell severity, Grad-CAM, and a module-level review flag.

**Non-goals (do not build these):** pixel-level segmentation, module power prediction in watts, edge-device deployment, anything commercial, new EL image capture.

---

## 2. Hard rules for the AI (read before writing any code)

1. **No fabricated results.** Do not write expected accuracies into the README or report. Numbers come only from saved run outputs.
2. **Leakage rules (the most common way student projects go wrong):**
   - The **test fold** is never used for training, early stopping, temperature fitting, conformal calibration, threshold tuning or hyperparameter choice.
   - **Early stopping and temperature scaling** use the *validation* split only.
   - **Conformal calibration** uses a separate *calibration* split that is never used for anything else.
   - Fit normalisation statistics (mean/std) on the training split only.
   - Augment only the training split, after splitting.
3. **Seeds and determinism:** every run takes a seed; set Python, NumPy and PyTorch seeds; log the seed and config with every result.
4. **Report variance:** every headline number is mean ± std over folds and seeds. Never report a single run as a result.
5. **Known dataset limitation to state, not hide:** ELPV ships no module IDs, so splits cannot be made module-disjoint. Cells from the same physical module can land in train and test, which can make results optimistic. Put this in the README and the report.
6. **Do not tune to hit a number from a paper.** Published ELPV accuracies (about 83% to 95%) use different protocols and are not directly comparable.
7. **Licences:** ELPV images are non-commercial share-alike. Keep attribution; no commercial claims.

---

## 3. Environment and repository layout

**Python 3.11.** Core packages: `torch`, `torchvision`, `timm`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `albumentations`, `opencv-python`, `scikit-image`, `pytorch-grad-cam`, `matplotlib`, `seaborn`, `streamlit`, `plotly`, `pyyaml`, `tqdm`, `pytest`. Optional: `mapie` (cross-check conformal), `tensorboard`.

```
uncertainpv/
├── SPEC.md                      # this file
├── README.md                    # how to install, run, reproduce; limitations; attribution
├── requirements.txt
├── configs/
│   ├── base.yaml                # shared defaults
│   └── exp_*.yaml               # one per experiment (head, backbone, seeds, ...)
├── data/
│   └── elpv-dataset/            # git clone of zae-bayern/elpv-dataset (not committed)
├── src/uncertainpv/
│   ├── data.py                  # loading, label mapping, splits, transforms, Dataset
│   ├── models.py                # backbone + heads (regression, softlabel, coral)
│   ├── losses.py                # MSE, soft-label CE, CORAL
│   ├── train.py                 # train one fold/seed from a config
│   ├── calibrate.py             # temperature scaling
│   ├── uncertainty.py           # MC-Dropout, ensemble, entropy
│   ├── conformal.py             # LAC, APS, ordinal nested sets
│   ├── metrics.py               # QWK, MAE, ECE, Brier, coverage, set size, ...
│   ├── modules_sim.py           # simulated modules + module flag rules
│   ├── cells.py                 # module image -> cell crops (grid extraction)
│   ├── explain.py               # Grad-CAM wrapper
│   └── export.py                # save the deployment bundle
├── scripts/
│   ├── run_cv.py                # loop folds x seeds for a config
│   ├── aggregate.py             # collect run outputs into tables/figures
│   ├── eval_conformal.py
│   ├── eval_modules.py
│   └── train_final.py           # final model(s) for the app
├── app/
│   └── streamlit_app.py
├── notebooks/
│   └── colab_train.ipynb        # thin wrapper that clones repo and runs scripts on GPU
├── results/                     # run outputs (gitignored except summaries)
├── reports/                     # tables (csv/md) and figures (png)
└── tests/
```

---

## 4. Data: ELPV

- Source: `https://github.com/zae-bayern/elpv-dataset`. Clone it into `data/`. Use its provided loader `utils/elpv_reader.py` (`load_dataset()` returns images, defect probabilities and cell types). **Verify the file format yourself before relying on it** (the labels file is plain text, not a typical CSV).
- **2,624 cells**, 300×300 px, 8-bit grayscale. Cell type: `mono` or `poly`.
- Expert defect probability takes exactly four values: `0`, `1/3`, `2/3`, `1`.
- Class counts (approximate, check in code): level 0: 1508, level 1: 295, level 2: 106, level 3: 715. **Heavily imbalanced; levels 1 and 2 are rare.**

**Label mapping (ordinal index):**

| Expert probability | Ordinal level k | Meaning |
|---|---|---|
| 0 | 0 | functional |
| 1/3 | 1 | possibly functional |
| 2/3 | 2 | possibly defective |
| 1 | 3 | defective |

Map with rounding, never float equality: `k = int(round(3 * p))`. Example: `p = 0.3333` gives `k = round(0.9999) = 1`.

**Derived binary task (for comparison with other papers):** defective = level >= 2. Example: a cell with `p = 0.66` is "defective" here.

---

## 5. Evaluation protocol

**Splits (per outer fold):** repeated stratified K-fold, K = 5, 3 seeds (15 outer runs per config). Stratify on level (optionally level + type).

Within each outer fold, the non-test 80% is split (stratified) into:

| Part | Share of whole data | Used for |
|---|---|---|
| train | ~60% | gradient updates |
| val | ~10% | early stopping, temperature scaling |
| calib | ~10% | conformal calibration only |
| test | 20% (the outer fold) | final metrics only |

Example: with 2,624 cells, test ≈ 525, train ≈ 1,574, val ≈ 262, calib ≈ 262. Level 2 has about 106 cells in total, so the calib split holds only about 10 of them per fold. This is why we also report class-conditional coverage (Section 9).

Save splits as index files (`results/splits/seed{S}_fold{F}.json`) so every experiment uses identical splits. Different heads and backbones must be compared on the same splits.

**Compute plan (do not exceed free GPU limits):**

- Stage A (screen): ResNet-18, all 4 head variants, 5 folds × 1 seed.
- Stage B (full): the best 2 heads × 3 backbones (ResNet-18, EfficientNet-B0, MobileNetV3-Small), 5 folds × 3 seeds.
- Stage C (uncertainty): MC-Dropout needs no extra training; the 5-model ensemble is trained only for the final 1–2 configs.

Training runs on GPU (Colab/Kaggle). Inference, CPU latency measurement and the app run on a laptop CPU.

---

## 6. Models and heads

**Backbones (via `timm`, pretrained ImageNet weights, `in_chans=1`, input resized to 224×224):** `resnet18`, `efficientnet_b0`, `mobilenetv3_small_100`. Dropout rate 0.3 in the classifier head (needed for MC-Dropout).

**Four heads (compare all; the first is the Deitsch-style baseline):**

1. **`reg`: MSE regression.** One output, trained to predict `p` in [0,1] with MSE. Predicted level = `clip(round(3*pred), 0, 3)`. No probabilities, so it cannot be calibrated or conformalised directly (report it as a baseline for QWK/MAE/accuracy only).
2. **`soft`: soft-label cross-entropy.** 4 logits, softmax. Target is a Gaussian-smoothed distribution over levels around the true level:
   `q_j ∝ exp(-(j-k)^2 / (2σ^2))`, normalised to sum to 1, with σ = 0.7.
   Example for k = 1: weights `[0.36, 1, 0.36, 0.017]`, normalised to about `[0.21, 0.58, 0.21, 0.01]`. Loss = cross-entropy between this target and the softmax output.
   Note: KL(q‖p) differs from this cross-entropy only by a constant (the entropy of q), so they have identical gradients. Do **not** present them as two different methods. Instead include a **plain CE with uniform label smoothing (ε = 0.1)** as a control.
3. **`ce`: plain cross-entropy (hard labels)** as the nominal-class baseline (similar to treating the levels as flat classes).
4. **`coral`: CORAL ordinal head** (Cao, Mirjalili, Raschka, 2020). 3 outputs = shared linear weights with 3 separate biases, giving logits `z_1, z_2, z_3` for the events "level > 0", "level > 1", "level > 2".
   - Training targets: `t_m = 1 if k > m-1 else 0` for m = 1..3. Example: k = 2 gives targets `[1, 1, 0]`.
   - Loss: sum of binary cross-entropies over the 3 outputs (optionally mean over batch).
   - Prediction: level = number of `sigmoid(z_m) > 0.5`.
   - **Class probabilities (needed for calibration and conformal):** let `g_m = sigmoid(z_m)` = P(level > m-1). Then
     `P(0) = 1 - g_1`, `P(1) = g_1 - g_2`, `P(2) = g_2 - g_3`, `P(3) = g_3`.
     Example: `g = [0.9, 0.6, 0.2]` gives `P = [0.1, 0.3, 0.4, 0.2]`.
     CORAL guarantees `g_1 >= g_2 >= g_3` only by construction of shared weights with ordered biases in the original method; **clip negative probabilities at 0 and renormalise**, and log how often this happens.

**Parameter/latency table:** record parameter count and CPU latency (batch 1 and batch 32, PyTorch eager, `torch.set_num_threads` fixed and logged) per backbone.

---

## 7. Training recipe (defaults, put them in `configs/base.yaml`)

- Optimiser AdamW, lr 3e-4, weight decay 1e-4, cosine schedule, 30 epochs, batch 32.
- Early stopping: patience 7 on validation QWK (use val NLL for softmax heads as a secondary check). Restore the best weights.
- Mixed precision (AMP) on GPU is fine.
- Augmentation (train only): random horizontal flip, vertical flip, rotation by multiples of 90°, brightness/contrast ±10%. **Do not** use heavy crops or elastic warps, which can erase or invent defects.
- Class imbalance: default = none. Ablation = class-balanced sampler (report as an ablation, not as the default).
- Normalisation: mean/std computed on the train split.
- Save after each run: `config.yaml`, `metrics.json`, and `preds.npz` containing for val, calib and test: ids, true level, logits, probabilities (where defined). Everything downstream (calibration, conformal, uncertainty, plots) must work from `preds.npz` without retraining.

---

## 8. Calibration and uncertainty

**Temperature scaling** (Guo et al., 2017): fit one scalar `T > 0` on the **validation** logits by minimising NLL; apply `softmax(z / T)`. For CORAL, divide the three logits by T before the sigmoid step. Example: logits `[2, 1, 0, -1]` with T = 2 become `[1, 0.5, 0, -0.5]`, a softer distribution with the same argmax. **Temperature scaling does not change which cell is predicted nor the ranking of confidence between cells in a monotonic way for review queues**, so it improves ECE but may not improve a review queue; compare against ensembles.

**MC-Dropout:** keep dropout layers in train mode at test time, batch-norm in eval mode; T_mc = 20 stochastic passes; average probabilities.

**Deep ensemble:** 5 models, same architecture and split, different seeds; average probabilities.

**Uncertainty scores per cell:** predictive entropy `H = -Σ p log p` (main), and 1 − max probability. Example: `p = [0.5, 0.5, 0, 0]` gives `H = 0.69` nats; `p = [1, 0, 0, 0]` gives `H = 0`.

**Ambiguity analysis (a headline experiment):** on the test folds, split cells into *clear* (true level 0 or 3) and *ambiguous* (true level 1 or 2). Report (a) mean entropy and mean conformal set size per true level, (b) AUROC of entropy for detecting ambiguous cells, (c) a Mann–Whitney U test (clear vs ambiguous entropy), (d) Spearman correlation between entropy and an ambiguity indicator. Interpret honestly: if uncertainty does **not** track ambiguity, report that.

---

## 9. Conformal prediction (ordinal)

Use **split conformal prediction** on the **calibration** split, with the (calibrated) probabilities from the model. Target coverage `1 − α` with α ∈ {0.10, 0.05}.

Implement three set constructors and compare them:

1. **LAC:** score = `1 − p_true`; set = all levels with `p_j >= 1 − q̂`. Can give non-contiguous sets (for example {0, 3}), which are meaningless for an ordered scale; report the fraction of non-contiguous sets.
2. **APS** (adaptive prediction sets): sort probabilities descending, accumulate until the true label is included; set = smallest top-prefix with mass >= q̂ (randomisation optional; state what you chose). Also can be non-contiguous.
3. **Ordinal nested sets (main method):** always contiguous.
   - For one cell: find the mode `m = argmax p`. Start with set `{m}`. Repeatedly add the adjacent level (left or right of the current interval) that has the larger probability, until all levels are included. This defines nested sets `S_1 ⊂ S_2 ⊂ S_3 ⊂ S_4` with masses `M(S) = Σ_{j∈S} p_j`.
   - **Calibration score** of a calibration cell = `M` of the *smallest* nested set that contains its true level.
   - `q̂` = the `⌈(n+1)(1−α)⌉ / n` empirical quantile of the calibration scores (n = calibration size).
   - **Test set** for a new cell = the smallest nested set with `M >= q̂`.

   *Worked example.* `p = [0.10, 0.60, 0.25, 0.05]`. Mode = 1. Nested sets: `{1}` (mass 0.60), then add level 2 since 0.25 > 0.10 → `{1,2}` (0.85), then add 0 → `{0,1,2}` (0.95), then 3 → all (1.00). If the true level is 2, the score is 0.85. If `q̂ = 0.80`, the test set is `{1,2}`.

**What to report per method, α and model:**

- Empirical marginal coverage on the test fold (mean ± std over folds; target ≈ 1 − α).
- Mean set size, fraction of singleton sets, fraction of non-contiguous sets.
- **Class-conditional coverage** (coverage separately for each true level). Marginal coverage can hide under-coverage on the rare levels 1 and 2; show this explicitly.
- Coverage vs set-size curve over a grid of α.
- Risk–coverage curve for the review queue: abstain (send to human) when set size > 1 (or entropy above a threshold); plot QWK/accuracy on the kept cells vs fraction kept. Compare with simple max-probability thresholding at the **same review rate**.

Remember the guarantee is marginal and needs exchangeability; the dataset-level issues in Section 2 (no module IDs) can weaken it. Say so.

---

## 10. Metrics (implement in `metrics.py`, all tested)

- Accuracy, macro-F1, per-class recall.
- **Quadratic weighted kappa (QWK)** (`sklearn.metrics.cohen_kappa_score(..., weights="quadratic")`).
- **Ordinal MAE** (mean `|k_pred − k_true|`, in levels). Example: predicting 1 for a true 3 costs 2.
- Binary metrics for "defective = level >= 2": accuracy, F1, ROC-AUC (use P(level >= 2)).
- NLL, **Brier score** (multiclass, mean squared error between probability vector and one-hot).
- **ECE** with 15 equal-width bins on max-probability confidence. Example: if in a bin the mean confidence is 0.9 but accuracy is 0.8, that bin contributes `(bin_size / N) × 0.1`.
- Reliability diagram.
- Conformal metrics (Section 9).
- Efficiency: parameters, CPU latency.

**Statistics:** compare configs on identical folds. Use paired Wilcoxon signed-rank on per-fold metrics (or the Nadeau–Bengio corrected t-test, since folds overlap); also McNemar on pooled test predictions for accuracy. State the test used and the p-value; do not claim "better" from overlapping mean ± std alone.

---

## 11. Experiments and expected outputs

| ID | Question | Output |
|---|---|---|
| E0 | Reproduce a baseline: ResNet-18, `reg` head, fixed protocol | table: acc, QWK, MAE, binary AUC (mean ± std) |
| E1 | Which head is best (reg, ce, soft, coral)? | table + paired tests, per-class recall, confusion matrices |
| E2 | Backbone comparison (3 backbones) at equal protocol | accuracy/QWK vs params vs CPU latency (Pareto plot) |
| E3 | Does temperature scaling help? Do MC-Dropout / ensemble help? | ECE, Brier, NLL before/after; reliability diagrams |
| E4 | Conformal methods (LAC, APS, ordinal) at α = 0.10, 0.05 | coverage, set size, contiguity, class-conditional coverage |
| E5 | Does uncertainty track expert ambiguity? | entropy/set size by true level, AUROC, Mann–Whitney |
| E6 | Review queue quality | risk–coverage curves: conformal set-size rule vs max-prob vs entropy |
| E7 | Module-level flag (Section 12) | flag rate vs missed-severe-module rate |
| E8 | Ablations: class-balanced sampler; input size 160 vs 224; with/without temperature scaling before conformal | small table |

All tables are written automatically by `scripts/aggregate.py` into `reports/` as CSV and Markdown; all figures as PNG at 200 dpi.

---

## 12. Module-level pipeline

### 12a. Simulated modules (for evaluation, because ELPV has no module images)

Build synthetic modules from **test-fold cells only**: for each simulated module, sample 60 cells (6×10) with a random "health profile" (for example, number of severe cells drawn from {0,0,0,1,2,3,6}, rest mostly level 0 with some level 1). Record the true levels. Define the ground truth: **module needs review = it contains at least one cell with true level >= 2.**

Example: a module with 57 cells at level 0 and 3 cells at level 3 → needs review = True.

State clearly in the report that these are simulated modules assembled from independent cells (no real spatial structure).

### 12b. Flag rules (implement all, compare)

- **R1 (conservative):** flag if any cell's conformal set contains a level >= 2. Reasoning: if a cell is truly severe, its set contains the true level with probability about 1 − α, so at least one of its set members is >= 2. This is a heuristic argument; verify empirically.
- **R2 (uncertainty share):** flag if the fraction of cells with set size > 1 exceeds τ.
- **R3 (point prediction):** flag if any cell's predicted level >= 2. This is the baseline without uncertainty.

Report for each rule: module-level recall of "needs review" modules (missed-severe rate = 1 − recall), precision, and **review rate** (fraction of all modules flagged). Tune τ on validation-derived simulated modules only. The headline plot is review rate vs missed-severe rate.

### 12c. Cell extraction from a real module image (`cells.py`)

- **v1 (required):** the user supplies the grid size (rows × cols, default 6×10). Steps: convert to grayscale, optional crop to the module's bounding box (Otsu threshold + largest contour), optional 4-corner perspective rectification using corner points provided in the app, then split into equal rows × cols crops, resize each crop to 300×300. Return crops and their (row, col) indices.
- **v2 (stretch, only after everything else works):** automatic cell-grid detection with edges + Hough lines + RANSAC grid fit (in the spirit of Deitsch et al., 2021).
- Unit-test v1 on a synthetic image: tile known ELPV cells into a 6×10 mosaic, extract, and check that the crops match the originals (mean absolute pixel difference below a small threshold).

Real module images for the demo: use any publicly available full-module EL images (for example sample images from papers' repositories; the Hoffmann et al. ELPVPower dataset is one option, **verify the link and licence**). If none is accessible, the simulated mosaics are an acceptable demo; say so in the README.

---

## 13. Explainability

Use `pytorch-grad-cam` (Grad-CAM) on the final backbone stage (ResNet-18: `layer4[-1]`; for other backbones choose the last conv block). Target: for softmax heads, the predicted class logit; for CORAL, the sum of the three threshold logits (a proxy for expected severity). Produce a heat-map overlay per cell. Add one sanity check: Grad-CAM from a randomly initialised model should look different from the trained model. Do not claim Grad-CAM "proves" where the defect is; there is no pixel ground truth in ELPV.

---

## 14. App (Streamlit)

File: `app/streamlit_app.py`. Loads the deployment bundle (Section 15). Runs on CPU.

**Sidebar:** model selection (if several bundles), α (0.10 / 0.05), grid rows × cols, rule choice (R1/R2/R3) and τ for R2, upload widget, and a "load demo module" button (a simulated mosaic).

**Main view:**

1. Module banner: green "No review needed" or red "Needs human review" with the reason (for example "2 cells possibly severe, 5 cells uncertain").
2. Module image with a colour-coded grid (level 0 green to level 3 red); a hatch or badge on cells whose conformal set has more than one level.
3. Cell inspector: choose a cell (row, col) to see the crop, Grad-CAM overlay, predicted level, probabilities bar chart, conformal set, entropy.
4. Review queue: table of cells sorted by severity then uncertainty, with download as CSV (columns: row, col, predicted level, set, entropy, max prob).
5. A short "How to read this" expander and a visible disclaimer: "Decision-support tool trained on one public dataset (ELPV); not validated for production use."

**Performance target:** about 60 cells processed in a few seconds on a laptop CPU (batch inference, `torch.no_grad`, cache the model with `st.cache_resource`). Handle bad input gracefully (non-image file, wrong grid size) with clear messages.

---

## 15. Deployment bundle and model card

`export.py` writes `bundle/`:

- `model.pt` (state dict) and `model_config.yaml` (backbone, head, input size, normalisation mean/std, class names).
- `calibration.json`: `{"temperature": T, "qhat": {"0.10": ..., "0.05": ...}, "calib_size": n}`.
- `MODEL_CARD.md`: intended use, data (ELPV, licence), training protocol, headline test metrics (copied from results files, not typed by hand), calibration/coverage numbers, known limitations (no module IDs, mono/poly only, lab-quality cells, one dataset), and "not for production" statement.

**Final model recipe (`train_final.py`):** use the best configuration from E1–E3; stratified split 70% train / 10% val / 10% calib / 10% held-out sanity test; if the ensemble wins E3, train 5 seeds and average. Record that the final model's calibration split is distinct from training.

---

## 16. Tests (`tests/`, run with `pytest`)

- Label mapping: `p = 0.3333 → 1`, `p = 0.6667 → 2`, `p = 1.0 → 3`, round-trip for the 4 values.
- CORAL: probabilities from 3 logits sum to 1 and are non-negative after clip-renormalise; example `g = [0.9, 0.6, 0.2] → [0.1, 0.3, 0.4, 0.2]`.
- Soft labels: target sums to 1; k = 1, σ = 0.7 matches the worked example within 0.01.
- ECE: perfectly calibrated synthetic predictions give ECE ≈ 0; always-overconfident synthetic predictions give ECE > 0.
- Ordinal conformal: on synthetic data where probabilities are exactly correct (labels sampled from the stated probabilities), empirical coverage over many trials is within ±1.5 percentage points of 1 − α; every set is contiguous; sets are nested as α decreases.
- Splits: no index appears in two of train/val/calib/test; class proportions are approximately preserved.
- Cell extraction: mosaic round-trip test (Section 12c).
- Smoke test: a 1-epoch run on 64 images finishes and writes the expected files.

---

## 17. Build phases and acceptance criteria

Mapped to the weekly plan (Weeks 7–14). Stop after each phase and wait for "go".

**Phase 0: Setup (Week 7).** Repo layout, `requirements.txt`, ELPV clone, `data.py` with label mapping and a dataset-statistics script (counts per level and type, a few sample images saved to `reports/figures/samples.png`). *Accept:* counts print and match about 2,624 total; label mapping tests pass.

**Phase 1: Splits and baseline (Week 7–8).** Split generator and saved indices; training loop; `reg` baseline (E0). *Accept:* 5-fold run finishes on Colab; metrics saved; tests for splits pass; no leakage (assert disjoint indices in code).

**Phase 2: Heads and backbones (Week 8–9).** Implement `ce`, `soft`, `coral`; run Stage A then Stage B (E1, E2). *Accept:* all heads produce `preds.npz`; aggregate script produces tables with mean ± std and paired tests; CPU latency table exists.

**Phase 3: Calibration and uncertainty (Week 10).** Temperature scaling, MC-Dropout, ensemble; E3 and E5. *Accept:* reliability diagrams; ECE/Brier/NLL before/after; ambiguity analysis table.

**Phase 4: Conformal (Week 10–11).** LAC, APS, ordinal nested sets; E4 and E6. *Accept:* conformal unit tests pass; coverage within a reasonable band of 1 − α on average; class-conditional coverage table; risk–coverage plots.

**Phase 5: Module pipeline (Week 11).** Simulated modules, rules R1–R3, cell extraction v1; E7. *Accept:* review-rate vs missed-severe plot; mosaic round-trip test passes.

**Phase 6: Explainability and app (Week 11–12).** Grad-CAM wrapper, bundle export, Streamlit app. *Accept:* app starts with `streamlit run app/streamlit_app.py`; demo module works end to end; CSV export works; screenshots saved to `reports/figures/app_*.png`.

**Phase 7: Final experiments and ablations (Week 12).** E8, final model, model card. *Accept:* every number in `MODEL_CARD.md` is traceable to a file in `results/`.

**Phase 8: Packaging and report material (Week 13–14).** README with exact reproduction commands; `scripts/aggregate.py --all` regenerates every table and figure; final figures; list of limitations; short results summary for the report and a possible student paper. *Accept:* a fresh clone plus the README commands reproduces the headline table.

---

## 18. What to report (so the paper/report writes itself)

**Tables:** (1) dataset statistics; (2) head comparison (E1); (3) backbone vs size vs latency (E2); (4) calibration before/after (E3); (5) conformal coverage/set size by method and α with class-conditional coverage (E4); (6) ambiguity analysis (E5); (7) module flag rules (E7).

**Figures:** sample cells per level; reliability diagrams; coverage vs set size; risk–coverage curves; entropy by true level (box plots); Pareto plot (QWK vs latency vs parameters); module flag trade-off curve; app screenshots; Grad-CAM examples (with the sanity check).

**Honest framing for any write-up:** ordinal heads are a baseline; the contribution is the uncertainty-aware, conformal, module-level system and the protocol; results on ELPV may be optimistic because of the missing module IDs; the simulated-module evaluation is not a field validation.

---

## 19. Pitfalls checklist (re-read before each phase)

- [ ] Any use of test data to choose a threshold, epoch, temperature or hyperparameter? (must be no)
- [ ] Calibration split used for anything besides computing `q̂`? (must be no)
- [ ] Augmentation applied before splitting, or to val/calib/test? (must be no)
- [ ] Comparing heads/backbones on different splits? (must be no)
- [ ] Float equality on `p` values? (use `round(3*p)`)
- [ ] CORAL probabilities negative or not summing to 1? (clip + renormalise, log the rate)
- [ ] Reporting only marginal coverage? (also report class-conditional)
- [ ] Reporting only the best run? (report mean ± std and the number of runs)
- [ ] README states the no-module-ID limitation and the non-commercial licence?
- [ ] Any hard-coded result numbers in README/report/model card? (must be generated)

---

## 20. Attribution and references to cite in the README

- ELPV dataset: S. Deitsch et al., "Automatic classification of defective photovoltaic module cells in electroluminescence images," Solar Energy, vol. 185, 2019; repository `zae-bayern/elpv-dataset` (non-commercial share-alike).
- Conformal prediction on EL images: V. B. Thomsen et al., IEEE 50th PVSC, 2023.
- Lightweight ELPV grading: I. Khosa et al., Comput. Intell. Neurosci., 2023.
- CORAL: W. Cao, V. Mirjalili, S. Raschka, Pattern Recognit. Lett., 2020.
- Calibration: C. Guo et al., "On calibration of modern neural networks," ICML 2017.
- Conformal tutorial: A. N. Angelopoulos and S. Bates, arXiv:2107.07511.
- Ordinal conformal sets idea: Lu et al., "Improving trustworthiness of AI disease severity rating in medical imaging with ordinal conformal prediction sets" (arXiv:2207.02238); check the exact citation before using.
- Grad-CAM: R. R. Selvaraju et al., ICCV 2017.
- Timm: Ross Wightman, PyTorch Image Models.
