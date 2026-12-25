# UncertainPV

Grades solar cells in electroluminescence (EL) images from level 0 (functional) to 3
(defective), says how sure it is, and suggests which modules a human should check. A
student research project, not a product. The full specification is in [SPEC.md](SPEC.md).

![Demo module A, flagged for review](reports/figures/app_module_flagged.png)

## Main results

Ensemble of 5 EfficientNet-B0 networks on the ELPV dataset, mean ± standard deviation over
15 runs (5 folds x 3 seeds). `scripts/summarise_results.py` writes this table.

<!-- headline:start -->
| Metric                                      | Cross-validation   |
|:--------------------------------------------|:-------------------|
| Accuracy (4 levels)                         | 0.778 ± 0.017      |
| QWK                                         | 0.808 ± 0.018      |
| AUC, level 2 or 3                           | 0.938 ± 0.009      |
| Recall of level 0                           | 0.933 ± 0.012      |
| Recall of level 1                           | 0.227 ± 0.070      |
| Recall of level 2                           | 0.138 ± 0.087      |
| Recall of level 3                           | 0.775 ± 0.038      |
| ECE                                         | 0.046 ± 0.009      |
| Coverage, 90% sets                          | 0.902 ± 0.013      |
| Coverage, 95% sets                          | 0.956 ± 0.012      |
| Coverage of level 1, 90% sets               | 0.706 ± 0.079      |
| Coverage of level 2, 90% sets               | 0.504 ± 0.095      |
| Rule R4 (miss 10%): damaged modules missed  | 0.097 ± 0.056      |
| Rule R4 (miss 10%): healthy modules flagged | 0.405 ± 0.277      |
<!-- headline:end -->

QWK (quadratic weighted kappa) measures agreement with the experts and punishes large
errors more; 1 is perfect. ECE is the average gap between confidence and accuracy; 0 is
perfect. Coverage is how often the prediction set contains the true level.

**In short:** clearly good and clearly defective cells are graded well. The rare levels 1
and 2 are not, and their prediction sets are right less often than promised.
**[reports/RESULTS.md](reports/RESULTS.md) answers each research question** and says what can
and cannot be claimed.

## Reproduce the results (no GPU needed)

Windows, PowerShell, Python 3.11. Run these in the project folder. The predictions of all
trained models are in `results/runs/`, so nothing has to be trained.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m pip install -e .
git clone https://github.com/zae-bayern/elpv-dataset data/elpv-dataset
git -C data/elpv-dataset checkout 9fbc5dab1232d19c65aa2d541eefd08b7683157d
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\aggregate.py --all
```

- `requirements-lock.txt` has the exact versions this was tested with. `requirements.txt`
  lists only the direct dependencies, without versions.
- The last command rebuilds the tables and figures in `reports/`, the summary and the table
  above. It takes a minute or two.
- **Not rebuilt by it:** the latency tables, because speed depends on the computer
  (`scripts\latency.py`, and again with `--input-sizes`, with other programs closed), and
  the app screenshots, which were taken by hand.
- The model card, the app bundle and the Grad-CAM check also need the trained weights,
  which are too large for the repository. Without them these steps are skipped. See [Train again](#train-again-free-colab-gpu).

## Tables and figures

All tables are in `reports/` as `.md` and `.csv`, all figures in `reports/figures/`.

| Topic | Tables | Figures |
|---|---|---|
| Dataset | `dataset_stats` | `samples.png` |
| E0 baseline | `e0_baseline` | |
| E1 heads | `e1_heads`, `e1_tests` | `e1_confusion.png` |
| E2 backbones, size, speed | `e2_backbones`, `e2_tests`, `latency` | `e2_pareto.png` |
| E3 calibration | `e3_methods`, `e3_tests`, `e3_temperature` | `e3_reliability.png` |
| E4 prediction sets | `e4_conformal`, `e4_coverage_by_level`, `e4_tests` | `e4_conformal.png` |
| E5 expert ambiguity | `e5_methods`, `e5_heads`, `e5_set_size` | `e5_entropy.png` |
| E6 review queue | `e6_same_rate`, `e6_fixed_rate`, `e6_tests` | `e6_review.png` |
| E7 module flag | `e7_rules`, `e7_ranking`, `e7_by_severe_cells`, `e7_tests` | `e7_rules.png` |
| E7 cutting out cells | `cell_extraction` | |
| E8 ablations | `e8_training`, `e8_temperature`, `e8_latency`, and `*_tests` | |
| Heat maps | `gradcam_check` | `gradcam.png` |
| App | | `app_*.png` |

The `*_runs.csv` files hold one row per run, from which means and tests are computed.

## The app

```powershell
.venv\Scripts\python -m streamlit run app/streamlit_app.py
```

It needs `bundle/`, which `scripts\export_bundle.py` builds from the trained weights (see
the next section). It grades a module image cell by cell and lists which cells to check
first. It offers the module rules R1 to R4, with R4 (miss 10%) as the default.

- The demo modules are **simulated** from cells the final model never saw. No real module
  image was used.
- The final model almost never predicts level 2 correctly. Look at the prediction set and at
  P(level 2 or 3), not only at the grade.
- Its scores are in `bundle/MODEL_CARD.md`, and with their sources in
  `results/model_card.json`.

## Train again (free Colab GPU)

Only needed to change something, or to get the weights for the app. The recorded training
time on a T4 GPU was about 2.7 hours for Stages A and B, 1.8 for Stage C, 0.9 for Stage D and
9 minutes for the final model. New runs will differ slightly from the saved ones, because
GPU training is not exactly repeatable.

1. Check the fixed splits and pack the code into `colab_package.zip`:

   ```powershell
   .venv\Scripts\python scripts\make_splits.py
   .venv\Scripts\python scripts\make_colab_zip.py
   ```

2. Open a notebook from `notebooks/` in Google Colab and follow it. Finished runs are kept
   in Google Drive and skipped after a disconnect. The package also contains the finished
   runs of this folder: **to train an experiment again, first move its folder out of
   `results/runs/`**.

   | Notebook | Trains | Download |
   |---|---|---|
   | `colab_train.ipynb` | Stage A: 5 heads on ResNet-18, 5 folds x 1 seed (E0, E1) | `phase2_results.zip` |
   | | Stage B: best 2 heads x 3 backbones, 5 folds x 3 seeds (E2) | `phase2_results.zip` |
   | | Stage C: 4 more models per split for the ensemble (E3 to E7) | `phase3_results.zip` |
   | `colab_ablations.ipynb` | Stage D: balanced sampling and 160 pixels (E8) | `phase7_results.zip` |
   | `colab_final.ipynb` | the 5 networks of the app, on `results/splits/final.json` | `phase6_model.zip` |

3. Unzip the download here, for example the final model, and rebuild everything:

   ```powershell
   Expand-Archive "$HOME\Downloads\phase6_model.zip" -DestinationPath . -Force
   .venv\Scripts\python scripts\aggregate.py --all
   ```

## How the experiments work

**Which data is used for what.** The test cells are never used for a choice. Early
stopping, temperature, model selection and module thresholds use validation cells only. The
calibration cells are used only for the thresholds of the prediction sets. Normalisation and
augmentation use training cells only.

**Heads (E1).** `reg` (MSE), `ce` (hard labels), `ce_ls` (uniform label smoothing, a control
for `soft`), `soft` (Gaussian soft labels) and `coral` (ordinal). The two heads with the best
mean **validation** QWK go on to E2. Only `ce`, `soft` and `coral` can be selected: `reg` has
no class probabilities, which later steps need, and `ce_ls` is only a control. The backbone
and head for all later steps are those with the best validation QWK in E2.

**Statistical tests.** QWK is compared with the Nadeau-Bengio corrected t-test over the
runs, accuracy with an exact McNemar test on the pooled test cells of seed 0. Both are
Holm-adjusted. The binary AUC of `reg` ranks cells by its raw output, which is not a
probability.

**Calibration and uncertainty (E3, E5).**

- **Temperature** is one number per run, fitted on the validation split only. For
  MC-Dropout and the ensemble it is fitted on the averaged probabilities.
- **MC-Dropout** has only one dropout layer to work with, just before the output.
- **Brier** is summed over the four levels, so it runs from 0 to 2.
- **ECE** uses 15 bins and the most likely level. `ece_floor` is the ECE that perfectly
  calibrated predictions would still get by chance with this few cells.
- **Mann-Whitney** treats cells as independent, although cells from one module are not.

**Prediction sets and review queue (E4, E6).**

- **Model:** the method with the lowest **validation** NLL in E3. Thresholds come from the
  calibration split, which is used for nothing else.
- **Change from SPEC.md:** Section 9 scores a calibration cell by the probability collected
  *including* its true level. With that score nearly every set contains all levels and the
  spec's own coverage test fails. `aps` and `ordinal` therefore use the probability
  collected *before* the true level. The original rules are reported as `aps_spec` and
  `ordinal_spec`. No randomisation is used.
- **Review by set size** ("more than one level in the ordinal set") is mathematically the
  same as reviewing cells whose highest probability is below a threshold. Conformal
  prediction chooses that threshold; it does not rank the cells better.

**Module flag (E7).** ELPV has no module images, so 500 modules per run are **simulated** from
test cells: 60 cells, of which 0, 0, 0, 1, 2, 3 or 6 (drawn at random) have level 2 or 3. A module needs
review if it has at least one such cell. The other cells are levels 0 and 1 in their
natural proportions.

| Rule | A module is flagged if |
|---|---|
| R1 | some cell's prediction set contains level 2 or 3 |
| R2 | more than a share tau of its cells have several levels in their set |
| R3 | some cell is graded 2 or 3 (baseline without uncertainty) |
| R4 | its most suspicious cell reaches a tuned probability of level 2 or 3 |

tau is the largest value that misses at most 5% of the modules needing review, tuned on
modules made of **validation** cells. SPEC.md does not say how to tune it.

**R4 is not in SPEC.md.** It was added after R1 to R3 turned out to flag nearly every
module. It was chosen on validation modules, and its threshold is tuned on them too, for
three settings: miss at most 5%, 10% or 20% of the modules needing review. On test
modules the missed share can be somewhat higher or lower. `reports/e7_ranking.md` compares
the scores behind R2 and R4 independently of any threshold.

`src/uncertainpv/cells.py` cuts a module image into cells for a given grid size. It can
remove a dark border or straighten a tilted module from its 4 corners.
`reports/cell_extraction.md` shows how closely the cells of ELPV mosaics are recovered.

**Ablations (E8).** Each changes one choice and keeps the rest, on the same 15 splits: temperature
scaling before the prediction sets, a class-balanced sampler (every level is drawn equally
often in training only), and 160 x 160 pixels. The two training ablations compare single
models, not ensembles. The final model was chosen before them and does not change because of
them.

**Heat maps.** `export_bundle.py` compares Grad-CAM maps of the trained model with those of an
untrained network. They show what influenced the model, not where a defect is.

## Changes from the specification

- The conformal score was corrected, because the original gives useless sets (E4 above).
- Module rule R4 was added (E7 above).
- `results/runs/` is kept in the repository without the weights, although SPEC.md excludes run
  outputs. Otherwise a fresh copy could not rebuild the tables without a GPU.
- Automatic grid detection (optional in SPEC.md) was not built. The user enters the grid size.

## Known limitations

**Data**

- **Splits cannot be module-disjoint.** ELPV cells come from 44 modules, but the dataset ships
  no module IDs. Cells from the same physical module can land in both train and test, which
  can make results optimistic.
- **One public dataset**, lab-quality images of single cells. Other cameras, cell types or
  defects were not tested.
- **Levels 1 and 2 are rare** (see `reports/dataset_stats.md`), so their scores are noisy.
  The experts were unsure about these cells, so their labels are uncertain too.

**Results**

- **Levels 1 and 2 are mostly graded wrong**, also with balanced sampling.
- **The coverage guarantee is an average over all cells.** It does not hold for each level
  (`reports/e4_coverage_by_level.md`). It also assumes that new cells resemble the
  calibration cells, which the missing module IDs can weaken.
- **Many differences are not significant.** Runs share training data, so 15 runs can only show
  large effects. The head comparison has only 5.
- **R4 was added after R1 to R3 had failed on the test folds.** It was chosen and tuned on
  validation cells, but the idea came after seeing those results.

**Modules**

- **Modules are simulated from independent cells.** They have no real spatial structure, and
  the review and precision rates depend on the assumed share of damaged modules.
- **Cutting a module into cells was only tested on such mosaics**, not on real module images.
- **The false alarm rate of R4 varies a lot** between runs, so it is hard to predict for a new
  model.

**Use**

- Not validated for production use. It supports an inspector and does not replace one.

## Data licence and attribution

ELPV images are licensed CC BY-NC-SA 4.0 (non-commercial, share-alike). The same
licence applies to the figures in `reports/figures/` that contain ELPV images: `samples.png`,
`gradcam.png` and the app screenshots (`app_*.png`).
The dataset authors ask users to cite:

- C. Buerhop-Lutz et al., "A Benchmark for Visual Identification of Defective Solar
  Cells in Electroluminescence Imagery," EU PVSEC, 2018.
  doi:10.4229/35thEUPVSEC20182018-5CV.3.15
- S. Deitsch et al., "Automatic classification of defective photovoltaic module cells
  in electroluminescence images," Solar Energy, vol. 185, pp. 455-468, 2019.
  doi:10.1016/j.solener.2019.02.067
- S. Deitsch et al., "Segmentation of photovoltaic module cells in uncalibrated
  electroluminescence images," Machine Vision and Applications, vol. 32, no. 4, 2021.
  doi:10.1007/s00138-021-01191-9

## References

- V. B. Thomsen et al., "Improving Deep Learning-Based Defect Classification in Solar Cells
  using Conformal Prediction," IEEE 50th Photovoltaic Specialists Conference, 2023.
  doi:10.1109/PVSC48320.2023.10360000
- I. Khosa et al., "Fault-Level Grading of Photovoltaic Cells Employing Lightweight Deep
  Learning Models," Computational Intelligence and Neuroscience, 2023.
- W. Cao, V. Mirjalili, S. Raschka, "Rank consistent ordinal regression for neural networks
  with application to age estimation," Pattern Recognition Letters, vol. 140, pp. 325-331,
  2020 (CORAL). doi:10.1016/j.patrec.2020.11.008
- C. Guo et al., "On Calibration of Modern Neural Networks," ICML, 2017.
- A. N. Angelopoulos and S. Bates, "A Gentle Introduction to Conformal Prediction and
  Distribution-Free Uncertainty Quantification," arXiv:2107.07511.
- C. Lu et al., "Improving Trustworthiness of AI Disease Severity Rating in Medical Imaging
  with Ordinal Conformal Prediction Sets," arXiv:2207.02238, 2022.
- R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization," ICCV, 2017.
- R. Wightman, PyTorch Image Models (timm), https://github.com/huggingface/pytorch-image-models
