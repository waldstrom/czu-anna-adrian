# Exploratory feature pruning and compact magnetometer indices

**Status: runnable experiment, not a reported full-dataset result.** This intentionally does not change the existing paper plan or the saved Windows workbench run. It is stacked on the current workbench branch and runs against a *read-only*, importer-generated `Revised_continuous_logger_data.csv`.

## What has already been measured

The earlier [feature correlation atlas](https://github.com/waldstrom/czu-anna-adrian/tree/analysis/feature-correlations-20261212/analysis/feature-correlations) contains 40,300 one-second context windows from 420,000 raw measurements across seven deer. Of the 104 candidate Local + Context features, 81/5356 distinct pairs had |pooled Pearson r| >= 0.90. An independent exploratory deterministic greedy check of the **pooled Pearson** matrix retained 89/104 columns at |r| < 0.98, 82/104 at |r| < 0.95, and 73/104 at |r| < 0.90. The **within-animal** Pearson matrix retained 90, 85 and 72, respectively, with the same simple ranking. These are *descriptive* numbers for the previously saved sample, not results from the new training-only selection algorithm below, and not accuracy improvements.

Existing DT5 screens showed an improvement upon removing all 41 magnetic columns from the 140-column Motion model. The exact scores differ slightly between earlier exploratory scripts and the current live workbench, so always preserve the source, model settings and run identity. This file reports **no new Macro F1**, because the user's local 3.39-million-row prepared CSV and its 7-animal training run were not executed here.

## Specific hypotheses

| Variant in the output | Source predictors | Pruning |
| --- | --- | --- |
| `full_mag` | All 140 original Motion predictors | None |
| `no_mag` | 99 acceleration / VeDBA / movement predictors | None |
| `compact_mag` | Same 99 + 23 compact magnetic scalar indices | None |
| `full_mag_corr` | Original 140 | Training-only Spearman >= 0.95 |
| `no_mag_corr` | Original 99 without magnetometry | Training-only Spearman >= 0.95 |
| `compact_mag_corr` | 99 + 23 scalar magnetic indices | Training-only Spearman >= 0.95 |
| `compact_mag_corr_gain` | Compact magnetic variant | Correlation pruning, then drop lowest 20% in-sample XGBoost-gain predictors **within training animals only** |

### Magnetic indices

The original feature extractor already supplies useful sensor-frame rotation-invariant context measures: magnetic magnitude, direction dispersion and the angular difference between the mean magnetic vectors over 3, 10 and 30 s. The compact representation *removes raw magnetic XYZ summaries* rather than retaining every magnetic channel. It adds:

- one-second norm of the mean magnetic vector, RMS of the three axis standard deviations, normalized local variability and the cosine between the acceleration mean and magnetic mean (a gravity *proxy*);
- for 3, 10 and 30 s: magnetic norm, coefficient of variation, vector RMS divided by field magnitude, direction dispersion, center-to-context angle and first-to-second-half angle;
- relative magnetic field strength change between 3 s and 30 s.

These are **23 indices**, alongside 99 nonmagnetic baseline predictors (total **122**, before optional pruning). No full-recording mean, target label, animal ID or test-animal calibration is inserted as a predictor. Sensor-frame invariance is not protection from hard-iron/soft-iron distortions or differing attachment geometry. The gravity proxy is not anatomical head orientation.

### Selection and evaluation controls

- Raw recordings and derived continuous context are processed **independently per animal**, through the established Studio extractor. Feature windows remain one second, with 3/10/30 s context and the unchanged Savitzky–Golay settings.
- Fixed XGBoost hyperparameters match `validation_studio/screening.py`; no tuning on the held-out animal.
- Every fold rebuilds its feature selections on the **training animals only**. The correlation sample gives animals approximately equal representation, adds training-only rare-class observations, computes within-animal percentile ranks, centers them within each training animal, then prunes highly correlated predictors. This avoids ranking features by between-animal collar offsets alone.
- The optional gain stage refits on the training fold and uses **in-sample tree gain**. It is a heuristic, *not* independent permutation importance or a p-value.
- Every variant is evaluated on identical, original one-second held-out targets. Six-class variants merge Running and Trotting; never interpret direct 6-versus-7-class score differences as matched effect sizes.
- One holdout is exploratory, especially because DT5 has already been examined. `--all-animals` supplies fixed-setting LOAO *sensitivity evidence* and conditional whole-animal bootstrap intervals; it is **not** nested-tuned independent confirmation, and seven animals do not support strong significance claims.

## Run locally, from the repository root

Use the imported, time-preserving continuous CSV **already registered in your Studio workspace**, not the fifteen raw TXT files directly:

```powershell
python -m scripts.magnetometer_trial --csv "C:\path\to\Revised_continuous_logger_data.csv" --out "magnetic-trial-dt5" --holdout DT5 --threads 16
```

To include all seven outer held-out animals with feature selection retrained on the other six:

```powershell
python -m scripts.magnetometer_trial --csv "C:\path\to\Revised_continuous_logger_data.csv" --out "magnetic-trial-loao" --all-animals --threads 16
```

The program does not update the existing live workbench queue or replace any saved reference analysis. Use a separate output directory for each new attempt. Run unit checks using `python -m pytest tests/test_magnetometer_trial.py -q`.

## Outputs and decision rule

- `scores.csv`: Macro F1, accuracy and MCC per held-out animal / label space / variant.
- `paired_deltas.csv`: within-task matched score changes for each ablation, magnetic-index addition, and pruning step against the directly preceding comparable variant.
- `feature_decisions.csv`: retained and discarded predictor names for every fold, including correlation partners and train-only gain.
- `per_class_scores.csv`: support, precision, recall and F1 for every behavior, particularly rare Running and Trotting.
- `design.json`: full source SHA-256, feature plan, frozen fit settings, selection controls, interpretation limitations.
- When `--all-animals` is used, `all_animal_scores.csv` includes pooled scores and conditional 95% animal-cluster bootstrap intervals. No bootstrapped interval is claimed for DT5-only screening.

**Decision:** prefer a compact magnetic representation only if it improves *both* the seven- and six-label models without harming minority-class recall across animals. Retain the no-magnetometer comparator regardless of the result. The primary manuscript model remains separately prespecified.
