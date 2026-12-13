# Exploratory feature pruning and compact magnetometer indices

**Status: runnable experiment, not a reported full-dataset result.** This intentionally does not change the existing paper plan or the saved Windows workbench run. It is stacked on the current workbench branch and runs against a *read-only*, importer-generated `Revised_continuous_logger_data.csv`.

## What has already been measured

The earlier [feature correlation atlas](https://github.com/waldstrom/czu-anna-adrian/tree/analysis/feature-correlations-20261212/analysis/feature-correlations) contains 40,300 one-second context windows from 420,000 raw measurements across seven deer. Of the 104 candidate Local + Context features, 81/5356 distinct pairs had |pooled Pearson r| >= 0.90. An independent exploratory deterministic greedy check of the **pooled Pearson** matrix retained 89/104 columns at |r| < 0.98, 82/104 at |r| < 0.95, and 73/104 at |r| < 0.90. The **within-animal** Pearson matrix retained 90, 85 and 72, respectively, with the same simple ranking. These are *descriptive* numbers for the previously saved sample, not results from the new training-only selection algorithm below, and not accuracy improvements.

Existing DT5 screens showed an improvement upon removing all 41 magnetic columns from the 140-column Motion model. The exact scores differ slightly between earlier exploratory scripts and the current live workbench, so always preserve the source, model settings and run identity. The performance check below covers feature extraction on all seven animals. Scientific comparisons use the scores exported by the model run.

## Table-build performance on the revision recordings

The 15 repository TXT files yielded 3,392,375 raw rows and 103,135 eligible one-second windows. The baseline was commit `3871462`. Feature timings used fresh Python 3.12 processes on a Linux Xeon Platinum 8573C with affinity to eight logical CPUs, NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0. The current extractor had an eight-thread budget. Values are observed wall times for individual runs.

| Stage | Baseline | Updated |
| --- | ---: | ---: |
| Import the 15 TXT files with provenance and overlap checks | 109.7 s | 26.5 s |
| Read and audit the prepared CSV | 40.28 s | 22.09 s |
| Build the 140-feature table and verify isolation for each animal | 50.17 s | 9.22 s |
| Peak process memory for CSV preparation and feature extraction | 3,300 MiB | 2,439 MiB |

All 14,438,900 predictor values, labels, window order, 39 metadata columns and aggregated extraction diagnostics matched. The imported CSV (SHA-256 `e9e1a8f8e892338e3827b7988316f4bd0e2f09df02386e715e8bda130de0d498`) and all three import sidecars were byte-identical. In a separate DT5 smoke test on 10,534 source rows, the four scientific CSV exports matched byte for byte across both label tasks and all seven variants.

## Restarting the Studio with registered data

The first successful audit of a registered CSV saves its prepared rows and audit under `datasets/<dataset-id>/.prepared-cache/` in the Studio workspace. On a subsequent launch the workbench can build an experiment plan from the saved audit. A run that needs the sensor rows loads the typed Parquet table. The Studio verifies the stored payload before using it and rebuilds a missing or damaged entry automatically.

The cache matches the CSV content (SHA-256), parser version and effective import settings, including column mapping, timestamp reconstruction, animal identity, sampling rate and decimal separator. Equivalent explicit and automatic column mappings share an entry. Changing the model, feature design or holdout can reuse the raw preparation. Local NTFS and supported Linux filesystems can also reuse a verified source checksum. On other filesystems the Studio hashes the CSV contents to verify the source.

Each measurement started a separate Studio process on Linux with eight logical CPUs and the same previously registered revision data. Times cover startup and creation of the 18-experiment plan, before model fitting.

| Wall time | Previous branch head (`27adcb5`) | First launch filling the cache | Second launch |
| --- | ---: | ---: | ---: |
| Studio process start to saved experiment plan | 28.19 s | 34.13 s | 3.72 s |
| Start button to saved experiment plan | 25.75 s | 31.32 s | 1.26 s |

Two more fresh launches took 3.76 s and 3.40 s from process start to plan. All produced the same scientific plan, including DT5 as the representative holdout. In a separate fresh process, loading all 3,392,375 rows and 20 prepared columns took 0.99 s from the cache, compared with 23.31 s from the CSV. The restored frame matched the original values, index, column order and data types exactly, and the full audit matched. This cache occupied 126.03 MiB.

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
- The optional gain stage uses **in-sample tree gain** from the compact correlation-pruned fit on the same training animals and label task. The reduced feature set receives its own final fit. It is a heuristic, *not* independent permutation importance or a p-value.
- Every variant is evaluated on identical, original one-second held-out targets. Six-class variants merge Running and Trotting; never interpret direct 6-versus-7-class score differences as matched effect sizes.
- One holdout is exploratory, especially because DT5 has already been examined. `--all-animals` supplies fixed-setting LOAO *sensitivity evidence* and conditional whole-animal bootstrap intervals; it is **not** nested-tuned independent confirmation, and seven animals do not support strong significance claims.

## Run locally, from the repository root

Use the imported, time-preserving continuous CSV **already registered in your Studio workspace**, not the fifteen raw TXT files directly:

```powershell
python -m scripts.magnetometer_trial --csv "C:\path\to\Revised_continuous_logger_data.csv" --out "magnetic-trial-dt5" --holdout DT5
```

To include all seven outer held-out animals with feature selection retrained on the other six:

```powershell
python -m scripts.magnetometer_trial --csv "C:\path\to\Revised_continuous_logger_data.csv" --out "magnetic-trial-loao" --all-animals
```

The console reports separate elapsed times for CSV preparation and the verified feature table. The automatic CPU budget leaves one available logical CPU free (maximum 256 threads). Pass `--threads N` to set a budget for both extraction and fitting, or `--threads 1` for serial execution. Long recordings can share work across windows. Available memory and recording size limit the number of simultaneous tasks.

The program does not update the existing live workbench queue or replace any saved reference analysis. Use a separate output directory for each new attempt. Run unit checks using `python -m pytest tests/test_magnetometer_trial.py -q`.

## Outputs and decision rule

- `scores.csv`: Macro F1, accuracy and MCC per held-out animal / label space / variant.
- `paired_deltas.csv`: within-task matched score changes for each ablation, magnetic-index addition, and pruning step against the directly preceding comparable variant.
- `feature_decisions.csv`: retained and discarded predictor names for every fold, including correlation partners and train-only gain.
- `per_class_scores.csv`: support, precision, recall and F1 for every behavior, particularly rare Running and Trotting.
- `design.json`: full source SHA-256, feature plan, frozen fit settings, selection controls, interpretation limitations.
- When `--all-animals` is used, `all_animal_scores.csv` includes pooled scores and conditional 95% animal-cluster bootstrap intervals. No bootstrapped interval is claimed for DT5-only screening.

**Decision:** prefer a compact magnetic representation only if it improves *both* the seven- and six-label models without harming minority-class recall across animals. Retain the no-magnetometer comparator regardless of the result. The primary manuscript model remains separately prespecified.
