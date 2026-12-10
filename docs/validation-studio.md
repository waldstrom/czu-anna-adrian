# Validation Studio

## Purpose and scope

The Studio runs locally and helps prepare the red-deer manuscript's revision analyses. It separates animal identity and recording metadata from predictors, constructs explicit validation groups, tunes both classifiers within outer training data, and writes a reproducible record of each run.

The seven-animal dataset with verified identifiers is still required. Existing manuscript performance values remain historical, exploratory results until the new analyses are run and checked. A completed software feature is not evidence that a reviewer concern has been scientifically resolved. Missing observer information, raw measurements or independent deployments cannot be recovered by changing the evaluation code.

## Start and keep a run

On Windows, double-click `launch_validation_studio.bat`. On Linux or macOS, run `bash launch_validation_studio.sh` from the repository root. The launchers require an installed Python 3.10 or newer and create an isolated environment. To use an existing Python environment:

```bash
python -m pip install -r requirements-studio.txt
python -m validation_studio --open
```

The interface is served on localhost. Inputs and outputs are stored under `.validation_studio/`; this directory is ignored by Git. Keep research data there or in another private local directory, rather than adding it to the source repository. The application does not publish the dataset or register an archive DOI.

## 1. Map and audit the input

### Identity and label information

Add a first column named `animal_id` and give each of the seven deer its own stable string ID. The column's position is a convenience; explicit mapping determines its meaning. Do not use a different ID for each behavior, day or window. If an animal was collared again, retain its animal ID and record a new session or deployment ID.

| Field | Meaning | Predictor? |
|---|---|---|
| Animal ID | Biological individual across all its observations | No |
| Session/deployment ID | Recording or collar deployment within an individual | No |
| Timestamp, or date plus time | Ordering, continuity and temporal support | No |
| Behavior label | Observed response class | No |
| Bout identifier, if available | Independent annotated behavioral episode | No |
| Site, observer and other study metadata | Coverage, interpretation and diagnostics | No |
| Selected sensor measurements and derived summaries | Inputs to the classifier | Yes |

Identifiers remain strings even when they look numeric. Do not convert them into covariates or one-hot encode them. A model trained on identity would defeat the purpose of testing new individuals.

### Time and sensor mapping

The interface accepts a combined timestamp or separate date/time columns, including `Date` and `Time hh:mm:ss`. Verify day/month order. Preserve fractional seconds where the source provides them. A nominal 10-Hz stream cannot be reconstructed unambiguously from timestamps rounded to whole seconds unless sample order and acquisition timing are known. Review duplicate timestamps and timing diagnostics rather than silently dropping rows.

Exact timestamps are the default. The explicit `ordered_samples_within_second` policy is for confirmed native exports containing complete, correctly ordered samples within each second. It requires an integer native rate, whole-second timestamps, chronological source order and exactly the declared sample count in every present animal/session/second. It rejects partial buckets instead of guessing their timing. This reconstructs offsets under a declared acquisition assumption; it does not independently measure logger/video synchronization error.

Map three acceleration axes for all feature sets. The combined and invariant sets also require three magnetometer axes. Historical names include `Acc_x sm`, `Acc_y sm`, `Acc_z sm`, `Mag_x`, `Mag_y`, `Mag_z` and `VeDBA`; the interface maps differently named columns too.

Check the audit for missing or unparseable timestamps, missing identities or labels, discontinuities, duplicate records, missing sensor values and sparse classes. Correct identifiers and acquisition metadata before using the output to answer the reviewer.

### Raw versus preprocessed input

The default input stage is **preprocessed**, because existing exports suggest previously smoothed acceleration and derived VeDBA. Change it only when the original acquisition measurements and their processing history are known.

Preprocessed inputs may already incorporate neighboring times or procedures applied to a full recording. The Studio can isolate its own transformations, but cannot certify that an upstream transformation respected the new partitions. This limitation is recorded with the run. For acquisition-rate sensitivity, use original raw axes and recompute downstream features at each rate.

### `Other` and uncertain observations

The default keeps observations labeled `Other` as a modeled class. Keeping it may reduce aggregate accuracy while providing a more complete deployment test. If excluded, the metrics are conditional on retained core classes. Exclusion does not give the classifier an ability to identify unmodeled behavior.

Confidence thresholds or abstention rules need separate calibration and evaluation. Low maximum class probability is not automatically a reliable unknown-behavior detector; do not describe an unvalidated threshold as solving the `Other` problem.

By default, mixed-label transition windows are dropped. A majority-label alternative is available, with tied windows excluded. These choices make evaluation conditional on retained windows, and different window lengths can change coverage. Report dropped windows and label support from `feature_diagnostics.json`; pure-window accuracy is not accuracy over every moment of a deployment.

## 2. Select the validation question

| Mode | Question | Interpretation |
|---|---|---|
| Leave one animal out | How well does the procedure predict an animal absent from training? | Default; seven outer test folds for seven animals |
| `stratified_group` | How well does it predict withheld animal groups while attempting class balance? | Groups stay intact; balance is not always possible with few animals |
| `blocked_time` | How well does it predict withheld contiguous recording blocks? | Temporal separation within represented animals; not a test on a new individual |

There is no recommended arbitrary random-window split for the revised primary analysis. Class stratification alone does not make neighboring samples independent.

For blocked-time validation, choose block duration and boundary separation from behavioral bouts, recording design and full preprocessing support. A filter radius alone is not an adequate independence gap for long bouts. Inspect exactly which animals and time ranges are held out. Neighboring or overlapping windows must not carry the same raw observations across a train/test boundary.

Leave-one-animal-out validation improves on random windows, but does not make contemporaneous herd recordings, site conditions or environmental exposure independent. One animal is from one site and six from the other, so individual, site, season, year and observation method cannot be cleanly separated. Report per-animal results and these design limits.

### Nested model selection

The default uses three inner grouped folds within each outer training partition. XGBoost and Random Forest each receive 20 Optuna trials on the same inner partitions and are compared on the same outer observations. No outer-test score is an optimization objective.

Equal trial counts provide a transparent common budget; they do not make the search spaces mathematically equivalent or require equal runtime. Record spaces, trial results, seeds and realized computation. Report the optimization metric. Claims concern the compared procedures under that budget, not a universal algorithm ranking.

If a rare class is absent from an outer training fold, the model cannot learn it there. If a class is absent from a test fold, its recall is not estimable there. Keep support and undefined-metric handling visible; do not remove a difficult animal or silently substitute a favorable split.

## 3. Separate temporal settings

| Setting | Meaning | Example |
|---|---|---|
| Raw acquisition frequency | Measurements actually recorded by the tag each second | 10 Hz, if established |
| Target acquisition rate | Rate simulated by retaining raw samples before new filtering | 1 Hz sensitivity run |
| Smoothing support | Samples and duration used by a filter | Five samples at the rate at that stage |
| Feature window width | Interval summarized by one predictor vector | 1 s |
| Feature stride | Time between starts of windows | 1 s for nonoverlapping windows |
| Prediction/export interval | Interval at which labels are written or repeated | Repeated 1-s labels at 10 Hz |

A one-second feature window containing ten raw observations is not a sensor acquiring at 1 Hz. Repeating a label ten times does not provide subsecond classification accuracy.

The current engine requires nonoverlapping feature windows: stride must be at least the window width. A larger stride deliberately leaves intervals without a prediction.

### One-sample features

A 0.1-s window on nominal 10-Hz data often contains one observation. Mean, median, minimum and maximum then coincide. Sample standard deviation and higher moments are not estimable from one observation even if software substitutes zeros or a missing-value marker. Inspect `feature_definitions.csv` and sample support; 49 nominal feature columns need not be 49 distinct informative predictors.

At simulated 1-Hz acquisition, a one-second window has the same problem. If a longer context is used while predictions are emitted every second, report both window width and stride.

### Reduced-acquisition experiments

The sensitivity route selects raw observations before new filtering and feature construction. This avoids borrowing high-rate samples that would not exist at the lower rate. Point decimation is still a hardware approximation: aliasing, sampling phase, logger filtering, calibration and power use may differ from an actual low-rate device. Classification results alone do not measure battery-life improvement.

Do not use a high-rate derived VeDBA column to claim a genuinely low-rate experiment. Its derivation may contain high-frequency information even after its rows are subsampled.

Predefine compared configurations. Use the same outer groups where possible and comparable timing conditions, then label the comparison as sensitivity analysis. Selecting the winner on outer results requires another untouched test for a confirmatory performance claim.

## 4. Compare feature alternatives

| Feature set | Purpose | Limit |
|---|---|---|
| `combined` | Axis-derived acceleration and magnetometer information | Heading, sensor orientation and local environment may contribute |
| `acceleration` | A model without magnetometer inputs | Does not isolate every source of site dependence |
| `invariant` | Reduce dependence on axis orientation | Coordinate invariance does not guarantee environmental or species transfer |
| Optional pose | Add gravity-derived sensor-frame pitch/roll | Requires verified axes, calibration and collar orientation |

Use the emitted feature definitions to describe the new model; do not copy the historical “49 features” statement unchanged. Ablation becomes evidence only after matched independent evaluation. Optional importance is a diagnostic, not a causal decomposition or proof of generalization.

The optional importance analysis jointly permutes a sensor family's columns across held-out feature rows, then records the decrease in recall by class. `importance_raw.csv` preserves signed results. `importance_normalised.csv` clips negative mean decreases to zero for relative shares and leaves shares undefined when no positive total exists. Correlated predictors, unequal feature-family sizes, perturbations outside the data distribution and small sampled class support limit interpretation. This explicitly documented new statistic is not automatically the method behind the manuscript's historical Figure 3.

## 5. Read run outputs

| Output | Purpose |
|---|---|
| `config.json` | Exact settings and mappings |
| `audit.json` | Input coverage, checks and provenance issues |
| `split_manifest.csv` | Evaluation partition assignments |
| `predictions_oof.csv` | Out-of-fold truth, predictions and identifiers |
| `metrics_summary.json` | Pooled performance and reported uncertainty |
| `metrics_per_class.csv` | Precision, recall, F1 and class support |
| `metrics_per_animal.csv` | Variation among individuals |
| `tuning_trials.csv` | Inner validation scores and search record |
| `feature_definitions.csv` | Feature construction and interpretation |
| `timings.csv` | Processing, training and inference timing |
| `environment.json` | Recorded software and hardware/runtime context |
| `software_manifest.json` | Source-module and requirements fingerprints, plus Git revision/dirty state when available |
| `data_source_notice.txt` | Whether the input is a synthetic demonstration, including in partial exports |
| `report.json` | Machine-readable summary and limitations |
| Fold model artifacts | Fitted transformations and models for evaluation partitions |
| `feature_diagnostics.json` | Retained windows, transition exclusions, short runs and undefined features |
| `reviewer_readiness.json` | All 32 reviewer items with evidence links and pending editorial decisions |
| `methods_results_draft.md` | Run-specific text draft, with synthetic results identified when applicable |

Optional diagnostic files appear only when enabled. Consult the run report for actual paths and completion state.

### Performance and uncertainty

Pooled out-of-fold accuracy weights animals by their test observation counts; it is not necessarily the accuracy of a typical animal. Read it with per-animal performance and per-class support. Repeated appearances of the same test window are not new independent observations.

Automatic “bout” support is based on contiguous runs of the same annotation label within continuous recordings. These counts must be checked against the actual ethogram and annotation procedure; they are not proof that all counted bouts are statistically independent. Describe them as label runs unless biological bout definitions have been verified.

The animal bootstrap resamples groups of existing out-of-fold predictions. Its intervals describe variability conditional on the fitted models and observed animals; the entire model-selection procedure is not retrained in each draw. With seven animals, intervals and rare-class estimates may be unstable. This does not eliminate shared-herd effects or measure uncertainty from unobserved deployment conditions.

The revised workflow reports effect sizes and uncertainty rather than uncorrected t-tests across dependent folds. A non-significant McNemar result is not evidence of temporal stability. Assess practical differences through rare-class sensitivity, error patterns and the ecological objective as well as overall accuracy.

### Timing

Report training and inference separately with the same hardware/thread settings, input size, feature count and output options for comparisons. Preprocessing, tuning, fitting, plotting and inference are different workloads. Smoke-test timings are not study benchmarks. Retain “100-fold” or “HPC required” claims only with a measured, comparable result.

### Optional final model and prediction

Outer-fold model files are evaluation artifacts, each fitted without its own held-out group. The optional `deployment.fit_final` setting is off by default. When enabled, the engine completes the outer evaluation first, then performs a fresh grouped inner search and fit using all eligible observations for each selected algorithm. Final bundles are saved separately as `models/<algorithm>_final.joblib`, with their selection record in `deployment_fits.json`. Their inner selection score is not an independent test score for those final bundles; the outer results characterize the training procedure.

For programmatic prediction, `validation_studio.engine.predict_csv` accepts a new recording CSV and a trusted final bundle. Behavior labels are not required or used as predictors. It applies saved feature construction and fitted transformations and writes predictions with a metadata sidecar when an output path is supplied. Final models still force inputs into modeled classes; they do not provide a validated unknown-behavior rejection scheme. Validate new deployment conditions before ecological interpretation.

## 6. Complete author information and release records

The [animal](../templates/animal_metadata.csv) and [annotation](../templates/annotation_metadata.csv) metadata templates are header-only forms with no invented study records. Fill them from source logs; unknown values should remain explicitly unknown. They are documentary companion files, not additional predictor tables or substitutes for correct IDs in the sensor CSV.

Use one animal-metadata row per deployment/session, retaining the same animal ID across repeated deployments. For annotation metadata, use `record_type` to distinguish a recording summary, a behavior summary or an agreement assessment. Put video-level hours on recording-summary rows and class-specific hours/counts on behavior-summary rows; do not sum repeated recording metadata across behaviors. Record whether duration means camera-hours or focal-animal hours in `video_duration_unit`.

Record video-selection denominators, exclusions, day/night coverage, observers, agreement assessments, synchronization and residual error. Distinguish camera-hours from focal-animal hours, especially where several animals were visible together.

Complete [the release checklist](../templates/release_checklist.json) only after reviewing evidence. A reproducibility release needs the exact code revision, environment, redistributable inputs, labels, mappings, trained models, split records and reproduction instructions. Add verified archive links and DOIs only after an author-approved release exists. Neither the Studio nor checklist publishes automatically.

## What the source-code audit established

These findings concern historical source at base commit `7431fc252557936fd1b47f2e88aec2da65b9a79f`. They establish implementation behavior, not which undocumented configuration produced every manuscript figure.

| Source | Finding | Revision consequence |
|---|---|---|
| `pipeline_scripts/preprocess.py`, `cv_scripts/cv_preprocess.py` | Clean and smooth, then extract fixed-duration statistical windows; the existing median-downsampling helper is not called in this path. | A 1-s feature output is not 1-Hz acquisition or proof of prior 1-Hz median reduction. |
| `helpers/utils.py::smooth_signal` | Filters each column in incoming row order without animal, session or gap grouping. | Separate streams before filtering. |
| `helpers/utils.py::clean_numeric_columns` | Computes column medians before the historical split. | Fit learned imputation within training data. |
| `helpers/utils.py::extract_one_second_features` | Groups by timestamp window, not animal. | Simultaneous animal records can be mixed; adding a column alone does not fix this helper. |
| `helpers/utils.py::_calc_second_features` | SD for n>1, skewness for n>2 and kurtosis for n>3; otherwise substitutes zero. | Short windows have degenerate/undefined statistics with explicit fallbacks, rather than a demonstrated unhandled exception. |
| `tuning/tune.py::objective` | Scores configured test data for every Optuna trial. | These data participate in selection and are not an untouched final test set. |
| `cv_scripts/cv_train.py::main` | Repeats label-stratified `train_test_split` with different seeds. | The 25 repetitions are not animal or bout holdouts. |
| `configs/cv_config.yaml`, `cv_scripts/cv_evaluation.py` | RF uses an empty parameter dictionary; no matched nested search is present. | Historical comparison does not establish matched tuning effort. |
| `cv_scripts/cv_evaluation.py` | Calls `ttest_rel` across repeated fold scores and McNemar across overlapping subsets. | Remove unsupported significance and temporal-stability interpretations. |
| `cv_scripts/cv_class_importance.py` | Computes mean absolute per-class contributions with `pred_contribs=True`. | SHAP-style contribution output, not permutation importance. |
| `cv_scripts/cv_evaluation.py` | Also implements permutation importance and a separate optional SHAP path. | Recover the exact Figure 3 provenance before naming its method. |

Historical random-split entry points require `CZU_ALLOW_LEGACY_RANDOM_SPLIT=1` for intentional reproduction. Their outputs remain historical when the guard is enabled. For revision analyses, start from records with verified animal/session IDs and use the grouped workflow.

## Remaining scientific limits

Validation can quantify held-out performance but cannot increase the number of independent animals or rare bouts. Captivity, sex, collar configuration and the one-versus-six site design constrain extrapolation. Missing raw provenance limits acquisition-rate tests. Missing observation logs limit annotation and selection-bias reporting. Public reproducibility needs an actual accessible archive and reviewed data rights.

Use the [32-point reviewer matrix](reviewer-response-matrix.md) to track these distinctions. [Manuscript drafts](manuscript-revisions.md) are suggested text; no Word manuscript has been silently edited or marked complete by this software.
