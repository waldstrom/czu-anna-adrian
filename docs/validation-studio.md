# Validation Studio

## Purpose and scope

The Studio runs locally and helps prepare the red-deer manuscript's revision analyses. It separates animal identity and recording metadata from predictors, constructs explicit validation groups, tunes both classifiers within outer training data, and writes a reproducible record of each run.

The identified seven-animal source is supplied in `example_data/merge_train_data_ID.zip`. The author has explicitly chosen evenly distributed offsets within each displayed second, retention of repeated records and disclosure of their original CSV lines. The Studio records that `uniform_within_second` assumption and its limitations in the [source audit](training-data-ID.md). Existing manuscript performance values remain historical, exploratory results until the new analyses are run and checked. Missing observer information, acquisition provenance or independent deployments cannot be recovered by changing evaluation code.

## Start and keep a run

On Windows, double-click `launch_validation_studio.bat`. On Linux or macOS, run `bash launch_validation_studio.sh` from the repository root. The launchers require an installed Python 3.10 or newer and create an isolated environment. To use an existing Python environment:

```bash
python -m pip install -r requirements-studio.txt
python -m validation_studio --open
```

The interface is served on localhost. Inputs and outputs are stored under `.validation_studio/`; this directory is ignored by Git. Keep research data there or in another private local directory, rather than adding it to the source repository. The application does not publish the dataset or register an archive DOI.

### If the opening screen does not finish loading

**No existing dataset, trained model, or saved run is required.** Version **0.4.2** opens the Data screen after connecting to the analysis service. Run history loads separately; a slow, unavailable, or empty history cannot prevent a new analysis. This path is verified with a nonexistent workspace folder and empty browser storage before importing any test data.

If the launcher reports `Application startup complete` but the page stays at **Opening your validation workspace**, check whether its request log contains a completed `GET /api/bootstrap`. Successful downloads of `/`, `styles.css`, and `app.js` alone do not show that the browser executed the interface code.

Open `http://127.0.0.1:8765/static/startup.js` to check the installed interface. **A 404 for that file means the server is serving an older or incomplete copy**, because the file has been included since version 0.4.1. Creating a run cannot resolve that missing file. Verify the feature branch and code folder before changing analysis settings.

To apply the fix:

1. Press **Ctrl+C** in the running launcher window.
2. Fetch and switch to `codex/reviewer-validation-studio-20261210`, then pull with `git pull --ff-only`. Stop if Git reports an error; launching afterward could reopen the older code. Check that `validation_studio/static/startup.js` exists.
3. Start `launch_validation_studio.bat` again. The terminal now prints **version 0.4.2**, the build and instance identifiers, process ID, and absolute code/data folders. It opens the browser only after that exact server is ready, using an instance-specific URL.
4. Compare the version/build in the page footer with the terminal. The always-visible **Startup diagnostics** link opens `/diagnostics`, which works without JavaScript or an external stylesheet. `/api/status` provides the same running-code identity and asset checksums as JSON without a session token or model data.

The launcher reserves the requested port before creating the application. If the port is already in use, it stops with an explicit message instead of opening the previous process or modifying its run statuses. Close the previous launcher, or explicitly select another port with `launch_validation_studio.bat --port 8766`; use the URL printed by that invocation. Incomplete interface checkouts are rejected with the missing filenames.

The earlier Windows MIME and cache fixes remain: explicit HTML, JavaScript, and CSS content types, fresh interface responses, and build-specific asset URLs. Python documents the Windows registry behavior in [mimetypes](https://docs.python.org/3.12/library/mimetypes.html); the browser's script-type checks are described in [MDN's nosniff documentation](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/X-Content-Type-Options).

The startup guard is embedded before the stylesheet and main script, with an exact content-security-policy hash. It can therefore report a stalled stylesheet or script even when deferred application code cannot execute. It displays **The workspace could not start**, reload and diagnostics links, and expandable technical details. Initial connection and draft-restoration requests have a 15-second timeout per request; this timeout is not applied to uploads, model runs, or their analysis requests. Saved drafts survive connection failures. If a problem remains, include the diagnostics identity and visible technical details or browser-console error with the launcher log.

## 1. Map and audit the input

### Identity and label information

Add a first column named `animal_id` and give each of the seven deer its own stable string ID. The column's position is a convenience; explicit mapping determines its meaning. Do not use a different ID for each behavior, day or window. If an animal was collared again, retain its animal ID and record a new session or deployment ID.

For the supplied export, keep its existing `Animal_ID` column and choose `animal_id_policy="logger_individual_suffix"`. The biological DT suffix defines the holdout; the numeric prefix is a logger ID that may be reused on another animal. The profile selects this policy explicitly. The original string and leading zeros remain in the audit crosswalk. If one DT individual has more than one logger, all its deployments remain in the same outer animal holdout, while new signal processing is separated at logger/session boundaries. Author animal metadata should use DT1–DT7 under this policy. Generic files use `animal_id_policy="literal"` by default.

The **Use repository training data** action and direct ZIP upload select the aggregate `XGB_all_logger.csv` only. An ambiguous archive requires selecting/extracting the intended CSV; components are never silently merged. The original CSV bytes remain unchanged. The recognized profile proposes the explicitly authorized reconstruction policy described below. Repeated values and conflicting labels are retained and flagged; bookmark labels are not treated as verified independent bouts.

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

For the supplied study export, the separately authorized `uniform_within_second` policy uses the actual number of records in each animal/session/whole-second bucket. The row with zero-based source rank `k` among `n` records receives offset `k / n` seconds. For example, eleven records receive offsets `0/11` through `10/11`; they are not forced onto a ten-sample clock. Original source order is preserved within each second, and the derived timeline is then ordered chronologically. The audit preserves original CSV line numbers and flags repeated raw-sensor combinations, overlapping bookmarks and label conflicts. No record is removed or relabeled merely because it is flagged.

This policy creates approximate analysis coordinates. It does not recover measured subsecond times, undo overlapping annotation exports or verify a physical acquisition rate. Temporal partitioning keeps ambiguous source seconds intact, and every report must retain the assumption. Ordinary feature-support rules, boundary exclusion gaps and explicit class policies still apply; retaining repeated source records does not guarantee that every row contributes to a valid feature window.

Map three acceleration axes for all feature sets. The combined and invariant sets require three magnetometer axes only while **Include magnetometer** is enabled. Disabling that family removes its input requirements and predictors. Historical names include `Acc_x sm`, `Acc_y sm`, `Acc_z sm`, `Mag_x`, `Mag_y`, `Mag_z` and `VeDBA`; the interface maps differently named columns too. The historical supplied VeDBA column is never used as a predictor: the new derived value is calculated only when its switch is enabled.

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

For blocked-time validation, the starting fixed block length is **15 seconds** and the separate exclusion gap is **3 seconds**. Both controls are editable in **Validation**. Blocks are constructed within continuous animal/session recordings without using behavior labels. This is the user's prospective grouping rule, not a claim that 15 seconds defines independent biological bouts. Choose both values using recording design, behavior persistence and full preprocessing support; a filter radius alone is not an adequate independence gap for long bouts. Inspect exactly which animals and time ranges are held out. Neighboring or overlapping windows must not carry the same raw observations across a train/test boundary.

Leave-one-animal-out is **LOOCV over animals**, giving seven outer folds for seven identifiers. It is not leave-one-row or leave-one-window-out validation. The 15-second setting affects only the blocked-time design; it does not divide an animal across the outer folds of the primary analysis. A campaign may explicitly add the blocked-time comparison, which is shown as a different validation target.

The split preview reports outer and inner raw-row/group separation and temporal gaps. During fitting, `partition_isolation.json` records actual feature-window and filter-support membership checks as well. The engine splits original sensor rows before subsampling, Savitzky–Golay filtering, static/dynamic acceleration calculation and feature summaries; inner tuning rebuilds those features inside each inner partition. Processing also stops at session/continuity gaps and excluded rows. Tests perturb held-out sensor values and verify that training features remain unchanged. These checks establish isolation of new processing, while the provenance of previously smoothed imports remains an author responsibility.

Leave-one-animal-out validation improves on random windows, but does not make contemporaneous herd recordings, site conditions or environmental exposure independent. One animal is from one site and six from the other, so individual, site, season, year and observation method cannot be cleanly separated. Report per-animal results and these design limits.

### Nested model selection

The default uses three inner grouped folds within each outer training partition. XGBoost and Random Forest each receive 20 Optuna trials on the same inner partitions and are compared on the same outer observations. No outer-test score is an optimization objective.

Equal trial counts provide a transparent common budget; they do not make the search spaces mathematically equivalent or require equal runtime. Record spaces, trial results, seeds and realized computation. Report the optimization metric. Claims concern the compared procedures under that budget, not a universal algorithm ranking.

If a rare class is absent from an outer training fold, the model cannot learn it there. If a class is absent from a test fold, its recall is not estimable there. Keep support and undefined-metric handling visible; do not remove a difficult animal or silently substitute a favorable split.

## 3. Separate temporal settings

| Setting | Meaning | Example |
|---|---|---|
| Raw acquisition frequency | Measurements actually recorded by the tag each second | 10 Hz, if established |
| Nominal source rate under reconstruction | Reference setting used to define optional row-thinning ratios; actual counts vary | 10 nominal Hz; keep all rows when target equals source |
| Target acquisition rate | Rate simulated by retaining raw samples before new filtering | 1 Hz sensitivity run |
| Smoothing support | Samples and duration used by a filter | Five samples at the rate at that stage |
| Feature window width | Interval summarized by one predictor vector | 1 s |
| Feature stride | Time between starts of windows | 1 s for nonoverlapping windows |
| Validation block length | Fixed time interval assigned intact to a temporal fold | 15 s starting value |
| Validation exclusion gap | Training time removed around held-out temporal blocks | 3 s starting value, separate from block length |
| Prediction/export interval | Interval at which labels are written or repeated | Repeated 1-s labels at 10 Hz |

A one-second feature window containing ten raw observations is not a sensor acquiring at 1 Hz. Repeating a label ten times does not provide subsecond classification accuracy.

With `uniform_within_second`, elapsed-time windows contain their actual retained samples rather than a forced count of ten. Static acceleration uses the reconstructed elapsed-time neighborhood. Savitzky–Golay filtering still operates over a declared number of sample indices, so its physical span varies with the source-second counts. Feature definitions and per-window metadata retain actual counts and the nominal settings separately. Whole-second block lengths keep source-second repetitions together in temporal folds and exclusion gaps.

The current engine requires nonoverlapping feature windows: stride must be at least the window width. A larger stride deliberately leaves intervals without a prediction.

### One-sample features

A 0.1-s window on nominal 10-Hz data often contains one observation. Mean, median, minimum and maximum then coincide. Sample standard deviation and higher moments are not estimable from one observation even if software substitutes zeros or a missing-value marker. Inspect `feature_definitions.csv` and sample support; 49 nominal feature columns need not be 49 distinct informative predictors.

At simulated 1-Hz acquisition, a one-second window has the same problem. If a longer context is used while predictions are emitted every second, report both window width and stride.

### Reduced-acquisition experiments

The sensitivity route selects raw observations before new filtering and feature construction. This avoids borrowing high-rate samples that would not exist at the lower rate. Point decimation is still a hardware approximation: aliasing, sampling phase, logger filtering, calibration and power use may differ from an actual low-rate device. Classification results alone do not measure battery-life improvement.

For the reconstructed study timeline, the same control is explicitly labeled a **nominal row-thinning diagnostic**. A setting of 5 nominal Hz against 10 nominal Hz retains every second source ordinal; it does not establish a physically measured 5-Hz signal. Figures S15/S16, configuration tables and manuscript wording retain that qualification. Common-time comparisons use `1/n` second per source row within each original bucket, preserving all repeated rows while avoiding a duration weight proportional to duplicate density. Window-level scores remain separately reported.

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

### Magnetometer and VeDBA removal experiment

The independent `features.include_magnetometer` and `features.include_vedba` switches default to `true`. The `acceleration` representation always disables magnetometer inputs, even when an imported old configuration still has its switch enabled. This effective state is visible in the interface and recorded in the manifest.

| Arm | Magnetometer | Derived VeDBA | Question |
|---|---|---|---|
| Reference | Included | Included | Prespecified full baseline |
| Without magnetometer | Removed | Included | Does the magnetic feature family improve held-out performance? |
| Without VeDBA | Included | Removed | Does this derived acceleration representation add predictive information? |
| Without both | Removed | Removed | How does the remaining acceleration representation perform? |

All arms keep the same selected representation, timing, label policy, outer holdouts and inner tuning budget. Each model is refitted; this is not an inference-time deletion or a permutation-importance score. The full-reference requirement is enforced when requesting these three removals. The interface can explicitly repair a baseline with one family already disabled, or the removal comparison can be deselected. No family is silently added under a “removal” label. Pitch/roll remains whatever the prespecified baseline chose, and is a separate experiment.

VeDBA is not an independent sensor measurement. Here it is recomputed as the norm of the gravity-subtracted acceleration vector. Removing VeDBA removes all of its statistics, but leaves the selected acceleration features intact; static acceleration is still needed if pose is enabled. When both VeDBA and pose are disabled, no static estimate is computed. The manifest and feature-definition table report the actual effective families and support. Main effects need not be additive, so the combined removal must be evaluated directly.

Figures S25/S26 and CT17/CT18 expose the native-window estimates and class-specific paired effects on common original annotated times. Read these together with coverage, per-animal results and conditional intervals. They estimate this configured predictive comparison, not the causal contribution of each sensor or evidence of battery savings.

The optional importance analysis jointly permutes a sensor family's columns across held-out feature rows, then records the decrease in recall by class. `importance_raw.csv` preserves signed results. `importance_normalised.csv` clips negative mean decreases to zero for relative shares and leaves shares undefined when no positive total exists. Correlated predictors, unequal feature-family sizes, perturbations outside the data distribution and small sampled class support limit interpretation. This explicitly documented new statistic is not automatically the method behind the manuscript's historical Figure 3.

## 5. Generate the full reviewer package

The **Models** step offers a single analysis or **Full reviewer analysis**. Both produce the primary publication report automatically. A full campaign also runs the prespecified sensitivity settings and builds their comparison figures/tables. The [output catalog](reviewer-output-catalog.md) gives every output ID, reviewer mapping and prerequisite.

### Plan the analyses before fitting

![Campaign preflight in the browser, using synthetic verification data](images/reviewer-campaign-plan.png)

| Comparison | Default requests | What stays comparable |
|---|---|---|
| Temporal feature support | 0.1, 1, 2 and 3 s | Native acquisition, feature family, model budget and animal holdouts; stride equals each requested width |
| Acquisition sensitivity | 10, 5, 2 and 1 Hz | Feature duration, sensor family, model budget and animal holdouts; requires appropriate raw samples |
| Sensor alternatives | Combined, acceleration-only and invariant | Timing, tuning budget and animal holdouts |
| Explicit sensor/derived-feature removals | No magnetometer, no VeDBA, neither, against the full reference | Same representation, timing, labels, tuning budget and animal holdouts |
| Pose addition | Baseline with gravity-derived pitch/roll added | Baseline inputs and validation design |
| Optional `Other` sensitivity | Explicit keep/exclude requests | Interpretation includes the change in modeled label support |
| Optional temporal holdout | Contiguous-time evaluation | A different prediction target, shown descriptively rather than as an equivalent new-animal test |

The plan combines one-factor temporal/representation changes with the explicit four-arm removal design. It does not execute a Cartesian product of every setting. With default raw 10-Hz inputs, equivalent requests collapse to **12 unique configurations**: the no-magnetometer arm reuses the equivalent acceleration representation, while the no-VeDBA and neither arms add two fits. The preview shows reuse, requested/actual filter support, invalid or skipped configurations, retained-window counts, exact holdout groups, optimization trials and estimated model fits. At seven outer folds, three inner folds, two algorithms and 20 trials, that default plan entails **3,360 optimization trials, 10,080 inner fits and 10,248 total model fits**. Importance permutations and report rendering add computation beyond those fits. The interface displays the workload before starting. Old saved plans that omit `sensor_ablations` retain an empty list, so importing a frozen plan does not silently expand its workload.

The primary baseline is retained regardless of the sensitivity results. Optional final deployment fitting happens only for that baseline. Sensitivity results do not silently choose or refit a winning configuration.

For reduced-rate runs, the default filter policy approximates the baseline smoothing duration with an admissible odd sample count at each rate. Exact equality is often impossible, especially at 1 Hz. The manifest records requested and actual sample counts, durations and polynomial orders. The alternative fixed-sample policy explicitly changes physical smoothing duration and is reported as an additional confound. Raw point decimation remains a sampling approximation, not a measurement of device battery life.

Preprocessed inputs cannot silently satisfy the acquisition experiment. Either provide verified raw measurements, deselect the unavailable rate comparisons, or explicitly permit a processed-input diagnostic. That diagnostic is labeled separately and leaves the raw-acquisition reviewer request unresolved. Invalid requests stop launch unless the user explicitly chooses to skip them; skipped analyses remain visible in the package.

### Read performance together with coverage

Each scenario retains its native window-based metrics. Different durations and transition policies can retain different moments. The campaign therefore also projects nonoverlapping out-of-fold predictions onto the original annotated sample times, intersects baseline and variant coverage, and recomputes metrics on the same original observations. The original sample label is the truth for this comparison, including when majority-label windows were used for model fitting.

Each comparison has its own baseline intersection. A common-support baseline for one variant cannot be reused as the baseline for another. Coverage tables show the excluded time and classes; common-support performance does not erase this loss. Paired intervals resample whole animals' fixed confusion counts and remain conditional on the fitted models. If test groups or prediction targets differ, the output explains why matched inference is withheld. There is no automatic p-value or winner.

### Figure and table exports

Generated figures have 300-dpi PNG and vector SVG/PDF versions. Each table has CSV, Markdown, LaTeX and HTML versions; very wide LaTeX tables use a documented long layout. Captions identify the measured quantities, denominators, missing support and sources. A self-contained HTML report embeds the figure previews and table previews, and a PDF atlas contains the figures with their captions. The ZIP also contains the complete table data, prediction records, configuration, trial history, software/source fingerprints and reviewer evidence index.

`publication/` holds a single analysis's report. A campaign keeps all analysis artifacts under `scenarios/<scenario-id>/`, generates the full primary report under the baseline scenario, and combines it with sensitivity outputs under `campaign_publication/`. A machine-readable `manifest.json` provides the paths, status, reviewer IDs and hashes. The browser gallery uses this manifest, so missing evidence appears as a pending output with a reason.

Figure 1 uses the original supplied collar photograph, with its provenance retained. Figure 2 uses the first 60 seconds of the first continuous available segment, capped at 10,000 source samples, chosen without inspecting model performance. The short excerpt and exact plotted data are exported. The default ZIP omits the full uploaded CSV but includes this excerpt. Explicitly choosing the data-inclusive ZIP adds the complete sensor input.

### Update a report without refitting

After a completed analysis, **Regenerate figures and tables** checks the saved analysis artifacts against their recorded hashes, then reuses the predictions and trial results. A missing or changed analysis file stops the refresh rather than mixing altered data with original summary scores. By default it uses the frozen author records. The explicit current-metadata option substitutes the selected annotation/deployment records and study-description fields, while retaining the original model configuration. A regeneration record and a separate publication software fingerprint document this operation. Predictions and optimization results are not recomputed. Previously completed reports are preserved if a new render fails; the job status records that failure.

Changing a model, validation split, feature setting or input observations requires a new analysis. A report refresh is appropriate for captions, verified author records and updated publication formatting.

### Run the same pipeline without the browser

Export the configured model settings from the interface, then run:

```bash
python -m validation_studio.run --data study.csv --config config.json --full-review --output results/revision --zip
```

The full-review command enables importance and uses the documented default comparison plan. For a custom plan, copy [reviewer_campaign.json](../templates/reviewer_campaign.json), edit the lists, and replace `--full-review` with `--campaign reviewer_campaign.json`. Set `importance.enabled` explicitly in the exported configuration when using a custom plan. A single run omits both campaign flags.

Use `--plan-only` to write the preflight without fitting. The same output directory can subsequently be used for the actual run while it contains only a preflight. Existing completed/partial analysis directories are protected from overwrite. Optional `--animal-metadata animal_metadata.csv` and `--annotation-metadata annotation_metadata.csv` import the documentary records.

```bash
python -m validation_studio.run --data study.csv --config config.json --campaign reviewer_campaign.json --output results/revision --plan-only
python -m validation_studio.run --data study.csv --config config.json --campaign reviewer_campaign.json --output results/revision --animal-metadata animal_metadata.csv --annotation-metadata annotation_metadata.csv --zip
python -m validation_studio.run --render-existing results/revision --zip
```

Passing metadata files with `--render-existing` explicitly replaces those author records for the report. Without them it uses the original run snapshot. `--demo` marks a user-provided synthetic input and all publication outputs as demonstration material. The browser's built-in demo is labeled automatically.

## 6. Read run outputs

| Output | Purpose |
|---|---|
| `config.json` | Exact settings and mappings |
| `audit.json` | Input coverage, checks and provenance issues |
| `identity_crosswalk.json` | Original IDs, DT individuals and reused logger numbers; metadata only |
| `timestamp_reconstruction_audit.json` | Reconstruction algorithm, retained-row counts, repetition/overlap summaries and timing limitations |
| `timestamp_row_audit.csv` | Every source row, physical CSV line range, original time and assigned within-second position |
| `repeated_sensor_rows.csv` | Repeated original six-axis values, exact source lines and label conflicts; no automatic removal |
| `source_blocks.csv` | Contiguous original annotation blocks and their source line ranges |
| `overlapping_source_blocks.csv` | Overlapping source-second blocks with exact lines and labels |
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
| `manuscript/review.json`, `draft.md`, `review.html` | Final-step source evidence, before/after drafts and last saved decisions |
| `manuscript/decisions/` | Editorial history keyed by the run's evidence fingerprint |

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

## 7. Complete author information and release records

The [animal](../templates/animal_metadata.csv) and [annotation](../templates/annotation_metadata.csv) metadata templates are header-only forms with no invented study records. Fill them from source logs; unknown values should remain explicitly unknown. They are documentary companion files, not additional predictor tables or substitutes for correct IDs in the sensor CSV.

Download and upload these CSVs in the browser's audit step. The interface validates their columns and numeric fields, preserves literal animal IDs, and reports incomplete records. The exact source CSVs and hashes accompany each run. Uploaded records populate the study metadata, annotation-accounting, synchronization and observer-agreement tables. Unknown facts remain pending.

Use one animal-metadata row per deployment/session, retaining the same animal ID across repeated deployments. For annotation metadata, use `record_type` to distinguish a recording summary, a behavior summary or an agreement assessment. Put video-level hours on recording-summary rows and class-specific hours/counts on behavior-summary rows; do not sum repeated recording metadata across behaviors. Record whether duration means camera-hours or focal-animal hours in `video_duration_unit`.

Record video-selection denominators, exclusions, day/night coverage, observers, agreement assessments, synchronization and residual error. Distinguish camera-hours from focal-animal hours, especially where several animals were visible together.

Complete [the release checklist](../templates/release_checklist.json) only after reviewing evidence. A reproducibility release needs the exact code revision, environment, redistributable inputs, labels, mappings, trained models, split records and reproduction instructions. Add verified archive links and DOIs only after an author-approved release exists. Neither the Studio nor checklist publishes automatically.

## 8. Review run-derived manuscript text

The final **Manuscript** screen follows Results in the browser. Select a completed run, choose which completed campaign scenarios to discuss, and explicitly choose the primary scenario. The saved prespecified baseline is the default. Selecting a different primary changes the editorial view; it does not choose or refit a winner, change the original campaign baseline, or create independent confirmation of a favorable setting.

The workspace combines all 32 original editor comments and 22 additional Reviewer 1 comments with their original passages, source drafts and shared paragraph decisions. Four author replies remain source context rather than additional reviewer requests. Separate run-derived narrative provides coherent Methods/Results material using the actual saved configuration, eligible observations, held-out animals/folds, model/class metrics, uncertainty, timings and completed comparisons. The observed label set is distinguished from the configured `Other` policy. Historical manuscript scores never substitute for missing new results.

Every proposed paragraph retains evidence links and remaining author facts. Native-window estimates and effects on common original annotated times are labeled separately. Figures from the prespecified baseline remain labeled as baseline figures when another manuscript primary is selected. Missing analyses, unrecorded annotation facts and unverified upstream processing stay explicit. Synthetic runs carry their demonstration status through the review and exports.

Edit the proposed text, add notes, then choose **Accept**, **Reject** or **Pending**. Editing accepted wording returns it to pending in the interface. Comments sharing a paragraph share its decision. Incompatible replacements of the same original passage cannot both be accepted; merge the desired wording into one replacement. Acceptance approves wording, not scientific completeness or the journal's acceptance of a response.

The server persists decisions by run and source fingerprint, including the selected scenarios. Revision checks prevent a second tab from silently overwriting newer decisions. A changed source requires a fresh review; prior decisions remain available in history. Export JSON for a recoverable snapshot, Markdown for accepted/custom text and review notes, or HTML for the before/after overview. Downloads use the saved server state; the browser waits for pending saves before exporting. The source Word files are not modified automatically.

Completed runs also generate `manuscript/review.json`, `manuscript/draft.md` and `manuscript/review.html` inside the evidence package. This editorial material is separate from the immutable models, predictions and comparison tables. Existing completed runs can populate the new final step without repeating training. A failed or incomplete evaluation cannot supply a completed-run manuscript draft.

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
