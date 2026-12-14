# Red deer behaviour on unseen animals

**Which model fits the question?** For a study of broad activity budgets with both accelerometer and magnetometer data, start with **Motion, six classes**. It had the highest animal-averaged macro F1 among the six-class candidates. Walking and foraging were comparatively reliable. Sleeping and vigilance need particular care. If separate running and trotting durations are essential, use the seven-class task and check those events against local annotations before drawing conclusions.

![Motion with six behaviours. Accuracy 76.27%, macro F1 74.63%. Precision–recall curves are strongest for foraging, walking and fast locomotion.](../models/overview.png)

## Four available XGBoost fits

Each score below uses predictions made while the corresponding deer was held out. The [downloadable fits](../models/README.md) were tuned again and trained on all seven deer for use on new recordings. They cannot give an independent estimate on their own training animals.

| Model | Sensors | Overall accuracy | Pooled macro F1 | Mean animal macro F1 | Accuracy range across deer |
|---|---|---:|---:|---:|---:|
| [Motion · 6](../models/motion-6) | Acc + Mag | 76.27% | 74.63% | 75.07% | 62.4–88.5% |
| [Relative posture · 6](../models/posture-no-mag-6) | Acc | 77.72% | 72.50% | 71.11% | 47.9–90.4% |
| [Motion · 7](../models/motion) | Acc + Mag | 75.72% | 65.06% | 64.68% | 61.1–88.2% |
| [Relative posture · 7](../models/posture-no-mag) | Acc | 77.43% | 63.50% | 62.62% | 47.3–90.1% |

- **Overall accuracy (OA)** counts the fraction of correctly classified one-second windows. Frequent behaviours and long recordings carry more weight.
- **Pooled macro F1** gives each behaviour equal weight after combining the held-out predictions. **Mean animal macro F1**, the primary comparison, gives each deer equal weight. Each animal’s F1 includes only behaviours present in its reference labels.
- **Six classes** combine Running and Trotting as Fast locomotion. **Seven classes** keep them separate. Scores across those tasks answer different questions. When seven-class Motion predictions and labels were collapsed after prediction, pooled macro F1 was 74.40%, close to the 74.63% from direct six-class training.
- The accelerometer-only relative posture models had the highest pooled OA in their respective tasks and are a practical option without magnetic axes. These were exploratory variants. The models with magnetometry had more consistent accuracy across these animals. Never fill missing magnetic channels with zero.

See [all 20 candidates](../models/overall.csv), [per-animal results](../models/animals.csv) and [matched comparisons](../models/comparisons.csv). In the comparisons file, `accuracy` and `pooled_macro_f1` are pooled, and `animal_macro_f1` is the equal-animal mean.

## What the scores mean in the field

For six-class Motion, precision answers “When the model called this behaviour, how often was it right?” Recall answers “How many of the observed examples did it detect?” Average precision (AP) summarises the one-versus-rest precision–recall curve over the full set of held-out scores.

| Behaviour | Windows | Deer | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|---:|
| Fast locomotion | 667 | 7 | 87.0% | 83.2% | 85.1% | 87.6% |
| Foraging | 23,304 | 7 | 93.8% | 89.0% | 91.4% | 96.5% |
| Resting | 48,277 | 6 | 81.5% | 77.1% | 79.3% | 88.0% |
| Sleeping | 8,979 | 5 | 45.8% | 63.0% | 53.0% | 51.5% |
| Vigilance | 13,365 | 7 | 50.4% | 51.7% | 51.0% | 50.4% |
| Walking | 8,543 | 7 | 87.5% | 88.5% | 88.0% | 93.5% |

In the seven-class Motion task, **Running had only 251 reference windows**. Recall was 17.5% and F1 was 24.5%. Trotting achieved 69.1% F1. The large Fast locomotion score above does not establish reliable discrimination between these gaits.

The [class table](../models/classes.csv) includes reference bout counts. Adjacent windows within bouts share context, so a large window count can greatly exceed the number of independent events. The [curve points](../models/pr.csv) are sampled for display at roughly one-percent recall increments. AP uses every score. The [evaluation JSON](../models/evaluation.json) includes confusion matrices with true classes in rows and predictions in columns, following each model's class order.

### Explore all 15 recordings

![Animal-level results for six-class models in Paper Example](images/deer-paper.png)

Open **Paper Example** in Deer Studio. Switch between six and seven classes, then between macro F1 and overall accuracy. Filter by XGBoost or Random Forest. Each task has nine XGBoost configurations and one matched Motion Random Forest. Sort by model, algorithm, individual deer, mean or pooled score. **Back to final pick** restores six classes, all algorithms, descending mean macro F1 and the Motion XGBoost study selection. Each of the ten model rows contains seven scores, one per deer. Select a row and then a recording to inspect the observed and predicted timelines. Open **Study files** for [all 15 original recordings by deer](../example_data/README.md#find-a-deer), the codebook and source checksums.

- The [recording table](../models/paper_series.csv) has one row for each combination of model and recording. Source row counts repeat across models. Choose one model before summing them.
- The [timeline data](../models/paper_series.json) stores runs as `[start, duration, observed, predicted]`. Start is an offset in seconds from the first sample and duration is in seconds. Both labels index the model’s class list from zero. **Export this timeline** writes the selected comparison with readable labels.
- Each run ends when either behaviour changes or a scored interval ends. The app counts observed and predicted bouts separately. Grey gaps have no eligible reference. Duration sums describe the scored portions of the recording. Models trained on all seven deer also make predictions during unlabelled periods in **Inference**.

### A recording where the model struggled

![Annotated and predicted bouts for DT1. The classifier frequently calls vigilance resting.](../models/paper_example.png)

In [032_DT1_3.txt](../example_data/revision-dataset/032_DT1_3.txt), the six-class Motion model trained without DT1 classified **1,020 of 2,376 windows correctly (42.93%)**. Macro F1 was 62.84% over the four observed classes. Just one scored window was Fast locomotion. The model identified 492 of 581 Walking windows. Of 1,521 Vigilance windows, it found 331 and called 1,008 Resting. The class mix and the errors on this individual make the overall study figure a poor estimate for this particular recording.

The [example predictions](../models/paper_example.csv) are the original fold results. Times use the recorded wall clock, with no confirmed time zone. The probability columns 0–5 follow the table above. Gaps include unlabelled intervals and mixed targets. Running the same recording through **Inference** uses the all-animal fit and also predicts during unlabelled time, so its output serves a different purpose.

## What changed with added features

For six classes, moving from local one-second features to centred context raised mean animal macro F1 from 63.94% to 73.89%. All seven deer improved in that comparison. Motion added another 1.18 percentage points, with gains on six deer. Adding posture and gait together gave 74.57%, below Motion's 75.07%. This run gives little reason to add those features to the magnetometer model.

In the figure, permuting the 10-second interquartile range of acceleration magnitude reduced macro F1 by an average of 7.23 percentage points. The [importance table](../models/importance.csv) records signed drops as fractions. Multiply by 100 for percentage points. Each individual feature was shuffled three times in each held-out fold on a fixed sample of up to 5,000 windows. We average the three drops within a fold, then report the mean and sample SD across the seven folds. Sensor-family and context-scale permutations jointly shuffle groups of columns. These effects can overlap. Correlated predictors can compensate for each other, and permutations can disrupt natural time patterns. Interpret the results as model dependence, without a causal interpretation.

<a id="sensor-contributions-by-behaviour"></a>

## Feature importance by behaviour

In **Paper Example**, select **Feature importance** below the animal holdouts. The chart follows the selected model for the four packaged XGBoost fits. **Sensor & family** groups predictors by physical sensor. Each bar totals 100% for one class. The sensor totals below the bars include all their families. The legend lists nominal window widths in seconds and predictor counts (n).

- **Stacked bars** show the composition of each class score. **Heatmap** gives the individual percentages, including small shares.
- **Heatmap by window** separates each family into one row per window width or contrast. Motion expands from 14 to 32 rows. Relative posture expands from 12 to 28 rows and has only the ACC section.
- Export the figure as SVG or PNG (4,720 pixels wide for **Sensor & family**, 3,600 for the other groupings). **Group values CSV** contains unrounded shares for the selected grouping. **Predictors CSV** includes every predictor, its contributions, original group assignments, physical source, source-specific family and window. Import `window_seconds` as text. The vertical bar separates widths in a family, and `3-10` and `3-30` identify differences.

VeDBA comes from acceleration. Its 20 predictors remain visible within ACC. The combined view separates cross-scale contrasts into four acceleration, four VeDBA and, for Motion, two magnetic predictors. Each difference counts once. For example, 3−10 subtracts the 10 s summary from its 3 s counterpart. The numbers refer to nominal centred windows. Filtering and the 2 s static acceleration estimate can extend the raw signal used, and windows can be clipped at segment boundaries.

| Model and sensor | 1 s | 3 s | 10 s | 30 s | 3−10 s | 3−30 s | Predictors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Motion · ACC including VeDBA | 40 | 21 | 21 | 9 | 4 | 4 | 99 |
| Motion · MAG | 21 | 6 | 6 | 6 | 1 | 1 | 41 |
| Relative posture · ACC including VeDBA | 40 | 25 | 25 | 9 | 4 | 4 | 107 |

The **Feature families** view separates one-second summaries from longer-window context and motion descriptors. All cross-scale differences have their own family, including those computed from VeDBA. The 140 predictors in Motion form 12 families. The 107 predictors in Relative posture form 11 families. Relative posture omits both magnetic families and two magnetic contrasts, and adds eight relative posture features.

| Feature family | Motion | Relative posture | Definition |
|---|---:|---:|---|
| Acceleration axes | 21 | 21 | One-second statistics for the three filtered acceleration axes. |
| Magnetic axes | 21 | 0 | One-second statistics for the three filtered magnetic axes. |
| Local VeDBA | 7 | 7 | One-second statistics for vectorial dynamic body acceleration. |
| VeDBA context | 9 | 9 | VeDBA mean, standard deviation and change between halves of 3, 10 and 30 s windows. |
| Acceleration context | 18 | 18 | Acceleration magnitude, vector variability, direction dispersion and angular differences over 3, 10 and 30 s. |
| Magnetic context | 18 | 0 | Magnetic magnitude, vector variability, direction dispersion and angular differences over 3, 10 and 30 s. |
| Cross-scale contrasts | 10 | 8 | Differences between a 3 s summary and its 10 or 30 s counterpart, including VeDBA, vector variability and direction dispersion. |
| Magnitude variation | 12 | 12 | Interquartile range, upper-tail spread, range and coefficient of variation of acceleration magnitude. |
| Dynamic acceleration | 6 | 6 | Root mean square and crest factor of dynamic acceleration. |
| Jerk | 6 | 6 | Root mean square and 95th percentile of the rate of acceleration change. |
| Orientation changes | 8 | 8 | Turn rates and variability of the static acceleration vector in the sensor frame. |
| Periodicity | 4 | 4 | Spectral peak strength and dominant frequency over 3 and 10 s. These describe the measured signal and do not establish gait frequency. |
| Relative posture | 0 | 8 | Extra direction and energy measures from the Relative posture fits only. |

Switch to **Feature blocks** to compare local statistics, temporal context (including contrasts), motion and any relative posture extension. **Time scales** uses the extraction window or pair of windows for each block. **Sensors** reproduces the original three groups, with posture included under acceleration and VeDBA shown separately. Each view assigns each predictor exactly once. Do not add shares across views.

### TreeSHAP calculation

We sampled 256 eligible one-second windows per deer without replacement (1,792 windows, seed 42). This gives each animal equal weight. For each model we used the same windows for every class output, regardless of the observed or predicted behaviour. We reconstructed predictors using the complete recording for context and applied the saved training medians. We computed exact TreeSHAP contributions to each raw XGBoost class score and checked that the signed values plus the bias reconstructed that score.

For each class we averaged the absolute contributions of each feature, excluded the bias and summed within feature families. We divided each sum by the total over all features for that class. The sensor view treats VeDBA as a separate quantity derived from acceleration. Feature counts and correlations can affect these percentages. They describe the fit trained on all seven deer. Use the held-out permutations or the paired retraining comparisons above to study predictive performance.

Run `python -m scripts.build_sensor_shap` from the repository root with all 15 original recordings present to rebuild [the feature report](../models/sensor_shap.json). It records the sampled offsets, source and model checksums, software versions, feature counts, margin checks and unrounded values. An optional `--cache` directory stores the sampled feature rows for repeated runs.

## Timing and sampling

The original models use recorded timestamps to form one-second windows with a one-second stride. Ten hertz is the processing reference. The 15 files had varying intervals, including windows of 9, 10 and 11 samples. Studio retains the measured clock for continuous segments averaging 9–11 Hz and resamples segments outside that range. [Import details](recordings.md)

We replayed the 15 original TXT files using the 28 outer-fold models behind the four selected variants. Each model saw only its held-out animal. We hid all labels during inference and matched the original reference windows by animal, file and exact start and end times. **The default importer reproduced all 103,135 held-out class predictions for each of the four models.** Forcing the data onto a regular 10 Hz grid changed 2.3–2.5% of the calls. No parameters were reselected.

| Task | Native OA | Forced 10 Hz OA | Native macro F1 | Forced 10 Hz macro F1 | Same prediction |
|---|---:|---:|---:|---:|---:|
| Motion · 6 | 76.27% | 76.20% | 74.63% | 74.51% | 97.66% |
| Relative posture · 6 | 77.72% | 77.60% | 72.50% | 72.32% | 97.71% |
| Motion · 7 | 75.72% | 75.64% | 65.06% | 64.57% | 97.50% |
| Relative posture · 7 | 77.43% | 77.34% | 63.50% | 62.77% | 97.63% |

[Sampling sensitivity by animal](../models/sampling.csv) compares the archived predictions (`native_*`), the default import (`default_*`) and deliberately forced regular spacing (`grid_*`). `agreement` compares the forced grid with the archive. This check concerns clocks close to the study frequency. It cannot establish transfer accuracy from substantially lower or higher rates.

## Validation design and uncertainty

FULL run `20261214T001521Z-ef91646f0d` completed on 14 December 2026. The continuous revision dataset comprised 3,392,375 samples across 15 sessions from seven biological individuals. Of these, 2,301,476 rows provided unlabelled context. Training and scoring excluded unlabelled and mixed one-second targets. Continuous signal on either side of eligible targets informed centred features up to 30 seconds wide. This is offline inference. The scores do not estimate accuracy on arbitrary unknown behaviours or the accuracy of recovered bout lengths.

Each of 20 model and task combinations held out each deer once, completing 140 outer folds. Each fold selected parameters over 12 trials with three inner grouped splits confined to the training animals. The run checked raw-row separation, group separation and feature support within partitions. Those checks cannot verify upstream processing. The original logger acquisition rate, orientation and sensor calibration should be checked against deployment records.

The six-class Motion 95% conditional intervals were **64.7–86.4% OA** and **66.3–80.0% pooled macro F1**. These percentile intervals resample whole deer from fixed held-out predictions 1,000 times with seed 42. With seven individuals and overlapping training sets, estimates can be unstable. They omit retraining and model-selection uncertainty.

None of the ten planned paired animal-level comparisons reached the Holm-adjusted 0.05 threshold. With seven pairs the minimum possible two-sided exact sign-flip p-value is 0.015625, above the first Holm cutoff of 0.005. This limits resolution even when all seven changes point in the same direction. Treat rankings as descriptive and verify performance independently for new populations, sites or devices.

## Reproduce the evidence

The run took 8 h 37 min 39 s on a host with four 32 GB V100 GPUs, 88 logical CPUs and eight threads per job. The [timing records](../models/timings.csv) are single measurements. Parallel jobs overlap and preprocessing can be shared. They do not predict desktop runtime.

### Check the data without training a model

The project includes [all 15 original TXT recordings, grouped here by animal](../example_data/README.md#find-a-deer), the event-code workbook and the [original SHA-256 hashes](../models/provenance.json). The two historical ZIPs and the earlier metadata CSV have separate checksums. Keep them outside the FULL input.

1. Open **Paper Example → Study files** to inspect the sources. Download the inventory, check the raw files or prepare entire animals locally. **Training** performs a fixed-setting fit. The [experiment workbench](quick-workbench.md) supports nested comparisons. Its default quick screening can select fewer models than the FULL run.
2. From the root of the extracted project, run `python scripts/build_recording_inventory.py --check`. This uses only the Python standard library. It checks the 19 originals and matches recording clocks, biological IDs, sample counts and held-out windows to the published results.
3. To verify the assembled input, start Deer Studio once to install its dependencies. Use the corresponding Python executable below from the project root. This step assembles a temporary table from the 15 TXT files and the workbook. It leaves the recordings and saved analyses unchanged.

| System | Command for a CPU installation |
|---|---|
| Windows PowerShell | `.\.validation-venv\Scripts\python.exe -m scripts.build_recording_inventory --check --assemble` |
| Linux or macOS | `.validation-venv/bin/python -m scripts.build_recording_inventory --check --assemble` |

If the launcher selected CUDA, replace `.validation-venv` with `.studio-cuda`. The expected assembled CSV SHA-256 is `e9e1a8f8e892338e3827b7988316f4bd0e2f09df02386e715e8bda130de0d498`. It covers all 3,392,375 samples. The 103,135 scored seconds form a subset of the recording time.

### Repeat the original nested search

The published FULL run used the [Apollo scheduler at the recorded revision](https://github.com/waldstrom/czu-anna-adrian/tree/bd4511e51277a9f43a8b2b7d5ff07ad031129974). Its 23 recorded code hashes match [the study provenance](../models/provenance.json). Use a separate copy of that software for the historical run. The commands below read the inputs from **this** Studio checkout and put new outputs under the separate Apollo checkout. Start in a Git clone of this project on Linux x86-64. For a ZIP download you can instead extract the [pinned scheduler ZIP](https://github.com/waldstrom/czu-anna-adrian/archive/bd4511e51277a9f43a8b2b7d5ff07ad031129974.zip) as a sibling folder named `deer-full` and skip the two Git commands.

```bash
STUDIO="$PWD"
git fetch origin bd4511e51277a9f43a8b2b7d5ff07ad031129974
git worktree add --detach ../deer-full bd4511e51277a9f43a8b2b7d5ff07ad031129974
cd ../deer-full
APOLLO_SETUP_PYTHON=python3.12 ./apollo.sh setup
./apollo.sh doctor --probe
./apollo.sh start --preset full --data "$STUDIO/example_data/revision-dataset" \
  --gpus 0,1,2,3 --cpu-budget 88 --threads-per-job 8 --trials 12 --inner-splits 3
./apollo.sh status
```

The start command returns a run ID while training continues. Keep the host running. Adjust the GPU list, CPU budget and threads to your allocation. For CPU-only work, run `./apollo.sh doctor` without the probe and replace `--gpus 0,1,2,3` with `--cpu-only`. Different hardware and package builds may change numerical results. Keep the model set, trials and grouped splits fixed. See the [scheduler guide](https://github.com/waldstrom/czu-anna-adrian/blob/bd4511e51277a9f43a8b2b7d5ff07ad031129974/docs/apollo.md) for resource settings and monitoring.

### Rebuild the tables and model packages

Wait for all 140 folds to complete. Retain the full local run directory, including `plan.json`, `submission.json`, `scheduler.json` and `outputs/`. The separate report export omits scheduler records needed for verification. Only read trusted locally generated runs because joblib can execute code during loading.

Back in the current Studio checkout, replace `YOUR_RUN_ID` with the returned ID. Use a fresh output directory to keep the published files intact.

```bash
cd "$STUDIO"
PY=../deer-full/.apollo-venv/bin/python
RUN_DIR=../deer-full/.apollo-work/runs/YOUR_RUN_ID
OUT=../review-models
"$PY" -m scripts.build_study "$RUN_DIR" --output "$OUT"
"$PY" -m scripts.build_paper_series "$RUN_DIR" --output "$OUT"
"$PY" -m scripts.check_sampling "$RUN_DIR" example_data/revision-dataset --output "$OUT/sampling.csv"
```

Compare `overall.csv`, `animals.csv`, `classes.csv` and `paper_series.csv` with the [published files](../models/). Verify 20 model configurations, seven outer animal folds per model, 103,135 test seconds per model and 300 recording summaries. The publisher checks file hashes, split separation, trial counts, confusion matrices and average precision against the saved predictions. It also checks native XGBoost probabilities against the trusted refits. Timestamps and run identifiers vary across repetitions.
