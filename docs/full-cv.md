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

Open **Paper Example** in Deer Studio. Switch between six and seven classes, then between macro F1 and overall accuracy. Each of the ten model rows contains seven scores, one per deer. Select a row and then a recording to inspect the observed and predicted timelines. This works from the compact checkout without the raw study folder.

- The [recording table](../models/paper_series.csv) has one row for each combination of model and recording. Source row counts repeat across models. Choose one model before summing them.
- The [timeline data](../models/paper_series.json) stores runs as `[start, duration, observed, predicted]`. Start is an offset in seconds from the first sample and duration is in seconds. Both labels index the model’s class list from zero. **Export this timeline** writes the selected comparison with readable labels.
- Each run ends when either behaviour changes or a scored interval ends. The app counts observed and predicted bouts separately. Grey gaps have no eligible reference. Duration sums describe the scored portions of the recording. Models trained on all seven deer also make predictions during unlabelled periods in **Inference**.

### A recording where the model struggled

![Annotated and predicted bouts for DT1. The classifier frequently calls vigilance resting.](../models/paper_example.png)

In [032_DT1_3.txt](../example_data/032_DT1_3.txt), the six-class Motion model trained without DT1 classified **1,020 of 2,376 windows correctly (42.93%)**. Macro F1 was 62.84% over the four observed classes. Just one scored window was Fast locomotion. The model identified 492 of 581 Walking windows. Of 1,521 Vigilance windows, it found 331 and called 1,008 Resting. The class mix and the errors on this individual make the overall study figure a poor estimate for this particular recording.

The [example predictions](../models/paper_example.csv) are the original fold results. Times use the recorded wall clock, with no confirmed time zone. The probability columns 0–5 follow the table above. Gaps include unlabelled intervals and mixed targets. Running the same recording through **Inference** uses the all-animal fit and also predicts during unlabelled time, so its output serves a different purpose.

## What changed with added features

For six classes, moving from local one-second features to centred context raised mean animal macro F1 from 63.94% to 73.89%. All seven deer improved in that comparison. Motion added another 1.18 percentage points, with gains on six deer. Adding posture and gait together gave 74.57%, below Motion's 75.07%. This run gives little reason to add those features to the magnetometer model.

In the figure, permuting the 10-second interquartile range of acceleration magnitude reduced macro F1 by an average of 7.23 percentage points. The [importance table](../models/importance.csv) records signed drops as fractions. Multiply by 100 for percentage points. Each individual feature was shuffled three times in each held-out fold on a fixed sample of up to 5,000 windows. We average the three drops within a fold, then report the mean and sample SD across the seven folds. Sensor-family and context-scale permutations jointly shuffle groups of columns. These effects can overlap. Correlated predictors can compensate for each other, and permutations can disrupt natural time patterns. Interpret the results as model dependence, without a causal interpretation.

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

[Recorded source and package hashes](../models/provenance.json) identify the original analysis. The [Apollo checkout](https://github.com/waldstrom/czu-anna-adrian/tree/bd4511e51277a9f43a8b2b7d5ff07ad031129974) contains the original 15 files, workbook and scheduler. Use its [installation instructions](https://github.com/waldstrom/czu-anna-adrian/blob/bd4511e51277a9f43a8b2b7d5ff07ad031129974/docs/apollo.md) on a suitable compute host. The original job settings were

```bash
./apollo.sh start --preset full --gpus 0,1,2,3 --cpu-budget 88 --threads-per-job 8 --trials 12 --inner-splits 3
```

Use the current Studio checkout for the following commands. Use the recorded Python environment and a trusted local run directory with original completion records and model assets. Joblib can execute Python. Keep it out of the browser import path. Rebuilding writes the study assets into `models/`.

```bash
python scripts/restore_study.py
python -m scripts.build_study "$RUN_DIR"
python -m scripts.build_paper_series "$RUN_DIR"
python -m scripts.check_sampling "$RUN_DIR" example_data/revision-dataset
python -m scripts.build_study_figures
```

The publisher verifies file hashes, split checks, trial counts, confusion matrices and AP against the saved out-of-fold probabilities. It compares native XGBoost probabilities with the trusted refits after format conversion. The figure command alone works from the compact published results. Use `python -m pytest tests/test_study_models.py tests/test_paper_series.py` for a local integrity check.
