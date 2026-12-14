# Red deer behavior classification | Manuscript and reviewer brief

**We selected six-class Motion XGBoost with accelerometer and magnetometer data for broad activity budgets.** It ranked first among ten six-class candidates by mean per-deer macro F1. The choice gives each deer equal weight and treats Running and Trotting as one behavior. For questions that require separate gait estimates, retain the seven-class results and report their limitations.

[Study run and reproduction](full-cv.md) · [Model settings](../models/motion-6/model.json) · [All scores](../models/overall.csv) · [Paired comparisons](../models/comparisons.csv) · [Animal scores](../models/animals.csv)

## Suggested manuscript text

### Methods

We analyzed 3,392,375 sensor samples from 15 recordings of seven captive female red deer. We preserved the recorded timestamps and defined nonoverlapping one-second windows with a one-second stride. We used only complete windows with a single eligible reference behavior throughout. Unlabeled samples, including event code 0 and Other, contributed sensor context only. After determining eligibility under the original seven labels, we combined Running and Trotting into Fast locomotion for the six-class analysis. Both tasks therefore used the same 103,135 labeled seconds (28 h 38 min 55 s).

We processed each continuous recording separately within its animal partition. We applied a five-sample, second-order Savitzky–Golay filter to each acceleration and magnetic axis. We estimated static acceleration with a centered two-second mean and derived vectorial dynamic body acceleration (VeDBA) as the Euclidean norm of the residual acceleration vector. The Motion model used 140 predictors comprising 49 local statistics, 55 context features spanning 3, 10 and 30 s and their contrasts, and 36 motion features spanning 1, 3 and 10 s. Centered features use preceding and subsequent signal, so this analysis describes offline classification.

We evaluated each candidate by nested leave-one-animal-out cross-validation. Each of the seven outer folds withheld all recordings of one deer. Within the six remaining deer, we used three animal-grouped inner folds and 12 Optuna trials per algorithm and configuration to maximize mean inner-fold macro F1. We estimated imputation medians from each training partition. We refitted each model with the selected hyperparameters on the six training deer and predicted the withheld deer once. We compared ten configurations for each of two label sets, yielding 140 outer fits. A separate search and refit using all seven deer produced the deployment model.

For the primary comparison, we averaged class F1 scores over behaviors observed in each held-out deer and then averaged the seven deer equally. We also computed macro F1, overall accuracy and multiclass Matthews correlation coefficient (MCC) from pooled held-out predictions. We obtained conditional 95% percentile intervals by resampling whole deer with replacement 1,000 times (seed 42), keeping predictions fixed. We assessed ten planned contrasts across both tasks using two-sided exact sign flips of paired per-deer macro F1 differences with Holm adjustment.

### Results

Among six-class candidates, Motion XGBoost with both sensors achieved the highest mean per-deer macro F1 (75.07%, conditional 95% interval 69.99–80.56%). Pooled macro F1 was 74.63% (66.32–79.99%), accuracy was 76.27% (78,662 of 103,135 windows, 64.66–86.45%), and MCC was 0.667 (0.556–0.778). Per-deer accuracy ranged from 62.39% to 88.51%. The accelerometer-only relative posture model achieved the highest pooled accuracy (77.72%) with a mean per-deer macro F1 of 71.11%. None of the ten planned comparisons met the Holm-adjusted 0.05 threshold.

Foraging (91.37% F1) and Walking (88.03%) were classified most reliably. The model assigned 4,233 of 13,365 Vigilance seconds to Resting and 4,859 of 48,277 Resting seconds to Sleeping. It predicted 12,357 seconds of Sleeping against 8,979 observed seconds in the scored intervals. These discrepancies warrant particular caution when deriving activity budgets for inactive behaviors.

### Interpretation

The results describe transfer to a withheld individual in the sampled enclosures. Animals could share environmental cues, social activity and logger hardware. Performance in wild populations, males, new sites and different sensor deployments remains uncertain. The seven outer training sets overlap, and model ranking used the same held-out results. The intervals omit retraining and model-selection uncertainty. They provide no independent validation of the selected all-animal fit. With seven pairs, even the smallest possible two-sided exact sign-flip probability (0.015625) exceeds the first Holm cutoff (0.005). The rankings are descriptive, and the comparisons cannot establish equivalence.

## Settings for the deployment model

These values describe the separate fit on all **103,135 eligible seconds**. Each outer fold had its own tuning search. The [exact configuration and feature order](../models/motion-6/model.json) accompany the [trained model](../models/motion-6/model.ubj).

| Setting | Value |
|---|---|
| Classifier | XGBoost 3.0.5, histogram trees, multiclass probabilities (`multi:softprob`) |
| Inputs | Three acceleration axes, three magnetic axes and recomputed VeDBA |
| Sampling | 10 Hz processing reference, recorded time retained, 10.388 Hz across within-file intervals |
| Model features | Filtered Motion with multitemporal context, no explicit pitch or roll, no raw gait extension |
| Class weighting and augmentation | Both off for this XGBoost fit |
| Boosting rounds, maximum depth, learning rate | 400, 6, 0.151985 |
| Row and tree-level column sampling fractions | 0.899711 and 0.974764 |
| Minimum child weight, gamma | 19.429381 and 1.276112 |
| L1 and L2 regularization | 0.0000103972 and 29.890384 |

The [archived run](../models/provenance.json) used Python 3.12.3, scikit-learn 1.6.1 and Optuna 4.4.0. The [original training code](https://github.com/waldstrom/czu-anna-adrian/blob/bd4511e51277a9f43a8b2b7d5ff07ad031129974/validation_studio/engine.py) defines both search spaces. The [timing log](../models/timings.csv) records 174.33 s for final tuning and 7.75 s for fitting Motion-6 on a host with four Tesla V100 GPUs and eight threads per job. These are single measurements. The full 8 h 37 min 39 s covered the entire comparison.

## Feature importance by behavior

### Figure caption for the six-class model

Relative feature importance by behavior in the six-class Motion XGBoost model fitted on all seven deer. Each segment shows a family’s share of the total mean absolute TreeSHAP contribution to a class score. The legend groups predictors by sensor and lists nominal centered window widths in seconds and predictor counts (n). Accelerometer (ACC) totals include vectorial dynamic body acceleration (VeDBA). MAG denotes the magnetometer. Fast locomotion combines Running and Trotting.

**Methods.** We sampled 256 eligible seconds per deer without replacement (1,792 seconds, seed 42). For each class score, we computed exact TreeSHAP values for all sampled windows, regardless of the observed behavior. We excluded the bias and averaged absolute contributions per predictor on the raw score scale. We assigned each predictor to one family and divided each family sum by the total for that class. Splitting the cross-scale contrasts into acceleration, VeDBA and magnetic differences gave 14 rows for 12 families. Each difference counts once. The labels 3−10 and 3−30 indicate subtraction of the 10 or 30 s summary from the corresponding 3 s summary. The [family definitions](full-cv.md#feature-importance-by-behaviour) describe all 140 predictors.

**Results by sensor and window.** Accelerometer-derived predictors accounted for 72.04% to 84.06% of relative importance across behaviors. The 30 s summaries contributed the largest share for Resting (45.19%) and the smallest for Walking (18.99%). These totals exclude contrasts. For Resting, the 30 s contributions came from acceleration context (25.42%), VeDBA context (9.24%) and magnetic context (10.54%).

| Share of class importance | Fast locomotion | Foraging | Resting | Sleeping | Vigilance | Walking |
|---|---:|---:|---:|---:|---:|---:|
| ACC including VeDBA (99 predictors) | 80.43% | 84.06% | 72.04% | 82.11% | 73.67% | 76.16% |
| MAG (41 predictors) | 19.57% | 15.94% | 27.96% | 17.89% | 26.33% | 23.84% |

### Alternative grouping by feature family

This view combines the ten cross-scale differences in one row. Acceleration context contributed the largest share for Resting (28.38%), Fast locomotion (26.72%), Sleeping (25.45%) and Vigilance (24.11%). One-second acceleration axis summaries led for Foraging (26.21%). Variation in acceleration magnitude led for Walking (28.68%). For Fast locomotion, longer-window VeDBA features contributed 15.02% and one-second VeDBA summaries contributed 0.24%.

| Feature family | Features | Fast locomotion | Foraging | Resting | Sleeping | Vigilance | Walking |
|---|---:|---:|---:|---:|---:|---:|---:|
| Acceleration axes | 21 | 5.73 | 26.21 | 11.29 | 22.01 | 21.38 | 13.66 |
| Magnetic axes | 21 | 5.90 | 7.16 | 11.60 | 7.38 | 7.34 | 9.49 |
| Local VeDBA | 7 | 0.24 | 0.18 | 0.12 | 0.24 | 0.57 | 0.64 |
| VeDBA context | 9 | 15.02 | 8.72 | 10.65 | 11.14 | 7.98 | 4.07 |
| Acceleration context | 18 | 26.72 | 19.16 | 28.38 | 25.45 | 24.11 | 16.52 |
| Magnetic context | 18 | 13.64 | 8.54 | 15.59 | 10.23 | 17.16 | 13.72 |
| Cross-scale contrasts | 10 | 0.56 | 1.66 | 2.47 | 1.57 | 5.01 | 3.93 |
| Magnitude variation | 12 | 15.94 | 22.45 | 15.37 | 14.29 | 6.52 | 28.68 |
| Dynamic acceleration | 6 | 1.86 | 0.79 | 1.04 | 2.47 | 0.81 | 1.81 |
| Jerk | 6 | 9.66 | 2.29 | 1.18 | 1.80 | 7.34 | 1.23 |
| Orientation changes | 8 | 0.90 | 2.34 | 1.75 | 2.29 | 1.16 | 3.88 |
| Periodicity | 4 | 3.83 | 0.50 | 0.58 | 1.14 | 0.61 | 2.37 |

Values are percentages of the total within each column before rounding. Feature counts and correlations influence these shares. They describe the fitted model. We evaluated predictive performance separately on held-out deer.

### Alternative grouping with VeDBA shown separately

The **Sensors** view splits the 99 ACC predictors into 79 other acceleration features and 20 VeDBA features. It assigns cross-scale contrasts to the quantity from which they were calculated. For example, the 15.53% VeDBA share for Fast locomotion includes the local statistics, the longer-window summaries and the VeDBA contrasts.

**Results.** Acceleration features excluding VeDBA accounted for the largest share in every class, from 60.60% for Resting to 74.34% for Foraging. Magnetometer contributions peaked for Resting (27.96%) and VeDBA contributions peaked for Fast locomotion (15.53%). In the separate seven-class model, VeDBA contributed 26.92% for Trotting and 14.02% for Running.

| Behavior | Accelerometer (79 features) | Magnetometer (41 features) | VeDBA (20 features) |
|---|---:|---:|---:|
| Fast locomotion | 64.90% | 19.57% | 15.53% |
| Foraging | 74.34% | 15.94% | 9.71% |
| Resting | 60.60% | 27.96% | 11.44% |
| Sleeping | 70.33% | 17.89% | 11.78% |
| Vigilance | 63.70% | 26.33% | 9.97% |
| Walking | 70.21% | 23.84% | 5.95% |

Rounding can cause a row to differ slightly from 100%. These percentages describe how the fitted model used its predictors. Correlations and the number of predictors per family influence the shares. Use the paired animal holdouts to discuss the effect of removing the magnetometer on predictive performance.

The [report](../models/sensor_shap.json) and [analysis script](../scripts/build_sensor_shap.py) document this calculation. The [figure export instructions](full-cv.md#feature-importance-by-behaviour) cover both label sets. Use the seven-class fit for separate gait bars. The six-class model was trained on pooled labels, so its Fast locomotion bar cannot be reconstructed by averaging the two gait bars.

## Supplementary tables

### Pooled held-out predictions for six-class Motion

| Behavior | Reference seconds | Bouts | Deer | Precision | Recall | F1 | 95% interval for F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fast locomotion | 667 | 102 | 7 | 86.99% | 83.21% | 85.06% | 79.31–94.35% |
| Foraging | 23,304 | 312 | 7 | 93.82% | 89.05% | 91.37% | 80.92–94.71% |
| Resting | 48,277 | 316 | 6 | 81.51% | 77.12% | 79.25% | 55.88–90.02% |
| Sleeping | 8,979 | 239 | 5 | 45.79% | 63.01% | 53.04% | 25.88–61.98% |
| Vigilance | 13,365 | 597 | 7 | 50.36% | 51.66% | 51.00% | 33.44–65.32% |
| Walking | 8,543 | 739 | 7 | 87.53% | 88.53% | 88.03% | 86.44–91.16% |

[Class scores](../models/classes.csv) and [confusion counts](../models/evaluation.json) use reference rows and prediction columns. Row normalization gives recall on the diagonal. Column normalization gives precision. Accuracy is the diagonal sum divided by all counts. The class intervals above were calculated for this brief from the [held-out timelines](../models/paper_series.json). We summed each timeline interval by deer, observed class and predicted class, reproduced the archived confusion matrix, and applied the [same whole-deer draws](../validation_studio/paper_results.py) to the seven matrices in DT1–DT7 order. Each draw contributed pooled class F1, twice the true positives divided by the sum of observed and predicted counts. All 1,000 draws contained every class.

### Reference seconds / scored bouts by animal

| Deer | Fast locomotion | Foraging | Resting | Sleeping | Vigilance | Walking | Total seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| DT1 | 322 / 46 | 4,168 / 79 | 1,752 / 3 | 0 / 0 | 8,202 / 223 | 2,734 / 188 | 17,178 |
| DT2 | 33 / 8 | 168 / 5 | 603 / 31 | 591 / 24 | 915 / 30 | 248 / 35 | 2,558 |
| DT3 | 31 / 6 | 111 / 6 | 0 / 0 | 0 / 0 | 417 / 29 | 533 / 40 | 1,092 |
| DT4 | 10 / 4 | 176 / 9 | 899 / 29 | 608 / 28 | 10 / 5 | 99 / 14 | 1,802 |
| DT5 | 61 / 5 | 6,116 / 63 | 14,655 / 124 | 4,423 / 97 | 1,282 / 76 | 1,820 / 133 | 28,357 |
| DT6 | 105 / 16 | 6,741 / 90 | 17,170 / 68 | 1,108 / 47 | 1,420 / 150 | 1,692 / 179 | 28,236 |
| DT7 | 105 / 17 | 5,824 / 60 | 13,198 / 61 | 2,249 / 43 | 1,119 / 84 | 1,417 / 150 | 23,912 |

Summed over [recordings](../models/paper_series.csv) with `model_id = motion-6`. A gap, a file boundary or a change of observed behavior ends a scored bout. Windows can share signal context, and scored bouts can be fragments of longer biological events.

## Responses to the main reviewer questions

IDs refer to the [editor comments](../validation_studio/review_items.json) and [additional review](../validation_studio/additional_review_items.json).

**Splits, tuning and dependence (R02–04, R09, AR07, AR16–17, AR21).** The [earlier analysis](validation-studio.md) used 25 repeated label-stratified random splits. The revised estimates use seven outer animal holdouts and three grouped inner folds. All recordings of a deer stay together. We checked raw-row and feature support within partitions, including filtering and centered context. The revised analysis provides no separate test of temporal stability or independent bout generalization.

**Sampling and feature support (R05–07, R17, R19, R25, R27–28, AR03–06, AR11, AR13, AR18, AR20).** One second is an operational output interval. Local windows contained 9–11 measurements in these recordings. The five-point filter works in sample order, whereas the two-second static estimate uses elapsed time. We retained measured time. [Forcing a regular 10 Hz grid](../models/sampling.csv) changed 2.34% of Motion-6 decisions. The run establishes neither an optimal window duration nor accuracy with a 1 Hz logger.

**RF and sensor removal (R08, R11, R16, AR08, AR10, AR15).** With the same Motion features, animal folds and trial budget, Random Forest achieved 71.31% mean per-deer macro F1, 69.61% pooled macro F1, 74.04% accuracy and MCC 0.624. The primary difference favored XGBoost by 3.76 percentage points (Holm-adjusted p = 0.500). Retraining Motion without magnetometry reduced mean per-deer macro F1 by 3.71 points to 71.36% (adjusted p = 0.469) and increased accuracy to 77.63%. Magnetic data may encode enclosure or heading cues. We cannot infer a universal sensor or class-imbalance advantage.

**Context and importance (R23–24, AR05–06, AR09).** Mean per-deer macro F1 was 63.94% for local features, 73.89% after adding centered context and 75.07% with Motion. We calculated signed macro F1 decreases after three within-fold permutations, then averaged across deer. Single features used up to 5,000 held-out seconds per fold. Group permutations used all held-out seconds. The leading individual feature was the 10 s interquartile range of acceleration magnitude (7.23 points). Jointly shuffling the VeDBA family cost 3.13 points. This measures model reliance. The FULL comparison contained no retrained VeDBA-removal arm. [Importance estimates](../models/importance.csv) · [Calculation](../validation_studio/importance.py)

**Gaits and reporting (R10, R13, R18, R21–22, R26, AR12, AR14, AR19).** Seven-class Motion yielded 24.51% F1 for Running (251 s, 44 bouts, 17.53% recall) and 69.11% for Trotting (416 s, 58 bouts). DT1 supplied 161 of 251 Running seconds. Merging the seven-class predictions and references after classification gave 74.40% pooled macro F1, close to direct six-class training (74.63%). The pooled task supports broader activity estimates and cannot recover separate gait durations. Of 3,392,375 sensor samples, 1,090,899 carried eligible behavior labels and 2,301,476 provided context only. Performance on unknown behaviors remains untested. Report the [precision–recall curves](../models/pr.csv) and class-specific average precision in place of any unverified AUC claim.

## Checks before submission

- **Field records (R12, R14–15, R20, R32).** Reconcile the earlier 185 h of video and 30.4 h of annotations with the revised 28 h 38 min 55 s of eligible targets. Document video selection, night coverage, visibility, annotator count, agreement and clock alignment from field notes. The model outputs alone cannot resolve these questions. Match the [seven animal IDs and four logger IDs](../example_data/README.md) to deployment records before describing collar reuse.
- **Text and access (R01, R29–31, AR01–02, AR22).** Add “behavior classification” as a keyword using journal spelling. Frame the contribution around multisensor behavior classification across deer. Report Python in Methods. Discuss hidden Markov models separately as latent-state sequence models. Check figure numbering, references, supplement links and reviewer access to a versioned archive from a non-author account.
