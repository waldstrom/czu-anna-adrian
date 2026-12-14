# Which feature sets should advance to full animal validation?

This exploratory screen preceded the [full seven-animal cross-validation](full-cv.md).

**Exploratory results on DT5** · 13 December 2026

Keep the 12 planned model and task combinations. Advance the two relative-posture models without magnetic inputs for additional validation. The gain from posture is sensitive to just a few movement seconds on this animal. The larger and more consistent signal across the two tasks comes from omitting the magnetic predictors.

## Fixed fits on the same test seconds

Each cell reports Macro F1. The change is relative to the indicated XGBoost reference within the same column's label space. A seven-label prediction mapped to six outcomes is examined separately below. The [data table](paper-screen-dt5.csv) contains all 20 results with accuracy, MCC, per-class F1, feature counts and gains.

| Model and features | Reference | Seven | Change | Six | Change | CV decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Local, 1 s | – | 0.5436 | – | 0.5636 | – | Planned |
| Context, 3 / 10 / 30 s | Local | 0.5833 | +0.0397 | 0.6681 | +0.1045 | Planned |
| Motion | Context | 0.5905 | +0.0072 | 0.6908 | +0.0227 | Planned |
| Random Forest on Motion | Motion | 0.5481 | -0.0424 | 0.6625 | -0.0283 | Planned |
| Motion, up to 10 s | Motion | 0.5648 | -0.0257 | 0.6786 | -0.0122 | Planned |
| Motion without magnetometry | Motion | 0.6567 | +0.0661 | 0.7383 | +0.0475 | Planned |
| Motion + relative posture | Motion | 0.6192 | +0.0287 | 0.6893 | -0.0015 | Screen only |
| Motion + raw peaks and rhythm | Motion | 0.6049 | +0.0144 | 0.6885 | -0.0022 | Screen only |
| Motion + both additions | Motion | 0.5832 | -0.0073 | 0.6969 | +0.0061 | Screen only |
| Motion + posture without magnetometry | Motion without magnetometry | 0.6842 | +0.0275 | 0.7424 | +0.0040 | Selected |

Every row except Random Forest uses XGBoost. Values and changes are rounded independently. “Planned” and “Selected” describe scheduling in a fresh default run. This screen contains no completed nested CV estimates.

## What changed on DT5

- **Longer context helps on both tasks.** Extending Motion from 10 to 30 seconds increased Macro F1 by 0.0257 and 0.0122. The output still represents one second.
- **Magnetometry merits a paired test across animals.** Dropping the magnetic predictors raised accuracy from 66.60% to 76.32% with seven classes. The number of Resting seconds classified as Vigilance fell from 4,717 to 2,162. Correctly detected Vigilance seconds also fell, from 1,007 to 924 of 1,282. Fewer false positives raised Vigilance F1 from 0.270 to 0.387. Whether that tradeoff holds on other animals remains open.
- **Posture has a narrow advantage.** On the acceleration-only reference, relative posture raised seven-class Running detections from 8 to 11 out of 21 and Trotting detections from 19 to 20 out of 40. These two classes contributed about 95% of the net seven-class Macro F1 increase. Resting F1 barely changed, and Vigilance F1 rose by 0.002. Pooling the fast behaviors left a smaller gain.
- **Training with six labels has little advantage here.** For Motion with posture and no magnetometry, mapping seven-class predictions into six labels gave 0.7440 Macro F1. Training directly on the same six labels gave 0.7424. For standard Motion the corresponding results were 0.6948 vs 0.6908 with XGBoost and 0.6587 vs 0.6625 with Random Forest. Both approaches should be evaluated on the same mapped outcomes.
- **The learner ranking depends on settings.** Two additional timing trials on the same Motion features used 80% of the features per Random Forest split. They scored 0.5993 and 0.6926, slightly ahead of fixed XGBoost on both tasks. The faster square-root default scored 0.5481 and 0.6625, behind XGBoost on both. The two 80% fits are outside the 20-fit plan and the selection rule. Hold the feature set fixed and tune both learners inside the animal splits before interpreting the difference.

## Why the rule selected this pair

The policy averages the two within-task Macro F1 changes relative to Motion with the same sensor inputs. Posture without magnetometry gained 0.0158 on average. Posture with magnetometry gained 0.0136 and gait gained 0.0061. Combining posture and gait lost 0.0073 on the seven-label task, exceeding the allowed loss of 0.005. See [the scheduling policy](quick-workbench.md#how-automatic-selection-works).

The no-magnetometer posture hypothesis was added after inspecting errors on this animal. The same animal contributed to earlier development decisions. Selection is exploratory. The next analysis should report all animal-level differences and prespecified comparisons even if the learner order reverses. There is no independent-animal confidence interval or significance test for this one-animal screen.

## Data and computation

- The revised continuous CSV from 15 recordings has SHA-256 `e9e1a8f8e892338e3827b7988316f4bd0e2f09df02386e715e8bda130de0d498`. Its 3,392,375 sensor rows produced 103,135 eligible one-second targets. DT1–DT4 and DT6–DT7 provided 74,778 for training. DT5 provided 28,357 for testing.
- DT5 was closest to the mean behavior proportions of the other six animals with total variation distance 0.2763. DT7 was second at 0.3050. Proportions use modeled annotation duration before applying target purity. Sensor calibration and recording conditions may differ even for similar behavior proportions.
- DT5 had 6,116 Foraging, 14,655 Resting, 21 Running, 4,423 Sleeping, 40 Trotting, 1,282 Vigilance and 1,820 Walking targets. Pooling Running and Trotting preserved all target positions.
- This numerical screen used the Studio feature extractor, fit and prediction routines outside the desktop queue. Features were cached by recording, checked for signal isolation and subset in feature-definition order. All fits shared the same eligible target rows. Ordered observed labels were checked across all models within each task and after pooling.
- The screen used seed 42, the [fixed learner settings](../validation_studio/screening.py), XGBoost CPU 3.4.1 and scikit-learn 1.8.0. Neither class weights nor extra alignments were used. Reproduction in Studio can differ slightly with input order, parallelism or package versions. No raw test predictions, fitted models or personal workspace paths are in this report.
