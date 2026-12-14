# Analyse your recordings in Deer Studio

The browser app runs locally. Start with [installation](install.md) and [recording import](recordings.md). For model choice and the results on seven deer, see [full cross-validation](full-cv.md).

## Apply a model

1. Open **Inference**. Choose **Files or folder**. Import one recording or a whole folder and inspect the animal, clock, source rate, sensor axes and derived VeDBA. Match the units, collar placement and orientation used to train the model. Use a relative-posture model if any recording lacks a complete magnetometer triplet.
2. Choose six classes for a combined **Fast locomotion** category or seven to separate Running and Trotting. A local model uses the label set and sensors saved by its training job.
3. Choose **Run inference**. Check the time series, changes in behaviour and confidence before exporting. The model assigns a known class to every complete window. An unfamiliar behaviour can still receive a high probability.
4. Optionally set a confidence threshold. If the largest class probability falls below it, the displayed label becomes **Uncertain**. The original prediction and every class probability remain available. This is a review aid. Check calibration on local annotations before using a threshold as evidence of reliability.

With several recordings, select a session above the activity timeline. The time budget below it covers that session. The trace shows sampled values at the VeDBA peaks and troughs of short display intervals. Use the prepared CSV for the complete signal. The bout table and coloured strip show at most 300 bouts in the selected session. The budget includes all bouts for that session. The CSVs cover the full run.

**Bouts** join consecutive prediction windows with the same displayed label within one animal and recording range. Gaps, range boundaries and label changes start new bouts. Start times are inclusive and end times exclusive. Confidence is the arithmetic mean of the largest class probability in each second. These bouts describe the classifier output. They do not establish independent biological events.

## Train on your own animals

All selected files contribute to a single training set. The app extracts features in batches, then combines the eligible windows before it assigns animal folds or fits the model. Assign the same biological ID to every deployment of one animal. A reused recorder can represent several animals. Split its recordings by the source rows belonging to each individual. Avoid overlapping ranges and duplicated exports. Keep unlabelled periods as signal context where available. A single file or animal can train a model, but cannot provide an independent animal holdout.

In **Training**, select **Train from scratch**. Use 2–32 distinct behaviours. Labels are case-sensitive after trimming. Blank labels, 0, Other, Not labelled and Unlabelled provide context only. The name Uncertain is reserved. A target second must be complete and consistently labelled. Check class counts after this filter, especially for short behaviours.

Use **Hold out each animal once** for 2–100 animals with eligible windows. Each fold trains on all remaining animals and must have at least two training classes. A class seen only in the held-out animal gets zero predicted probability in that fold. Review warnings and `folds.csv`. The app reports scores on the held-out windows, then fits a separate deployment model to all eligible windows. With validation disabled it produces the final model without performance claims.

The desktop workflow uses fixed XGBoost settings for every fold, starting with 80 boosting rounds, depth 5, learning rate 0.1 and seed 42. Change the settings before a run. Repeatedly choosing settings from the same evaluation results introduces selection bias. For nested tuning use the linked Validation Studio workflow. The published full CV results describe that study procedure and cannot be transferred directly to your dataset.

### Continue a fit

Choose **Fine-tune a model** to append boosting rounds to a copy of a completed local or bundled model. Supply matching sensors and include every original class with identical spelling. Six-class study models pool Running and Trotting as Fast locomotion, including during continuation. Training from scratch preserves the supplied categories.

Continuation keeps the original feature order, class mapping, imputation medians and trees. The new rounds use the specified depth and learning rate. Start with few rounds and a low rate, and reserve new animals for an independent comparison. Existing trees may already have seen the animals you import, so fine-tuning produces no validation scores. For a new behaviour taxonomy, train from scratch.

## What happens to the clock and features

- For each continuous recording near the reference rate (9–11 Hz), Studio preserves measured times. For example, 10.4 Hz stays at 10.4 Hz on average. More distant rates are converted during [import](recordings.md). A reconstructed or resampled clock is an approximation.
- Each segment starts its own one-second grid. The app uses observed elapsed intervals and the median within-segment interval for the last sample. A gap over 150 ms on the prepared clock starts another segment. An incomplete final second produces no prediction. Counts in `predictions.csv` can vary across seconds.
- Filtering, signal context and features stay within each animal, session and selected range. The extractor applies a five-sample quadratic Savitzky–Golay filter, estimates static acceleration with a centred two-second mean and computes VeDBA as the length of the remaining three-axis acceleration vector. It recomputes this for each range even when DDMT includes VeDBA. Centred context up to 30 seconds requires future observations, so these are offline predictions.
- Training with magnetometry uses motion features. Without magnetometry it also uses relative posture. Each fitted model stores its exact schema. Undefined derived features, such as skewness of a constant signal, use the training partition’s median. Entirely undefined columns in that partition are dropped. Raw axes must be finite. Inference ignores any supplied behaviour labels.

## Explore the scores

![Evaluation screen showing held-out predictions, uncertainty intervals, precision–recall and permutation importance](images/deer-evaluation.png)

Select a study comparison or a completed local validation in **Evaluation**. Use the sensor and class definitions to identify the task. The horizontal axis of a precision–recall curve shows how many observed positives were recovered. The vertical axis shows how often a predicted positive was right. Use average precision in the class table to compare full curves for the same class on the same data.

## Read the exports

| File | Contents |
| --- | --- |
| `predictions.csv` | Inference or held-out predictions for complete seconds, input sample count, raw prediction, displayed label, confidence and numbered probability columns. |
| `bouts.csv` | All predicted bouts, including those beyond the 300-bout result preview. |
| `time_budgets.csv` | Predicted seconds, bout counts and fraction of eligible predictions per animal and displayed label across sessions. |
| `reference_time_budgets.csv` | Training reference seconds and fractions by animal and class. |
| `skipped.csv` | Sections without a complete eligible window, when present. For training, check labels on those sections. |
| `analysis.json` | Probability column map, software versions, device, warnings, timing and extraction diagnostics. |
| `features.csv.gz`, `feature_definitions.csv` | Compressed features before imputation and the definitions for this run. Empty numeric cells indicate undefined features. |
| `performance.json`, `folds.csv` | Held-out summary, class support, confusion matrix and per-animal results when validation ran. |
| `precision_recall.csv` | One-versus-rest precision and recall at each distinct held-out score threshold. The endpoint has no threshold. The browser displays a reduced set of points. |
| `gain.csv` | Mean split gain by feature in the final fit. This measures tree split improvement. Study evaluation uses a different importance measure based on held-out permutation. |
| `model.ubj`, `model.json` | Native XGBoost fit and companion preprocessing metadata. Keep them together. The app reuses completed local jobs and bundled fits. |
| `provenance.json`, `console.log` | Browser job settings, input hashes, source ranges and execution messages. Review identifiers before sharing. |

Overall accuracy is the fraction of correctly classified held-out seconds. Macro F1 averages class-specific F1 for classes present in the reference labels. Pooled metrics combine all held-out predictions. Long recordings have more influence on these estimates than short ones. Compare the animal rows separately. The confidence threshold affects the displayed labels and bouts only. Validation metrics always use the highest-probability class, including low-confidence seconds.

## Resource use

The desktop engine accepts up to 50 million prepared samples, 2,048 selected ranges and 20,000 segments in one analysis. Feature extraction works in batches of about 200,000 samples with 18 seconds of signal context on each available side of an internal cut. Predictions, features and bouts are written incrementally. A bout that continues across two internal batches is counted once. [Recording boundaries and resampling](recordings.md#oversized-recordings) affect the available context.

A joint fit requires memory for all labelled windows. The limit is one million labelled seconds. The engine estimates memory before extraction and fitting, and stops if the estimate exceeds 75% of available RAM or disk headroom is insufficient. Leave room for the operating system and other jobs.

**Whole-folder check.** Selecting the 15 original TXT files in one 565 MiB folder yielded 3,392,375 sensor samples. Six-class Motion on CPU took about 129 s after preparation, including exports. Its 24 batches produced 326,548 complete prediction seconds and 16,845 bouts across 15 sessions. A separate fixed-setting training check on a Tesla V100 used 80 rounds, depth 5 and both sensors. It took about 75 s to evaluate seven animal folds and fit the combined model on 103,135 labelled seconds. These desktop checks measure resource use. The [paper metrics](full-cv.md) come from nested model selection.

An illustrative check on Linux used 64-bit Python 3.12, XGBoost 3.0.5, up to eight CPU threads on Intel Xeon Gold 6152 and a Tesla V100 32 GB. It loaded the bundled TXT, applied Motion with six classes at threshold zero and wrote the analysis exports. The 46,748 native samples averaged 9.843 Hz. Of 4,749 complete seconds, 4,004 contained ten samples and 745 contained nine. Both runs returned the same 4,749 top labels and 287 bouts. The largest difference in class probability was below 0.00000012.

| Run | Elapsed time | Peak process RAM | Export size |
| --- | ---: | ---: | ---: |
| CPU | 2.8 s | 349 MiB | 7.3 MiB |
| CUDA including device checks | 6.1 s | 494 MiB | 7.3 MiB |

These single runs used different Python dependency environments, excluded browser and server startup, and measured the main analysis process only. CUDA memory and child-process RAM are separate. The example checks reproducibility of inference and gives a scale for local tests. It provides no estimate of performance on unseen animals.
