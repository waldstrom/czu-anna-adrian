# Analyse your recordings in Deer Studio

The browser app runs locally. Start with [installation](install.md) and [recording import](recordings.md). For model choice and the results on seven deer, see [full cross-validation](full-cv.md).

Learn the controls with the [first study walkthrough](first-study.md). Hover or use Tab for tips, select a circled **i** for a section guide or open **Help** for the screen.

## Apply a model

1. Choose **Pre-trained → Apply model** or **Custom model → Inference**. Open **Files or folder**. Import a recording, a folder or [just a time interval](recordings.md#import-a-time-interval). Check the animal, clock, source rate and [column mappings](recordings.md#columns). Match the units, collar placement and orientation used to train the model. Use a relative-posture model if any recording lacks a complete magnetometer triplet.
2. Under **Choose recording dates**, check the [calendar and matching files](#time-explorer). Select **Continue to model settings**. Choose six classes for a combined **Fast locomotion** category or seven to separate Running and Trotting. A local model uses the label set and sensors saved by its training job.
3. Check **VeDBA for inference** and optionally set a confidence threshold. If the largest class probability falls below it, the displayed label becomes **Uncertain**. The original prediction and every class probability remain available. Check calibration on local annotations before using a threshold as evidence of reliability.
4. For one recording, choose **Run inference** or **Run interval**. For several, choose [**Review batch**](#batch-inference) for a result per file or **Run together** for one combined result. Check the time series and confidence before exporting. An unfamiliar behaviour can still receive a high probability.

### Choose the VeDBA signal

**Calculate new VeDBA (for compatibility with pre-trained models)** is the default. Training and continuation always use this calculation. **Use VeDBA from DDMT** requires an original VeDBA column in g with finite, non-negative values throughout the selected data. Check **Column mappings**. For [indexed imports](recordings.md#oversized-recordings), Studio checks the values during inference. A detected header alone cannot establish that the column is usable.

The DDMT choice changes the signal used for both local and contextual VeDBA predictors and the displayed trace. [Resampling](recordings.md#how-studio-handles-sampling) also applies to the supplied trace. Motion and posture features still need the original acceleration axes. Differences in preprocessing can affect predictions. Compare both settings on the same labelled interval before interpreting a change in behaviour.

### Time explorer

For the bundled example, choose **Explore by time**. After import, the calendar opens first. **Recorded time** estimates duration from continuous sessions, including one estimated final sample interval per session. Overlapping recordings count separately. Check the matching file names and number of recorded days before running a model.

Compare **Sample count** and **Embedded label coverage**, the fraction of samples with an embedded label. These use source rows for indexed files and prepared samples for fully prepared files. Separate observation CSVs do not contribute. When all files are fully prepared, you can also compare mean and peak VeDBA in g. The scale adjusts to the view.

For indexed files, **Preview VeDBA** opens a curve for the first 15 minutes of the selection or the whole selection if shorter. Choose mean or peak and zoom to inspect the signal. Studio reads only the preview interval, checks the chosen channels and uses the selected VeDBA source. Previews are limited to one hour, 200,000 source rows and 64 intersecting ranges. A wider view returns to sample counts. Previewing does not change the interval for the next model run.

- **Calendar** shows a month at a time. Select a day or jump to a date.
- **Daily rows** aligns up to 14 days in 15-minute bins. Drag across one or several rows to include an overnight interval.
- **Curve** adjusts the bin width as you zoom. Use +, − or Ctrl while scrolling. Drag across the curve and choose **Zoom to selection** for a closer look.

Under **Next inference**, check the start (inclusive) and end (exclusive) on the logger clock. Enter exact times, apply a preset or choose **Use view**. The interval applies to **all** selected recordings, including animals with overlapping dates. Use **Review data & ranges** to restrict the recordings first. **All dates** clears the time filter within the imported rows.

Inference intersects the dates with the selected original rows. Only complete one-second windows inside the interval produce predictions. A cut can change the grid origin and the context at the edges, so the result can differ from cropping a full run. To examine existing results without rerunning, choose **Inspect predictions** or **Inspect first matching session**. Choose **Use visible interval** in **Activity explorer** to copy a detailed view back to the time selection.

After inference, switch between **Input signals** and **Predictions**. Choose a session or combine them. Each prediction counts in the bin containing its start time. Overlapping sessions contribute separately, so predicted seconds can exceed elapsed time.

| Prediction measure | Interpretation in each bin |
|---|---|
| Dominant behaviour | Most frequent displayed label, breaking ties alphabetically. Colour intensity shows its share. The curve shows mean confidence above the behaviour band. |
| Behaviour share | Fraction of predicted seconds assigned the displayed label, including **Uncertain** when present. |
| Mean confidence | Mean of each second’s largest class probability. |
| Observation coverage | Fraction of predicted seconds with a [comparable observation](#compare-observations). |
| Disagreement rate | Fraction of comparable seconds where the raw top class differs from the observation. Grey means no comparison. |

**Bins CSV** downloads the non-empty bins in the displayed view. Input bins contain sample and label counts, with mean and peak VeDBA when available. Prediction bins include seconds by displayed label and counts for comparisons and disagreements. Changing the view leaves saved run files unchanged.

### Batch inference

1. In **Files or folder**, select two or more recordings. For text files the [import calendar](recordings.md#import-a-time-interval) opens automatically. Import the dates of interest or all files. Check **Import report** for skipped files.
2. On the recording calendar, check which files match the dates. Choose **All dates** for deployments on different dates. Set the model, threshold, device, VeDBA source and optional label file.
3. Open **Review batch**, check the matching files and deselect any to leave out. **Change dates** returns to the calendar. Choose **Start batch** for a separate run per file, including its selected parts in recording order.

Studio processes one file at a time. Keep the local server running. You can close the browser, reopen **Run history** and inspect completed results during the batch. **Pause after file** lets the active recording finish, even if it spans many blocks. **Resume** continues with the waiting files. **Cancel remaining** also lets the active file finish and keeps completed outputs. An open batch reserves the analysis slot even while paused.

After a server restart, unfinished work waits for **Resume**. Studio checks for a worker still finishing its recording. If the recording was interrupted before it could save a result, Studio starts that file from the beginning. Completed files keep their original run IDs.

If a recording fails, the queue records the reason and continues. Use **Show only failed files** to review errors. Once processing ends, **Retry** repeats one file and **Retry failed files** repeats all failures with the same settings. To change the interval, model or input, make a new selection.

**DDMT ZIP** and **CSVs ZIP** collect completed runs at download time. The first contains a bookmark CSV per session. The second contains predictions, bouts and time budgets for each recording. Each archive includes `manifest.json` with the source names, job IDs, file status and any omissions, including unsupported DDMT labels. Allow local disk space for the temporary ZIP.

### Reopen an inference run

Choose a completed run from **Inference history** above **Recording & model**. Each workspace lists its own runs, newest first. The date, source, model and short run ID distinguish repeated analyses. New runs also show the confidence threshold. Selection restores the recordings, ranges, time interval, VeDBA choice, labels, model settings and results without running the model again.

The history stays in your local Studio data directory across restarts. **All runs** also lists training jobs and interrupted or failed attempts. If you remove an import, opening a saved run still gives you its exports. Earlier inference runs with a complete bout table and summary can also produce DDMT files.

### Load predictions in DDMT

1. Under **Full run**, choose **DDMT ethogram CSV**. For multiple sessions, **DDMT ethograms ZIP** contains a separate CSV for each animal and continuous recording segment. Alternatively, select a session in **Activity explorer** and choose **DDMT · this recording** for that entire session.
2. Open the corresponding logger recording in DDMT. Check that the clocks match, including any time offset. Studio converts explicit offsets to UTC and keeps timezone-free timestamps unchanged. Recordings without dates use a synthetic clock beginning on 1 January 1970 and need time alignment.
3. In DDMT, choose **Bookmarks → Load bookmarks → Do action**, select the behaviour ethogram CSV file type and open the extracted CSV. Check the first bout against the original clock. For the DT1 example it starts on 14 March 2019 at 14:35:03.300.

The export uses the saved prediction threshold and the full `bouts.csv`. Zooming, filtering scores or paging through bouts leaves the file unchanged. The 14 code rows and event columns follow the [DDMT manual, chapter 6](https://github.com/DDMT-Software/DDMT/blob/main/DDMT%20User%20Manual%2002%20May%202024.pdf) and the [updated ethogram example](https://github.com/DDMT-Software/DDMT/blob/26883b5fed9254863d793f7f8994a88b746717d8/DDMT04112026.zip). The `decimal` column holds the fraction of the start second. Duration is in seconds and `events width` is zero. Gaps remain empty.

Study labels keep their original codes 1–8. Studio assigns **9** to **Fast locomotion** and **10** to **Uncertain** when present. A pooled prediction cannot distinguish Running from Trotting. Custom labels use free slots, preserving numeric event IDs from 1 to 14 where available. Check the mapping at the top of the CSV. If more than 14 labels occur in a run, Studio offers the ordinary CSVs and explains the DDMT limit.

### Activity explorer

The first available batch appears while later sections are processing. **Follow latest** switches to newly available recordings. Select a recording or zoom to stay with a particular interval. Predictions are provisional until completion. A bout can continue into the next batch. This is offline processing of recorded data.

- Choose VeDBA or an acceleration axis. Drag over a time interval, use the zoom buttons or hold Ctrl while scrolling. Use the slider or arrows to move in time. Double-click or choose **Full** to reset. With keyboard focus on the plot use +, −, left, right and Home.
- Signal values are sampled for display at several levels of detail. Zooming queries measured points near the selection. Every bout remains accessible regardless of the number drawn. Wide views summarise multiple seconds per bin. Grey blocks signal changes within the bin. Zoom in to resolve single seconds. Hatching marks missing coverage. Red ticks mark disagreements with the model’s highest-probability class where both behaviours are resolved.
- **Behaviour bouts** lists bouts overlapping the current view and preserves their complete durations. Choose a behaviour and 100, 300, 1,000, 2,500 or 5,000 rows per page. Select any start time to zoom to that bout. The time budget covers the complete session. The startup example and older saved jobs use a sampled preview. Run inference again to create the full index.

![Zoomed sensor data, observed label gaps and predicted bouts with scores for the visible interval](images/deer-explorer.png)

**Bouts** join consecutive prediction windows with the same displayed label within one animal and recording range. Gaps, range boundaries and label changes start new bouts. Start times are inclusive and end times exclusive. Confidence is the arithmetic mean of the largest class probability in each second. These bouts describe the classifier output. They do not establish independent biological events.

## Compare observations

**Inference** uses any embedded behaviour column automatically. Use [Add label CSV](recordings.md#separate-observations) for a separate field log. Labels are aligned after prediction. The model sees the same sensor data and makes predictions during gaps. Missing labels never count as a behaviour or an error.

A one-second prediction is comparable only when one recognised label covers the entire second. Each annotation on a sensor sample extends up to the next sample. A preceding sample on a jittered clock can cover part of the next second. A gap takes priority over a transition. The six-class study models combine Running and Trotting after screening for changes. Unknown labels are reported for correction. The demo DT1 file yields 4,749 prediction windows, including 2,376 comparable seconds, 2,371 gaps and two transitions.

Choose **All animals**, the current animal, the current recording or **Visible time range**. The last option follows zoom and pan. A window overlapping either edge counts once in full. The **Minimum confidence** slider filters comparable seconds without changing saved predictions or bouts. Review the number of excluded seconds alongside accuracy. A higher threshold can increase apparent performance while leaving fewer usable predictions. The matrix can show counts or row percentages. **Scores JSON** records the selection, threshold, exclusions, matrix and per-class and per-animal results.

**Training overlap** flags a shared source checksum or animal ID in the available training history. Identical files may contain different selected ranges. Reused IDs and renamed animals require manual checking. A missing warning cannot establish independence. Packaged study fits used all seven original animals. For their independent results, use [Paper Example](full-cv.md).

## Train on your own animals

All selected files contribute to a single training set. The app extracts features in batches, then combines the eligible windows before it assigns animal folds or fits the model. Assign the same biological ID to every deployment of one animal. A reused recorder can represent several animals. Split its recordings by the source rows belonging to each individual. Avoid overlapping ranges and duplicated exports. Keep unlabelled periods as signal context where available. A single file or animal can train a model, but cannot provide an independent animal holdout.

Choose **Open training** and select **Train a new model**. This workspace has its own recordings, labels and results. To explore the controls, select **Try synthetic data**. This generates seven simulated individuals with two sessions each. Clear the selection before working on research data. Use 2–32 distinct behaviours. Labels are case-sensitive after trimming. Blank labels, 0, Other, Not labelled and Unlabelled provide context only. The name Uncertain is reserved. A target second must be complete and consistently labelled. Check class counts after this filter, especially for short behaviours.

Use **Hold out each animal once** for 2–100 animals with eligible windows. Each fold trains on all remaining animals and must have at least two training classes. A class seen only in the held-out animal gets zero predicted probability in that fold. Review warnings and `folds.csv`. The app reports scores on the held-out windows, then fits a separate deployment model to all eligible windows. With validation disabled it produces the final model without performance claims.

The desktop workflow uses fixed XGBoost settings for every fold, starting with 80 boosting rounds, depth 5, learning rate 0.1 and seed 42. Change the settings before a run. Repeatedly choosing settings from the same evaluation results introduces selection bias. Reserve independent animals when choosing settings. The [original nested study](full-cv.md#reproduce-the-evidence) used a separate tuning protocol. A local fit uses the settings you selected here.

### Continue a fit

Choose **Continue a local model** to append boosting rounds to a copy of a completed local model. The study models are read only. Supply matching sensors and include every original class with identical spelling. Training from scratch preserves the supplied categories.

Continuation keeps the original feature order, class mapping, imputation medians and trees. The new rounds use the specified depth and learning rate. Start with few rounds and a low rate, and reserve new animals for an independent comparison. Existing trees may already have seen the animals you import, so fine-tuning produces no validation scores. For a new behaviour taxonomy, train from scratch.

## What happens to the clock and features

- For each continuous recording near the reference rate (9–11 Hz), Studio preserves measured times. For example, 10.4 Hz stays at 10.4 Hz on average. More distant rates are converted during [import](recordings.md). A reconstructed or resampled clock is an approximation.
- Each segment starts its own one-second grid. The app uses observed elapsed intervals and the median within-segment interval for the last sample. A gap over 150 ms on the prepared clock starts another segment. An incomplete final second produces no prediction. Counts in `predictions.csv` can vary across seconds.
- Filtering, signal context and features stay within each animal, session and selected range. For calculated VeDBA the extractor applies a five-sample quadratic Savitzky–Golay filter, estimates static acceleration with a centred two-second mean and computes the length of the remaining three-axis acceleration vector. Centred context up to 30 seconds requires future observations, so these are offline predictions.
- Training with magnetometry uses motion features. Without magnetometry it also uses relative posture. Each fitted model stores its exact schema. Undefined derived features, such as skewness of a constant signal, use the training partition’s median. Entirely undefined columns in that partition are dropped. Raw axes must be finite. Inference uses annotations only after generating the predictions.

For the exact inputs used by the packaged fits, see the [140 Motion predictors](continuous-context-feature-definitions.csv) and [107 Relative posture predictors](posture-feature-definitions.csv). The run-specific dictionary travels with each fit as `feature_definitions.csv`.

## Explore the scores

**Evaluation** lists local training runs and labelled inference with local models. Select a validated training run to inspect its out-of-fold predictions. A coloured band marks a held-out target. Both rows remain empty where no test window was eligible. Time coverage compares scored windows to complete recording seconds within sessions that have test predictions. Entirely skipped sections appear separately. The full PR curves, final-fit gain and fold table below the explorer retain the original validation population.

![Local evaluation of seven synthetic individuals for practice only](images/deer-evaluation.png)

This illustration shows the practice run with seven synthetic individuals. For held-out results from the seven real study animals, open **Paper Example → PR curves & importance**.

Select **Test this model** to load a fresh selection of animals, attach their observations if needed and run inference. This also works with fine-tuned models and fits trained without validation. The result is a label comparison. It remains distinct from a held-out training fold.

The horizontal axis of a precision–recall curve shows how many observed positives were recovered. The vertical axis shows how often a predicted positive was right. Use average precision in the class table to compare full curves for the same class on the same data.

## Read the exports

**Visible seconds** exports the exact windows in the selected time range with observation status and raw predictions. **Scores JSON** saves that comparison when **Visible time range** is selected. **Export results** groups files for the complete run. Those files retain the run settings even after changing display filters.

![Result downloads grouped by the scientific question they answer](images/deer-downloads.png)

| File | Contents |
| --- | --- |
| `ddmt-*.csv`, `ddmt-*.zip` | DDMT ethograms generated from saved inference bouts on download. Each CSV covers one session. |
| `predictions.csv` | Inference or held-out predictions for complete seconds, input sample count, raw prediction, displayed label, confidence and numbered probability columns. |
| `bouts.csv` | Every predicted bout across the complete run. |
| `observed_predictions.csv` | Inference seconds with observed class, status (`matched`, `gap`, `mixed`, `unknown`), raw prediction, confidence and displayed label. Matched means the reference can be compared, even for an incorrect prediction. |
| `comparison.json`, `confusion.csv`, `class_scores.csv` | Overall agreement, exclusions, confusion counts, support, precision, recall and F1 at the run threshold. |
| `labels.csv` | Copy of the attached field log, if supplied. |
| `time_budgets.csv` | Predicted seconds, bout counts and fraction of eligible predictions per animal and displayed label across sessions. |
| `reference_time_budgets.csv` | Training reference seconds and fractions by animal and class. |
| `skipped.csv` | Sections without a complete eligible window, when present. For training, check labels on those sections. |
| `analysis.json` | VeDBA source, requested time interval when set (epoch milliseconds), probability column map, software versions, device, warnings, timing and extraction diagnostics. |
| `features.csv.gz`, `feature_definitions.csv` | Compressed features before imputation and the definitions for this run. Empty numeric cells indicate undefined features. |
| `performance.json`, `folds.csv` | Held-out summary, class support, confusion matrix and per-animal results when validation ran. |
| `precision_recall.csv` | One-versus-rest precision and recall at each distinct held-out score threshold. The endpoint has no threshold. The browser displays a reduced set of points. |
| `gain.csv` | Mean split gain by feature in the final fit. This measures tree split improvement. Study evaluation uses a different importance measure based on held-out permutation. |
| `model.ubj`, `model.json` | Native XGBoost fit and companion preprocessing metadata. Keep them together. The app reuses completed local jobs and bundled fits. |
| `provenance.json`, `console.log` | Browser job settings, input hashes, source ranges and execution messages. Review identifiers before sharing. |

Overall accuracy is the fraction of correctly classified held-out seconds. Macro F1 averages class-specific F1 for classes present in the reference labels. Pooled metrics combine all held-out predictions. Long recordings have more influence on these estimates than short ones. Compare the animal rows separately. Saved validation scores use the highest-probability class across all eligible held-out predictions. Inference agreement at a chosen confidence threshold uses comparable seconds meeting that threshold. Coverage reports how many predictions contributed.

## Workflow benchmark

Open **Setup & hardware → Run benchmark** when no analysis, import or batch is active. Use **Stop benchmark** to end the test early. The test has a five-minute timeout and creates no saved models or inference history entries. **Results JSON** includes workload settings and timings.

Studio checks `example_data/revision-dataset/032_DT1_3.txt` against `example_data/archive.json`. If Windows line endings or a UTF-8 byte order mark changed the file, the benchmark uses a temporary copy only when it reproduces the original SHA-256. The JSON field `workload.source_normalized` records this step. Studio leaves the original file untouched. Paper imports and downloads still require the original bytes.

If a checksum error persists, keep any edits separately and restore the TXT from the same project ZIP as the manifest. A failed or cancelled benchmark keeps the previous hardware status. Skipped CUDA rows mean the benchmark did not test the GPU.

| Test | What is measured |
|---|---|
| Data preparation | Import 46,748 DT1 sensor samples, compute VeDBA and write the clock index, Parquet and compressed CSV. |
| Feature extraction | Build 4,749 one-second windows with motion and temporal context. |
| Model inference | Score 82,307 windows with six-class Motion. The reported time is the median of three passes after warm-up, including imputation and matrix transfer. |
| Apply model | Run the CPU workflow from the prepared DT1 table through feature extraction, scoring, the activity index and exports. |
| Model training | Fit six-class XGBoost on 82,307 windows for 200 rounds at depth 5, without validation. |

The inference and training tests also run on CUDA when available. They reuse DT1 feature rows sampled with replacement. Training labels are drawn from Motion probabilities. These timings measure speed only.

Enter **Recording hours** for a linear estimate based on the CPU **Apply model** test. This already includes extraction and scoring. Import time is separate. Storage, gaps, input format and the number of files affect actual runtimes.

## Resource use

One analysis accepts up to 2,048 selected ranges and 20,000 segments. A batch can span 65,536 ranges with the analysis limits applied per file. Training combines eligible windows in memory and has a 50 million prepared-sample cap. Inference checks disk space for exports and RAM for a single part.

For [indexed text recordings](recordings.md#oversized-recordings), Studio prepares the selected sensor rows as each part is needed. Inference starts with about 5,000 prepared samples and continues in batches of up to 40,000. Training uses batches of up to 200,000. The extractor retains 18 seconds of signal context on each available side of an internal cut. Studio writes predictions, features and bouts incrementally. A bout that continues across two internal batches is counted once.

A joint fit requires memory for all labelled windows. The limit is one million labelled seconds. The engine estimates memory before extraction and fitting, and stops if the estimate exceeds 75% of available RAM or disk headroom is insufficient. Leave room for the operating system and other jobs.

The local activity index stores sensor summaries and prediction windows on disk. For a job with two million synthetic samples and 200,000 alternating bouts, the index occupied about 81 MB. Actual use depends on the signals and labels.

**Earlier v2.1 whole-folder check.** Selecting the 15 original TXT files in one 565 MiB folder yielded 3,392,375 sensor samples. Six-class Motion on CPU took about 129 s after preparation, including exports. Its 24 batches produced 326,548 complete prediction seconds and 16,845 bouts across 15 sessions. A separate fixed-setting training check on a Tesla V100 used 80 rounds, depth 5 and both sensors. It took about 75 s to evaluate seven animal folds and fit the combined model on 103,135 labelled seconds. These desktop checks measure resource use. The [paper metrics](full-cv.md) come from nested model selection.

An illustrative check on Linux used 64-bit Python 3.12, XGBoost 3.0.5, up to eight CPU threads on Intel Xeon Gold 6152 and a Tesla V100 32 GB. It loaded the bundled TXT, applied Motion with six classes at threshold zero and wrote the analysis exports. The 46,748 native samples averaged 9.843 Hz. Of 4,749 complete seconds, 4,004 contained ten samples and 745 contained nine. Both runs returned the same 4,749 top labels and 287 bouts. The largest difference in class probability was below 0.00000012.

| Run | Elapsed time | Peak process RAM | Export size |
| --- | ---: | ---: | ---: |
| CPU | 2.8 s | 349 MiB | 7.3 MiB |
| CUDA including device checks | 6.1 s | 494 MiB | 7.3 MiB |

These single runs used different Python dependency environments, excluded browser and server startup, and measured the main analysis process only. CUDA memory and child-process RAM are separate. The example checks reproducibility of inference and gives a scale for local tests. It provides no estimate of performance on unseen animals.
