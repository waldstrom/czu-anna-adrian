# Paper comparisons in Deer Validation Studio

From Deer Studio open **Validation Studio**. The workbench discovers the [15 original recordings and workbook](../example_data/README.md) in the project automatically. Read the [completed FULL results](full-cv.md) without rerunning any fits.

Choose **Run paper comparisons** for the current continuous recordings. The main action creates a frozen analysis plan. It attempts every quick screen before starting expensive tuning. The launcher runs the queue locally while the tab is closed. Keep the host awake.

## Recovering an earlier Windows run

A previous release wrote Windows separators in final inventories while the workbench checked for forward slashes. This could produce `ValueError: Numerical phase finished without its required auditable artifacts.` after the last outer fold.

1. Pause the existing queue and let the active fold finish. Stop the old launcher before updating. Leave the run folder and registered input in their existing locations. The Windows launcher defaults to the `.validation_studio` directory beside the launcher. When testing a separate checkout, pass the original directory as an absolute path using `launch_validation_studio.bat --data-dir "D:\path\to\original\.validation_studio"`. Replace the example path with the location of the existing workspace.
2. Restart Studio using the same workspace. Select the earlier run. **Recover saved CV** is available when Studio finds an unsealed export and checkpoint evidence.
3. Choose the action for each affected stage. Studio checks the original plan, source digest, software fingerprint, configuration, fold splits, model hashes and the correspondence between saved fold predictions and the final CSV. It normalizes separators in memory, seals the inventory and regenerates the reports. This path never loads a fitted model or trains a new one.
4. A missing or altered file blocks recovery. Keep the source and checkpoints for inspection. Partial analyses remain available. Finish missing folds with compatible original code or start a separate run on the new design. Recovery does not fabricate a deployment fit for an earlier run.

An ordinary restart reuses compatible verified phases. The run plan records input and source fingerprints, software versions, trial budget and model settings. Scheduling controls and author notes have their own history.

## Holdout selection

For each animal, divide its annotated seconds in each of the seven modeled behaviors by its total modeled seconds. Exclude unlabelled context. Compute half the sum of absolute differences between these proportions and the arithmetic mean proportions of the other animals. This total variation distance ranges from 0 to 1. Each animal has equal weight, independent of recording length. Choose the closest eligible individual before fitting. Predictive scores do not enter this calculation.

The default is one test animal. If the analyst requests two or three, minimize the sum of individual distances. Each candidate must leave at least two animals and all observed behavior labels in training. Reduce the requested count if necessary. Break ties by greater class coverage, more labelled time and then stable animal ID. The frozen ranking includes every animal with positive modeled support. Raw annotation support may exceed pure one-second support. An animal can have typical behavior proportions and atypical sensor measurements.

For revised CSV SHA-256 `e9e1a8f8e892338e3827b7988316f4bd0e2f09df02386e715e8bda130de0d498`, the closest is DT5 (0.27628), followed by DT7 (0.30501). The raw source retains all 3,392,375 rows. DT5 supplies 28,357 of the 103,135 eligible target seconds. The [DT5 screening results](paper-screen-dt5.md) give the observed differences, class support and selection decision for this input.

## What is compared

Each row is fitted twice. Seven labels retain separate Running and Trotting, while six labels combine them into Fast locomotion. The original seven-label purity check precedes pooling. Each row uses the same one-second centers, with centered context available for offline inference.

| Experiment | Candidate features | Matched comparison | Scheduling |
| --- | ---: | --- | --- |
| Local | 49 | One-second reference | Planned |
| Multitemporal context | 104 | Add 3, 10 and 30 s neighborhoods to Local | Planned |
| Motion, XGBoost | 140 | Add filtered motion to Context | Planned |
| Motion, Random Forest | 140 | Change learner on the same Motion features | Planned |
| Shorter context | 120 | Omit 30 s summaries and their dependent contrasts from Motion | Planned |
| Without magnetometry | 99 | Remove magnetic inputs at every scale from Motion | Planned |
| Relative posture | 148 | Add sensor direction and stability to Motion | Exploratory |
| Gait | 150 | Add short raw peaks and rhythm to Motion | Exploratory |
| Both additions | 158 | Add both groups to Motion | Exploratory |
| Relative posture without magnetometry | 107 | Add posture to Motion with magnetometry removed | Exploratory |

VeDBA is derived from the recorded acceleration inside each permitted signal segment. An externally supplied VeDBA column is unnecessary. The [feature reference](feature-hypotheses.md) describes the hypotheses and the time scales. The original weight, offset and raw-motion sensitivities remain optional. The older within-animal block checks use a fixed block split for screening. They answer a different question and stay outside the paper table.

## How automatic selection works

The 20 fixed-parameter fits use no inner tuning. For screening, Random Forest considers the square root of the feature count per split and uses 200 trees. Full tuning has its own search space. Automatic selection applies to the four optional additions above. Studio verifies the quick results and matches the original animal, recording, sensor row span, time interval, label and split before calculating XGBoost differences. With both tasks selected, each variant must have a matched quick comparison against Motion with the same sensor inputs in both label spaces.

1. Take the candidate minus its sensor-matched Motion pooled Macro F1 within each task. Average the two gains with equal task weight. Never subtract the seven-class score from a six-class score.
2. Require an average gain of at least 0.005. Reject a variant that loses more than 0.005 Macro F1 or 0.01 accuracy in either task.
3. Among qualifying sets within 0.002 of the best mean gain, prefer fewer features, then larger mean gain, then stable ID. Advance that set on both tasks. If none qualifies, advance only the planned models.

These are practical scheduling thresholds. A single quick score does not establish significance or generalization. The interface and `selection.json` show the choices. Use **Run CV** for an override or disable selection before starting to run all selected stages. In a custom plan, an experiment explicitly requested without its Motion comparator runs as requested. If the comparator was planned but has no verifiable result, the optional fit stays available for manual CV. Pause, skip, order and assessment notes never change the frozen models. CV results are never used to select a feature set.

## The paper table

Open **View table** or download `paper/comparisons.csv` and `paper/comparisons.json`. The table shows every planned model, including unavailable or screening-only rows. Only completed, verified animal holdouts contribute scores. The default nested setup uses seven outer animals, three inner animal groups and 12 Optuna trials per learner and fold. Set the trial count before starting if a different budget is required.

The primary score is the equally weighted mean of animal Macro F1. An animal's score averages its observed classes. Pooled Macro F1, accuracy, multiclass MCC, class F1 and support help explain the differences. Pooled accuracy weights each eligible second equally. Cross-task scores answer different questions. The matched pooling check maps the seven-class decisions and observed labels to the same six labels as the direct six-class model.

The default report resamples complete animals 1,000 times, using the same draw on each side of a paired comparison. The 95% percentile intervals condition on the stored out-of-fold predictions. They omit variability from fitting new models and sampling other populations. The paired two-sided sign-flip sensitivity enumerates all animal signs under the sign-exchangeability assumption. Holm adjustment covers ten fixed contrasts across the two tasks. Missing planned comparisons keep their places. Exploratory selections receive effect estimates without significance stars.

With seven animals the smallest attainable two-sided exact p-value is 0.015625. The first Holm threshold is 0.05 / 10 = 0.005. Consequently even an effect in the same direction in all seven animals cannot pass that threshold. The table retains effect sizes, intervals and animal-level directions. Shared training sets and previous inspection of these animals further limit interpretation. The individual seconds are correlated and cannot serve as independent test replicates.

## Scientific controls and model preservation

A recording never supplies signal to another animal. The cache can reuse deterministic whole-animal features within one run after checking exact source membership and order. Imputation, missing-column decisions, any class weights, hyperparameters and models are learned within the appropriate training partition. Time-block splits and augmented training use separate extraction.

Each retained paper model receives a separate inner search and all-data fit after its outer scores are fixed. Its [inference archive](inference-bundles.md) contains trained models, preprocessing, feature order, label mapping, source and runtime checksums, required versions and a prediction command. Only load trusted archives. Independent evaluation on the intended application population is still needed before community deployment.
