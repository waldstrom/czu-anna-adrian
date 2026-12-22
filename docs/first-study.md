# Your first study in Deer Studio

[Startup](install.md) · [File formats](recordings.md) · [Analysis and exports](field-engine.md) · [Study evidence](full-cv.md)

## 1. Check that predictions work

Choose **Apply model**. Leave the DT1 sample selected with the six-class Motion model, calculated VeDBA and confidence threshold zero. Choose **Run inference**. A successful run returns 4,749 one-second predictions. Adjacent seconds with identical displayed behaviour form 287 bouts.

Open **Observed vs predicted**. For the entire example, 2,376 seconds have usable labels, 2,371 have annotation gaps and two straddle a transition. Drag over the activity trace and choose **Visible time range** to see how the counts change. A zoom changes your view. The saved full-recording predictions remain available.

This sample came from one of the training animals. To see independent predictions, choose **Paper Example**, select six-class Motion and find `032_DT1_3.txt`. Its held-out results illustrate how strongly transfer can vary [between animals](full-cv.md#a-recording-where-the-model-struggled).

## 2. Run a small training exercise

In a new training workspace, choose **Try synthetic data**. Deer Studio creates seven simulated individuals with two sessions each. Leave **Hold out each animal once** enabled, choose CPU and keep 80 rounds, depth 5 and learning rate 0.1. Leave magnetic axes unchecked. Choose **Start training**.

The console should report seven animal folds and a final fit on 924 labelled seconds. In **Evaluation**, check the number of animals, class counts and held-out confusion matrix. In **Inference**, select your saved fit to see how a custom model is applied. Keep simulated and observed data separate.

### CPU practice run

One Linux check of this example used CPython 3.12, XGBoost 3.0.5 and two CPU threads on an AMD EPYC 9V45 host. Reading 10,080 synthetic rows, computing features, evaluating seven holdouts, fitting the final model and writing results took about 3.9 seconds. Peak process memory was about 221 MiB. The check ran the analysis engine directly. It excluded dependency installation, demo generation, web serving and display. Use this as a scale reference for the exercise. The scores have no scientific interpretation.

For real deployments, **Setup & hardware → Run benchmark** times a larger fit and separates preparation, features, prediction and export costs. The estimate for recording hours covers the CPU prediction workflow after preparation. It cannot forecast validation across a different number of animals. [How the benchmark works](field-engine.md#workflow-benchmark)

## 3. Check a real recording

Copy a few consecutive minutes from a representative deployment, including known activity and rest. Keep the original header. Choose **Files or folder** and check the mapping before import.

| What to inspect | A useful check | If it looks wrong |
| --- | --- | --- |
| Acceleration | Three original axes in g. A stationary interval should have a vector magnitude near 1 g. | Check for milligravity units, axis swaps, clipping and already smoothed columns. Convert a copy and import again. |
| Magnetometry | All three axes, calibrated consistently with the training data. | Use Relative posture or retrain with your sensors. Avoid placeholder zeroes. |
| Clock | Compare first and last times, sample count, rate and gaps with the logger export. | Check date format, offsets, resets and row order in the [timing audit](recordings.md#how-studio-handles-sampling). |
| Identity | Every file from one animal carries one stable ID. | Split row ranges where a collar changed animals. Keep leading zeros in IDs. |
| Annotations | Reference labels line up with known events on the trace. | Align clocks and check [interval boundaries](recordings.md#separate-observations). Leave unobserved periods blank. |

Apply a pre-trained model if the sensors and behaviour definitions match. Examine a few bouts and compare them to observations before scaling to a folder. A high model probability alone cannot establish accuracy on a new collar, site or population.

## 4. Train and test on your animals

1. Assign consistent animal IDs and select **Train a new model**. Import labelled files or attach one observation CSV covering the selection. Aim for examples of every behaviour in several individuals. Only complete seconds with consistent reference labels enter training.
2. Keep **Hold out each animal once** enabled with two or more individuals. Every training partition must contain at least two behaviours. Look in `folds.csv` for classes absent from a training fold. A one-animal fit requires disabling holdouts and arranging an independent test.
3. Check the confusion matrix, class support and per-animal scores. Look for behaviour pairs with frequent mistakes. Compare accuracy with macro F1 and review the amount of unscored time.
4. If you change the settings after reading these results, reserve fresh animals for the final estimate. Use **Evaluation → Test this model** with their recordings and labels. A later fit that continues training from an existing model can retain information about earlier animals.
5. For a long deployment, import a short interval first. If its traces and outputs pass inspection, use **Review batch** to run one recording at a time. Save [the outputs](field-engine.md#read-the-exports) with the model and the settings that produced them.

## What to report

Report biological individuals and recordings separately. Include collar placement, sensor units, native sampling and resampling, annotation protocol, behaviour definitions, class support, split unit, model settings, confidence exclusions and observation coverage. Distinguish held-out predictions from results of the final fit. State whether scores pool windows or average across animals. Use the [citation metadata](../CITATION.cff) with your software version.
