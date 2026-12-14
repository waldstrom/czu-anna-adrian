# Deer Studio · v2.0.0

Apply red deer behaviour models to collar recordings, train a classifier for your own animals and inspect the evidence behind each prediction. The app runs in a local browser on Windows, Linux and macOS. Recordings and model fits stay on your computer.

[Install](docs/install.md) · [Prepare recordings](docs/recordings.md) · [Train and predict](docs/field-engine.md) · [Full CV results](docs/full-cv.md) · [Models](models/) · [Version history](CHANGELOG.md)

![Deer Studio with the example recording, measured clock, activity timeline, predicted bouts and time budget](docs/images/deer-studio.png)

## Try the example

1. Install **64-bit Python 3.12**. Download the project using **Code → Download ZIP** and extract it.
2. On **Windows**, double-click `launch_validation_studio.bat`. On **Linux or macOS**, open a terminal in the extracted folder and run `bash launch_validation_studio.sh`. Leave the terminal open. The first launch installs the dependencies.
3. Select **Run inference** on the included [TXT recording](example_data/032_DT1_3.txt). The six-class Motion model produces **4,749 one-second predictions and 287 bouts** at the default threshold. Select **Export results** for the predictions, probabilities, bouts and feature tables.
4. Open **Paper Example** to see the difference when this deer is left out of training. Open **Evaluation** to compare models across all seven deer.

A CPU is sufficient. The [installation guide](docs/install.md) covers optional NVIDIA acceleration with `--cuda`, hardware checks, the local benchmark and CPU fallback. The **Console** shows progress and diagnostics. Return to **Run history** to reopen results.

## Which model should I use?

Seven biological individuals provided 3,392,375 sensor observations and **103,135 eligible one-second targets**. Each of the 20 candidates held out each deer once. All 140 outer folds completed. These are pooled scores from the held-out animals. The four downloadable XGBoost models were fitted separately using all eligible data.

| Behaviour set | Model | Required sensors | Overall accuracy | Macro F1 |
|---|---|---|---:|---:|
| Six classes | [Motion](models/motion-6/) | Acceleration + magnetometry | 76.27% | **74.63%** |
| Six classes | [Relative posture](models/posture-no-mag-6/) | Acceleration | **77.72%** | 72.50% |
| Seven classes | [Motion](models/motion/) | Acceleration + magnetometry | 75.72% | **65.06%** |
| Seven classes | [Relative posture](models/posture-no-mag/) | Acceleration | **77.43%** | 63.50% |

**Motion with six classes** is a useful starting point when both sensors are present. It combines Running and Trotting as Fast locomotion. Use seven classes if your research requires separate gaits. Running is difficult to distinguish in these data, with **24.5% F1** for seven-class Motion. With acceleration alone, choose **Relative posture**. Never invent magnetic readings.

![Held-out Motion results with per-animal variation, precision–recall and variable importance](models/overview.png)

The highest accuracy and highest macro F1 favour different models. Accuracy gives frequent behaviours more influence. Macro F1 gives each class equal weight. Across animals, six-class Motion accuracy ranged from **62.4% to 88.5%**. None of the ten planned paired contrasts reached the Holm-adjusted 5% threshold. Check transfer to your collars, population and site before using predicted time budgets as scientific evidence.

[Methods, uncertainty and limitations](docs/full-cv.md) · [All scores](models/overall.csv) · [Per animal](models/animals.csv) · [Per class](models/classes.csv) · [PR curves](models/pr.csv) · [Permutation importance](models/importance.csv) · [Paired comparisons](models/comparisons.csv)

## Work with your own data

| Workspace | What you can do |
|---|---|
| **Inference** | Import multiple DDMT CSV, TSV, TXT, COL or [supported Wildbyte binary recordings](docs/recordings.md#wildbyte-and-ddmt-binary-files). Inspect VeDBA, choose a model, review bouts per session and export time budgets per animal. |
| **Training** | Assign files or original row ranges to biological IDs. Fit XGBoost with optional leave-one-animal-out validation. Continue a saved fit with additional labelled data. |
| **Evaluation** | Explore held-out predictions, class performance, precision–recall curves, variable importance, uncertainty and differences among animals. Compare fixed-setting local training with its own animal holdouts. |
| **Paper Example** | Inspect the single DT1 example and its [2,376 held-out test predictions](models/paper_example.csv). The deployment model shown in Inference includes this animal in training. |

**Timing matters.** The importer keeps the measured clock when a continuous recording averages **9–11 Hz**, including normal Wildbyte jitter. Only more distant rates are resampled to 10 Hz. The original 15 recordings averaged 10.388 Hz across observed intervals. Using native times reproduced every held-out class decision from all four model variants. A forced 10 Hz grid changed about 2.3–2.5% of decisions. [Sampling check](models/sampling.csv)

Original acceleration axes are required. Magnetometry and supplied VeDBA are optional. The app derives VeDBA and the ordered model features within recording boundaries. Binary support is experimental and limited to tested layouts. Compare a short interval with a calibrated DDMT export first.

Start with one deployment. The app checks file size, row count, free RAM and disk space. A desktop analysis accepts up to two million prepared samples. [Split larger recordings](docs/recordings.md) and retain the same biological ID for all deployments of an animal.

## Reproduce the study

The [study archive instructions](example_data/README.md) explain how to recover the full input from Git history and verify the checksums. The compact checkout includes one example TXT, the original event codebook, four native model packages and evaluation tables. The [FULL report](docs/full-cv.md#reproduce-the-evidence) identifies the original Apollo software, the analysis settings and the reconstruction commands.

**Validation Studio** opens the [experiment workbench](docs/quick-workbench.md) at `/overnight.html`. It supports nested tuning and recovery of earlier studies. The [advanced workspace](docs/validation-studio.md) remains at `/index.html`. The original [overnight queue](docs/overnight-revision.md) and [reviewer outputs](docs/reviewer-output-catalog.md) remain available. See the [documentation index](docs/README.md) for methods, historical pipelines and reproducibility checks.

## Citation

[CITATION.cff](CITATION.cff) records the associated manuscript, *Machine-Learning Classification of Red Deer Behaviour Using Multisensor Biologging: An XGBoost Approach*, by Anna Pilská, Miloš Ježek, Václav Silovský, Mark Holton, Rory Wilson, Luděk Bartoš and Adrian F. Meyer. The manuscript is in preparation. No publication DOI is asserted.

The [MIT license](LICENSE) covers the software. Confirm permission separately before redistributing animal observations, video, annotations or third-party materials.
