# Deer Studio · v2.3.0

Apply red deer behaviour models to collar recordings, train a classifier for your own animals and inspect the evidence behind each prediction. The app runs in a local browser on Windows, Linux and macOS. Recordings and model fits stay on your computer.

[Study data by deer](example_data/README.md) · [Install](docs/install.md) · [Prepare recordings](docs/recordings.md) · [Train and predict](docs/field-engine.md) · [Full CV results](docs/full-cv.md) · [Manuscript and reviewer brief](docs/motion-6-manuscript.md) · [Models](models/) · [Version history](CHANGELOG.md)

![Deer Studio with the example recording, measured clock, observations, label gaps and predicted behaviour](docs/images/deer-studio.png)

## Try the example

1. Download the project using **Code → Download ZIP**. Extract the entire ZIP into a writable folder. Connect to the internet for the first launch.
2. On **Windows**, double-click `launch_validation_studio.bat`. The launcher checks for Python 3.12 x64 and tries to install it for your account if needed. On **Linux or macOS**, install 64-bit Python 3.12 with pip and venv, then run `bash launch_validation_studio.sh` in the extracted folder. Leave the terminal open. See [setup and troubleshooting](docs/install.md) if a step fails.
3. Choose **Apply model** under **Pre-trained**, then **Run inference** on the preselected [TXT recording](example_data/revision-dataset/032_DT1_3.txt). The six-class Motion model produces **4,749 one-second predictions and 287 bouts** at the default threshold. Download the [DDMT ethogram](docs/field-engine.md#load-predictions-in-ddmt), predictions, bouts or time budgets directly. **Inference history** reopens completed runs. **Export results** includes the feature tables and settings.
4. Drag across the **Activity explorer** to zoom. Choose **Visible time range** under **Observed vs predicted**. The [example](docs/field-engine.md#compare-observations) has 2,376 comparable seconds, 2,371 seconds with label gaps and two transitions. DT1 contributed to the packaged model’s training. For an independent test on DT1, open **Paper Example**.
5. Choose **Train your own model** for an empty workspace or **Try synthetic data** for a practice run. Custom **Inference** and **Evaluation** unlock after a local fit. The pre-trained models and their settings stay read only.

On Windows x64 and Linux x86-64 the [launcher](docs/install.md) automatically checks for NVIDIA hardware, installs a separate GPU-enabled XGBoost environment when detected and verifies a CUDA fit and prediction. CPU fallback is automatic. macOS uses CPU. The **Console** shows progress and diagnostics. Return to **Run history** to reopen results.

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
| **Pre-trained → Apply model** | Read a whole folder or individual DDMT CSV, TSV, TXT, COL or [supported Wildbyte binary recordings](docs/recordings.md#wildbyte-and-ddmt-binary-files). Follow batches live, zoom into paired timelines, page through every bout and [score a visible interval](docs/field-engine.md#compare-observations) against embedded labels or a separate CSV. |
| **Pre-trained → Training details** | Inspect the fitted hyperparameters, predictor list, sensor requirements, behavior classes and validation protocol. |
| **Custom model → Training** | Assign files or original row ranges to biological IDs. Fit XGBoost with optional leave-one-animal-out validation. Continue a saved local fit with additional labelled data. Use **Advanced validation** for feature and split controls. |
| **Evaluation** | Explore your own animal holdouts, precision–recall curves and variable importance. Filter scores by animal, recording, time and confidence. Test the fit on a fresh set of labelled animals. |
| **Paper Example** | Compare all [300 model and recording combinations](models/paper_series.csv). Inspect observed and predicted bouts for each file, export a timeline and replay the [raw DT1 example](example_data/). |

**Timing matters.** The importer keeps the measured clock when a continuous recording averages **9–11 Hz**, including normal Wildbyte jitter. Only more distant rates are resampled to 10 Hz. The original 15 recordings averaged 10.388 Hz across observed intervals. Using native times reproduced every held-out class decision from all four model variants. A forced 10 Hz grid changed about 2.3–2.5% of decisions. [Sampling check](models/sampling.csv)

Original acceleration axes are required. Magnetometry and supplied VeDBA are optional. Check the [column mappings](docs/recordings.md#columns) for units, transformations and ignored fields. Studio calculates VeDBA by default to match model training. For inference you can [use VeDBA from DDMT](docs/field-engine.md#choose-the-vedba-signal) and compare predictions against your observations. Binary support is experimental and limited to tested layouts. Compare a short interval with a calibrated DDMT export first.

### Explore long recordings

In **Apply model → Files or folder**, choose text recordings. The browser [opens a calendar](docs/recordings.md#import-a-time-interval) automatically for multiple files or a selection of at least 32 MiB. For one smaller file, choose **Choose dates first**. Select a day, adjust the hours and choose **Import interval** to copy only the matching rows. You can also skip the scan and import entire files.

After import, compare calendar days, line up daily activity patterns and zoom into a curve in the [Time explorer](docs/field-engine.md#time-explorer). Select the period to classify. Inspect behaviour shares, confidence and disagreements across time or download the time bins as CSV. For whole-second DDMT clocks, check the [timing audit](docs/recordings.md#how-studio-handles-sampling) for unusually dense seconds and possible bookmark overlaps.

### Process a folder

Choose **Files or folder → Choose folder** in **Apply model** or **Training**. The browser includes subfolders. If each animal has a separate subfolder, you can fill missing IDs from its name. Studio prepares large files in parts automatically. Check the **Import report** and review IDs. **Run history → Saved imports** reopens the group.

For [batch inference](docs/field-engine.md#batch-inference), check the dates first, then choose **Review batch**, select matching files and choose **Start batch**. Studio processes one recording at a time. **Pause after file** lets the active recording finish. Resume from **Run history**, retry failures or download completed DDMT ethograms and analysis CSVs as ZIPs. **Run together** combines the files in one analysis.

Select up to 1,024 recordings per import. When an inference transfer totals at least 32 MiB, Studio indexes text recordings first and prepares selected sensor data in blocks during inference. Training and binary imports use full preparation. Check [storage and analysis limits](docs/recordings.md#oversized-recordings) before importing a whole deployment.

Use **Setup & hardware → Run benchmark** to [measure preparation, inference and training](docs/field-engine.md#workflow-benchmark) on your computer and estimate CPU time for your recording hours.

### Explore the full study

![Study comparison across seven animal holdouts in Deer Studio](docs/images/deer-paper.png)

The **Paper Example** view covers all 15 recordings and all 20 candidates offline. Filter by XGBoost or Random Forest, then click column headings to sort. **Back to final pick** restores six-class Motion with both sensors, ranked by mean per-deer macro F1. [Sensor contributions](docs/full-cv.md#sensor-contributions-by-behaviour) describe the four packaged fits. [Recording summaries](models/paper_series.csv) include per-class time budgets and bout counts. [Paired timelines](models/paper_series.json) preserve every scored interval and the gaps in between. Open **Study files** to download any original TXT or prepare selected animals for local inference and training.

## Reproduce the study

[All 15 original TXT recordings](example_data/README.md#find-a-deer) are included in `example_data/revision-dataset/` along with the [event codebook](example_data/explanation_revision_data.xlsx) in the parent directory. The project includes the [two earlier archives](example_data/README.md#earlier-datasets-kept-for-historical-analyses) separately. Use the [verification instructions](example_data/README.md#verify-the-source-data) to check the inputs without fitting a model. The [FULL report](docs/full-cv.md#reproduce-the-evidence) identifies the original Apollo software, the analysis settings and the reconstruction commands.

**Validation Studio** opens the [experiment workbench](docs/quick-workbench.md) at `/overnight.html`. It supports nested tuning and recovery of earlier studies. The [advanced workspace](docs/validation-studio.md) remains at `/index.html`. The original [overnight queue](docs/overnight-revision.md) and [reviewer outputs](docs/reviewer-output-catalog.md) remain available. See the [documentation index](docs/README.md) for methods, historical pipelines and reproducibility checks.

## Citation

[CITATION.cff](CITATION.cff) records the associated manuscript, *Machine-Learning Classification of Red Deer Behaviour Using Multisensor Biologging: An XGBoost Approach*, by Anna Pilská, Miloš Ježek, Václav Silovský, Mark Holton, Rory Wilson, Luděk Bartoš and Adrian F. Meyer. The manuscript is in preparation. No publication DOI is asserted.

The [MIT license](LICENSE) covers the software. Confirm permission separately before redistributing animal observations, video, annotations or third-party materials.
