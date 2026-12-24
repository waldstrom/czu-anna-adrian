# Deer Studio · v2.4.0

Turn collar recordings into a second-by-second record of red deer behaviour. Apply one of four XGBoost models, train a model with your own observations, or check how well a model transfers to animals it has never seen. Deer Studio runs in your browser on your computer. Your recordings, fits and exports stay local.

[Install](docs/install.md) · [Check your data](docs/recordings.md) · [Train and predict](docs/field-engine.md) · [Study results](docs/full-cv.md) · [Reproduce the study](REPRODUCIBILITY.md) · [Documentation](docs/README.md) · [Version timeline](#version-timeline) · [Citation](#citation) · [License](#license)

## Start here

Choose **Code → Download ZIP** on GitHub. Extract the entire archive into a writable folder. The download includes the original study recordings and fitted models. Allow several GB of free space for setup and local work. Connect to the internet for the first launch, then keep the terminal open while using Studio.

| System | Start Deer Studio | Check setup without opening a browser |
| --- | --- | --- |
| Windows x64 | Double-click **launch_deer_studio.bat**. The launcher can install Python 3.12 for your account. | `.\launch_deer_studio.bat --cpu --setup-only` in PowerShell |
| Linux x86-64 | Install 64-bit Python 3.12 with pip and venv. Run `bash launch_deer_studio.sh`. | `bash launch_deer_studio.sh --cpu --setup-only` |
| macOS | Limited, untested CPU support. See [platform notes](docs/install.md#first-start). | Try the Linux check with Python 3.12 and OpenMP. |

**You can train on a CPU.** Both launchers create a local Python environment. If they detect an NVIDIA GPU, they try a separate CUDA environment and test it with a fit and prediction. Use `--cpu` to skip that step. [Setup and troubleshooting](docs/install.md) covers interpreter selection, upgrades, saved runs and offline restarts.

![Choosing between a pre-trained classifier and training on your own data in Deer Studio](docs/images/deer-studio.png)

## Try a complete analysis

| Your goal | Where to start | How to check it worked |
| --- | --- | --- |
| Predict without labels | **Apply model → Run inference** with the preselected DT1 file, Motion, six classes and threshold zero. | Look for **4,749 predicted seconds and 287 bouts**. Zoom in on the activity trace. Download a CSV or DDMT ethogram and reopen the run in **Inference history**. |
| Practice training | **Open training → Try synthetic data → Start training**. Keep the defaults and hold out each animal once. | **Evaluation** shows seven animal holdouts. **Inference** can use the saved model. The simulated data demonstrate the workflow and have no biological interpretation. |
| Inspect the research | **Paper Example** shows observations and predictions for 15 recordings and 20 candidate models. | Choose DT1, file `032_DT1_3.txt`, and six-class Motion. **2,376 seconds** had eligible reference labels. The held-out model classified 1,020 correctly. |
| Explore a model’s decisions | Choose six-class Motion in **Paper Example → Feature importance**. Select **Sensor & family** and **Heatmap by window**. | Explore [how 140 predictors contribute to each behaviour score](docs/full-cv.md#feature-importance-by-behaviour). The chart groups them into 32 rows. Export a figure or the underlying values without retraining. |

**Why do the two DT1 views differ?** The packaged classifier learned from all seven deer and predicts through gaps in the annotations. The study withheld every DT1 recording while fitting the model used to score DT1. Use **Paper Example** for independent performance on those animals.

Hover over a control or move to it with **Tab** for a short explanation. Select a circled **i** for guidance on a section or **Help** for the current screen. **Esc** closes a tip or guide. The start page also has a **Will my recording work?** example.

## Bring your own recordings

Start with a few continuous minutes from one collar. Choose **Apply model → Files or folder** and inspect the column mapping, units, sampling rate, animal ID and gaps. A standard CSV can begin like this. Each row represents one sample.

```csv
Timestamp,Animal_ID,Recording_ID,Acc_x,Acc_y,Acc_z,Behaviour
2026-04-11T09:00:00.000,003,collar-7,0.055,-0.989,0.122,Resting
2026-04-11T09:00:00.100,003,collar-7,0.052,-0.991,0.126,Resting
```

- **Acceleration only** – supply three original axes in g and choose **Relative posture**. With three additional calibrated magnetic axes (`Mag_x`, `Mag_y`, `Mag_z`), you can also use **Motion**. Check tag orientation and units against training conditions.
- **Timing** – use timestamps where possible. For clockless text, specify the source rate. Studio keeps measured times near 10 Hz (9–11 Hz) and resamples more distant rates. Read the [formats and clock guide](docs/recordings.md) before using unfamiliar binary files.
- **Training labels** – omit `Behaviour` for unlabelled prediction. For training, supply labels in the sensor table or [a separate observation CSV](docs/recordings.md#separate-observations). Keep the same biological ID across deployments. Each animal holdout requires at least two behaviour classes in its training partition.
- **Independent evaluation** – reserve new animals for testing when you tune settings. Compare observation coverage, confusion, class support and per-animal scores before interpreting predicted time budgets. [Plan a defensible analysis](docs/first-study.md).

![Predictions, field observations and missing labels on the same time axis](docs/images/deer-explorer.png)

### How much computing power do I need?

For a first fit, start on the computer you already use. In a [Linux CPU check](docs/first-study.md#cpu-practice-run), the seven-animal practice dataset took about **four seconds** to import, evaluate and fit with two CPU threads. Real recording length, feature count, classes and folds determine the workload.

For a long deployment, [import a time interval](docs/recordings.md#import-a-time-interval) or [queue a folder](docs/field-engine.md#batch-inference). Inference reads large recordings in blocks and writes outputs as it goes. Training combines eligible labelled windows in memory. A workstation with more memory helps with joint fits. NVIDIA acceleration can shorten repeated XGBoost fits. Feature extraction and exports still use the CPU. **Setup & hardware → Run benchmark** measures each stage on your computer.

## Which model should I use?

The following results use held-out predictions from seven deer and 103,135 scored seconds per candidate. Pooled macro F1 weights behaviours equally after combining predictions. Mean animal macro F1 gives each deer equal weight.

| Model | Sensors | Accuracy | Pooled macro F1 | Mean animal macro F1 |
| --- | --- | ---: | ---: | ---: |
| [Motion · 6](models/motion-6/) | Acceleration + magnetometry | 76.27% | 74.63% | 75.07% |
| [Relative posture · 6](models/posture-no-mag-6/) | Acceleration | 77.72% | 72.50% | 71.11% |
| [Motion · 7](models/motion/) | Acceleration + magnetometry | 75.72% | 65.06% | 64.68% |
| [Relative posture · 7](models/posture-no-mag/) | Acceleration | 77.43% | 63.50% | 62.62% |

Six classes pool Running and Trotting as **Fast locomotion**. Use seven if you need separate gaits and can validate them locally. Running reached only 24.5% F1 for seven-class Motion. Six-class Motion accuracy ranged from 62.4% to 88.5% across deer. None of ten planned paired contrasts reached the Holm-adjusted 5% threshold.

[Study design and uncertainty](docs/full-cv.md) · [Recordings by deer](example_data/README.md) · [Model packages](models/README.md) · [By animal](models/animals.csv) · [By behaviour](models/classes.csv) · [All candidates](models/overall.csv)

### Verify the scores

Start with the [reproducibility guide](REPRODUCIBILITY.md) for the file checks, expected results, [ROC AUC tables](models/roc_auc/overall.csv) and original model search. The [out-of-fold predictions](models/oof/) contain all class probabilities for 2,062,700 windows across 20 candidates. [Read a Parquet table](REPRODUCIBILITY.md#read-one-candidate) or run `python scripts/roc_auc.py` in the Studio environment to reproduce the scores.

Run `python scripts/verify_results.py` from the project root with standard Python. It reconstructs counts, time budgets and scores from **300 held-out timelines** and checks all 140 animal folds against the summary tables. No training or GPU is needed. [Reproducing the evidence](docs/full-cv.md#reproduce-the-evidence) separates these checks from raw input verification and the original nested search.

### Repeat the study from the ZIP

The [research runner](reproduction/README.md) reads the 15 original recordings and the event workbook included here. It repeats the nested search for all 20 model configurations, with one deer held out at a time. Use `python reproduction/verify.py` to check source, input and model checksums before training. The full search runs separately from Deer Studio on Linux x86-64. No Git history is needed.

## Version timeline

| Date | Version | What changed |
| --- | --- | --- |
| 22 Dec 2026 | **2.4.0** | Deer Studio becomes the sole application. Contextual help, a setup check, date-first import, streamed inference, resumable batches, DDMT downloads, a workflow benchmark, independent score verification and [feature importance by behaviour](docs/full-cv.md#feature-importance-by-behaviour). |
| 14 Dec 2026 | 2.3.0 | Separate study and custom models, synthetic training, local continuation, sensor contributions and larger recordings. |
| 14 Dec 2026 | 2.2.0–2.2.1 | Live activity, external observations, local evaluation and Windows Python setup. |
| 14 Dec 2026 | 2.1.0 | Folder imports, study recordings by animal, 300 timelines and optional CUDA detection. |
| 14 Dec 2026 | 2.0.0 | Local browser application, four packaged models, training, animal holdouts and time budgets. |
| Jan 2026 | 1.4.0 | Cross-validation reports and Random Forest comparisons. |
| Aug–Nov 2025 | 1.0–1.3 | DDMT workflow, confidence analysis, large-file handling and configurable exports. |
| Jul–Aug 2025 | 0.1–0.3 | Parallel feature extraction, ethogram durations and chunked prediction. |

[Full version history and upgrade guidance](CHANGELOG.md). These are source milestones. The historical notes do not establish GitHub release tags.

## Citation

**Machine-Learning Classification of Red Deer Behaviour Using Multisensor Biologging: An XGBoost Approach**

Anna Pilská<sup>1*</sup>, Miloš Ježek<sup>1</sup>, Astrid Olejarz<sup>1</sup>, Václav Silovský<sup>1</sup>, Mark Holton<sup>2</sup>, Rory Wilson<sup>2</sup>, Luděk Bartoš<sup>1,3</sup>, Jitka Bartošová<sup>3</sup>, Adrian F. Meyer<sup>4,5</sup>

1. Department of Game Management and Wildlife Biology, Faculty of Forestry and Wood Sciences, Czech University of Life Sciences, Czech Republic
2. Swansea Lab for Animal Movement, Biosciences, College of Science, Swansea University, Swansea, UK
3. Department of Ethology, Institute of Animal Science, Prague, Czechia
4. Institute Geomatics, University of Applied Sciences and Arts Northwestern Switzerland (FHNW), Muttenz, Switzerland
5. Remote Sensing Laboratories, Department of Geography, University of Zurich, Zurich, Switzerland

\* Corresponding author. Manuscript in preparation (2026).

**Software** · Pilská, A. & Meyer, A. F. (2026). *Deer Studio – Software, data and models for classifying red deer behaviour from multisensor biologging* (v2.4.0). Zenodo. [10.5281/zenodo.25597833](https://doi.org/10.5281/zenodo.25597833).

[CITATION.cff](CITATION.cff) credits the two software creators and lists the nine-author manuscript as a separate reference. Report the software version, model, class definition, preprocessing and validation settings with your results.

## License

The [Deer Studio Scientific Use License 1.0](LICENSE) allows **free, unlimited scientific use** of the software, documentation, four model packages and [bundled datasets](example_data/README.md). The same terms apply when you use the data on their own, including for training and evaluating models.

**Commercial use**, including commercial SaaS and training commercial models on the data, is reserved to Adrian F. Meyer and Anna Pilská. Anyone else needs a separate written license from both.

When sharing covered material, include the license, identify changes and provide the corresponding source. For data, share the records in editable, machine-readable form with the metadata needed to interpret them. If you serve a modified version over a network, offer its source to users. Your own recordings and independent research outputs remain yours. Standalone research figures and third-party materials are outside this grant.
