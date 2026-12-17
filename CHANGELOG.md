# Deer Studio history

Versions identify software in the source tree. A version entry alone does not establish a tagged GitHub release or a deposited dataset.

## Unreleased

- Queue [batch inference](docs/field-engine.md#batch-inference) for a folder or a selection of recordings. Pause after a file, resume after a restart, retry failed files and download completed results in bulk.
- [Choose dates before import](docs/recordings.md#import-a-time-interval) across text recordings. The calendar opens automatically for multiple files or at least 32 MiB. Large inference imports index clocks first and prepare the selected sensor data in blocks on demand.
- Review column mappings, units and exclusions. Inference can use supplied DDMT VeDBA or the default calculation used for training. [Whole-second clocks](docs/recordings.md#how-studio-handles-sampling) now retain isolated dense seconds within supported rates and flag possible bookmark overlaps with original row numbers.
- Run a [workflow benchmark](docs/field-engine.md#workflow-benchmark) in **Setup & hardware**. Measure data preparation, feature extraction, inference, the CPU workflow and a 200-round fit. Compare CPU and available CUDA timings and download the results as JSON.
- Select the interval to classify in the [Time explorer](docs/field-engine.md#time-explorer). Compare input signals and predictions by calendar day, daily row or zoomable curve. Download time bins as CSV.
- Reopen pre-trained and custom runs from **Inference history**. Download [DDMT ethograms](docs/field-engine.md#load-predictions-in-ddmt), predictions, bouts and time budgets directly from completed inference results.

## v2.3.0 · 14 December 2026

- Choose between read-only study fits and a custom workspace with synthetic practice data, local continuation, inference and evaluation.
- Inspect the [selected model](docs/motion-6-manuscript.md), filter by algorithm, sort by any comparison column and return to the paper selection. Download [sensor contributions by behaviour](docs/full-cv.md#sensor-contributions-by-behaviour) for the four fitted XGBoost models.
- Large recordings use [disk-aware import](docs/recordings.md#oversized-recordings). Inference streams beyond 50 million prepared samples and preserves the spectral interpolation grid across internal batch boundaries. Training limits remain in place.

## v2.2.1 · 14 December 2026

- On Windows, double-clicking the launcher now [checks and installs Python 3.12 x64](docs/install.md#python-on-windows) before GPU setup. Studio verifies the interpreter after installation and keeps the console open with recovery steps if startup fails.
- The launcher checks existing CPU and CUDA environments. It preserves incompatible environments in dated backup folders, rebuilds them and records the selected Python and any repairs in `.validation_studio/setup.log`.

## v2.2.0 · 14 December 2026

- **Inference** shows activity as batches finish. Zoom to one second, load up to 5,000 bouts per page and export the exact windows in view. The [download guide](docs/field-engine.md#read-the-exports) describes the complete scientific tables.
- **Observed vs predicted** aligns embedded labels or [separate observation intervals](docs/recordings.md#separate-observations) to the logger clock. Compare accuracy, macro F1, coverage, confusion and class performance in a selected interval. Incomplete observations, transitions, unknown classes and confidence exclusions are reported separately.
- **Evaluation** focuses on local animal holdouts and labelled predictions from local models. **Test this model** starts with a fresh selection. Published performance, curves and importance are available under **Paper Example**.
- Local training and inference now check the entire reference interval, including fractional sample overlaps. Re-import recordings resampled in older versions to use the stricter gap handling. Earlier jobs keep their original preview and exports. Start a new run for indexed exploration.

## Reviewer data update · 14 December 2026

- All 15 continuous recordings, the event workbook, two historical ZIPs and their earlier CSV metadata are available directly in [example_data](example_data/README.md). The DT1 startup example points to its original path.
- **Paper Example → Study files** provides downloads and verified imports by biological individual. A [source verification workflow](docs/full-cv.md#reproduce-the-evidence) checks the recorded inputs and reconstructs the model-ready study table.

## v2.1.0 · 14 December 2026

- **Paper Example** covers 15 recordings and 20 model variants. Compare [seven animal holdouts](docs/full-cv.md#explore-all-15-recordings), review observed and predicted bouts, and download individual timelines or all 300 summaries.
- **Files or folder** includes subfolders, optional animal IDs from folder names, automatic file partitioning, a downloadable import report and saved selections. One analysis can process [up to 50 million prepared samples](docs/recordings.md#oversized-recordings). Training uses one set of animal folds across the folder.
- **Windows and Linux launchers** try a separate CUDA installation on detected NVIDIA hardware. A test fit and prediction verify GPU support before launch. Inference and training default to automatic device selection. See [startup diagnostics and CPU fallback](docs/install.md#how-studio-chooses-the-device).

## v2.0.0 · 14 December 2026

- **Inference** opens by default. The browser displays the example data and trained red deer models without requiring a previous experiment. New recordings retain their measured clock near 10 Hz. Users can compare bouts across sessions and export time budgets, features and probabilities.
- **Training** accepts several labelled recordings or ranges, groups validation by individual, saves reusable models and can append trees to an existing fit. CPU and optional CUDA environments are separate.
- **Evaluation** includes the completed [FULL study](docs/full-cv.md) and local held-out results. **Paper Example** compares observations and predictions for DT1 with the animal excluded from training.
- The compact checkout replaces the old demonstration notebook, fitted random-split example and bulk archives with [one original TXT](example_data/README.md) and [four native models](models/README.md). The [previous tree](https://github.com/waldstrom/czu-anna-adrian/tree/d8fb5a154e99b8c4d0dd286dca266c811913f02c) retains the original files.

### Migrating from Validation Studio

Stop the earlier launcher after saving or pausing the current analysis. Back up `.validation_studio/`. Use the same data folder for existing reports. Open **Validation Studio** for the original workbench and saved runs. Desktop jobs have their own `field/` subdirectory. For unfinished analyses, resume with the original compatible version if fingerprint verification requires it.

## Validation Studio milestones

The component used a separate internal version sequence during manuscript review. These versions come from `validation_studio/__init__.py` at the indicated revisions.

| Studio version | December 2026 | Changes |
|---|---|---|
| 0.7.0 | 13 | [Sensor and temporal contrasts, animal cache and inference bundles](https://github.com/waldstrom/czu-anna-adrian/commit/6b780ff). Subsequent work added paired tests, recovery of numerical exports and preparation history. |
| 0.6.0 | 12 | [Experiment workbench](https://github.com/waldstrom/czu-anna-adrian/commit/72ad2e2) with quick screening and grouped background validation |
| 0.5.0 | 11 | [Resumable overnight revision queue](https://github.com/waldstrom/czu-anna-adrian/commit/cc1bd78) with checkpointed folds |
| 0.4.0–0.4.2 | 10 | [Manuscript review](https://github.com/waldstrom/czu-anna-adrian/commit/dfc8825), [Windows browser recovery](https://github.com/waldstrom/czu-anna-adrian/commit/70fc2e6) and [independent startup diagnostics](https://github.com/waldstrom/czu-anna-adrian/commit/cfca487) |
| 0.3.0 | 10 | [Temporal blocks and sensor ablation](https://github.com/waldstrom/czu-anna-adrian/commit/aa878d7) |
| 0.2.0 | 10 | [Reviewer figure and table packages](https://github.com/waldstrom/czu-anna-adrian/commit/26b2532) |
| 0.1.0 | 10 | [Initial animal-aware validation and manuscript workflow](https://github.com/waldstrom/czu-anna-adrian/commit/ca1098b) |

## Historical version notes

These notes retain the dates and versions previously recorded in this repository. They are not a verified release chronology.

| Recorded version | Recorded date | Main changes |
|---|---|---|
| v1.4.0 | January 8, 2026 | CV reporting, Random Forest comparison and diagnostic tools |
| v1.3.0 | November 23, 2025 | Inference export toggles and large-file handling |
| v1.2.0 | September 11, 2025 | Full prediction exports and confidence analysis |
| v1.1.0 | August 14, 2025 | Chunked inference, plausibility checks and `Other` handling |
| v1.0.0 | September 2025 | Integrated DDMT inference and model reporting |
| v0.3.0 | August 14, 2025 | Chunked inference and class exclusion option |
| v0.2.0 | August 6, 2025 | Ethogram sorting and duration aggregation |
| v0.1.0 | July 16, 2025 | Parallel feature extraction and configurable feature windows |
