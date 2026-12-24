# Deer Studio version history

[Version timeline](README.md#version-timeline) · [Installation and upgrade guide](docs/install.md#data-and-upgrades)

These milestones follow the versions recorded in the source. Several releases share a date. Historical dates are grouped where earlier entries were out of sequence. Version numbers alone do not imply a GitHub release or archive deposit.

## 2.4.0 · 22 December 2026

- The [versioned study archive](REPRODUCIBILITY.md) includes the 16 original study inputs, the software citation, full out-of-fold probabilities and ROC AUC tables for all 20 candidates. Historical datasets are excluded.
- Deer Studio is the only application. The local server exposes its own workspace, recording tools, model runs and diagnostics. The [original nested search](reproduction/README.md) runs separately from the command line. Its pinned environment, scientific source and archive checks let researchers repeat the study from the ZIP. The former experiment interface and standalone random-split pipelines are retired.
- Use `launch_deer_studio.bat` or `bash launch_deer_studio.sh`. The launchers support CPU setup checks, optional CUDA verification and a browser-free startup. Python module users can run `python -m deer_studio --open`. [Platform notes](docs/install.md)
- A column example on the start screen, keyboard and pointer tooltips, section guides and page-level help explain imports, model settings, animal holdouts and downloads. **Paper Example** includes offline citation and license downloads.
- [Choose recording dates](docs/recordings.md#import-a-time-interval) before transferring large text exports. Inspect column mappings, units, ignored fields and dense whole-second clocks. Compare supplied DDMT VeDBA with the default calculation.
- [Run inference in blocks](docs/field-engine.md#resource-use), select intervals and inspect daily activity. [Batch processing](docs/field-engine.md#batch-inference) supports pause, resume, retry and bulk downloads. Inference history reopens completed runs and their DDMT ethograms.
- [Benchmark](docs/field-engine.md#workflow-benchmark) preparation, feature extraction, predictions, exports and a 200-round fit. The benchmark handles Windows text line endings without modifying the original recording.
- [Feature importance by behaviour](docs/full-cv.md#feature-importance-by-behaviour) adds stacked bars and heatmaps for the four packaged fits. Compare sensors, feature families, extraction blocks and time windows. Export SVG or PNG figures and grouped or per-predictor CSV tables. The predictor contributions sum to the original sensor totals on the same 1,792 sampled seconds.
- The [study verifier](scripts/verify_results.py) checks all 300 held-out timelines against the released tables using standard Python. The accompanying citation includes the nine study authors and five affiliations.
- [Scientific Use License 1.0](LICENSE) allows free, unlimited scientific use of the software, documentation, model packages and bundled datasets. Commercial use, including commercial SaaS, is reserved to Adrian F. Meyer and Anna Pilská.

**Upgrading** – back up the workspace before replacing the application. Existing Deer Studio recordings and runs can be reused. For a fresh checkout, point `--data-dir` at the directory containing `field`. Use the original software version if you still need to complete a historical experiment. No workspace migration deletes files.

## 2.3.0 · 14 December 2026

Separated read-only study fits from custom models. Added synthetic practice data, continued local training, access to the selected study configuration, comparison filters and sensor contributions by behaviour. Disk-aware imports and streaming support longer deployments.

## 2.2.1 · 14 December 2026

Added user-level Python setup on Windows and checks for existing CPU and CUDA environments. Incompatible environments are backed up during repair.

## 2.2.0 · 14 December 2026

Added live activity views, per-bout navigation, external observation intervals, confidence filtering and local model evaluation. Improved treatment of incomplete observations and gaps in resampled recordings.

## 2.1.0 · 14 December 2026

Added the complete study series, folder imports, reusable selections and optional NVIDIA detection with a CPU fallback. The recording inventory links 15 original files to seven animals and 300 held-out timelines.

## 2.0.0 · 14 December 2026

Introduced the Deer Studio browser workflow with four fitted XGBoost models, local training, animal-level evaluation, native-time prediction, time budgets and a held-out example.

## Earlier development

| Period | Milestone | Main capability |
| --- | --- | --- |
| 10–13 Dec 2026 | Study methods | Animal-aware splits, grouped model comparisons, temporal context, sensor ablations and resumable computing. |
| 8 Jan 2026 | 1.4.0 | Cross-validation reporting, Random Forest comparison and diagnostics. |
| 23 Nov 2025 | 1.3.0 | Inference export selection and large-file handling. |
| Aug–Sep 2025 | 1.0.0–1.2.0 | Integrated DDMT predictions, plausibility checks, full prediction exports and confidence analysis. |
| 14 Aug 2025 | 0.3.0 | Chunked prediction and class exclusion. |
| 6 Aug 2025 | 0.2.0 | Ethogram sorting and aggregation of bout durations. |
| 16 Jul 2025 | 0.1.0 | Parallel feature extraction and configurable windows. |
