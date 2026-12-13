# Apollo benchmark and local acceptance results

## Measured CPU performance

A Linux Xeon Platinum 8573C environment exposed nine logical processors. These runs used a budget of two, Python 3.12.16, XGBoost CPU 3.4.1, scikit-learn 1.8.0 and NumPy 2.3.5. They measure this allocation and dataset. Apollo GPU measurements are pending access to its V100s.

The revised CSV contained 3,392,375 source rows. A cold CSV audit took 19.57 s. Building the 140 Motion features, verifying partition isolation and writing benchmark matrices took another 10.47 s. The full six-animal training partition yielded 74,778 one-second windows. DT5, selected from annotation coverage before fitting, yielded 28,357. The matrix benchmark took 2,500 evenly spaced windows from each partition. Data SHA-256 was `e9e1a8f8e892338e3827b7988316f4bd0e2f09df02386e715e8bda130de0d498`.

| Model | Trees | Workers × threads | Two fits incl. launch and predictions (s) | Fits/min | Mean fit (s) | Peak sampled worker RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 16 | 1 × 2 | 3.24 | 37.0 | 0.69 | 214 |
| XGBoost | 16 | 2 × 1 | 4.43 | 27.1 | 1.42 | 419 |
| XGBoost | 64 | 1 × 2 | 8.13 | 14.8 | 3.14 | 215 |
| XGBoost | 64 | 2 × 1 | 5.53 | 21.7 | 3.67 | 420 |
| Random Forest | 16 | 1 × 2 | 2.31 | 51.9 | 0.25 | 177 |
| Random Forest | 16 | 2 × 1 | 2.31 | 51.9 | 0.39 | 341 |
| Random Forest | 64 | 1 × 2 | 3.69 | 32.5 | 0.85 | 181 |
| Random Forest | 64 | 2 × 1 | 4.22 | 28.4 | 1.44 | 340 |

The faster layout depended on model size. Two one-thread workers improved 64-tree XGBoost throughput by 47%. One two-thread worker led on the combined, equally weighted throughput criterion. The CLI records a recommendation for the measured host and budget. Each table entry is a single batch in a shared environment. Additional repeats reduce the influence of process startup. RSS sums can count shared pages more than once.

On a separate real 10,534-row subset spanning seven deer, a complete seven-fold fixed-parameter CPU XGBoost LOAO experiment took **27.99 s** including fold models, held-out predictions, metrics, importance and checkpoint writes. A second call in the same Python process reopened and verified the on-disk checkpoints in **0.76 s**. It reported folds 1 through 7 reused. This timing applies to the subset. The experiment uses every eligible window in its input CSV even if `--max-windows` caps the throughput test.

## End-to-end SSH launcher acceptance

A cold `./apollo.sh start --preset quick --experiments local --cpu-only` on the full revised CSV completed in **70.62 s** from invocation through the saved combined report, using four CPU threads. This run included data registration, the raw cache fill, preparation, feature extraction and a fixed 200-tree seven-class XGBoost fit. It held out DT5 and exported 28,357 one-second predictions. The run continued in a separate session after the launcher command returned.

On the 10,534-row seven-deer subset, a separate two-worker LOAO run was stopped while later fold jobs were active. After `resume`, all seven folds, the assembly job and the combined report completed. The two previously committed fold receipts retained their original digests and modification times. The single-threaded FULL acceptance used one trial and two grouped inner splits for each of seven outer folds. All 765 held-out prediction records and their class probabilities matched an ordinary Studio CPU run. The final all-animal inference bundle was exported.

The scheduler tests exercised four concurrent GPU assignments using four real subprocesses with simulated GPU telemetry. Actual XGBoost CPU fits covered training and prediction. GPU throughput and CPU/GPU prediction differences require the native hardware benchmark below.

## Measure Apollo

After setup, run the following from the checkout. Choose CPU and GPU budgets matching the SSH session or batch allocation.

```bash
./apollo.sh doctor --probe
./apollo.sh benchmark --data /data/Revised_continuous_logger_data.csv \
  --gpus 0,1,2,3 --cpu-budget 192 --trees 32,128 --repeats 16 --max-windows 20000 \
  --output "$HOME/deer-benchmark-v100"
```

Use `--measure-cv` to add an end-to-end CPU fixed LOAO run and a checksum-verified resume. GPU throughput profiles compare the same number of independent fits on one GPU and all selected GPUs. Each GPU worker trains on its assigned UUID and checks the fitted XGBoost booster for the CUDA device, histogram updater and completed boosting rounds. `benchmark.json` includes per-GPU comparisons with matched CPU labels and probabilities, macro F1 and accuracy differences, observed concurrent fit calls and sampled device-wide utilization and memory. Device-wide telemetry can include other users' workloads. Any unavailable or failed GPU run must be interpreted using the recorded hardware/error fields.

For a CPU reference run, use `--cpu-only` and a fresh output path. The CSV, feature settings, fit seeds and holdout stay fixed across machine layouts. The benchmark uses read-only memory-mapped input arrays. The Studio estimator fits its imputation and column selection separately on training rows for every fit. `throughput.csv` summarizes completed profiles; `benchmark.json` additionally records exact matrix hashes, window counts, hardware, software, fit times and worker/device measurements.

To reproduce the local CPU comparison with the same revised input:

```bash
./apollo.sh benchmark --data /data/Revised_continuous_logger_data.csv \
  --cpu-only --cpu-budget 2 --trees 16,64 --repeats 2 --max-windows 2500 \
  --output "$HOME/deer-cpu-reference"
```

## Persistent per-animal feature cache

Three separate Python processes used the complete 3,392,375-row revised CSV, the 140-column Motion configuration and affinity to four logical CPUs on the same Linux host. Each process restored the registered raw frame before its feature timer started. The timer covers feature extraction or loading and assembly of all 103,135 one-second windows.

| Extraction mode | Wall time | Animal shards |
| --- | ---: | ---: |
| Studio's ordinary in-process extractor | 9.79 s | 7 computed |
| First process filling the Apollo cache | 13.11 s | 7 published |
| Next process using the verified cache | 2.68 s | 7 reused |

The seven cached animals occupied 123.28 MiB. Feature matrix, target labels, all window metadata and extraction diagnostics had identical checksums in the three processes. The partition-isolation audit passed in each. Full predictor matrices per animal are backed by read-only NumPy memory maps. Workers allocate private arrays for partition assembly, training-only imputation and model fitting. The complete-animal cache is enabled for eligible exact-elapsed LOAO configurations. Partial animal slices, blocked temporal partitions and augmented training use the ordinary partition-local extractor.
