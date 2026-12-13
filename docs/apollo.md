# Running Deer Validation Studio on Apollo over SSH

Run the paper experiments from a shell on the HP Apollo 6500. `./apollo.sh start` submits the run and immediately returns a run ID. Reconnect to the same machine and workspace to read progress or collect results. The headless backend uses the Studio's experiment definitions, split logic, extractors and reporting code.

## First login

In these commands, `apollo6500` is the SSH hostname or alias configured for your account. Clone into a new checkout to keep the software used by earlier runs available.

```bash
ssh apollo6500
git clone --branch feature/apollo-multi-gpu-parallel-cv \
  https://github.com/waldstrom/czu-anna-adrian.git czu-apollo
cd czu-apollo
./apollo.sh doctor
./apollo.sh setup
./apollo.sh doctor --probe
```

Setup requires Linux x86-64, glibc 2.28 or later, CPython 3.11 or 3.12 with `venv`, and access to the wheel repository. It creates `.apollo-venv` without root privileges. The Apollo environment pins the full Linux XGBoost 3.0.5 wheel and checks that its compiled CUDA major version is 12. Exact installed versions are saved in `.apollo-venv/apollo-installed.txt`. To select another interpreter for setup, set `APOLLO_SETUP_PYTHON`. To store the isolated environment elsewhere, set `APOLLO_VENV` for setup and subsequent invocations.

The target has four 32 GB V100 cards, with compute capability 7.0. NVIDIA gives Linux driver 525.60.13 as the minimum for CUDA 12 minor-version compatibility. Driver features, compiled kernels and the installed wheel still determine whether a fit succeeds. `doctor --probe` runs a real histogram fit per visible GPU, checks the physical GPU UUID, and inspects the fitted Booster for both its CUDA device and its GPU histogram updater. Use `doctor --json` to inspect visible core and socket counts, process affinity, available memory, disk space, devices and package versions. Use 192 as a CPU budget only when the allocation exposes that many usable logical processors. [XGBoost installation guide](https://xgboost.readthedocs.io/en/release_3.0.0/install.html) · [XGBoost GPU requirements](https://xgboost.readthedocs.io/en/release_3.0.0/gpu/) · [NVIDIA compute capabilities](https://developer.nvidia.com/cuda/gpus/legacy) · [CUDA 12 driver compatibility](https://docs.nvidia.com/cuda/archive/12.6.2/cuda-toolkit-release-notes/index.html)

## Start the first analysis

With the revised TXT files and explanation workbook in the checkout, the default source is the repository. This one command submits all 18 paper hypotheses for a quick screen.

```bash
./apollo.sh start --preset quick
```

To use an existing continuous revision CSV on Apollo, set its actual path once. If available, keep the matching `*.revision-import.json` next to it. The backend checks the source SHA-256. It also accepts a registered dataset directory containing `input.csv`, the revision TXT directory with its workbook, or the revision ZIP.

```bash
DATA="$PWD/Revised_continuous_logger_data.csv"
./apollo.sh start --preset quick --data "$DATA" --gpus 0,1,2,3 --cpu-budget 192
```

For a short end-to-end test of the local feature baseline, add `--experiments local`. The full default set includes the matching `local-6` and the seven- and six-class versions of the other paper hypotheses. Later submissions in the same workspace can omit `--data` to reuse the last source.

| Preset | Scientific comparison | Execution |
| --- | --- | --- |
| `quick` | Fixed hyperparameters on the same representative animal holdout for every selected arm | One screening fit per arm and model, per-arm outputs and combined comparison table |
| `loao` | Prespecified fixed settings, each of the seven deer held out once | Independent outer-fold jobs, verified pooled predictions, paired comparisons and per-class results |
| `full` | Nested model selection using grouped inner folds restricted to the outer training animals | Independent outer-fold jobs, then separate deployment fitting, bundles, uncertainty estimates and combined reports |

Submit each of the following as a separate run after the preceding run completes or releases the workspace allocation.

```bash
./apollo.sh start --preset loao --gpus 0,1,2,3 --cpu-budget 192
./apollo.sh start --preset full --gpus 0,1,2,3 --cpu-budget 192 --trials 12 --inner-splits 3
```

The six-class task pools Running and Trotting as Fast locomotion. Both tasks retain the original one-second prediction targets, unlabelled sensor context and animal grouping. Each FULL fold and model owns its Optuna study. Independent studies execute concurrently across devices, while trials within one study retain deterministic proposal order. Fold checkpoints and the study configuration freeze the scientific design. Compare GPU and CPU class predictions and metrics using the benchmark's matched partitions.

## Calibrate the machine

Set `DATA` to an importer-produced CSV for the benchmark. Run this when the workspace allocation is free. `--detach` prints the console log and results directory and survives a normal SSH disconnect. Use a new output directory for each invocation.

```bash
./apollo.sh benchmark --data "$DATA" --gpus 0,1,2,3 --cpu-budget 192 \
  --trees 32,128 --repeats 2 --max-windows 20000 --measure-cv --detach
```

The throughput sweep measures CPU XGBoost, CPU Random Forest, single-GPU XGBoost and independent fits on the selected GPUs. The profiles compare identical train/test feature matrices, model sizes and seeds. `--max-windows` caps each benchmark partition separately after feature construction. `--measure-cv` adds a CPU fixed-parameter seven-animal CV run on the input dataset, then measures verified fold reuse. `benchmark.json` contains dataset and environment details, timing, device checks and CPU/GPU numerical differences. `throughput.csv` contains the measured layouts. Completed benchmark recommendations apply to a matching machine and resource allocation.

The development environment exposed CPU XGBoost and had no NVIDIA devices or SSH route to Apollo. Native V100 fit evidence, CPU/GPU parity and four-card throughput must be measured on the server using the commands above. The [benchmark report](apollo-benchmarks.md) records the available CPU measurements and their test conditions.

Each XGBoost GPU process owns one physical device, addressed inside the process as `cuda:0`. Random Forest uses CPU slots. The scheduler limits aggregate worker threads, observes NVIDIA free VRAM, reserves host RAM per active job and limits nested thread pools. Set `--threads-per-job` to override the selected thread layout. Increase `--job-ram-mib` above its 4 GiB default for workloads whose measured worker peak warrants more headroom. Use `--min-free-ram-mib` and `--min-free-vram-mib` to reserve additional free memory. A deliberate CPU-only sanity run uses `./apollo.sh start --preset quick --experiments local --cpu-only`.

## Monitor and recover

```bash
./apollo.sh status
./apollo.sh status --all
./apollo.sh logs --follow
./apollo.sh pause
./apollo.sh resume
./apollo.sh stop
./apollo.sh retry
```

`status` shows progress and resource assignments. The ETA becomes available when comparable completed work supplies timings. `logs --follow` shows scheduler events and preparation messages. Use `./apollo.sh logs --job JOB_ID --follow` for a specific worker. Replace `JOB_ID` with the ID shown by `status`. The commands select the most recent submission by default. Use `--run RUN_ID` to address an earlier run.

`pause` stops dispatching new jobs and lets active fits reach their job boundary. `stop` interrupts active jobs and retains verified results. `resume` restarts interrupted or paused work. After correcting a failed worker's cause, use `retry` to retry failed jobs. A fit interrupted before publishing its checkpoint may execute again. Completed jobs and folds are verified before reuse. Input, configuration or numerical-code mismatches produce a diagnostic and require a compatible checkout or a new run.

Detached subprocesses continue after ordinary shell logout. A reboot, allocation termination or a site's login-session cleanup can still stop them. Re-enter the same host and workspace and use `resume`. Jobs share the configured CPU/GPU budget within one Apollo workspace. Use the same workspace for jobs targeting the same devices. Independent users, other workspaces and unrelated CUDA applications need allocations coordinated by the host or cluster scheduler.

## Export and retain evidence

```bash
./apollo.sh export
./apollo.sh export --output "$HOME/deer-results/quick-review-01"
```

The first command verifies the results and prints their directory. The second copies them to a new destination including the frozen run plan and manifest. Open `workbench/index.html` on any machine to review the results, or use `workbench/overall.csv` and `workbench/paired_comparisons.json` directly. Export from the named source run with `./apollo.sh export --run RUN_ID --output NEW_DIRECTORY`. From another machine, for example:

```bash
scp -r apollo6500:deer-results/quick-review-01 .
```

The default workspace is `.apollo-work` in the checkout. For a large dataset, set `APOLLO_HOME` to a persistent local POSIX scratch volume before the first run and use the same value after reconnecting. The optional global switch `./apollo.sh --workspace /path/to/workspace status` selects it per invocation. Each run keeps its own manifest, checkpoints, logs, job receipts and outputs. The shared per-animal cache stores verified deterministic features in read-only memory-mapped matrices. Fold-specific fitting, imputation and tuning remain within the corresponding training partition.
