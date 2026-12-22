# Repeat the red deer model search

Extract the complete Deer Studio ZIP to a writable directory. Run the commands below **from the top level of the extracted archive**, alongside `models/` and `example_data/`. There is no Git step. The original study runner is isolated here so ordinary Deer Studio users do not need to install it.

## Check the archive

With Python 3.11 or 3.12, check the scientific source files, dependency pins, 15 recordings, event workbook and four fitted models. The second command recomputes the published scores from the held-out timelines. Both use only the Python standard library.

```bash
python3 reproduction/verify.py
python3 scripts/verify_results.py
```

The original scientific code and Linux runner are preserved from `bd4511e51277a9f43a8b2b7d5ff07ad031129974`. That identifier records their origin. The [study manifest](../models/provenance.json) contains hashes for 23 scientific modules and all 16 inputs. The additional launcher, scheduler and supporting modules are included here. Only the command-line workflow is supported in this snapshot. The [Deer Studio license](../LICENSE) applies to both the code and bundled data.

## Prepare the research environment

Use Linux x86-64 with glibc 2.28 or later, Bash and CPython 3.12 with `venv` (study version 3.12.3). Setup also accepts 3.11. It needs access to a Python package index or a local wheel collection. It installs the [pinned packages](requirements-apollo.txt) into `reproduction/.apollo-venv`, including the CUDA-capable XGBoost build even on a CPU host. An NVIDIA card is optional.

```bash
APOLLO_SETUP_PYTHON=python3.12 bash reproduction/apollo.sh setup
bash reproduction/apollo.sh doctor
reproduction/.apollo-venv/bin/python reproduction/verify.py --plan
```

The last command is an optional check before a long run. It assembles all 3,392,375 samples in temporary storage, compares the input checksum and builds the original 20-candidate plan with 140 animal holdouts. It checks the settings against the four model packages. It starts no training jobs and needs no GPU. A missing `nvidia-smi` diagnostic from `doctor` is expected on a CPU host.

## Submit one FULL run

Choose **one** hardware configuration below. Keep the 12 trials, three animal-grouped inner splits and full candidate set. The scheduler uses the [source recordings](../example_data/README.md) and finds the workbook one directory above them. It writes new files to `reproduction/.apollo-work` by default. For a larger disk, set `APOLLO_HOME` to an absolute directory on a persistent Linux filesystem before starting and keep that setting for all subsequent commands.

**CPU only** – adjust the thread budget to your allocation.

```bash
bash reproduction/apollo.sh start --preset full --data "$PWD/example_data/revision-dataset" \
  --cpu-only --cpu-budget 8 --threads-per-job 8 --trials 12 --inner-splits 3
```

**Original GPU allocation** – four 32 GB NVIDIA V100s and 88 logical CPUs. Adjust physical GPU indices and the CPU budget to the available hardware. The probe fits a small model on each visible GPU.

```bash
bash reproduction/apollo.sh doctor --probe
bash reproduction/apollo.sh start --preset full --data "$PWD/example_data/revision-dataset" \
  --gpus 0,1,2,3 --cpu-budget 88 --threads-per-job 8 --trials 12 --inner-splits 3
```

The 18 experiment definitions include two Motion variants that each fit XGBoost and Random Forest, giving 20 candidates. Each holds out all recordings of one deer in turn. Inner tuning uses only the other animals. After the seven folds, the runner fits a separate model on all seven deer for each candidate. The original run took 8 h 37 min 39 s. CPU runtime and numerical results can differ.

## Monitor and recover

`start` returns a run ID while the scheduler continues in the background. Keep the host and allocation running. These commands select the latest submission. Add `--run YOUR_RUN_ID` to inspect another run.

```bash
bash reproduction/apollo.sh status
bash reproduction/apollo.sh logs --follow
```

Use `pause` to let active jobs finish, `resume` to continue a paused or interrupted run, and `retry` after correcting a failed job. Keep the same source files, workspace and environment. Wait for **COMPLETED** and **140/140** outer folds, including completion of the final fits and report job.

Keep the entire run directory. The standalone report export omits records used by the study builder. Continue with [rebuilding and verifying the study tables and model packages](../docs/full-cv.md#rebuild-the-tables-and-model-packages).
