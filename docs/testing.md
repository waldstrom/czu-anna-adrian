# Verifying a Deer Studio checkout

## Check the results without installing the application

Use standard 64-bit Python 3.12 from the extracted project root. On Linux the command may be `python3`. On Windows you can use `py -3.12`.

```sh
python scripts/verify_results.py
python reproduction/verify.py
python scripts/build_recording_inventory.py --check
```

The first command compares timelines with summary tables and works without any raw recordings. The second verifies the original search code, package pins, 16 study inputs and four fitted models. The third checks the recording clocks, sample counts, animal IDs and holdout assignments. See the [reproducibility guide](../REPRODUCIBILITY.md) for the ROC AUC checks and release procedure. [Study methods](full-cv.md#reproduce-the-evidence) covers assembling the input table and independently reproducing the research analysis.

## Check a CPU installation

Use [the launcher check](install.md#check-your-installation) to train and predict on a small input. For the automated suite, create a separate virtual environment in the project root. It installs the CPU package even if a GPU is available.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-studio-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

**Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-studio-dev.txt
.venv/bin/python -m pytest -q
```

The [CPU checks](https://github.com/waldstrom/czu-anna-adrian/actions/workflows/deer-studio.yml) run on Windows and Linux for pull requests targeting main. Run from a complete checkout. Several integration tests read original recordings or model files. The tests use temporary workspaces. The suite covers numerical features, file import, temporal boundaries, grouped predictions, the job queue, exports, the local server, launcher repair and hardware checks. Some tests exercise only the native Windows or POSIX shell.

## Exercise the interface

With the test environment’s Python executable, install `playwright` using `-m pip install playwright` and then run `-m playwright install chromium`. To use a locally installed compatible Chrome or Chromium instead, set `STUDIO_CHROME` to its executable path. Run each script directly from the project root using the same test interpreter.

| Script | What it exercises |
| --- | --- |
| `tests/field_help_flow.py` | Hover, focus, Escape, nested help and small screens |
| `tests/field_browser_flow.py` | DT1 import, predictions, DDMT exports, custom training, holdouts, continued training, evaluation, study data and mobile layout |
| `tests/field_slice_flow.py` | Calendar selection, original bytes, clocks and large text files |
| `tests/field_stream_flow.py` | Deferred import, sparse dates and block processing |
| `tests/field_timeline_flow.py` | Mapping, time selection, VeDBA and replay |
| `tests/field_queue_flow.py` | Batch pause, reload, retry and bulk downloads |
| `tests/field_benchmark_flow.py` | CPU timing, report download, cancellation and hardware status |

The tests start their own local server on an available port. The workflow benchmark uses a large synthetic fit. The real GPU path requires a separate check on an NVIDIA workstation.
