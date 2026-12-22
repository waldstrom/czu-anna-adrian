# Install Deer Studio

**You can train and apply models on a CPU.** Start with a short recording on your laptop or desktop. A workstation helps with long deployments and repeated model fits. You can measure both on your own machine before committing to a large job.

## First start

1. On [GitHub](https://github.com/waldstrom/czu-anna-adrian), choose **Code → Download ZIP**. Extract the entire ZIP into a writable local folder. Leave several GB free for dependencies, recordings, prepared tables and exports.
2. Connect to the internet for the first installation. Follow the row for your system. The launcher keeps Python packages in the project folder. Subsequent starts reuse them until the environment or requirements change.
3. Leave the terminal open. When **Studio is ready** appears, your browser should open automatically. Otherwise copy the printed local URL into a modern browser. No account is needed.
4. Press **Ctrl+C** in the terminal to stop the server after you finish. Closing a browser tab leaves local jobs running.

| Platform | Start in the extracted folder |
| --- | --- |
| Windows x64 | Double-click **launch_deer_studio.bat**. It looks for compatible Python installations and can install Python 3.12 for your Windows account. |
| Linux x86-64 | Install 64-bit Python 3.12 with pip and venv, then run `bash launch_deer_studio.sh`. On Ubuntu or Debian, install your interpreter’s matching venv package if needed. |
| macOS – limited and untested | CPU only. Try the [standard Python 3.12 installer](https://www.python.org/downloads/macos/) and `bash launch_deer_studio.sh` in Terminal. If XGBoost cannot load OpenMP, see [libomp](https://formulae.brew.sh/formula/libomp). |

### Check your installation

For a quick test without opening a browser, run one of the following commands. It checks the application imports, trains a small XGBoost classifier on synthetic data and checks its predictions. It leaves your study data untouched. Omit the options for a normal launch.

| Windows PowerShell | Linux terminal |
| --- | --- |
| `.\launch_deer_studio.bat --cpu --setup-only` | `bash launch_deer_studio.sh --cpu --setup-only` |

For an end-to-end check, open **Pre-trained → Apply model**. Keep the example recording, six-class Motion and the default threshold. Select **Run inference**, inspect the timeline and export a CSV. This animal contributed to the fitted model. For held-out predictions, open **Paper Example**. To practice training before importing your own files, select **Try synthetic data**.

## Bring your own study

- [Check your columns, units and clock](recordings.md) with one short, representative file. Start with the three acceleration axes. Choose Relative posture if you lack magnetometry.
- [Train a model](field-engine.md) with labeled records and stable biological animal IDs. Include repeated deployments under the same animal ID. Use held-out animals to estimate transfer to new individuals.
- [Benchmark your workflow](field-engine.md#workflow-benchmark) in **Setup & hardware → Run benchmark**. The test measures preparation, feature extraction, inference, exports and a training fit. These are performance measurements. They do not estimate accuracy on your study.
- For long deployments, [choose a time interval](recordings.md#import-a-time-interval) or [process one recording at a time](field-engine.md#batch-inference). Training combines the eligible windows in memory. Check the [analysis limits](field-engine.md#resource-use) before a joint fit.

## Data and upgrades

Recordings, fits and run history live in `.deer_studio/field` by default. Both CPU and CUDA use this workspace. An existing `.validation_studio/field` is reused in place if the new location has no `field` directory. This keeps earlier Deer Studio work accessible on upgrade.

Stop Studio and back up your workspace before upgrading. When extracting a new copy, point it to the previous workspace with `--data-dir` or copy the **whole workspace** into the new project folder. Select the folder containing `field`, one level above your recordings and runs. Do not copy Python environments. Keep one running server per workspace and only open workspaces you trust.

For a permanent study folder outside the application, run the same command each time. Paths containing spaces need quotes.

```powershell
.\launch_deer_studio.bat --data-dir "$HOME\Documents\Deer study"
```

```bash
bash launch_deer_studio.sh --data-dir "$HOME/Deer study"
```

With no explicit path, the environment variable `CZU_STUDIO_DATA` overrides the default workspace. To use a different local port, append `--port 8766`. For a terminal without a desktop, append `--no-open` and open the printed URL in a browser on the same computer. The app listens on the local loopback address.

## CPU and optional NVIDIA acceleration

On Windows x64 and Linux x86-64 the launcher checks `nvidia-smi`. When it finds a GPU, it installs the [full XGBoost package](https://pypi.org/project/xgboost/3.0.5/#files) into `.studio-cuda` and verifies a fit and prediction. Linux GPU wheels need glibc 2.28 or newer. Expect a larger first download. Look for **CUDA verified** in the terminal.

If the check fails, Studio explains the reason and tries the CPU environment in `.studio-cpu`. The CPU profile uses [CPU-only XGBoost](https://pypi.org/project/xgboost-cpu/3.0.5/#files) on Windows and Linux. Intel or AMD graphics need no special setup. On macOS the standard XGBoost package runs on CPU.

| Option | When to use it |
| --- | --- |
| No options | Automatic device selection for normal use. |
| `--cpu` | Skip GPU setup. Suitable for initial tests, small jobs and computers with limited storage. |
| `--cuda` | Try NVIDIA setup directly if automatic detection failed. CPU fallback remains available. |
| `--help` | List the launcher options and local server settings. |
| `--version` | Display the Deer Studio version. |

The **Automatic** setting uses verified CUDA for XGBoost. Data preparation, feature extraction and exports use the CPU. For short runs, GPU startup may take longer than the work it saves. Check the run console and `analysis.json` for the actual device. If a native driver crash ends a job, restart with `--cpu`.

## Python on Windows

The launcher prefers standard 64-bit CPython 3.12. It also accepts 3.10–3.14 when the required packages are available. It checks for working venv and ensurepip modules. If no interpreter passes, it tries the [Python install manager](https://docs.python.org/3/using/windows.html#installing-runtimes) and then [WinGet](https://learn.microsoft.com/en-us/windows/package-manager/winget/install) for your account.

On a managed computer, set `STUDIO_PYTHON` to the full path of an existing interpreter to bypass automatic Python installation. Package installation still requires access to an approved package source.

```powershell
$env:STUDIO_PYTHON = "C:\Tools\Python312\python.exe"
.\launch_deer_studio.bat
```

Close the PowerShell window or run `Remove-Item Env:STUDIO_PYTHON` to restore automatic selection. On Linux the equivalent is `STUDIO_PYTHON=/usr/bin/python3.12 bash launch_deer_studio.sh`.

## Troubleshooting

The terminal shows package download errors. The launcher records its main decisions in `.deer_studio/setup.log` in the project folder, or alongside an existing older workspace there. This log is separate from the run history selected by `--data-dir`.

| Symptom | What to do |
| --- | --- |
| No usable Python on Windows | Install [Python 3.12 x64](https://www.python.org/downloads/windows/) or use `py install 3.12` with the Python install manager. Reopen the launcher. |
| Missing DLL on Windows | Check the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) for x64. |
| Missing venv or ensurepip on Linux | For the default Ubuntu Python, use `sudo apt install python3-venv` if you administer the computer. A different Python version needs its corresponding venv package. |
| No matching package | Check the printed Python version, operating system, package source and internet access. Use standard 64-bit CPython 3.12 with binary wheels. Free-threaded builds are unsupported. |
| Port in use | Stop the previous launcher or use `--port 0` for a free port with a separate workspace. Copy the new URL from the terminal. |
| GPU unavailable or memory error | Try `--cpu`. For NVIDIA, check `nvidia-smi`, the [driver](https://www.nvidia.com/en-us/drivers/) and allocated devices. For large runs, shorten the interval or reduce tree depth. |
| Python changed or project moved | Close Studio and any active environment, then relaunch. The launcher backs up incompatible virtual environments with a dated suffix. If needed, rename only `.studio-cpu` or `.studio-cuda` and retry. Preserve the data workspace. |

For support, include the OS, Studio version, device, model, sampling audit and last error. Remove sensitive paths, animal IDs and location details first.

## Manual CPU installation

If you need to inspect each installation step, run these commands from the extracted project folder. They use a dedicated virtual environment without activation.

**Windows PowerShell**

```powershell
py -3.12 -m venv .studio-cpu
.\.studio-cpu\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-studio.txt
.\.studio-cpu\Scripts\python.exe -m deer_studio --open
```

**Linux or experimental macOS**

```bash
python3.12 -m venv .studio-cpu
.studio-cpu/bin/python -m pip install --only-binary=:all: -r requirements-studio.txt
.studio-cpu/bin/python -m deer_studio --open
```
