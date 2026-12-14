# Start Deer Studio on your computer

**Run the launcher once.** It selects a suitable installation for your computer. All four study models, training and evaluation work on CPU. On Windows and Linux, Studio checks for an NVIDIA graphics card automatically.

1. On [GitHub](https://github.com/waldstrom/czu-anna-adrian), choose **Code → Download ZIP**. Extract the entire folder somewhere you can write files, such as Documents. Allow about 736 MiB for the extracted project, including all paper recordings and the historical examples. Keep several more GB free for installation, prepared data and exports.
2. On **Windows**, go straight to the launcher. On **Linux or macOS**, first install 64-bit Python 3.12 with pip and venv. Use the [macOS installer](https://www.python.org/downloads/macos/) or your Linux distribution’s Python. On Ubuntu or Debian, install the corresponding `python3-venv` package if needed.
3. Connect to the internet and start the launcher for your system. Leave the window open while Studio downloads the required packages. Later starts reuse the local [Python environment](https://docs.python.org/3/library/venv.html) while it remains compatible.

| System | Start here |
| --- | --- |
| Windows | Double-click **launch_validation_studio.bat** in the extracted folder. Allow a few minutes for [automatic Python setup](#python-on-windows). |
| Linux | Open a terminal in the extracted folder and run `bash launch_validation_studio.sh`. |
| macOS | Open Terminal. Type `cd ` followed by a space, drag the extracted folder into Terminal and press Return. Run `bash launch_validation_studio.sh`. If XGBoost reports missing OpenMP, install [libomp](https://formulae.brew.sh/formula/libomp) with `brew install libomp` using [Homebrew](https://brew.sh/) and try again. |

On Linux and macOS the launcher checks the installed Python versions, starting with 3.12. It skips versions that cannot run the setup checks. If none work, it asks you to install Python with pip and venv.

The browser opens when the local server is ready. If needed, copy the URL printed after **Studio is ready** into your browser. Choose **Pre-trained → Apply model**. Keep the example, the six-class Motion model and the default confidence threshold. Choose **Run inference**. Check the timeline and **Export results**. This example uses a deer included in the deployment fit. Use **Paper Example** for held-out predictions and **Evaluation** for independent animal folds.

Press **Ctrl+C** in the launcher to stop the server. Recordings and analyses remain in `.validation_studio` by default. Keep this directory private and back it up before replacing the project folder. CPU and CUDA launchers use the same data directory. Run one instance per workspace.

## Python on Windows

The launcher checks that Python 3.12 x64 can actually run the setup script and create environments with pip. If the check fails, it tries the [Python install manager](https://docs.python.org/3/using/windows.html#installing-runtimes) and then [WinGet](https://learn.microsoft.com/en-us/windows/package-manager/winget/install) for your Windows account. It checks again after each attempt. If installation is unavailable, it looks for a working standard x64 CPython 3.10–3.14. The console shows which Python it used before checking for NVIDIA hardware.

**Managed or offline computer** — To skip automatic Python installation, set `STUDIO_PYTHON` to the full path of an existing supported interpreter. For example, in PowerShell opened in the extracted folder, replace the example path with your own and run both lines. The first installation of Studio packages still requires access to those packages.

```powershell
$env:STUDIO_PYTHON = "C:\Tools\Python312\python.exe"
.\launch_validation_studio.bat
```

Close that PowerShell window or run `Remove-Item Env:STUDIO_PYTHON` to return to automatic selection. If a previous CPU or CUDA environment has a missing interpreter or an incompatible Python version, Studio saves it with a dated `.backup-` suffix before rebuilding it. The original recordings and runs stay in `.validation_studio`.

## How Studio chooses the device

On **Windows x64 and Linux x86-64**, a normal launch checks for NVIDIA cards with `nvidia-smi`. When it finds one, Studio installs the [full XGBoost 3.0.5 package](https://pypi.org/project/xgboost/3.0.5/#files) in `.studio-cuda`, even if you already installed the CPU version. Allow extra time and disk space for the first download. Each launch verifies CUDA by training a small model and making predictions in a separate process. Look for **CUDA verified** in the console.

If setup or verification fails, Studio explains why and starts with the separate CPU environment in `.validation-venv`. It also uses CPU on macOS, including Apple Silicon, or if you have only Intel or AMD graphics. The [XGBoost installation guide](https://xgboost.readthedocs.io/en/release_3.0.0/install.html) lists supported platforms. Linux GPU wheels need glibc 2.28 or later.

**Optional overrides** are useful on managed computers or when troubleshooting. Close Studio first and run one command from the extracted folder. The CUDA option tries setup even when the driver tool is missing. Studio still falls back to CPU if verification fails.

| System | Skip GPU setup | Try CUDA directly |
| --- | --- | --- |
| Windows x64, PowerShell | `.\launch_validation_studio.bat --cpu` | `.\launch_validation_studio.bat --cuda` |
| Linux x86-64 | `bash launch_validation_studio.sh --cpu` | `bash launch_validation_studio.sh --cuda` |

### Check a run

1. In **Setup & hardware**, run the benchmark. The inventory lists cards, drivers and free memory. The CUDA test checks that XGBoost actually trained on the first visible device and made finite predictions.
2. Keep **Automatic** for inference and training. Choose **CPU** for short runs if GPU startup takes longer than the work itself. Signal processing, feature extraction and exports use the CPU.
3. Check the device recorded in the run console and `analysis.json`. When initialization or a recoverable GPU operation fails, Studio reports the reason and restarts model computation on CPU, including all validation folds. An unexpected native worker crash can still end the job. Choose **CPU** and rerun it.

The benchmark reports milliseconds for eight shallow boosting rounds and a prediction on 4,096 synthetic rows with 12 columns. The CPU benchmark uses one thread. These times exclude interpreter startup and feature extraction. See [a measured recording example](field-engine.md#resource-use) for a full analysis.

## If something goes wrong

| Symptom | Next step |
| --- | --- |
| Windows reports “No runtime installed that matches 3.12” | Use the updated launcher and check your connection. If automatic installation is blocked, try `py install 3.12` in PowerShell with the Python install manager or use the [Windows Python installer](https://www.python.org/downloads/windows/). Choose 3.12 x64 and double-click the launcher again. |
| No Python or no matching package | Check the interpreter printed in the console. Choose standard 64-bit Python 3.12 with pip and venv. Check `STUDIO_PYTHON` if you configured a specific interpreter. |
| Missing DLL on Windows | Install the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) for your architecture and reopen the launcher. |
| Missing `venv` or `ensurepip` on Linux | Install your distribution’s venv package for the Python version in use. On Ubuntu with its default Python, run `sudo apt install python3-venv` if you administer the computer. |
| Port already in use | Stop the previous Studio. Alternatively choose a separate workspace with `--port 8766 --data-dir "second-study"` after the launcher name. |
| GPU detected but probe says “built without CUDA” | This describes the installed XGBoost package. Close the previous launcher with **Ctrl+C**, start the updated launcher normally and look for **CUDA verified**. Studio tries one repair if it finds a CPU-only library in `.studio-cuda`. If detection failed, try the CUDA command above. |
| Setup falls back to CPU | Read the reason in `.validation_studio/setup.log` in the project folder. The launcher window also shows full package download errors. Check internet access, free disk space and the driver. Restart to retry, or use the CPU command above to skip the download. |
| GPU memory, driver or initialization error | Run `nvidia-smi`, close other GPU jobs you own, and check the [NVIDIA driver](https://www.nvidia.com/en-us/drivers/) and [XGBoost GPU requirements](https://xgboost.readthedocs.io/en/release_3.0.0/gpu/index.html). On managed machines, ask the administrator which GPU your process can use. Respect `CUDA_VISIBLE_DEVICES` assignments. Reduce tree depth or split recordings by deployment. |
| Python changed or the project moved | Close Studio and any terminal using the old environment, then relaunch. Check `.validation_studio/setup.log` for the interpreter and any repair details. If repair fails, rename only the affected package folder (`.validation-venv` or `.studio-cuda`) and retry. Preserve `.validation_studio`, which contains your work. |

For support, record the OS, Studio version, selected model, device, sampling audit and last console error. Remove private file paths, animal identifiers and other sensitive details before sharing.

## Manual CPU installation

If the launcher cannot install packages, run each line separately from the extracted project folder to see which step fails. If a previous installation failed, rename the affected .validation-venv directory first. These commands require no shell activation.

**Windows PowerShell**

```powershell
py -3.12 -m venv .validation-venv
.\.validation-venv\Scripts\python.exe -m pip install -r requirements-studio.txt
.\.validation-venv\Scripts\python.exe -m validation_studio --open
```

**Linux or macOS**

```bash
python3.12 -m venv .validation-venv
.validation-venv/bin/python -m pip install -r requirements-studio.txt
.validation-venv/bin/python -m validation_studio --open
```

For import formats and splitting, see [Recording import](recordings.md). For training choices and result files, see [Field analyses](field-engine.md).
