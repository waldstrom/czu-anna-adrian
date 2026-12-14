# Start Deer Studio on your computer

**Start with the CPU.** It runs all four study models, training and evaluation. Try the included recording before importing your own files.

1. Install **64-bit Python 3.12** with pip and venv. Get the [Windows installer](https://www.python.org/downloads/windows/) or the [macOS installer](https://www.python.org/downloads/macos/). On Ubuntu or Debian, use your distribution’s Python 3 and install the corresponding `python3-venv` package if needed.
2. On [GitHub](https://github.com/waldstrom/czu-anna-adrian), choose **Code → Download ZIP**. Extract the entire folder somewhere you can write files, such as Documents. Keep a few GB of free disk space.
3. Start the launcher for your system. The first start downloads packages over the internet. Later starts reuse the local [Python environment](https://docs.python.org/3/library/venv.html) unless the requirements change.

| System | Start here |
| --- | --- |
| Windows | Double-click **launch_validation_studio.bat** in the extracted folder. Keep the console window open. |
| Linux | Open a terminal in the extracted folder and run `bash launch_validation_studio.sh`. |
| macOS | Open Terminal. Type `cd ` followed by a space, drag the extracted folder into Terminal and press Return. Run `bash launch_validation_studio.sh`. If XGBoost reports missing OpenMP, install [libomp](https://formulae.brew.sh/formula/libomp) with `brew install libomp` using [Homebrew](https://brew.sh/) and try again. |

The browser opens when the local server is ready. If needed, copy the URL printed after **Studio is ready** into your browser. In **Inference**, keep the example, the six-class Motion model and the default confidence threshold. Choose **Run inference**. Check the timeline and **Download files**. This example uses a deer included in the deployment fit. Use **Paper Example** for held-out predictions and **Evaluation** for independent animal folds.

Press **Ctrl+C** in the launcher to stop the server. Recordings and analyses remain in `.validation_studio` by default. Keep this directory private and back it up before replacing the project folder. CPU and CUDA launchers use the same data directory. Run one instance per workspace.

## Optional NVIDIA acceleration

The default launcher uses `.validation-venv`. For a compatible NVIDIA card, first run `nvidia-smi` in your terminal. If it lists a card and driver, stop Studio and launch the optional build from the project folder.

| System | Command |
| --- | --- |
| Windows x64, PowerShell | `.\launch_validation_studio.bat --cuda` |
| Linux x86-64 | `bash launch_validation_studio.sh --cuda` |

This installs a separate `.studio-cuda` environment. Expect a larger download. The launcher leaves your CPU setup available. Launch without `--cuda` to return to it. Both profiles use XGBoost 3.0.5 to keep model files interchangeable and support the V100 workflow. The [XGBoost installation guide](https://xgboost.readthedocs.io/en/release_3.0.0/install.html) lists supported platforms. Linux GPU wheels require glibc 2.28 or later. The desktop app uses one visible NVIDIA device. Use CPU on macOS, including Apple Silicon, and for AMD or Intel graphics.

1. In **Setup & hardware**, run the benchmark. The inventory reports physical NVIDIA cards and free memory. A separate process tests a real fit and finite predictions, then checks that XGBoost used its CUDA training algorithm. A driver listing alone cannot establish this.
2. Choose **Automatic** or **CUDA with CPU fallback** for the analysis. Inference defaults to CPU. Signal processing, feature extraction and exports still use the CPU. Short runs can finish faster there because the GPU has a startup cost.
3. Check the device recorded in the run console and `analysis.json`. When initialization or a recoverable GPU operation fails, Studio reports the reason and restarts model computation on CPU, including all validation folds. An unexpected native worker crash can still end the job. Choose **CPU** and rerun it.

The benchmark reports milliseconds for eight shallow boosting rounds and a prediction on 4,096 synthetic rows with 12 columns. The CPU benchmark uses one thread. These times exclude interpreter startup and feature extraction. See [a measured recording example](field-engine.md#resource-use) for a full analysis.

## If something goes wrong

| Symptom | Next step |
| --- | --- |
| No Python, or no matching package | Check `py -3.12 -V` on Windows or `python3.12 -V` on Linux/macOS. Use 64-bit Python 3.12. To choose a specific interpreter set `STUDIO_PYTHON` to the executable path before starting the launcher. |
| Missing DLL on Windows | Install the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) for your architecture and reopen the launcher. |
| Missing `venv` or `ensurepip` on Linux | Install your distribution’s venv package for the Python version in use. On Ubuntu with its default Python, run `sudo apt install python3-venv` if you administer the computer. |
| Port already in use | Stop the previous Studio. Alternatively choose a separate workspace with `--port 8766 --data-dir "second-study"` after the launcher name. |
| GPU detected but probe says “built without CUDA” | Restart with `--cuda`. Check the launcher reports `.studio-cuda`. If installation failed, read the error above the CPU fallback message. |
| GPU memory, driver or initialization error | Run `nvidia-smi`, close other GPU jobs you own, and check the [NVIDIA driver](https://www.nvidia.com/en-us/drivers/) and [XGBoost GPU requirements](https://xgboost.readthedocs.io/en/release_3.0.0/gpu/index.html). On managed machines, ask the administrator which GPU your process can use. Respect `CUDA_VISIBLE_DEVICES` assignments. Reduce tree depth or split recordings by deployment. |
| Python changed or the project moved | Close Studio, rename the affected package folder (`.validation-venv` or `.studio-cuda`) and relaunch. Preserve `.validation_studio`, which contains your work. |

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
