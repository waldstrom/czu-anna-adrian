# Reproducing the Deer Studio 2.4.0 study

**Anna Pilská and Adrian F. Meyer** · [Software citation](CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25597833)

Run the commands from the extracted project root. The reference run is `20261214T001521Z-ef91646f0d`. The original [scientific source hashes](models/provenance.json) and [pinned research packages](reproduction/requirements-apollo.txt) identify the implementation used for the paper.

## Three checks without training

Use Python 3.11 or 3.12. These checks use only the standard library. On Windows, `py -3.12` can replace `python`.

```sh
python reproduction/verify.py
python scripts/build_recording_inventory.py --check
python scripts/verify_results.py
```

| Check | Expected result |
| --- | --- |
| Archive identity | 23 scientific module hashes, dependency pins, 15 original recordings, the event workbook and four fitted models |
| [Recording inventory](example_data/README.md) | 3,392,375 raw samples from seven deer, 103,135 scored one-second windows per candidate |
| [Held-out timelines](models/paper_series.csv) | 300 timelines, 20 candidates and 140 animal holdouts |

Every outer fold excludes one deer and all its recordings. The four distributed XGBoost models were subsequently fitted on all seven deer for deployment. Use the held-out results to assess transfer between animals.

| Candidate | Accuracy | Pooled macro F1 | Mean deer macro F1 | Pooled macro ROC AUC | Mean deer macro ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `motion-6` | 76.27% | 74.63% | 75.07% | 0.941880 | 0.953945 |
| `posture-no-mag-6` | 77.72% | 72.50% | 71.11% | 0.931400 | 0.948126 |
| `motion` | 75.72% | 65.06% | 64.68% | 0.940843 | 0.959582 |
| `posture-no-mag` | 77.43% | 63.50% | 62.62% | 0.939396 | 0.953506 |

## ROC AUC

[Overall](models/roc_auc/overall.csv) · [By behaviour](models/roc_auc/classes.csv) · [By deer](models/roc_auc/animals.csv)

These tables retain the full precision of the original Apollo `metrics_summary.json` reports. The pooled macro is the mean of the one-versus-rest AUCs after combining the seven holdouts. The mean per deer first averages within each deer over behaviours with both positive and negative examples, then gives all seven deer equal weight.

The [out-of-fold predictions](models/oof/) include **2,062,700 rows**. Each of the 20 candidates has 103,135 one-second windows. A row identifies the test animal, recording, fold, time interval, observed and predicted behaviour, and the probabilities for every class. The original sensor-window metadata is preserved. Join across candidates by `session_id` and `window_start_ns` within the same behaviour definition.

Use Python with the [Studio dependencies](docs/install.md) or the [research environment](reproduction/README.md#prepare-the-research-environment). Run this from the project root to verify the original Apollo CSV hashes, class maps, fold coverage, class counts and average precision, then recompute the AUCs. The script compares all 130 class scores, 140 deer scores and both macro averages for every candidate to an absolute tolerance of `1e-9`. Omit `--out` to check without exporting.

```sh
python scripts/roc_auc.py --out reproduced-auc
```

### Read one candidate

Each folder contains a compressed Parquet table and the original JSON mapping from probability columns to behaviour names. Use the mapping for that candidate because the six- and seven-class tasks have different labels. For example, this prints the first few six-class Motion predictions for the held-out deer DT1.

```python
from pathlib import Path
import json
import pandas as pd

folder = Path("models/oof/motion-6")
columns = json.loads((folder / "probability_columns.json").read_text())
data = pd.read_parquet(folder / "predictions_oof.parquet")
dt1 = data.loc[data.animal_id == "DT1", ["timestamp", "label", "prediction", *columns]]
print(dt1.rename(columns=columns).head())
```

The Parquet tables preserve every original score. XGBoost probabilities fit exactly in 32 bits. Random Forest probabilities retain 64 bits. To recover the original CSV bytes for any candidate, use `original_csv` from [scripts/roc_auc.py](scripts/roc_auc.py). Its SHA-256 must match `predictions_sha256` in [overall.csv](models/overall.csv).

```python
from hashlib import sha256
from scripts.roc_auc import original_csv

raw = original_csv(folder / "predictions_oof.parquet")
print(sha256(raw).hexdigest())
```

## Repeat the full experiment

Follow the [Linux runner instructions](reproduction/README.md) for CPU or GPU execution, then [rebuild the tables and models](docs/full-cv.md#rebuild-the-tables-and-model-packages) in a fresh directory. The original design used 12 tuning trials, three inner splits grouped by animal and seven outer folds per candidate. A new fit can differ numerically. Verify it against its own run outputs and compare its metrics with the reference results.

## Build the Zenodo ZIP

From a clean Git checkout, use the Studio or research Python environment and run `python scripts/build_release.py`. It verifies the inputs, held-out scores and probability tables, then writes `dist/Deer-Studio-2.4.0.zip` under one `Deer-Studio-2.4.0/` folder and prints the SHA-256. Only committed files are packaged. Git settings, CI workflows, local workspaces and untracked training outputs stay outside the ZIP. Move any previous ZIP before rebuilding.
