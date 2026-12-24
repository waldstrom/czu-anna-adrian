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

The timelines contain discrete predictions. Recomputing AUC requires the probability ranks for every scored second. The single DT1 example and the sampled precision–recall curves cannot supply those ranks.

If the archive includes `models/oof/`, use Python with the [Studio dependencies](docs/install.md) or the [research environment](reproduction/README.md#prepare-the-research-environment). The following command reads the compressed predictions, checks the original CSV hashes, class mappings, holdouts, supports and average precision, then recomputes the three tables. Omit `--out` to verify without exporting. The output folder must be new.

```sh
python scripts/roc_auc.py --out reproduced-auc
```

### Import the original Apollo predictions

For a checkout without `models/oof/`, the required inputs are `predictions_oof.csv` and `probability_columns.json` under `outputs/cv/<candidate-id>/` for each of the 20 IDs in [overall.csv](models/overall.csv). Keep the CSVs byte-for-byte intact. In Bash on the original host, set `APOLLO_HOME` to the workspace containing `runs/` and run

```bash
(
  cd "${APOLLO_HOME:?Set APOLLO_HOME}/runs/20261214T001521Z-ef91646f0d/outputs" || exit 1
  set -- cv/*/{predictions_oof.csv,probability_columns.json}
  [ "$#" -eq 40 ] || { echo "Expected 20 CSVs and 20 class maps" >&2; exit 1; }
  tar -czf "$HOME/Deer-Studio-OOF.tar.gz" -- "$@"
)
```

Transfer that file to the analysis host. From the project root, with the archive in your home directory, run

```bash
mkdir apollo-input
tar -xzf "$HOME/Deer-Studio-OOF.tar.gz" -C apollo-input
python scripts/roc_auc.py --import-cv apollo-input/cv
```

The importer verifies all 20 candidates and compares 130 class scores, 140 deer scores and both macro averages per candidate within an absolute tolerance of `1e-9`. It creates `models/oof/<candidate-id>/predictions_oof.csv.gz` and the corresponding JSON maps only after all checks pass. It refuses to overwrite an existing package.

## Repeat the full experiment

Follow the [Linux runner instructions](reproduction/README.md) for CPU or GPU execution, then [rebuild the tables and models](docs/full-cv.md#rebuild-the-tables-and-model-packages) in a fresh directory. The original design used 12 tuning trials, three inner splits grouped by animal and seven outer folds per candidate. A new fit can differ numerically. Verify it against its own run outputs and compare its metrics with the reference results.

## Build the Zenodo ZIP

Maintainers can run `python scripts/build_release.py` from a clean Git checkout with the verified probabilities present. This creates `dist/Deer-Studio-2.4.0.zip`, rooted at `Deer-Studio-2.4.0/`, and prints its SHA-256. It packages committed files and the 40 verified probability files. Git configuration, CI workflows, local workspaces and untracked training outputs stay outside the ZIP.

For a preview before the probabilities arrive, use `python scripts/build_release.py --allow-missing-oof`. The script refuses to overwrite a previous ZIP.
