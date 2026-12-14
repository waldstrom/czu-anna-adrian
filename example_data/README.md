# One recording to explore

[032_DT1_3.txt](032_DT1_3.txt) is the third continuous export from deer DT1. It contains 46,748 measurements with their original timestamps on 14 March 2019. The average frequency is 9.843 Hz. Deer Studio preserves these timestamps. [The codebook](explanation_revision_data.xlsx) defines the study’s event labels. Event 0 and Other contribute sensor context only.

![Annotated and held-out predicted behaviour in the example](../models/paper_example.png)

The [2,376 eligible seconds](../models/paper_example.csv) were scored with a model that never saw DT1. In **Inference**, the all-animal deployment model also predicts the unlabelled periods and covers 4,749 seconds. Its outputs on a familiar animal illustrate the application. Use [the independent folds](../docs/full-cv.md) to assess generalisation. The [preview](preview.json) for the opening screen can be regenerated with `python -m scripts.build_preview`.

Open **Paper Example** to review [all 15 recordings across 20 models](../docs/full-cv.md#explore-all-15-recordings). Only the optional raw-data replay uses the single TXT on this page.

## Reproduce the full study

The original files remain in [the pre-v2 revision](https://github.com/waldstrom/czu-anna-adrian/tree/d8fb5a154e99b8c4d0dd286dca266c811913f02c/example_data). A full Git clone can restore the 15 TXT files (565 MiB) for **Validation Studio** from the project root.

```sh
python scripts/restore_study.py
```

The script reads the pinned Git objects locally and verifies the [SHA-256 manifest](archive.json). Existing files must match. The restored folder is ignored by Git. In **Inference** or **Training**, choose **Files or folder → Choose folder**, select `revision-dataset`, enable the paper event codes and import. The example is already part of the folder. From a ZIP checkout, obtain the complete recordings from the linked revision and put them in `example_data/revision-dataset/`.

For the earlier identified CSV analysis only, add `--legacy` to recover `merge_train_data_ID.zip`. Use its combined `merge_train_data_ID/XGB_all_logger.csv` once. The other files are components of that same table. The [original metadata](animal_recording_metadata.csv) and [earlier audit](../docs/training-data-ID.md) describe that generation of the data. It had whole-second clocks and its own assumptions.
