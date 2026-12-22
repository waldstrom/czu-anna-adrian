# Study recordings and examples

The [15 original DDMT exports](revision-dataset/) and [event codebook](explanation_revision_data.xlsx) are the complete source data for the paper’s FULL cross-validation run. The files are included in both the Git repository and its ZIP download. You can inspect the results, verify the inputs and prepare the recordings in a single download.

The [Deer Studio Scientific Use License 1.0](../LICENSE) allows free, unlimited scientific use of these recordings, annotations, event codes, metadata and historical datasets, including use outside Deer Studio. Commercial use, including commercial SaaS and training commercial models, is reserved to Adrian F. Meyer and Anna Pilská. Anyone else needs written permission from both.

When sharing a dataset or an extract, include the license and notices, document changes and dates, and provide the data in editable, machine-readable form with the metadata needed to interpret them. Please [cite the study](../CITATION.cff).

## Find a deer

Each row is one biological individual and one outer validation fold. Files are in recording order. Select a filename to open the original TXT on GitHub. For a large file use **Download raw file**. Logger numbers are hardware IDs and can recur across deer. Keep the leading zero in `032`.

| Deer | Logger | Original recording files | Sensor samples | Scored seconds |
|---|---|---|---:|---:|
| **DT1** | 032 | [032_DT1.txt](revision-dataset/032_DT1.txt) · [032_DT1_2.txt](revision-dataset/032_DT1_2.txt) · [032_DT1_3.txt](revision-dataset/032_DT1_3.txt) | 305,016 | 17,178 |
| **DT2** | 168 | [168_DT2.txt](revision-dataset/168_DT2.txt) | 387,004 | 2,558 |
| **DT3** | 172 | [172_DT3.txt](revision-dataset/172_DT3.txt) | 110,743 | 1,092 |
| **DT4** | 182 | [182_DT4.txt](revision-dataset/182_DT4.txt) | 360,860 | 1,802 |
| **DT5** | 168 | [168_DT5_2.txt](revision-dataset/168_DT5_2.txt) · [168_DT5_3.txt](revision-dataset/168_DT5_3.txt) · [168_DT5_4.txt](revision-dataset/168_DT5_4.txt) | 823,014 | 28,357 |
| **DT6** | 172 | [172_DT6.txt](revision-dataset/172_DT6.txt) · [172_DT6_2.txt](revision-dataset/172_DT6_2.txt) · [172_DT6_3.txt](revision-dataset/172_DT6_3.txt) | 703,496 | 28,236 |
| **DT7** | 182 | [182_DT7.txt](revision-dataset/182_DT7.txt) · [182_DT7_2.txt](revision-dataset/182_DT7_2.txt) · [182_DT7_3.txt](revision-dataset/182_DT7_3.txt) | 702,242 | 23,912 |
| **All seven** | **4 loggers** | **15 files** | **3,392,375** | **103,135** |

The original filenames and directory layout are preserved to keep the study manifest and analysis scripts compatible. DT5 starts at suffix `_2` in the recorded study inventory. Each source occurs exactly once. The [machine-readable index](recordings.json) includes recording times, measured rates, byte sizes, SHA-256 checksums and fold assignments. No time zone was supplied.

## Explore or train

1. [Start Deer Studio](../docs/install.md) and open **Paper Example → Study files**. Download any original TXT, the workbook or the inventory. Select all deer or a subset. The app checks the files and applies the study event codes automatically.
2. Choose **Open in Inference** to apply a fitted model. **Prepare for Training** opens the same observations for a new local fit. Keep all files for an individual in the same fold. Leave-one-animal-out validation requires at least two eligible animals.
3. To read the folder manually, choose **Files or folder → Choose folder** and select only `example_data/revision-dataset/`. Enable the paper event codes. The logger files already contain the animal identifiers.
4. To inspect the original held-out results, use **Paper Example** or the [300 recording summaries](../models/paper_series.csv). A desktop training run uses local settings. Follow the [FULL protocol](../docs/full-cv.md#reproduce-the-evidence) to repeat the paper’s nested hyperparameter search.

![Select the original recordings by animal or download individual files](../docs/images/deer-study-files.png)

The original clock averages 10.388 Hz across within-file intervals. Keep measured time near 10 Hz. Unlabelled observations and Other supply signal context. A second contributes to the validation score only if it is complete and has a consistent eligible reference label. The same 103,135 seconds are scored for each of the 20 comparisons.

### One example to check first

[032_DT1_3.txt](revision-dataset/032_DT1_3.txt) contains 46,748 samples. The deployment fit predicts 4,749 seconds including unlabelled periods. The paper’s independent evaluation held out all three DT1 recordings together. Only [2,376 seconds from this file](../models/paper_example.csv) qualified for scoring. The [opening preview](preview.json) is derived from this same file.

![Observed and held-out predicted behaviour for the third DT1 recording](../models/paper_example.png)

## Verify the source data

The [checksum manifest](archive.json) covers all 19 original files. From the project root the following check uses Python's standard library. It compares the raw bytes with the recorded study hashes, checks logger and deer identifiers on each row, and reconciles the recording inventory with the [study results](../models/evaluation.json).

```sh
python scripts/build_recording_inventory.py --check
```

For a stronger check, rebuild the exact analysis input in temporary storage using [the Studio environment](../docs/full-cv.md#reproduce-the-evidence). Both checks leave the originals unchanged. Keep local analysis files and edited data outside the source directory.

## Earlier datasets kept for historical analyses

| File | Purpose |
|---|---|
| [merge_train_data_ID.zip](merge_train_data_ID.zip) | Earlier identified training export. Use `merge_train_data_ID/XGB_all_logger.csv` once. Its 1,111,106 labelled rows already include the four component CSVs in the archive. |
| [animal_recording_metadata.csv](animal_recording_metadata.csv) | Author-provided recording bounds, counts and enclosures for the earlier whole-second CSV. The continuous TXT exports have their own clocks and row counts. |
| [red_deer_examples.zip](red_deer_examples.zip) | Original inference example containing `test_all_wo_other.csv`. |

Keep these historical sources separate from the 15-file FULL analysis. Combining them would mix different preprocessing and time conventions and could duplicate observations.
