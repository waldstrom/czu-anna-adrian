# Example data and recording metadata

This folder contains the identified study training data, its animal-level recording metadata, and a historical inference example. Use the identified study archive for the reviewer-validation workflow.

## Files

| File | Contents and use |
| --- | --- |
| [merge_train_data_ID.zip](merge_train_data_ID.zip) | Study archive containing the combined `merge_train_data_ID/XGB_all_logger.csv` and four component logger CSVs. The combined file contains **1,111,106 labeled sensor rows**, seven biological individuals, and seven behavior classes. |
| [animal_recording_metadata.csv](animal_recording_metadata.csv) | Author-supplied recording bounds, row counts, and enclosure for each of the seven source `Animal_ID` values. UTF-8, comma-separated, with a header row. |
| [red_deer_examples.zip](red_deer_examples.zip) | Historical inference example used with [run_example_inference.ipynb](../run_example_inference.ipynb). Use the identified study archive above for new grouped validation runs. |

## Import the study data into Validation Studio

1. From the repository root, double-click `launch_validation_studio.bat` on Windows, or run `bash launch_validation_studio.sh` on Linux or macOS. The launcher requires Python 3.10 or newer. Manual installation is described in the [Studio guide](../docs/validation-studio.md).
2. In **Data**, select **Use repository training data**. Uploading `merge_train_data_ID.zip` directly is also supported.
3. Import only **`merge_train_data_ID/XGB_all_logger.csv`**. It is already the complete concatenation of the four logger exports. Importing the combined file and its components together would count every observation twice.
4. Review the proposed column mapping, individual-ID policy, timestamp reconstruction, and downloadable audit files before continuing to validation and model fitting.

The combined CSV has these 20 source columns:

```text
Animal_ID,Category,Bookmark number,Acc_x,Acc_y,Acc_z,Mag_x,Mag_y,Mag_z,Date,Time hh:mm:ss,Total secs,Acc_x sm,Acc_y sm,Acc_z sm,VeDBA,Mag X smoothed,Mag Y smoothed,Mag Z smoothed,VeDBA smoothed
```

Use the original-axis columns for the proposed new preprocessing workflow. The names alone do not confirm raw acquisition or upstream filtering history; retain that provenance qualification. The [complete training-data audit](../docs/training-data-ID.md) documents column mapping, class support, source hashes, repeated records, and the timing assumptions.

## Animal identity and recording overview

The `DT1` through `DT7` suffixes identify the **seven biological individuals**. The numeric prefix identifies logger hardware, so `032_DT1` means logger `032` on individual `DT1`. Preserve `Animal_ID` and logger prefixes as strings, including leading zeros. Logger `168` was reused for DT2 and DT5, `172` for DT3 and DT6, and `182` for DT4 and DT7. Group leave-one-animal-out validation by the DT suffix, rather than by the four hardware identifiers.

The table below mirrors [animal_recording_metadata.csv](animal_recording_metadata.csv). The original date and time formatting and enclosure names are preserved.

| Animal_ID | Start date | Start time | End date | End time | Rows | Enclosure |
| --- | --- | --- | --- | --- | ---: | --- |
| `032_DT1` | 28.02.2019 | 14:59:14 | 14.03.2019 | 15:53:30 | 175,362 | Hutě pod Třemšínem |
| `168_DT2` | 13.08.2024 | 19:15:44 | 14.08.2024 | 5:22:32 | 28,793 | Uhříněves |
| `168_DT5` | 16.08.2024 | 16:50:39 | 18.08.2024 | 14:48:27 | 302,602 | Uhříněves |
| `172_DT3` | 12.08.2024 | 19:19:18 | 14.08.2024 | 0:45:45 | 32,131 | Uhříněves |
| `172_DT6` | 15.08.2024 | 16:39:27 | 20.08.2024 | 14:45:53 | 303,736 | Uhříněves |
| `182_DT4` | 14.08.2024 | 0:37:51 | 14.08.2024 | 23:24:00 | 19,722 | Uhříněves |
| `182_DT7` | 21.08.2024 | 16:32:20 | 23.08.2024 | 14:46:12 | 248,760 | Uhříněves |
| **Total** | | | | | **1,111,106** | **Two enclosures** |

### Metadata fields and verification

| Field | Meaning and format |
| --- | --- |
| `Animal_ID` | Exact source identifier used to join metadata to `XGB_all_logger.csv`; one row per identifier. Store as text. |
| `Start_date`, `End_date` | Calendar dates in `DD.MM.YYYY` format. Parse day-first. The training CSV uses slash-separated day-first dates. |
| `Start_time`, `End_time` | Whole-second times in `H:MM:SS` or `HH:MM:SS` format, preserved as supplied. No timezone was supplied. |
| `Rows` | Number of source sensor records for that identifier, excluding the header. These are pre-validation row counts, including retained repetitions. |
| `Enclosure` | Author-provided enclosure name. DT1 is assigned to Hutě pod Třemšínem; DT2 through DT7 are assigned to Uhříněves. Preserve the UTF-8 Czech characters. |

On **10 December 2026**, every supplied row count and start/end timestamp was checked against the complete combined CSV. All seven counts and chronological minima/maxima matched, with zero timestamp parsing failures and no unexpected animal identifiers. Bounds were computed chronologically, rather than taken from the first and last source rows. Enclosure assignments are author-provided metadata and cannot be verified from the sensor values alone.

The bounds describe the **extent of available source records, including intervening gaps**. Subtracting start from end does not give continuously recorded, annotated, or video-observed duration. These bounds do not establish collar deployment dates. No timezone, fractional acquisition timestamps, or sampling frequency can be inferred from this metadata.

This CSV is a documentary companion to the study data. It is not a predictor file or an automatic Studio metadata import. The Studio's author-metadata import uses the separate schema in [templates/animal_metadata.csv](../templates/animal_metadata.csv), with fields such as `animal_id` and `site_id`. When preparing that template, use the biological individual (`DT1`, etc.) for `animal_id` and the supplied enclosure for `site_id`; retain the full source ID and observed bounds in `notes`. Populate deployment fields only from confirmed deployment records.

## Timing, repetitions, and validation

The training export provides only whole-second timestamps. Under the explicitly selected `uniform_within_second` policy, the importer distributes each animal/second's rows evenly within that second in original CSV order, and records the approximation in its audit files. The source CSV remains unchanged. Assigned fractions are approximate times, not recovered measurements or proof of uniform 10 Hz acquisition.

Repeated sensor values, repeated annotation blocks, and conflicting behavior labels are retained. The audit reports their exact source line numbers and block membership. Repetition flags do not themselves remove records from training, testing, or inner validation; ordinary embargo and feature-window eligibility rules still apply and are reported separately.

In **Validation**, the default temporal block length is **15 seconds**, with a separately configurable **3-second exclusion gap**. Both can be changed in the interface. These fixed intervals are not verified biological bouts. Leave-one-animal-out validation uses the seven DT individuals; smoothing and feature construction are isolated within the outer and inner partitions. See the [Studio guide](../docs/validation-studio.md) for the full workflow and reviewer outputs.
