# Importing collar recordings

Try **Pre-trained → Apply model → Files or folder → Use paper example** to inspect [a DDMT text export](../example_data/revision-dataset/032_DT1_3.txt). Review the trace, sample count, inferred rate and recording dates before running a model. The supplied file covers one deer and is suitable for trying prediction. For a practice fit, use [seven synthetic animals](first-study.md#2-run-a-small-training-exercise). Leave-one-animal-out validation requires multiple independent individuals.

## Prepare your own files

1. Export the original acceleration axes in **g**. Keep the collar orientation and axis signs consistent across deployments. Inspect a stationary interval to check whether acceleration magnitude is close to 1 g. An already smoothed export can change model behaviour.
2. Include the three magnetic axes if recorded. Verify the same axis order, units and calibration as the training data. For acceleration alone, choose **Relative posture** or train an acceleration-only model. Remove unused magnetic columns entirely. Do not fill them with zeros.
3. Include the most precise timestamps available, ideally milliseconds. Leave **Source Hz** blank to use the measurements. If no timestamps exist, enter the known **source** rate. This generates a relative clock starting on 1 January 1970, with no evidence of actual dates, gaps or clock drift.
4. In **Inference** or **Training**, open **Files or folder**. Use **Choose files** for individual recordings or **Choose folder** to include its subfolders. Relative paths remain visible in the app. Hidden and unsupported files are skipped.
5. For a folder such as `Study/DT1/May.txt`, enable **Use the immediate subfolder as the animal ID** if `DT1` is the biological individual. This fills missing IDs only. A folder organised by date, site or logger number is unsuitable for this option. Use the same ID for one animal across files and collars.
6. Check **Column mapping preview** and **Source rate, row interval & binary settings**. These settings apply to every file selected together. In inference, [choose dates to import](#import-a-time-interval) or use the whole-file option. For training and binary recordings choose **Import files**. **Stop after file** keeps successful imports.
7. Check **Last import → Import report** for the prepared files, part counts, rates, warnings and skipped files. **Download report** saves the JSON record. Duplicate file contents with overlapping selected rows are excluded even if the filenames differ. The report and audit contain study paths and identifiers, so check them before sharing.
8. In **Review data & ranges**, review the animal IDs and download each part’s audit. Fully prepared recordings also offer **Prepared CSV with VeDBA**. If an animal ID is missing, enter it and choose **Use ID for all parts** when the whole recording belongs to one animal.
9. If the same logger recorded different animals in succession, choose **Split**, enter the original row ranges and assign each animal. Row numbers in the browser always refer to the original file, even after importing a subset. Both endpoints count and the first measurement is row 1, excluding the header. For example, use 1–3200 for one deer and 3201–6400 for the next. Each manual range is processed separately to keep its filtering and model context within that range.

**Run history → Saved imports → Select all** reopens a folder or group of recordings in import order, including all its available parts. Use the saved analysis above it to recover any later changes to ranges and animal IDs.

![Selecting a folder of two study recordings and checking the column mapping](images/deer-folder-import.png)

### Columns

CSV, TXT and TSV accept a header and comma, tab or semicolon separators. UTF-8 is recommended. Tab and semicolon files may use decimal commas. Each measurement belongs on its own line. Keep the header within 64 KiB and 128 columns. DDMT COL is a special case with no header and exactly three tab-separated columns in acceleration X, Y, Z order. Enter its source Hz.

Before importing, select a file in **Column mapping preview** to see the original column numbers and headers, Studio fields, expected units, transformations and reasons for exclusions. Check axis units yourself. Studio applies no unit conversion to text axes. A full timestamp takes precedence over separate date and time columns. Smoothed aliases such as `Acc_x_sm` are ignored.

After import, **Column mappings** shows each part’s mapping. For [indexed recordings](#oversized-recordings), headers identify potential channels. Studio checks their values during inference. An all-zero magnetic triplet can disappear and a malformed VeDBA column can become unavailable. **Download report** groups parts with the same mapping under `column_profiles`. Each **Audit JSON** includes `column_mapping` and `ignored_columns`.

| Field | Accepted examples and interpretation |
|---|---|
| Acceleration | `Acc_x`, `Acc_y`, `Acc_z` or `Ax`, `Ay`, `Az`. All three are required. |
| Magnetometry | `Mag_x`, `Mag_y`, `Mag_z` or `Mx`, `My`, `Mz`. All three or none. |
| Time | ISO 8601 `Timestamp`, or `Date` with `Time hh:mm:ss` or `Time hh:mm:ss.ddd` in day-first DDMT format. Explicit offsets convert to UTC. Wall clocks without a time zone remain unchanged. |
| Bookmark | `Bookmark number` helps separate overlapping blocks in crowded whole seconds. Ordinary changes keep the same session. |
| Individual | `Animal_ID` or `Individual_ID`. Leading zeros are preserved. For study-style `Filename` values such as `032_DT1`, the biological ID is `DT1`. Otherwise confirm a missing ID before training. |
| Recording | `Recording_ID`, `Session` or `Filename` identifies a deployment. A change of recording or animal always starts a new segment. |
| Reference behaviour | `Category`, `Label`, `Behaviour`, `Behavior` or a DDMT `Marked event` code. Text takes precedence. During inference `Category A` and other labels are references only. They never filter predictions. |
| VeDBA | Studio calculates `vedba` from the original axes. A valid unsmoothed `VeDBA` column in g is also retained as `vedba_ddmt` for [optional use in inference](field-engine.md#choose-the-vedba-signal). |

A minimal labelled file with a header looks like this. Supply longer continuous recordings to cover the feature windows.

```csv
Animal_ID,Recording_ID,Timestamp,Acc_x,Acc_y,Acc_z,Label
003,collar-7,2026-04-11T09:00:00.000,0.055,-0.989,0.122,Resting
003,collar-7,2026-04-11T09:00:00.091,0.052,-0.991,0.126,Resting
003,collar-7,2026-04-11T09:00:00.182,0.059,-0.984,0.119,Resting
```

Only enable the paper code mapping if your annotations use [the study codebook](../example_data/explanation_revision_data.xlsx). Codes 1–6 map to Vigilance, Walking, Running, Foraging, Resting and Trotting. Code 8 is Sleeping. Codes 0 and 7 (Other) are unlabelled context. Otherwise the importer keeps nonzero codes as labels.

### Wildbyte and DDMT binary files

**Experimental.** The [DDMT manual, chapter 1](https://github.com/DDMT-Software/DDMT/blob/main/DDMT%20User%20Manual%2002%20May%202024.pdf) distinguishes binary logger TXT files from human-readable exports. The readers implement these specific layouts from the [DDMT release of 4 November 2026](https://github.com/DDMT-Software/DDMT/blob/26883b5fed9254863d793f7f8994a88b746717d8/DDMT04112026.zip). Tests cover constructed byte fixtures, and the study archive contains text exports only. **Compare a short interval against a trusted DDMT export** before interpreting predictions. Check timestamps, signs, scale and the number of samples.

| Input | What Studio reads |
|---|---|
| Native Daily Diary Thumb 32 GB SPA, binary `.txt` or `.bin` | Confirm Thumb hardware in the dialogue. Studio expects two header sectors with an SPA identifier and supported range code, then 38 acceleration and magnetometer samples per 512-byte sector. It uses the sector date, sample second markers, Thumb axis convention and scale. A reset flag, chopped recording or invalid clock stops import. |
| Unmerged DDMT `.raw` with RS identifier | Reads the six fixed-point channels and whole-second calendar fields. Other RAW layouts are rejected. |
| DDMT `_accel_binary_*.bin` | Reads ten-channel float records, using the first six axes. Enter source Hz because no timestamp channel is available. This export can contain smoothed acceleration and offset-corrected magnetic axes. |

Magnetic axes that are all empty or all zero throughout the selected data are treated as absent. These profiles supply sensor input only. Attach a separate label CSV or export labelled text for training. For other firmware, merged files, unsupported binary layouts, external-device `.ddmt` files or uncertain timing, use DDMT to export the original axes and millisecond times as delimited text. Renaming a binary file cannot convert its contents.

## Separate observations

Use **Add label CSV** in **Inference** or **Training** when a field observer kept a separate log. Select the sensor files first and check the animal IDs. The dialog offers a template with the first source ID and clock. Store the field log outside a folder of sensor files so the importer can distinguish the two.

Save four columns as UTF-8 CSV or TSV. The limit is 8 MiB and 100,000 intervals. An example for one animal is

```csv
animal_id,start,end,label
007,2026-01-01 08:00:00.000,2026-01-01 08:00:12.500,Walking
007,2026-01-01 08:00:19.000,2026-01-01 08:00:44.000,Resting
```

- Keep leading zeros. Match the assigned biological ID and the imported sensor clock, including the date. Use `YYYY-MM-DD HH:MM:SS` with optional fractional seconds and no zone suffix. For a recording imported with an explicit UTC offset use its converted UTC clock.
- Intervals include their start and exclude their end. Leave unobserved time empty, as between the two rows above. Intervals for one animal cannot overlap. Adjacent entries of the same class are joined. For one animal, the same clock times apply to every selected session, so separate runs are appropriate when clocks reset to overlapping dates.
- The attached CSV replaces all embedded labels in the selection, including for animals absent from the CSV. **Use embedded labels** switches back. Choose **Run inference** or **Start training** to apply the new selection. Studio preserves the original CSV and its checksum with the run.
- On inference, match model class names. Case differences are accepted only for unambiguous names. During training, capitalisation distinguishes local classes. See [comparison rules and excluded seconds](field-engine.md#compare-observations).

Re-import older resampled files to regenerate their labels with v2.2 gap handling. Native recordings retain their measured sampling clock.

## How Studio handles sampling

**Continuous segments averaging 9–11 Hz keep their original samples and measured timestamps.** One-second model windows follow elapsed time. Natural logger jitter can give different sample counts per second. The rate estimate is the number of observed intervals divided by their elapsed duration. The audit also gives the reciprocal median interval. Gaps between sessions contribute to neither estimate.

- A backward or repeated precise timestamp starts a new session. For a nominal 10 Hz clock, the hard gap is above 150 ms. For other rates the threshold is 1.5 times the median positive interval within an animal and recording.
- For repeated whole seconds, Studio estimates fractions from the row order and sample count within each second. **Source Hz** sets a fixed spacing instead. A crowded second alone no longer rejects an otherwise usable file. The audit lists the maximum count, dense seconds and possible overlaps. **Check original rows** shows up to eight examples per part with timestamps and row numbers. A second crossing a part boundary can appear twice.
- In a crowded second, distinct bookmark blocks can represent overlapping recordings. Studio keeps them in separate sessions. Review repeated intervals before pooling time budgets. For a count that exceeds the declared rate or the 1,000 Hz limit per stream, check the reported rows, time column and logger settings. Leave **Source Hz** blank for automatic timing. Reconstructed fractions cannot recover missing timestamps or establish whether a sample was duplicated.
- Outside 9–11 Hz, Studio creates a 100 ms grid starting at the first measurement, stopping at or before the last. For faster streams it first applies a fourth-order, zero-phase Butterworth low-pass filter at 4.5 Hz in sample order. Sensor values then use linear interpolation. Each 100 ms cell retains a label only if the overlapping observations agree. A missing label leaves a gap. Conflicting labels mark a transition. The importer holds the current annotation until the next measurement. No interpolation crosses a session break. A slower source cannot recover unobserved movements through upsampling. Validate the model locally when using substantially different acquisition rates.
- The calculated VeDBA trace smooths acceleration with a five-sample, second-order Savitzky–Golay filter, then subtracts the local static acceleration on each axis and computes the Euclidean norm. The static estimate uses all measurements within one second either side of the current time, clipped to the segment. Short segments with fewer than five samples skip smoothing. When resampling is necessary, the supplied DDMT trace follows the same filtering and interpolation as the axes. Negative filter undershoots are clipped to zero.
- In the JSON audit, `sampling` is `native`, `resampled` or `mixed` across segments. For synthetic clocks, `native` means the declared rate was retained. The [held-out sampling check](full-cv.md#timing-and-sampling) also evaluates deliberately forcing every segment onto the 10 Hz grid.

### Measured rates in the FULL run

All 3,392,375 records from the original 15 files were within the accepted range at the recording level. Intervals spanned 90–112 ms with a median of 100 ms in every file. Pooling within-recording intervals gives **10.38836 Hz**. These estimates describe exported timestamps and do not independently establish the acquisition settings.

| Recording | Average Hz | Recording | Average Hz | Recording | Average Hz |
|---|---:|---|---:|---|---:|
| 032_DT1 | 9.843222 | 168_DT5_3 | 10.445378 | 172_DT6_3 | 10.445421 |
| 032_DT1_2 | 9.843191 | 168_DT5_4 | 10.445599 | 182_DT4 | 10.445561 |
| 032_DT1_3 | 9.843131 | 172_DT3 | 10.445674 | 182_DT7 | 10.445657 |
| 168_DT2 | 10.445604 | 172_DT6 | 10.445076 | 182_DT7_2 | 10.445638 |
| 168_DT5_2 | 10.445610 | 172_DT6_2 | 10.445663 | 182_DT7_3 | 10.445317 |

## Import a time interval

1. In **Apply model** or **Custom model → Inference**, select CSV, TXT, TSV or COL text files. Leave **First data row** at 1 and **Last data row** empty. Enter **Source Hz** for files without timestamps. Import these separately from dated recordings.
2. The calendar opens automatically for multiple text files or at least 32 MiB in total. For a smaller single file, choose **Choose dates first**. The browser scans the clocks locally in 4 MiB blocks. To skip the scan, use the whole-file button, for example **Stream entire file**.
3. The initial interval covers up to one hour for a single file and the full span for multiple files. Green bars mark hours containing samples. Select a day, then use **Extend selection** or Shift-click another day to span dates. Adjust **Move interval** or enter **From** (inclusive) and **Until** (exclusive). **All dates** restores the full span.
4. Check the file and sample counts and transfer size. For multiple files, expand **Review rows** to see original row numbers and exclusions. Files that failed the scan or have fewer than two matching samples are skipped. **Import interval** transfers just the matching rows and headers. The [Time explorer](field-engine.md#time-explorer) can narrow the inference further. Reopen the originals to go beyond the imported dates.

Keep each measurement on one line of up to 64 KiB. Use `DD/MM/YYYY` or `YYYY-MM-DD` with `HH:MM:SS` and optional fractions. Boundaries have millisecond precision unless repeated whole seconds must stay together. Check time zones across files. If a clock reset makes the selection non-contiguous in a file, widen the dates or import the whole file and select the inference interval afterwards.

For a browser-selected interval the SHA-256 covers the transferred data including any header. The audit records `file_slice` with the original byte size, modification time, row offset and transferred size. Keep the original file and check overlaps manually when comparing differently cut copies.

## Oversized recordings

**Studio divides large recordings automatically.** The original files stay unchanged. During inference import, if the selected transfer totals at least 32 MiB, Studio indexes the text files by time, recording and labels. The transfer size is calculated **after** any browser date selection. A small interval from a huge file can therefore receive full preparation.

Indexed files retain the local source rows and clock. Studio reads sensor values, checks channels and computes VeDBA in blocks when the model runs. It aims for 200,000 source rows per block, adjusting for rate, recording length and resource limits. A sensor error can appear during inference. For training, continuation or a prepared CSV, import through **Training**. Smaller transfers and supported binary inputs also receive full preparation.

| Scope | Limit |
|---|---|
| Import | Up to 1,024 supported files, with disk checks during transfer and preparation. The part format supports at most 2,048 parts and 256 GiB per source |
| Internal part | Up to 128 MiB, one million selected source rows and one million prepared rows |
| Calendar, overview or batch | Up to 65,536 selected ranges across files |
| Single analysis, including each file in a batch | Up to 2,048 ranges and 20,000 continuous segments. Inference can stream more than 50 million prepared samples |
| Training | Up to 50 million prepared samples and one million labelled windows, subject to memory availability |

Keep at least 1 GiB free **in addition to** temporary uploads, local source copies, indexes, any prepared tables and results. A complete upload needs space for two source copies temporarily. Studio checks free space during transfer and preparation. A failed import leaves earlier successful files available. If a job reaches a limit, narrow the dates, choose fewer ranges or [run a batch](field-engine.md#batch-inference).

For standard imports the audit records the original file SHA-256, part index and count, source row bounds and a checksum of the local part. JSON uses zero-based, half-open bounds. For a full single recording, a null `source_stop` means the end of the file. For example, the browser range 1–3200 corresponds to JSON `source_start` 0 and `source_stop` 3200.

**Keep consecutive parts together and in order.** The analysis can carry the elapsed-time window grid and surrounding model context across adjacent full parts of the same continuous recording and animal. A removed part, new ID, clock break or manual range creates a boundary. For low-rate inputs a normal interval spanning two consecutive parts can be interpolated at analysis time. Separate per-part CSVs and previews omit this interval. Rate detection, anti-alias filtering and resampling run within each part, so border values can differ from a single pass through the entire file. No model context is shared between distinct recordings.
