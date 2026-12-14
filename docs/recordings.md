# Importing collar recordings

Try **Inference → Import files → Use paper example** to inspect [a DDMT text export](../example_data/032_DT1_3.txt). Review the trace, sample count, inferred rate and recording dates before running a model. The supplied file covers one deer and is suitable for trying prediction. Leave-one-animal-out validation requires multiple independent individuals.

## Prepare your own files

1. Export the original acceleration axes in **g**. Keep the collar orientation and axis signs consistent across deployments. Inspect a stationary interval to check whether acceleration magnitude is close to 1 g. An already smoothed export can change model behaviour.
2. Include the three magnetic axes if recorded. Verify the same axis order, units and calibration as the training data. For acceleration alone, choose **Relative posture** or train an acceleration-only model. Remove unused magnetic columns entirely. Do not fill them with zeros.
3. Include the most precise timestamps available, ideally milliseconds. Leave **Source Hz** blank to use the measurements. If no timestamps exist, enter the known **source** rate. This generates a relative clock starting on 1 January 1970, with no evidence of actual dates, gaps or clock drift.
4. Select one or more files with the same import settings. Open **Recordings & animal IDs** to review the audit and download the prepared CSV. Each recording keeps a separate session. Assign the same animal ID across all files from one individual, even if the animal wore different collars.
5. If the same logger recorded different animals in succession, choose **Split**, enter the original row ranges and assign each animal. In the browser, both endpoints count, the first measurement is row 1, and the header is excluded. After importing a subset, row 1 refers to its first selected measurement. Overlapping ranges of the same source cannot be assigned twice. The analysis prepares each range independently before filtering.

### Columns

CSV, TXT and TSV accept a header and comma, tab or semicolon separators. UTF-8 is recommended. Tab and semicolon files may use decimal commas. Each measurement belongs on its own line. DDMT COL is a special case with no header and exactly three tab-separated columns in acceleration X, Y, Z order. Enter its source Hz.

| Field | Accepted examples and interpretation |
|---|---|
| Acceleration | `Acc_x`, `Acc_y`, `Acc_z` or `Ax`, `Ay`, `Az`. All three are required. |
| Magnetometry | `Mag_x`, `Mag_y`, `Mag_z` or `Mx`, `My`, `Mz`. All three or none. |
| Time | ISO 8601 `Timestamp`, or `Date` and `Time hh:mm:ss.ddd` in day-first DDMT format. Explicit offsets are converted to UTC. Wall clocks without a time zone remain unchanged. |
| Individual | `Animal_ID` or `Individual_ID`. Leading zeros are preserved. For study-style `Filename` values such as `032_DT1`, the biological ID is `DT1`. Otherwise confirm a missing ID before training. |
| Recording | `Recording_ID`, `Session` or `Filename` identifies a deployment. A change of recording or animal always starts a new segment. |
| Reference behaviour | Optional for inference. Use `Category`, `Label`, `Behaviour`, `Behavior` or a DDMT `Marked event` code for training. Text labels take precedence. Empty labels and event code 0 provide sensor context. |
| VeDBA | Optional. The supplied column is flagged in the audit. Studio derives a consistent trace from the original axes. |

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

Magnetic axes that are all empty or all zero throughout the selected data are treated as absent. These profiles supply sensor input only. Export labelled text to train a model. For other firmware, merged files, unsupported binary layouts, external-device `.ddmt` files or uncertain timing, use DDMT to export the original axes and millisecond times as delimited text. Renaming a binary file cannot convert its contents.

## How Studio handles sampling

**Continuous segments averaging 9–11 Hz keep their original samples and measured timestamps.** One-second model windows follow elapsed time. Natural logger jitter can give different sample counts per second. The rate estimate is the number of observed intervals divided by their elapsed duration. The audit also gives the reciprocal median interval. Gaps between sessions contribute to neither estimate.

- A backward or repeated precise timestamp starts a new session. For a nominal 10 Hz clock, the hard gap is above 150 ms. For other rates the threshold is 1.5 times the median positive interval within an animal and recording.
- A clock containing only repeated whole seconds needs approximate fractions. Studio uses the row order and count in each second, or the declared source frequency if supplied. Short or ambiguous inputs can require **Source Hz**. This approximation cannot recover missing timing information.
- Outside 9–11 Hz, Studio creates a 100 ms grid starting at the first measurement, stopping at or before the last. For faster streams it first applies a fourth-order, zero-phase Butterworth low-pass filter at 4.5 Hz in sample order. Sensor values then use linear interpolation and labels use the nearest observation. No interpolation crosses a session break. A slower source cannot recover unobserved movements through upsampling. Validate the model locally when using substantially different acquisition rates.
- The preview VeDBA trace smooths acceleration with a five-sample, second-order Savitzky–Golay filter, then subtracts the local static acceleration on each axis and computes the Euclidean norm. The static estimate uses all measurements within one second either side of the current time, clipped to the segment. Short segments with fewer than five samples skip smoothing. Model features are recalculated from the axes in their own partitions.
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

## Oversized recordings

The browser accepts up to 64 files and 512 MiB per batch, subject to a **128 MiB limit per file**. A selection may contain up to one million source rows and one million prepared rows. Use shorter intervals when upsampling. A run accepts up to two million prepared rows, subject to available memory.

For a large recording, first try exporting separate deployments or days from DDMT. To split a plain delimited file locally, run the following command from the repository root in the Studio Python environment. Replace the input name and use a new output directory.

```bash
python -m validation_studio.recordings large.txt parts --rows 250000
```

Each part preserves the header and original lines. The filename records its first data row. Keep the same individual ID across parts. Splits create boundaries, so centred feature windows near each edge may lose context. For files without timestamps, every separate part starts its own relative clock. For binary recordings, split in DDMT.
