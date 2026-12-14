# Training data with logger and individual IDs

Historical audit of the earlier ZIP, available via [archive recovery](../example_data/README.md). The [completed FULL run](full-cv.md) used continuous TXT recordings with measured timestamps.

## Current outcome

The delivered ZIP contains **1,111,106 labelled sensor rows for seven animals and seven behaviour classes**. The four hardware loggers were reused across animals. The Studio imports the correct combined CSV and preserves every source row and existing label. The user has explicitly chosen **`uniform_within_second`**: distribute each displayed second's rows evenly in original CSV order, retain repetitions and overlaps, and disclose the assigned times and exact source lines. The profile therefore reports **ready under this approximation, subject to the ordinary engine checks**.

No models were fitted during this data audit. The original CSV bytes, timestamps, labels and sensor values remain unchanged. A separate derived timeline assigns approximate fractional times; no source records are deduplicated or removed. **Assigned fractions are not recovered measurements or evidence of measured 10 Hz acquisition.** The auditable summary is [training-data-ID-audit.json](training-data-ID-audit.json). Counts below were measured from the complete files on 10 December 2026; they are not sample-preview estimates. The earlier blocked assessment is retained in the JSON as history of the policy decision.

## Which file to import

The uploaded `merge_train_data_ID.zip` and repository `example_data/merge_train_data_ID.zip` are byte-identical:

```text
ZIP SHA256: 0562c086196d18548314cdea7d99e556f5620231d69e49b4e6545a60fca2ae4c
ZIP bytes:  96082136
```

Select exactly **`merge_train_data_ID/XGB_all_logger.csv`**. Its SHA256 is `22a4f12db4b27f8383a2f99de2b27de982b9906d91c4c2444147903dc7ff86f7`; it contains 199,236,621 bytes and 1,111,106 data rows.

| CSV member | Data rows | Purpose |
| --- | ---: | --- |
| `032_DT1_with_ID.csv` | 175,362 | Logger 032 component |
| `168_DT_with_ID.csv` | 331,395 | Logger 168 component |
| `172_DT_with_ID.csv` | 335,867 | Logger 172 component |
| `182_DT_with_ID.csv` | 268,482 | Logger 182 component |
| `XGB_all_logger.csv` | 1,111,106 | Complete aggregate of the four components |

The aggregate is the exact ordered concatenation of the four components in all 20 shared columns. This was verified by canonical row serialization and SHA256, not inferred from filenames or row counts. Both normalized row streams have SHA256 `94bfc9a306eaa42419a7f580764a6045e8017a9be8f3336b5bb0b0b8666f7347`. The 032 and 168 components additionally contain `V20`, which is blank on every row. Importing the aggregate and the components together would double the dataset.

The ZIP importer extracts only the selected member to the caller's chosen destination. It never expands the archive directory tree or concatenates members. Archive/member identity and hashes remain in provenance. An unknown ZIP containing multiple CSVs without a unique aggregate requires an exact member selection. Duplicate member names, unsafe paths, symbolic links, encrypted entries, and selected CSVs above the 512 MB limit are refused.

## Animal identity and logger reuse

The supplied identity definition is explicit: the `DT` suffix identifies the biological individual; the numeric prefix identifies logger hardware. The profile proposes `animal_id_policy: "logger_individual_suffix"`. The original `Animal_ID` string is retained, and the engine exports the crosswalk used by grouped validation. IDs and logger prefixes are metadata and never predictors.

| Source Animal_ID | Biological individual | Hardware logger | Rows | Classes represented | Recorded dates |
| --- | --- | --- | ---: | ---: | --- |
| `032_DT1` | `DT1` | `032` | 175,362 | 6 | 28 February, 1 March, 14 March 2019 |
| `168_DT2` | `DT2` | `168` | 28,793 | 7 | 13–14 August 2024 |
| `172_DT3` | `DT3` | `172` | 32,131 | 7 | 12 and 14 August 2024 |
| `182_DT4` | `DT4` | `182` | 19,722 | 7 | 14 August 2024 |
| `168_DT5` | `DT5` | `168` | 302,602 | 7 | 16–18 August 2024 |
| `172_DT6` | `DT6` | `172` | 303,736 | 7 | 15, 19 and 20 August 2024 |
| `182_DT7` | `DT7` | `182` | 248,760 | 7 | 21–23 August 2024 |

Logger 168 was used on DT2 and DT5; logger 172 on DT3 and DT6; logger 182 on DT4 and DT7. Grouping by logger alone would produce four groups and merge different animals. The DT suffix is therefore the outer-validation grouping variable. If an animal later receives replacement hardware, its different source IDs must remain in the same animal holdout while hardware changes remain signal-session boundaries.

`Bookmark number` is annotation metadata. It identifies exported annotation intervals here; it is **not** verified as a unique physical recording, independently observed biological bout, deployment identifier, or independent statistical replicate. Do not map it to `session` merely to make overlapping animal timestamps appear unique. The suggested session mapping remains empty; genuine deployment/session information can be supplied when documented.

## Class support

These are exported row counts, before any new validation exclusions or feature construction. A zero below means that no rows with that label occur for that animal in this file. It does not establish that the animal never performed the behaviour.

| Animal | Resting | Foraging | Vigilance | Sleeping | Walking | Trotting | Running | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DT1 | 17,271 | 41,747 | 83,262 | 0 | 29,475 | 1,774 | 1,833 | 175,362 |
| DT2 | 6,589 | 1,894 | 10,066 | 6,463 | 3,360 | 391 | 30 | 28,793 |
| DT3 | 11,759 | 1,371 | 7,845 | 4,522 | 6,243 | 329 | 62 | 32,131 |
| DT4 | 9,681 | 1,923 | 151 | 6,636 | 1,187 | 72 | 72 | 19,722 |
| DT5 | 155,471 | 64,715 | 14,081 | 47,233 | 20,358 | 446 | 298 | 302,602 |
| DT6 | 180,019 | 73,985 | 16,529 | 12,101 | 19,854 | 990 | 258 | 303,736 |
| DT7 | 138,456 | 56,407 | 12,675 | 23,950 | 16,216 | 805 | 251 | 248,760 |
| **Total** | **519,246** | **242,042** | **144,609** | **100,905** | **96,693** | **4,807** | **2,804** | **1,111,106** |

DT1 has no Sleeping rows. Running and Trotting are sparse, particularly for some held-out animals. These support limitations need to remain visible in per-class/per-animal outputs and uncertainty interpretation. There are **no `Other` rows**. This confirms the content of this export, but not the historical stage of Other exclusion or whether the manuscript's 30.4-hour denominator included that category.

## Timestamp findings and the authorized approximation

`Date` is day-first, including unpadded entries such as `12/8/2024`. The proposed full format for this file is `%d/%m/%Y %H:%M:%S`. All 1,111,106 dates and times parse with that convention. Every `Time hh:mm:ss` value has only whole-second precision. `Total secs` is always integer seconds since midnight and exactly equals the displayed time of day; it adds no fractional timing information and resets daily.

There are 107,166 distinct animal/whole-second buckets:

| Rows sharing one animal and displayed second | Number of buckets |
| ---: | ---: |
| 8 | 87 |
| 9 | 4,172 |
| 10 | 63,613 |
| 11 | 38,818 |
| 18 | 19 |
| 19 | 54 |
| 20 | 233 |
| 21 | 34 |
| 22 | 136 |

**43,553 buckets differ from ten rows**, affecting **474,976 rows, or 42.748% of the export**. These rows are retained. The new convention divides by each bucket's **actual** row count, rather than by ten. For an animal/session/second containing `n` rows, zero-based original-order rank `r` receives offset `floor(r × 1,000,000,000 / n)` nanoseconds. Thus an eleven-row second receives ranks 0 through 10 inside that same second; overlapping twenty-row seconds retain all twenty records with their original labels. Both import-time and engine-time audits use the identical integer-floor rule.

The buckets are defined by biological animal, genuine session (including hardware boundaries) and the displayed whole second. Bookmark and label are deliberately excluded from the bucket key. The assigned timeline is stably sorted chronologically for processing while source-record identifiers remain fixed. This is an explicit numerical convention for otherwise unresolved timing, not an assertion that samples were acquired at those instants.

This problem is not confined to annotation endpoints. Across interior seconds of contiguous source annotation blocks, there are 2,649 nine-row seconds, 61,797 ten-row seconds and 38,325 eleven-row seconds. DT1 has 8–10 rows per bookmark-second and no eleven-row seconds. The six 2024 animals have 9–11 rows per bookmark-second. Across interior seconds, the descriptive averages are 9.8424 rows per displayed second for DT1 and 10.4455 for the 2024 animals. **These are export-count summaries, not verified acquisition-frequency estimates.** The cause could involve acquisition timing, clock rounding, export rules, omitted/repeated samples, or other processing; the data do not distinguish these explanations.

The original animal-specific row order contains 38 backwards timestamp steps. Some data are not chronologically ordered; 420 animal-second buckets recur in separated source blocks. The chosen convention preserves original order **within** each bucket before stable chronological sorting; this does not establish the true acquisition order of overlapping exports. The audit also found 1,855 gaps greater than one displayed second after sorting unique animal-second timestamps; these calendar gaps must not be counted as continuously observed behaviour.

The file contains 2,497 contiguous animal/bookmark/label source blocks. This is an annotation-export description. It is not a count of verified independent biological bouts. The selected approximation spreads even partial endpoint buckets across their displayed second; their actual starting phase and acquisition support remain unknown.

## Overlapping intervals and repeated sensor values

All 476 buckets with 18–22 rows involve more than one bookmark. Of the animal-second buckets, 152 contain more than one behaviour label. The user has chosen to retain these records and disclose their exact source lines. The import performs no label arbitration; the underlying annotation conflicts or transitions remain unresolved scientific facts.

The aggregate contains **zero exact duplicate full rows** across its 20 columns. However, there are 5,517 groups with identical animal, displayed second and all six original-axis sensor values. Those groups contain 11,044 rows, or 5,527 entries beyond one per identical key. Of these groups:

- 4,818 span different bookmarks.
- 1,492 span different behaviour labels, involving 2,988 rows.
- 699 occur entirely within one bookmark.
- The largest group contains four rows.

Identical quantized sensor values can occur in real consecutive samples. Without exact subsecond times, these groups cannot all be declared duplicate physical samples. Changing processed values or bookmark/label fields also means a full-row duplicate check alone would miss overlapping exports. The importer therefore performs no deduplication. Repetition flags never exclude a row or change its label or group assignment. The same repeated records remain available to the grouped train/test/inner-validation partitions. Ordinary embargo, feature-support, trailing-window and transition-window rules still determine which **windows** are evaluated, and those effects are reported separately.

## Exact source-line audit files

The import page exposes the following five audit files before model fitting. Each model run creates its own corresponding immutable audit artifacts. CSV record IDs are zero-based positions excluding the header; physical CSV lines are one-based, normally beginning with header line 1 and the first data record on line 2. Multiline quoted records retain an exact start/end line range rather than an incorrect record-index shortcut.

| File | Complete disclosure |
| --- | --- |
| `timestamp_row_audit.csv` | All 1,111,106 rows in original CSV order, exact physical source lines, original ID and biological animal, genuine session, label/bookmark, original timestamp, bucket rank/count, assigned nanosecond offset and derived timestamp. |
| `repeated_sensor_rows.csv` | Every repeated original-time/raw-sensor key group, exact source-record IDs and line ranges, labels/bookmarks, and cross-label/block flags. All six original axes are checked even if magnetometer predictors are disabled in the fitted model. |
| `source_blocks.csv` | Every contiguous source annotation block, its exact line ranges and timestamp extent, plus a hash of the original-time/raw-axis sequence. Repeated sequence groups are flagged; labels and bookmarks do not enter the sequence hash. |
| `overlapping_source_blocks.csv` | Each displayed-second bucket spanning multiple source blocks, with block-specific labels, bookmarks, row counts and exact line ranges. One bucket record avoids expanding overlaps into a misleading or unnecessarily large list of pairs. |
| `timestamp_reconstruction_audit.json` | Formula, integer-floor convention, row-retention totals, bucket histogram, repeated/cross-label counts, source hash, line-numbering method, limitations and CSV checksums. Previews are capped at 20 groups and 20 line ranges per group; the CSVs preserve the full lists. |

The audit is descriptive. A repeated sequence or overlapping block is not automatically a duplicate biological event, and retaining it does not create an independent observation. Repetition and label conflict may affect observation weighting and uncertainty; the disclosure makes that choice traceable rather than resolving it statistically.

The complete audit found one exactly repeated nine-row original-time/six-axis sequence in two source annotation blocks: **DT7 Running, bookmark 213, CSV lines 923166–923174**, and **DT7 Vigilance, bookmark 214, CSV lines 923175–923183**. Both describe the displayed second `21/08/2024 19:17:46`. Both blocks and both labels are retained; the audit flags the repeated sequence and the label conflict.

## Sensor mapping and preprocessing provenance

The proposed sensor inputs are `Acc_x`, `Acc_y`, `Acc_z`, `Mag_x`, `Mag_y`, and `Mag_z`. The file separately supplies `Acc_x sm`, `Acc_y sm`, `Acc_z sm`, `Mag X smoothed`, `Mag Y smoothed`, `Mag Z smoothed`, `VeDBA`, and `VeDBA smoothed`. The profile chooses the original-axis names and leaves the supplied derived streams out of the new predictor construction.

All 16 numeric columns in the delivered aggregate—bookmark, clock seconds, six original axes and eight derived streams—are populated, numeric and finite. Numeric completeness does not establish physical calibration, units, or upstream filtering history. The names distinguish exported streams but cannot prove that a column labelled as an original axis is an untouched acquisition stream.

The suggested `input_stage: "raw"` is therefore a **candidate setting requiring provenance confirmation**. The profile records `raw_column_provenance_confirmed: false` and `sampling_hz_confirmed: false`. The new engine derives VeDBA with its documented dynamic-axis/static-component procedure. The supplied `VeDBA` column is retained as source metadata and is not silently substituted for that derivation. It cannot resolve the historical supplement's missing dynamic-acceleration definition or the 5-versus-20-sample smoothing contradiction by itself.

Dividing the row count by an assumed 10 Hz gives **30.864056 nominal sample-count hours**. The selected uniform-second convention assigns **29.768333 reconstructed seconds-of-support hours** across 107,166 observed animal-second buckets. **Neither value is a verified camera-observation or acquisition duration**, because of timing ambiguity, overlapping intervals and export semantics. Both are reported with their basis. Neither should replace the manuscript's 30.4-hour figure without tracing its annotation denominator and exclusions.

Different buckets now have different assigned spacings. Under this policy, feature windows and static-acceleration means use **reconstructed elapsed time**, so their actual row counts can vary. Savitzky–Golay smoothing remains **sample-index based**, and its physical duration therefore varies with local row density. The configured `target_hz` controls row thinning; it does not establish measured acquisition frequency. The revised Methods/Results wording must distinguish these operations and retain the timing limitation alongside the conditional nature of fixed-prediction animal-bootstrap intervals.

On the complete supplied export, the default one-second, pure-label window check produced **107,014 eligible windows** and excluded **152 mixed-label windows** under the existing `transition_policy: "drop"`. In the first outer split, those eligible windows comprised 89,234 training and 17,780 test windows. These are feature-eligibility counts, not missing source records: all 1,111,106 original rows remain in the imported data and raw split manifests, and no repetition flag causes an exclusion. The observed 152 mixed windows and the selected policy are reported explicitly.

## What the importer does

`validation_studio/study_data.py` provides five APIs:

- `inspect_archive(path)` inventories ZIP entries and suggests one exact CSV member without extraction.
- `extract_archive_csv(path, destination, member=None)` copies the selected CSV bytes unchanged and returns archive/member/CSV provenance. The `destination` is a full file path chosen by the application, not an archive member path.
- `profile_csv(path, sampling_hz=10.0)` scans the complete recognized schema in bounded chunks. It returns source hashes, identity crosswalk, support counts, numeric checks, timing histograms and `readiness` status. `config` and `suggested_config` expose the same candidate configuration for the UI.
- `write_source_audit(csv_path, output_dir, profile=None)` prepares the chosen derived timeline and writes the complete line disclosure before fitting; it never rewrites the CSV.
- `write_timestamp_reconstruction_audit(frame, output_dir, config, source_path=...)` audits the canonical engine frame before label exclusions. It verifies the same formula and retains audit-only original sensor axes even when those axes are disabled as predictors. Both audit writers return file descriptors and a compact JSON-safe summary.

For this whole-second export the profile proposes the expressly chosen `timestamp_policy: "uniform_within_second"`, returns `readiness.status: "ready"` and `can_run: true`, and records full row retention. The source profile itself does not change a timestamp; reconstruction occurs in the separately auditable derived timeline. The full engine audit still checks support, configuration and split feasibility. Invalid dates, malformed IDs or nonfinite required sensors remain errors.

The other timing policies remain distinct. `exact` does not invent fractional times, while `ordered_samples_within_second` still requires exactly the declared integer sample count in every chronological second. This supplied file fails that strict policy. Genuine fractional input timestamps are preserved and proposed as `exact`; the uniform policy is not applied to measured fractional times.

CSV files without the recognized study headers receive no ID or date reinterpretation and no configuration override. Their usual mapping and engine validation remain in force. Generic identifiers such as `001`, `NA` or `3e2` are not converted to DT identifiers.

[study_data_config.json](../templates/study_data_config.json) records the proposed mapping and explicit identity policy. It is a partial Studio configuration, not a declaration that the input is ready. The template does not bypass timing checks.

## Remaining scientific uncertainty

The user has settled the operational choices: **uniform allocation within each displayed second; retain and disclose repeated/overlapping rows and existing labels**. No further timing approval is required to proceed under that convention. Original fractional timestamps or acquisition counters could later assess its fidelity, and acquisition records remain necessary to substantiate filtering, calibration and physical sample-rate claims.

Subsequent fitted results must be described as conditional on this approximate timeline and the retained annotation records. The convention does not establish measured fixed-rate acquisition, resolve label conflicts, prove independence of repeated records or supply the missing historical video/annotation facts.

## Verification

The independent complete-file audit and streaming profile agree on the total rows, all identity/class counts, all timing-bucket histograms, overlap counts and backwards steps. The complete canonical engine preparation passed under the chosen policy, retaining all 1,111,106 rows; preparation plus its five-file disclosure took approximately 28.5 seconds in the development environment. These are data-preparation measurements, not model runtime or a hardware benchmark. Eighteen focused tests cover ZIP selection/safety, unchanged source bytes, chunk boundaries, exact integer offsets, true sessions versus bookmarks, physical multiline CSV ranges, original six-axis repetition keys under sensor ablation, JSON-safe audit export, strict-policy rejection, preservation of measured fractional times and generic compatibility. No model fit was part of this data audit.

A fresh browser import and an independent canonical engine preparation produced byte-identical copies of all four CSV audit artifacts, including the 167,450,090-byte full row map. Every row's original record position, physical source line and integer-floor offset was checked: the source lines run from 2 through 1,111,107 with no omissions or substitutions.
