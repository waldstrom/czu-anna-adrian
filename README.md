# Red Deer Behavior Classification with XGBoost

This repository contains the red-deer multisensor classification pipeline and a local **Validation Studio** for preparing the analyses requested during manuscript review. The launcher opens a **scientific experiment workbench**: first inspect a quick comparison of all seven new hypotheses, then let full nested cross-validation continue in the background. The main page contains the experiment queue, scientific controls and an embedded report viewer. The original overnight revision and the eight-step advanced workspace remain available.

**Two source generations remain explicit.** The workbench imports the revised continuous TXT recordings with their measured fractional timestamps, `Marked event` labels and unlabelled sensor context. It can rerun the earlier reviewer tests on that source without replacing their older results. The original revision and its saved analyses retain the earlier archive and timing policy.

**The original training archive uses an explicitly disclosed timing reconstruction.** For the seven DT individuals, the authorized `uniform_within_second` policy places each second's records at evenly spaced offsets using that second's actual row count. Repeated observations and conflicting labels remain in the data and are flagged by original CSV line number. This is an approximate reconstructed timeline, not evidence of measured subsecond timing or a verified uniform 10-Hz acquisition stream. Historical random-split scores remain historical until the revised analysis is completed and reviewed.

## Start the Validation Studio

Download or clone [this repository](https://github.com/waldstrom/czu-anna-adrian), then start the launcher for your platform:

| Platform | Launcher |
|---|---|
| Windows | Double-click `launch_validation_studio.bat` |
| Linux or macOS | Run `bash launch_validation_studio.sh` from the repository directory |

The launcher uses an installed Python 3.10 or newer, prepares an isolated environment and opens the local web interface. For a manual installation in an existing environment:

```bash
python -m pip install -r requirements-studio.txt
python -m validation_studio --open
```

The application runs on localhost. Sensor data, run outputs and model files remain on the computer where it is running. Generated inputs and outputs belong under `.validation_studio/`, which is excluded from Git.

No previous successful run is required. The launcher opens `/overnight.html`; the main hypothesis button imports or reuses the revised source and starts the workbench. The retained overnight controls can still import the original combined training archive. The application verifies the running instance and offers startup diagnostics that work without JavaScript. For advanced manual setup, open `/index.html`. If an older opening screen remains visible, follow the [startup recovery instructions](docs/validation-studio.md#if-the-opening-screen-does-not-finish-loading).

## Recommended quick hypothesis workflow

1. On an existing run, request **Pause after this fold** and wait for the saved boundary before stopping its launcher and updating `codex/reviewer-validation-studio-20261210`. Restart the normal launcher. Earlier reports remain readable; a numerical-code change requires a fresh compatible run rather than mixing old checkpoints into a changed design.
2. Click **Run hypotheses: quick results → background CV**. The default quick phase fits each XGBoost variant once using fixed settings, normally holding out the same two complete animals. Cohort selection uses behavior coverage before model fitting and keeps every observed class represented in training where feasible. All seven quick attempts precede automatic CV.
3. Read the results directly in the main page. Reports include class precision/recall/F1 and support, confusion matrices, animal-specific results, grouped permutation diagnostics, exact exports and matched changes. Missing behavior support stays visible. Quick evidence is exploratory.
4. Leave **Automatic CV** enabled to start the expensive analyses after the quick pass. Partial reports update after each saved outer fold. Pause, skip, resume, prioritize or explicitly request CV per experiment; record your assessment and notes alongside the evidence. The launcher and computer must stay running, but the browser may close.
5. Select earlier reviewer tests from the same catalog to rerun sensor ablations, temporal blocks, output intervals or the XGBoost/Random Forest reference on the chosen source. Every rerun receives its own frozen plan and provenance.

The default seven-hypothesis quick pass uses **seven model fits**, with no tuning loop. The full seven-animal, three-inner-fold, 24-trial CV budget remains **3,577 planned model fits**. Fit counts do not predict wall-clock speed: feature extraction, prediction and reporting also take time. Quick screening, partial CV and completed CV have separate files and labels. CV on animals already inspected during exploration does not erase selection bias.

[Workflow, interpretation and control details](docs/quick-workbench.md) ·
[Verification and tested scope](docs/workbench-verification.md)

## Original overnight manuscript revision

1. Update **`codex/reviewer-validation-studio-20261210`**, then start the normal launcher. Let an existing run finish before closing its launcher to load the updated code.
2. Click **Start overnight revision**. The plan fixes the source interpretation, 1-second output, seven animal holdouts, three inner group folds, 20 tuning trials, XGBoost and matched Random Forest. No feature or split menu needs configuring.
3. Leave the launcher and workstation running. The default soft budget is 12 hours; the current outer fold finishes before a pause. The page can close. Existing active jobs can finish before the overnight queue starts.
4. Open **the revision brief** in the morning. Completed stages already have exact tables, figures and evidence-bound draft text, even if later stages are paused or failed. **Resume** reuses verified completed folds and retries unfinished work.

The eight-stage queue starts with the primary paired model evaluation, no magnetometer, no VeDBA, 15-second blocks and 60-second blocks. Secondary 2-second/3-second epochs and axes-only inputs follow while time remains. The 0.1-second output sensitivity has been withdrawn from automatic presets; the original sensor input rate is unchanged. Class policy is fixed to exclude `Other`, preserving the paper's seven-core-behavior scope. Results never select a different primary model or a more favorable split.

The plan is bounded at 2,318 core model fits and 3,599 fits if every secondary stage runs. These are workload counts, not a completion-time promise. CPU threads are selected automatically (up to 16); fits and stages run sequentially. Failed stages remain visible and do not erase earlier evidence. Checkpoints verify source data, resolved settings, numerical code/software and artifact checksums before reuse. Old partial manual runs did not contain complete fold checkpoints and cannot be resumed by this new mechanism; their original files remain available.

For an older run stopped at **0.1-second output intervals**, select it and click **Finish without 0.1-second test**. The worker verifies the eight retained analyses and completes their reports without refitting. The original request, plan and saved files remain intact; a separate scope amendment records the withdrawn step. If a retained analysis is incomplete or its files changed, recovery stops with the exact reason. Short Windows file-replacement locks are retried; persistent access errors remain visible. See [recovery details](docs/overnight-revision.md#finish-an-older-run-without-the-01-second-test).

The deadline-focused queue makes **no 1-Hz acquisition or battery-life claim**. A 1-second output epoch is different from low-rate sensor acquisition, especially with the study's reconstructed timestamps. The generated author checklist keeps this distinction and annotation/provenance facts explicit.

[Full overnight instructions and output catalog](docs/overnight-revision.md)

### Additional temporal-context test

The button **Additional temporal-context test** below the overnight controls
queues a separate XGBoost comparison after every stage of the selected overnight
run is complete. It keeps one-second predictions and all seven behavior classes,
and compares a newly fitted local reference with **49 local + 55 context
features** from centered 3-, 10- and 30-second sensor neighborhoods. Both variants
use the same animal holdouts and inner tuning budget. Results include matched
differences, class/animal metrics and context coverage; the original primary
analysis remains the primary result.

This is an exploratory offline sensitivity motivated by the initial reports.
The supplied completed context report shows descriptive overall gains but weaker
Running recognition; it predates the revised continuous input. See the
[evidence and next tests](docs/context-next-tests.md) for the measured values
and comparison limits. The fixed legacy comparison requires 854 model fits;
completion time depends on the workstation.
Finish a currently running overnight analysis before updating its numerical code,
then restart the launcher to load this addition.

[Scientific rationale, complete formulas, safeguards and manuscript wording](docs/multitemporal-features.md)

For a terminal-only run in the configured environment:

```bash
python -m validation_studio.overnight --data study.csv --output overnight --hours 12
python -m validation_studio.overnight --resume overnight --hours 12
```

The packet is saved at `overnight/artifacts/revision/index.html`. Use a new output directory for a new input or analysis version.

![Validation Studio with the identified study data and disclosed timing policy](docs/images/studio-study-timing-audit.png)

## Revised continuous source and retained legacy queue

The main workbench is the recommended route for the seven new hypotheses. The
older **Next experiments** panel remains inside the retained original workflow
for historical run inspection and compatible resumption. Its **Start the seven fixed tests** action imports
all TXT files in `example_data/revision-dataset` and validate the adjacent
`example_data/explanation_revision_data.xlsx`. Import, preflight and queueing
continue in the local service if the browser closes. Keep the launcher running.
A file-upload alternative accepts multiple TXT recordings plus their mapping
workbook, or a ZIP containing both.

`Marked event` codes such as `5.000000` are parsed as integer 5 (Resting).
Other/code 7 becomes unlabelled 0: its sensor measurements supply context, but
it is never a supervised target or model feature. Multiple files for one DT
animal stay in the same held-out group. Original timestamps, repetitions,
source file/line identities and clock boundaries remain auditable.

The fixed sequence compares 49 local features, 104 context features, 140
movement/context features, mild class weights, additional rare-class training
phases, a six-class Running/Trotting pooling sensitivity, and a raw-movement
smoothing sensitivity. The last stage changes only the source of the 36 added
movement features; the original 104 filtered features remain identical. Every
stage uses seven outer animal holdouts, three inner folds and 24 tuning trials.
Evaluation keeps one-second windows. All results, including deteriorations,
are retained, with matched comparisons, signed held-out feature importance and
PDF/SVG/PNG figures.

For this retained legacy queue, the **3,577 planned model fits** plus feature extraction and importance are a
work estimate, not a guarantee of completion overnight. A soft 12-hour session
pauses before the next outer fold and can resume. Completed stages already have
usable reports. The existing revision package and its selected primary analysis
remain separate. Finish active numerical work before updating this numerical
implementation, then restart the launcher; old saved reports remain readable.

[Scientific specification and interpretation](docs/context-next-tests.md) ·
[Paper figures and exact source values](docs/figures/README.md)

## Prepare the study CSV

In **Data**, choose **Use repository training data** to import `example_data/merge_train_data_ID.zip`, or upload that ZIP directly. The importer selects only `merge_train_data_ID/XGB_all_logger.csv`; the four logger exports are already included in that aggregate and are not concatenated again. CSV uploads remain supported. The source rows and timestamp values are preserved exactly.

The recognized study profile maps `Animal_ID` with the explicit **logger/individual suffix** policy: `032_DT1` becomes biological individual **DT1**, while **032** remains logger metadata. The seven individuals are DT1–DT7; loggers 168, 172 and 182 were reused. Full source IDs and logger IDs remain in `identity_crosswalk.json` and never become predictors. Generic CSVs retain the default literal-ID policy.

The profile selects `Acc_x`, `Acc_y`, `Acc_z` and `Mag_x`, `Mag_y`, `Mag_z`. Dates are day-first. `Total secs` is another whole-second clock field; `Bookmark number` is annotation metadata and must not be used as a workaround to hide overlapping observations. The original CSV remains unchanged. Derived sample times use source order within each second, and the audit discloses the algorithm, row counts, repeated-value groups, overlapping bookmarks and original line positions. See the [training-data audit and exact mapping](docs/training-data-ID.md).

The interface maps your actual column names. It accepts a combined timestamp or separate date and time columns, including the existing `Date` and `Time hh:mm:ss` convention, a behavior/category label, and the selected sensor axes. Animal IDs, session IDs, labels and timestamps are metadata; they must never become predictors. A numeric-looking animal ID is still an identifier.

The existing columns `Acc_x sm`, `Acc_y sm`, `Acc_z sm` and `VeDBA` may already contain derived or smoothed values. Identify these as **preprocessed input** unless their raw provenance is established. Lower-rate acquisition claims require original sensor samples; subsampling a previously derived signal is not an equivalent experiment.

## Advanced manual study workflow

1. Import the study ZIP/CSV and inspect the DT/logger crosswalk, original-axis mapping and source audit. The supplied profile applies the authorized evenly distributed timing policy and retains repeated/conflicting records. Keep the reconstructed-time and annotation limitations with every report. Measured fractional times can replace this assumption in a later sensitivity analysis.
2. Check recording continuity, sensor provenance and the treatment of `Other`. The default retains `Other`; exclusions must be explicit and reported.
3. Select leave-one-animal-out validation. With seven animals, this produces seven outer test folds. The default tuning uses three inner grouped folds and 20 Optuna trials for each algorithm in each outer fold.
4. Review the split manifest, class support and warnings before starting. A class absent from a training fold cannot be learned in that fold.
5. In **Models**, choose **Full reviewer analysis**, review the proposed comparisons and estimated workload, then start the campaign. The plan covers 1/2/3-second feature windows, 10/5/2/1-Hz acquisition sensitivities, feature representations, pitch/roll and all four magnetometer/VeDBA combinations. Equivalent settings reuse the baseline. Invalid or unavailable experiments must be corrected or explicitly skipped. The 0.1-second output test is no longer selected by this preset; historical explicit configurations remain readable.
6. Open **Results** to inspect the main figures, supplementary figures and table gallery. Download individual PNG/SVG/PDF figures, CSV/Markdown/LaTeX/HTML tables, the self-contained report, the figure atlas or the complete evidence ZIP.
7. Add verified annotation/deployment records using the blank templates in the audit step. **Regenerate figures and tables** can refresh a completed report with explicitly selected metadata without repeating model fitting. Use the reviewer evidence index to track the remaining author facts and external release work.
8. Open **Manuscript**, select the completed run and prespecified primary scenario, then review the generated Methods/Results and all 54 editor/reviewer comments. Edit, accept, reject or leave paragraphs pending; add notes and export the saved decisions, Markdown text or HTML overview. Numbers and evidence links come from the selected run, with synthetic status and missing facts retained.

The full preset enables held-out sensor-family importance visibly in the interface. If it is disabled, the corresponding figure stays pending. Acquisition experiments require raw inputs; an explicitly selected processed-input diagnostic remains labeled as such. Predefine the comparisons before running them. Choosing a favorable configuration from the outer results does not create a new untouched confirmatory test.

### Temporal blocking and sensor removals

In **Validation**, the optional blocked-time design starts with **15-second fixed intervals** and a separate **3-second exclusion gap**, both editable. These are label-independent time blocks within an animal/session, not verified biological bouts. Leave-one-animal-out remains the primary seven-fold test of transfer to another individual; blocked-time validation addresses new periods within represented animals. Filtering, static-acceleration calculation and feature extraction are isolated in every outer and inner partition, with checks exported in `partition_isolation.json`.

In **Features**, independent switches control magnetometer predictors and derived VeDBA. The full campaign compares the reference with both enabled against **no magnetometer**, **no VeDBA**, and **neither**. It refits each configuration on the same animal holdouts and tuning budget. Figures **S25/S26** and tables **CT17/CT18** report overall performance and class-specific changes; feature importance alone cannot answer the removal question. VeDBA is derived from acceleration, so its removal tests a representation choice rather than removal of a separate sensor.

### Additional document review

The final **Manuscript** step now integrates the **32 original editor comments and 22 additional Reviewer 1 comments** with run-derived wording. It retains original passages, editorial source drafts, shared paragraph links, actual run evidence and pending author facts. The prespecified baseline stays primary by default; selecting a different scenario is explicit and does not create an independently validated winner.

Decisions are saved for one run, scenario selection and evidence fingerprint. A changed analysis or report does not silently inherit accepted wording. Older decisions remain recoverable in history, simultaneous saves use revision checks, and incompatible replacements of the same source passage cannot both be accepted. Acceptance concerns wording, not proof that missing analyses or author facts have been completed.

![Before/after manuscript editor with saved decisions; the displayed scores are synthetic software checks](docs/images/studio-manuscript-review.png)

The original [revision-review.html](validation_studio/static/revision-review.html) and [additional-review.html](validation_studio/static/additional-review.html) remain available as standalone source worksheets. The [document audit](docs/additional-review-audit.md) distinguishes four author replies, conflicting tracked changes and the supplied supplement. Reports include **ST23/ST24**, and completed runs also generate `manuscript/review.json`, `manuscript/draft.md` and `manuscript/review.html`.

## Figures and tables produced automatically

![Publication gallery from a completed synthetic verification run](docs/images/reviewer-publication-gallery.png)

The [output catalog](docs/reviewer-output-catalog.md) maps every figure/table to the reviewer comments and the artifacts used to calculate it. The package includes the source collar photograph, a deterministic labeled sensor excerpt, sensor-family importance, absolute and normalized confusion matrices, the validation diagram, class metrics, animal/class/bout coverage, conditional uncertainty, ROC/precision-recall curves, RF/XGBoost effects, measured runtimes and tuning records. A full campaign adds window-duration tables, acquisition-rate comparisons, feature/pose ablations, retained-time coverage and paired effects on common annotated times.

The HTML report and manifest distinguish generated outputs from missing evidence. No agreement statistic, video-selection denominator or calibration record is invented. Original figure numbering is documented in the catalog; the new validation diagram occupies the previously missing Figure 5 slot as a proposed revised layout.

For unattended execution, use the same pipeline from Python:

```bash
python -m validation_studio.run --data study.csv --config config.json --full-review --output results/revision --zip
python -m validation_studio.run --render-existing results/revision --zip
```

Use a configuration exported from the interface so the column mapping and input provenance are explicit. See the [campaign and command-line guide](docs/validation-studio.md#5-generate-the-full-reviewer-package) for custom plans, metadata imports and preflight-only checks.

## Read next

| Document | Purpose |
|---|---|
| [Validation checks](docs/validation-checks.md) | Recorded engine, service and browser verification |
| [Continuous-context next experiments](docs/context-next-tests.md) | Revised TXT import, seven fixed comparisons, rare classes, pooling, smoothing and measured importance |
| [Multitemporal feature specification](docs/multitemporal-features.md) | Fixed 104-feature XGBoost sensitivity, literature, formulas and matched validation |
| [Validation Studio guide](docs/validation-studio.md) | Input mapping, validation modes, temporal settings, output files and interpretation |
| [Reviewer figure/table catalog](docs/reviewer-output-catalog.md) | Automatic outputs, source data, reviewer IDs and prerequisites |
| [Reviewer response matrix](docs/reviewer-response-matrix.md) | All 32 comments, implementation support and unresolved evidence |
| [Manuscript revision drafts](docs/manuscript-revisions.md) | Before/after wording anchored to the supplied manuscript; conditional text is marked |
| [Animal metadata template](templates/animal_metadata.csv) | Individual and deployment information |
| [Annotation metadata template](templates/annotation_metadata.csv) | Video selection, labeling, synchronization and coverage |
| [Release checklist](templates/release_checklist.json) | Prepare a reviewed reproducibility release; no upload or DOI registration is automatic |

The final **Manuscript** step contains all 54 comments, 58 shared source-edit proposals and ten coherent run-derived paragraph drafts. The older **Manuscript decisions** link opens the original standalone worksheet. Both retain editorial decisions separately from analysis evidence.

## Project structure

| Path | Contents |
|---|---|
| `validation_studio/` | Local web application, validation/campaign engines and publication exporters |
| `docs/` | Workflow instructions, source audit, reviewer mapping and manuscript drafts |
| `templates/` | Blank author metadata and release planning templates |
| `tests/` | Focused checks for the revised workflow |
| `configs/` | Historical pipeline configuration files |
| `helpers/` | Shared helpers used by the historical scripts |
| `pipeline_scripts/` | Historical preprocessing, model training and DDMT-compatible inference |
| `cv_scripts/` | Historical repeated random-split evaluation and diagnostics |
| `tuning/` | Historical tuning entry point |
| `example_data/`, `example_model/` | Existing example material, separate from revised study validation |
| `.validation_studio/` | Local user inputs and run outputs; not committed |

## Historical workflow and compatibility

The existing scripts and examples are retained so historical outputs and DDMT workflows can be understood. They are **not the recommended evaluation route for the revised manuscript**. Historical CV uses random feature-window splits, and the historical Optuna objective repeatedly scores the configured test dataset. See the [source audit](docs/validation-studio.md#what-the-source-code-audit-established).

Historical random-split entry points require the explicit environment setting `CZU_ALLOW_LEGACY_RANDOM_SPLIT=1`. This is for reproducing historical experiments. It does not correct their independence limitations, and it should not be used with a newly combined seven-animal dataset without understanding the old timestamp-only grouping behavior.

See [historical CV documentation](cv_scripts/README.md), [historical tuning documentation](tuning/README.md), and [pipeline scripts](pipeline_scripts/README.md) for those commands. The existing `run_example_inference.ipynb` remains an example inference workflow. Repeating a prediction at 10 Hz for DDMT export changes its output format, not its acquisition or prediction resolution.

## Citation and licensing

Software is licensed under the [MIT License](LICENSE). [CITATION.cff](CITATION.cff) provides software citation metadata and identifies the associated manuscript as unpublished. [.zenodo.json](.zenodo.json) is draft release metadata, not proof that an archive or DOI exists.

Associated manuscript, as named in the existing repository:

*Machine-Learning Classification of Red Deer Behaviour Using Multisensor Biologging: An XGBoost Approach.* Anna Pilská, Miloš Ježek, Václav Silovský, Mark Holton, Rory Wilson, Luděk Bartoš and Adrian F. Meyer. In preparation, 2026. Publication details and the final author-approved citation must be updated when available.

The MIT software license does not establish permission to redistribute the animal data, video, annotations or other third-party material. Confirm the applicable data licenses before preparing an archive.

## Historical version notes

These notes retain the dates and versions previously recorded in this repository; they are not a verified release chronology.

| Recorded version | Recorded date | Main changes |
|---|---|---|
| v1.4.0 | January 8, 2026 | CV reporting, Random Forest comparison and diagnostic tools |
| v1.3.0 | November 23, 2025 | Inference export toggles and large-file handling |
| v1.2.0 | September 11, 2025 | Full prediction exports and confidence analysis |
| v1.1.0 | August 14, 2025 | Chunked inference, plausibility checks and `Other` handling |
| v1.0.0 | September 2025 | Integrated DDMT inference and model reporting |
| v0.3.0 | August 14, 2025 | Chunked inference and class exclusion option |
| v0.2.0 | August 6, 2025 | Ethogram sorting and duration aggregation |
| v0.1.0 | July 16, 2025 | Parallel feature extraction and configurable feature windows |

