# Red Deer Behavior Classification with XGBoost

This repository contains the red-deer multisensor classification pipeline and a local **Validation Studio** for preparing the analyses requested during manuscript review. The Studio guides the user through CSV mapping, animal-aware validation, matched XGBoost/Random Forest tuning, prespecified sensitivity analyses and a complete figure/table export. Each completed run produces captioned publication figures, exact source tables, a browsable HTML report and a PDF figure atlas.

**The revised scientific results still need to be generated from correctly identified animal data.** The new workflow supplies the analysis and reporting machinery. It does not turn historical random-split scores into independent validation results, supply missing observations, or establish transferability to free-ranging deer.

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

![Validation Studio browser interface](docs/images/validation-studio.png)

## Prepare the study CSV

Add a first column named **`animal_id`** containing a stable string identifier for each of the seven individual deer. Keep the same identifier across all recordings of the same animal. Use separate session identifiers for deployments or recording sessions when available.

The interface maps your actual column names. It accepts a combined timestamp or separate date and time columns, including the existing `Date` and `Time hh:mm:ss` convention, a behavior/category label, and the selected sensor axes. Animal IDs, session IDs, labels and timestamps are metadata; they must never become predictors. A numeric-looking animal ID is still an identifier.

The existing columns `Acc_x sm`, `Acc_y sm`, `Acc_z sm` and `VeDBA` may already contain derived or smoothed values. Identify these as **preprocessed input** unless their raw provenance is established. Lower-rate acquisition claims require original sensor samples; subsampling a previously derived signal is not an equivalent experiment.

## Recommended first study run

1. Import the CSV and verify all seven animal identifiers, timestamp parsing and behavior labels in the data audit.
2. Check recording continuity, sensor provenance and the treatment of `Other`. The default retains `Other`; exclusions must be explicit and reported.
3. Select leave-one-animal-out validation. With seven animals, this produces seven outer test folds. The default tuning uses three inner grouped folds and 20 Optuna trials for each algorithm in each outer fold.
4. Review the split manifest, class support and warnings before starting. A class absent from a training fold cannot be learned in that fold.
5. In **Models**, choose **Full reviewer analysis**, review the proposed comparisons and estimated workload, then start the campaign. The plan covers 0.1/1/2/3-second feature windows, 10/5/2/1-Hz acquisition sensitivities, feature representations, pitch/roll and all four magnetometer/VeDBA combinations. Equivalent settings reuse the baseline. Invalid or unavailable experiments must be corrected or explicitly skipped.
6. Open **Results** to inspect the main figures, supplementary figures and table gallery. Download individual PNG/SVG/PDF figures, CSV/Markdown/LaTeX/HTML tables, the self-contained report, the figure atlas or the complete evidence ZIP.
7. Add verified annotation/deployment records using the blank templates in the audit step. **Regenerate figures and tables** can refresh a completed report with explicitly selected metadata without repeating model fitting. Use the reviewer evidence index to track the remaining author facts and external release work.

The full preset enables held-out sensor-family importance visibly in the interface. If it is disabled, the corresponding figure stays pending. Acquisition experiments require raw inputs; an explicitly selected processed-input diagnostic remains labeled as such. Predefine the comparisons before running them. Choosing a favorable configuration from the outer results does not create a new untouched confirmatory test.

### Temporal blocking and sensor removals

In **Validation**, the optional blocked-time design starts with **15-second fixed intervals** and a separate **3-second exclusion gap**, both editable. These are label-independent time blocks within an animal/session, not verified biological bouts. Leave-one-animal-out remains the primary seven-fold test of transfer to another individual; blocked-time validation addresses new periods within represented animals. Filtering, static-acceleration calculation and feature extraction are isolated in every outer and inner partition, with checks exported in `partition_isolation.json`.

In **Features**, independent switches control magnetometer predictors and derived VeDBA. The full campaign compares the reference with both enabled against **no magnetometer**, **no VeDBA**, and **neither**. It refits each configuration on the same animal holdouts and tuning budget. Figures **S25/S26** and tables **CT17/CT18** report overall performance and class-specific changes; feature importance alone cannot answer the removal question. VeDBA is derived from acceleration, so its removal tests a representation choice rather than removal of a separate sensor.

### Additional document review

Open **Additional reviewer comments** in the sidebar, or [additional-review.html](validation_studio/static/additional-review.html) locally, for the **22 additional Reviewer 1 comments**, shared before/after paragraph edits, accept/reject decisions, notes and offline exports. The original 32 editor-comment decisions remain separate. The [document audit](docs/additional-review-audit.md) also distinguishes four author replies, conflicting tracked changes and the now-supplied supplement. Table S2's “20 data points (1 sec)” still conflicts with five samples at 10 Hz in Methods; the actual processing stage needs confirmation. Reports include source-aware review tables **ST23/ST24** without automatically accepting any request.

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
| [Validation Studio guide](docs/validation-studio.md) | Input mapping, validation modes, temporal settings, output files and interpretation |
| [Reviewer figure/table catalog](docs/reviewer-output-catalog.md) | Automatic outputs, source data, reviewer IDs and prerequisites |
| [Reviewer response matrix](docs/reviewer-response-matrix.md) | All 32 comments, implementation support and unresolved evidence |
| [Manuscript revision drafts](docs/manuscript-revisions.md) | Before/after wording anchored to the supplied manuscript; conditional text is marked |
| [Animal metadata template](templates/animal_metadata.csv) | Individual and deployment information |
| [Annotation metadata template](templates/annotation_metadata.csv) | Video selection, labeling, synchronization and coverage |
| [Release checklist](templates/release_checklist.json) | Prepare a reviewed reproducibility release; no upload or DOI registration is automatic |

The interface's **Manuscript decisions** link opens the interactive review: 32 reviewer comments, 36 proposed edits, accept/reject controls, editable wording, saved decisions and export. Accepting text records an editorial decision; it does not resolve outstanding data or analysis requirements.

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
