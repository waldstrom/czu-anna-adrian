# Reviewer response matrix

This matrix covers all **32 comments: 18 major and 14 minor** in `Pliska_LT_review.txt`, checked against the supplied `Manuscript_XGBoost_model_proofread.docx` and the historical repository source. Those source attachments are not redistributed in this repository.

The source audit found substantive implementation issues, including test-set scoring during Optuna selection and timestamp-only feature grouping. The revised workflow addresses these at the code level. **No revised scientific scores are claimed here:** the study must be rerun using verified animal/session identifiers and appropriate input provenance.

## Status meanings

| Status | Meaning |
|---|---|
| Implemented support | Code, report structure or a text draft is available; this does not certify study results or reviewer acceptance. |
| Needs new data/run | Requires the identified study dataset, a completed analysis, or genuinely additional observations/deployments. |
| Author metadata | Requires factual records or author confirmation that software cannot infer. |
| External release | Requires an accessible, reviewed archive or publication action outside the local application. |

Use these as separate evidence states. A comment can have implemented support while still requiring a run and author information. Do not mark all comments resolved after a successful smoke test.

## Automatic evidence package

The **Full reviewer analysis** workflow now executes prespecified window/rate/feature/pose comparisons and creates the primary figures, supplementary figures, exact tables, captions, HTML report and PDF atlas directly from the resulting artifacts. The [reviewer output catalog](reviewer-output-catalog.md) maps the individual files to all 32 comments. Each report's `publication_outputs` links and machine-readable evidence index distinguish generated outputs from pending facts; reviewer decisions remain pending until an author evaluates the evidence.

The campaign adds common-annotated-time comparisons alongside native scenario metrics, so changing retained time is visible. Annotation/deployment CSVs populate documentary tables without being used as predictors. Reports can be regenerated with explicitly updated author records after fitting; model predictions and tuning histories are preserved.

## Major comments

| ID and easy summary | Support and evidence location | Remaining evidence/status |
|---|---|---|
| **M01. Make the study reproducible.** The reviewer could not obtain the data/code. | Local guide, recorded `config.json`, `environment.json`, splits, predictions, model artifacts, `CITATION.cff`, `.zenodo.json`, and `templates/release_checklist.json`. | **External release; author metadata.** Confirm licenses and access, include exact analysis inputs and labels, create a versioned archive, verify DOI/reviewer access and reproduce the selected result from that release. Metadata files do not create an archive. |
| **M02. Test independent animals or substantial time blocks.** Random neighboring windows can make performance optimistic. | `validation_studio/engine.py`: grouped outer validation and split preview. `split_manifest.csv`, per-animal scores and OOF predictions expose the evaluated groups. | **Needs new data/run.** Add true IDs to all observations, inspect session/bout structure and run the study. Seven animals and shared herd/site conditions still limit independence. |
| **M03. Keep Optuna away from outer test data.** | Nested grouped tuning in `engine.py`; `tuning_trials.csv` and the saved configuration. Historical `tuning/tune.py` did score the configured test set in every trial. | **Needs new data/run.** Refit and re-evaluate. Historical tuned test accuracy cannot be relabeled as independent performance. |
| **M04. Prevent smoothing across train/test boundaries.** | Partition-aware processing in `features.py` and explicit raw/preprocessed provenance. Session/continuity handling and split records identify processing boundaries. | **Author metadata; needs new data/run.** Verify upstream processing, original sample timing and appropriate temporal gaps. Already smoothed inputs cannot establish independent raw-signal provenance. |
| **M05. Explain the one-sample windows and 49 features.** | Separate window/stride/rate controls, sample-support audit and `feature_definitions.csv`. Legacy code inserts zero for moments with too few samples. | **Author metadata; needs new data/run.** Verify historical configuration; report actual features and degenerate-statistic rules. Do not describe zero fallbacks as estimated variability. |
| **M06. Check whether the apparent short-window advantage survives independent validation.** | Preplanned duration/stride sensitivity runs with the same outer groups; metrics by class and animal. | **Needs new data/run.** Recompute the comparison. The observed historical advantage does not prove that 0.1 s captures a gait cycle or transfers to new animals. |
| **M07. Test low-rate acquisition correctly.** | Target-rate selection before new filtering, raw-input provenance and recomputed downstream features. | **Needs raw data/run; author metadata.** High-rate derived values cannot support this test. Point decimation remains an approximation with aliasing/phase/hardware limits; battery benefit needs separate evidence. |
| **M08. Give Random Forest a fair search.** | Matched inner folds and equal default trial budgets for RF and XGBoost; search histories and timings. | **Needs new data/run.** Report actual search spaces, metric, trial count and runtime. Equal trials are transparent effort, not identical optimization difficulty. |
| **M09. Replace the dependent-fold t-test.** | `metrics.py` reports paired descriptive performance and animal-level uncertainty from OOF predictions; no uncorrected fold t-test is the new significance claim. | **Needs new data/run.** Replace historical p-values. Bootstrap intervals are conditional on fixed fitted models and observed animals; seven animals still give limited uncertainty information. |
| **M10. Explain whether the RF/XGBoost difference matters ecologically.** | Per-class, per-animal and pooled OOF reports, including rare-class support and confusion. | **Needs new data/run; author judgment.** Evaluate the intended application and error costs. P223 also contains an arithmetic error: 92.04−91.15 is 0.89 percentage points. |
| **M11. Remove automatic class-imbalance superiority claims.** | Draft correction in `manuscript-revisions.md`; explicit selection metric and matched benchmark. | **Implemented text support; needs new run.** Any superiority statement must be conditional on the actual comparison. XGBoost is not inherently a solution to scarce independent bouts. |
| **M12. Explain 185 h of video versus 30.4 h of labels.** | Dataset coverage audit plus `templates/annotation_metadata.csv` and `templates/animal_metadata.csv`. | **Author metadata.** Define camera-hours versus animal-hours, selection/exclusion rules, day/night visibility and whether 30.4 h includes `Other`. The original video eligibility history cannot be inferred from a sensor CSV. |
| **M13. Report rare-class duration, animals and bouts.** | Class/animal support reports and metadata fields for annotated bouts. | **Needs new data/run; author metadata.** Verify actual bout identifiers and definition. Consecutive equal labels or window counts are not automatically independent bouts. Add genuinely new rare-class observations if needed. |
| **M14. Put seven animals and 30.4 h in the abstract.** | Supported wording draft with source paragraph P012/P036 in `manuscript-revisions.md`. | **Implemented text support; author confirmation.** State captive females and clarify whether the 30.4 h total includes excluded categories. No Word file was automatically changed. |
| **M15. Limit claims about free-ranging deer, males and other species.** | Revised abstract, aim, limitations and conclusion drafts. | **Implemented text support; needs independent deployments for broader claims.** Seven captive females cannot validate other populations, collars or species. |
| **M16. Check heading-dependent magnetometer shortcuts.** | `combined`, `acceleration` and `invariant` feature alternatives in `features.py`; matched sensitivity runs. | **Needs new data/run.** A possible enclosure/heading shortcut is not already demonstrated. Coordinate-invariant features do not guarantee immunity to environment or domain shift. |
| **M17. Clarify and evaluate pitch/roll.** | Optional sensor-frame pose features and feature definitions. Historical listed predictors did not explicitly include pitch/roll. | **Author metadata; needs new data/run.** Verify axis orientation, calibration and collar fit; evaluate incremental performance. Do not claim historical use or measured benefit merely because the option now exists. |
| **M18. Make treatment of `Other` explicit.** | Retain by default; explicit exclusion and coverage reporting; conditional-performance limitation in drafts. | **Author metadata; needs new data/run.** Verify historical inclusion/exclusion and retrain as appropriate. If excluded, deployment predictions may force unmodeled behavior into core classes. Abstention needs separate validation. |

## Minor comments

| ID and easy summary | Support and evidence location | Remaining evidence/status |
|---|---|---|
| **m01. Resolve the smoothing conflict in Table S2.** | Stage-specific rate/support settings and feature definitions; source audit of the five-sample filter. | **Author metadata.** S2 was not supplied. Determine whether its 20-sample statement concerns a different stage such as static acceleration/VeDBA; do not simply substitute 5 or 10. |
| **m02. Describe annotators and synchronization accuracy.** | Annotation metadata template and Methods draft. | **Author metadata.** Observer count/training, any independent agreement assessment, nighttime visibility, clock alignment/drift and residual error require records. State if reliability was not measured. |
| **m03. Correct the accuracy equation.** | Draft gives multiclass diagonal-sum accuracy and correct binary equivalent. Historical evaluation imports `accuracy_score`, while the manuscript's printed equation has TP alone. | **Implemented text support.** Correct Eq. 3 in the actual manuscript and verify reporting. A printed formula error does not establish an implementation error. |
| **m04. Report all metrics and uncertainty.** | `metrics_summary.json`, class/animal reports, OOF predictions and documented conditional animal bootstrap. | **Needs new data/run.** Supply final tables, support, averaging conventions and interval method. Clarify any ± notation; do not manufacture CIs from rounded historical scores. |
| **m05. Define and normalize per-class importance.** | Optional importance reporting and emitted feature descriptions; historical SHAP/permutation paths are identified in the audit. | **Author metadata; needs new data/run.** Recover the exact Figure 3 provenance. Specify metric, repetitions/subset, grouping, signed values and normalization. Do not equate SHAP with permutation scores. |
| **m06. Make Figure 3 match its text.** | Image-based draft correction: accelerometer group is largest for six classes, VeDBA for Trotting; magnetometer exceeds VeDBA in the other six. | **Implemented text support; needs new run if figure changes.** Describe normalized within-class scores, not causal or absolute cross-class effects. |
| **m07. Support runtime claims and explain choosing 1 s.** | `timings.csv`, environment report and operational-compromise draft. | **Needs new data/run; author metadata.** Compare measured workloads/hardware. The original table has no timing support for “100-fold”; do not label 1 s most accurate. |
| **m08. Correct the >0.94 precision/recall statement.** | Table-based draft: historical foraging P/R/F1=0.94/0.94/0.94; resting=0.92/0.97/0.95. | **Implemented text support; needs final values.** Correct all occurrences and replace historical numbers after reanalysis. |
| **m09. Correct the window-duration conclusion.** | Draft uses the full tested range and avoids claiming every metric declines monotonically. | **Implemented text support; needs final values.** 0.1, 1, 2 and 3 s are the historical configurations; some class metrics increase between settings. |
| **m10. Define feature duration before Results.** | Distinct acquisition, target rate, smoothing support, window, stride and export interval in the guide and Methods draft. | **Implemented support; author metadata.** Verify historical settings and describe actual revised settings from the configuration/feature report. |
| **m11. State a precise research gap.** | Scope draft and verified references to Yu et al. (2021) and Ladds et al. (2017), alongside the existing red-deer literature. | **Implemented text support; author bibliography edit.** Present a red-deer multisensor workflow/evaluation, not a novel introduction of XGBoost to animal behavior classification. |
| **m12. Separate HMMs from the supervised list.** | Revised terminology in manuscript drafts. | **Implemented text support.** HMMs can use varying amounts of label information; avoid saying they can never be supervised. |
| **m13. Standardize citations and complete references.** | Identified mixed `[26]`/author-year style, duplicate Reimoser entries and unresolved figure/supplement placeholders. | **Author metadata/editorial work.** Audit the actual Word bibliography and missing supplements. Do not guess which Wilson 2008 or Bidder 2012 references S2 intended. |
| **m14. Explain whether three females were new animals or recollared.** | Animal/deployment template and conditional cohort wording. | **Author metadata.** Verify six distinct Podlesek females and deployment dates. Shared herd/day conditions remain relevant to validation even after identities are fixed. |

## Sequence for a defensible response

1. Confirm animal IDs, sessions, timestamps, original sensor provenance and annotation records.
2. Agree on the primary validation question and preplanned sensitivity configurations before examining new outer scores.
3. Run the analysis, inspect support/splits and replace historical performance claims with the actual outputs.
4. Complete the author facts, update figures/tables and integrate approved manuscript wording.
5. Verify a reproducible, licensed archive and accessible release links; then write the response letter in the past tense for work actually completed.

The source-code audit and document review support these actions. They do not justify inventing positive reanalysis results, an archive DOI, annotation agreement or new independent observations.
