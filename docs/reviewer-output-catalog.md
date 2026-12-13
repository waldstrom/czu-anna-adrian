# Reviewer figure and table catalog

The validation studio generates a publication pack from a completed analysis and its frozen artifacts. A campaign adds the prespecified duration, sampling-rate, sensor and pose comparisons. The pack contains figures, exact numerical tables, captions, a self-contained HTML report, a PDF figure atlas and an index linking evidence to **32 original editor comments**, plus source-aware tables for **22 additional Reviewer 1 comments** and supplement reconciliation. Four author replies are tracked separately and do not increase the reviewer-comment count.

The figures are evidence for author review. They do not automatically accept a manuscript decision, establish that an unavailable observation was made, or turn a synthetic demonstration into study results. An output with missing prerequisites remains **pending**, with its reason visible in the gallery and manifest. There is no imputed zero result for an invalid, skipped or failed configuration.

## Open and download the outputs

After a run, use the **Figures and tables** gallery. Open the complete report for the captions, support information and reviewer index. The existing **Manuscript decisions** page retains the before/after paragraph editor and its independent accept/reject/custom-text decisions.

The final Studio **Manuscript** step combines all 54 original/additional comments and their 58 shared source-edit proposals with ten paragraphs generated from a selected completed run. It links measured scores, configuration choices, figures and tables to the before/after wording. Saved decisions, custom text and notes are bound to the run evidence and scenario selection; prior versions remain in history. The older companion **Additional reviewer comments** page remains a standalone source worksheet. The [document audit](additional-review-audit.md) and `additional_review_findings.json` retain file hashes, comment IDs, native Word paragraph IDs, tables and tracked-change provenance.

For the identified study export, timing is reconstructed under the author's explicit `uniform_within_second` decision. The five source-audit files disclose every original CSV line, approximate sample position, repeated raw-value group and overlapping source block. Repetitions and conflicting labels are retained. Publication and manuscript text distinguish reconstructed durations and nominal row-thinning from measured acquisition timing; see [training-data-ID.md](training-data-ID.md).

| Deliverable | Single analysis | Campaign |
|---|---|---|
| Offline HTML report | `publication/report.html` | `campaign_publication/report.html` |
| Captioned PDF figure atlas | `publication/figure_atlas.pdf` | `campaign_publication/figure_atlas.pdf` |
| Machine-readable output index | `publication/manifest.json` | `campaign_publication/manifest.json` |
| Figures | `publication/figures/` | Comparison figures in `campaign_publication/figures/`; baseline figures remain in `scenarios/{baseline_id}/publication/figures/` |
| Exact numerical tables | `publication/tables/` | Comparison tables in `campaign_publication/tables/`; baseline tables remain in the baseline scenario folder |

Every generated figure has a **300-dpi PNG, SVG and PDF**. Every exported table has **CSV, Markdown, LaTeX and HTML** versions. The HTML report embeds its figure images, so viewing it requires no network connection. Linked individual downloads still require the accompanying output folder. Large HTML tables preview the first 500 rows and say so; CSV, Markdown and LaTeX retain every row in the exported table. ROC/precision–recall coordinate tables contain the exact plotted vertices, with their original indices; the complete OOF probability file retains the source needed to reconstruct every threshold.

The standalone figure PDFs/SVGs retain vector elements. The combined campaign atlas embeds the baseline's 300-dpi PNG panels to combine existing packs without refitting or duplicating the original figure files; individual baseline vector downloads remain available. Captions have their own atlas pages. The cover, figures, captions, tables and report carry an explicit synthetic watermark when the run uses demonstration data.

LaTeX tables require `longtable` and `booktabs`. Wide tables and tables containing long records use a lossless long-form layout in LaTeX; their CSV column structure is preserved. Blank CSV fields and `NA` in formatted tables mean missing or mathematically undefined. Literal animal identifiers such as `001` and `NA` remain strings.

## Numbering and relationship to the supplied manuscript

The original manuscript contains Figures **1, 2, 3, 4 and 6**, and a duration-comparison Table 1. Its supplied captions are anchored below by the paragraph IDs used in the review. The new pack preserves those figure roles and proposes a validation workflow as **F05**. All `S`, `ST` and `CT` identifiers are proposed revision/supplement numbering, subject to the journal's final requirements.

The original Figure 3 is not silently relabeled as a verified new importance experiment. The new F03 uses the documented held-out sensor-family permutation procedure. The original DDMT screenshot is not regenerated from feature values: F02 is a real excerpt of the imported signals and annotation labels. The historical screenshot's VeDBA trace is not invented when no recorded trace is available. **Table S2 is now supplied** in `additional_file_1_XGB.docx`; it says “20 data points (1 sec),” conflicting with the manuscripts' five-sample filter at 10 Hz. ST02 reports the revised workflow's actual features and supports. ST24 documents the historical contradiction without guessing which native processing stage was used.

| Proposed output | Original manuscript anchor / purpose | Actual source and condition |
|---|---|---|
| **F01 — Collar mounting and sensor orientation** | Original Fig. 1, P033 | The original supplied collar illustration, preserved with provenance in `author_metadata/`. Applicability of its axes/mounting to each deployment still needs author verification. Without a trusted supplied asset the figure is pending. |
| **F02 — Labeled signal example** | Original Fig. 2, P038 | `sensor_excerpt.csv`: one identified animal/session, actual acceleration and available magnetometer channels, plus observed labels. The plot retains at most 600 observed rows. It is described as input, with raw/preprocessed provenance explicit. No absent magnetometer channel, reconstructed timestamp or unrecorded VeDBA trace is invented. |
| **F03 — Signed and normalized sensor-family importance** | Original Fig. 3, P067–P068 | `importance_raw.csv` and `importance_normalised.csv`, only after the optional importance analysis completes. Signed recall drops and declared positive-only shares are both shown. |
| **F04 — OOF confusion matrices** | Original Fig. 4, P215/P217 | `metrics_summary.json`. Exact counts and true-class row percentages for every completed selected classifier. Empty true-class rows have undefined percentages. |
| **F05 — Validation and model-selection workflow** | Proposed new figure, filling the original numbering gap | Recorded configuration and split structure. Explains grouped outer testing, grouped inner tuning, partition-local processing and held-out prediction. Prior processing of an already processed input is not certified by this diagram. |
| **F06 — Class precision, recall and F1** | Original Fig. 6, P218/P220 | Actual pooled OOF class metrics, support and conditional animal-cluster intervals when available. Replaces a static classification-report image with an inspectable plot/table pair. |
| **T01 — Baseline overall performance** | A constituent of original Table 1, P069–P070 | One completed configuration only, including actual accuracy intervals and the complete recorded aggregate metrics. A single run is not a duration experiment. |
| **T01_full — Completed campaign Table 1, long form** | Replacement for the original multi-duration Table 1 after author review | `scenario_metrics.csv` plus `scenario_class_metrics.csv`. Overall and class rows for every completed prespecified configuration; the requested but unrun configurations remain visible in CT01. The table includes the actual tested durations, rather than hard-coding 0.1/1/2/3 s as if they had all completed. |

The historical scores are not chart inputs. The pack does not recompute a confidence interval from rounded manuscript numbers or reuse the reported 92.1%/95.5% as revised independent-animal performance.

## Single-analysis supplementary figures

| ID | Figure | Source and interpretation |
|---|---|---|
| **S01** | Observation and analysis coverage stages | Author study facts, deduplicated recording summaries and computed sensor coverage. Every stage displays its duration denominator. An incomplete stage shows a pending total and, where defensible, its known subtotal. This is not a subtractable loss funnel unless the author establishes equivalent observation units. |
| **S02** | Animal-by-class coverage | Audit duration heatmap. An absent class/animal cell is zero only because the audit covers that animal and confirms no such label. Missing author metadata is never filled with zero. |
| **S03** | Class duration and replication | Labeled hours, contributing animals and contiguous annotation label runs. These run counts are not verified independent biological bouts. |
| **S04** | Fold support and boundary exclusions | Actual training/test/embargo sensor-row counts from split summaries. Training partitions overlap across outer folds; bars are not independent replicate datasets. |
| **S05** | Variation among held-out animals | Animal-specific accuracy and macro F1. Correlated windows are not used to invent within-animal precision intervals. |
| **S06** | Rare behavior performance and uncertainty | Running, trotting and sleeping when those labels occur in the recorded outputs. Exact support and missing/undefined rates remain visible. |
| **S07** | One-versus-rest ROC curves | OOF probabilities and their exact class mapping. A class must have both positive and negative observations. Full-probability AUC is reported separately from the thinned display. |
| **S08** | Precision–recall curves | Same probability provenance; exported coordinates include the class prevalence. This shows an imbalance-sensitive view alongside ROC. |
| **S09** | Matched classifier effects | XGBoost/RF differences on identical held-out observations, including animal-specific differences and conditional pooled intervals. Requires both completed models. No fold t-test or p-value is introduced. |
| **S10** | Measured model computation | Actual inner tuning, outer refitting and held-out inference times. Shared preprocessing and optional final deployment fitting are separate. |
| **S11** | Evaluation coverage after window selection | Held-out window time divided by imported labeled sensor time, using one model's common test-window set to avoid duplicate counting. It is not a natural activity budget or a camera-time percentage. |
| **S12** | Inner model-selection history | Actual Optuna objective values by outer fold and classifier. These are model-selection scores, not independent final test estimates. |

## Campaign supplementary figures

Campaign comparisons include one-factor configurations and the explicit four-arm magnetometer/VeDBA design declared in the plan. Equivalent configurations are deduplicated. Completed points are shown; skipped or invalid requests remain in CT01 without invented values. A missing experiment family produces a pending card, except optional Other-policy, validation-target and explicit removal figures, which are added only when requested.

| ID | Figure | What it establishes / does not establish |
|---|---|---|
| **S13** | Temporal-window sensitivity: overall accuracy and macro F1 | Native-window performance with recorded conditional intervals. Variant windows set stride equal to window duration; the prespecified baseline retains its actual stride. The x-axis is feature-window duration only. |
| **S14** | Temporal-window sensitivity: class F1 | Each behavior's actual F1 trajectory at completed durations, with exact support/precision/recall in CT03. Undefined class results appear as gaps. No universal monotonic decrease is assumed. |
| **S15** | Input-rate sensitivity: overall performance | Raw-input rate sensitivity when raw inputs were supplied. Explicitly permitted processed-input experiments are titled **processed-input diagnostics** and do not resolve the raw-acquisition claim. |
| **S16** | Input-rate sensitivity: class F1 | Behavior-specific effects of the actual retained input rates, with exact sample/support information and the same provenance qualification as S15. |
| **S17** | Sensor-feature ablation | Actual combined, acceleration-only and invariant-feature comparisons. This can investigate heading/environment dependence; it does not prove an existing shortcut from the mere presence of magnetometer importance. |
| **S18** | Sensor-frame pitch/roll ablation | Actual added-pose comparison, if completed. Derived sensor-frame pitch/roll does not establish anatomical head/neck orientation without calibration and collar-fit evidence. |
| **S19** | Paired effects on common annotated times | Scenario-minus-baseline effects in accuracy percentage points, macro F1, MCC and kappa. Each comparison has its own common-time intersection. Only eligible matching holdout groups supply paired intervals. |
| **S20** | Evaluation coverage across configurations | Actual native sensor samples/time covered by OOF windows. Differences due to duration, stride, Other policy and transition exclusion stay visible rather than being hidden by a performance-only plot. |
| **S21** | Measured computation across configurations | Model-specific tuning/refit/inference workload on the recorded host. Actual workload sizes, trial counts and shared preprocessing are reported. A general speedup, minimum hardware requirement or battery benefit is not inferred. |
| **S22** | Rare-class effects on common annotated times | Running/trotting/sleeping paired F1 effects where defined, with class coverage and eligible bootstrap draws. The shared observation support is checked separately for each comparison. |
| **S23** | Other-label policy sensitivity, if requested | Shows the completed policy comparison and its changed label set/denominator. Excluding Other is not evidence of performance on all deployment behavior. |
| **S24** | Validation-target comparison, if requested | Descriptive comparison of new-animal and blocked-time targets. Different heldout groupings are not given a paired interval merely because some original times overlap. |
| **S25** | Magnetometer and VeDBA removal: overall performance | Full reference, no magnetometer, no VeDBA and neither, using the completed configurations' native accuracy/macro F1 and conditional intervals. Equivalent acceleration/no-magnetometer runs are reused and recorded. CT17 retains actual effective flags and feature counts. |
| **S26** | Magnetometer and VeDBA removal: class-specific paired F1 effects | Scenario-minus-reference F1 on each pair's common annotated times, with a zero-centered signed scale. CT18 supplies intervals, support and pairing provenance. Undefined results remain missing; color does not encode statistical significance. |

### Common time is not a universal common dataset

`common_support_metrics.csv` has a separate baseline row **for each comparison**. For example, the baseline versus 2-s windows may share a different set of annotated samples from the baseline versus 1-Hz input. The report keeps those baseline rows separate. S19 plots the paired effects, not a falsely pooled common-support baseline.

Each non-overlapping OOF prediction is projected onto the original observed sensor samples covered by its feature window, in canonical animal/session/time order. The original sample annotation is the reference label. Only samples covered by both predictions enter that pair's comparison. Consequently these metrics answer a different, explicitly stated question from the native retained-window metrics. AUC and average precision remain in the native-window tables, where probabilities were evaluated; the comparison does not invent a new probability experiment.

An optional change to blocked-time validation changes the prediction target. CT06's `paired_eligible` and `same_test_groups` fields identify whether paired inference is supported. Descriptive common-time metrics can still exist for an ineligible pair; paired effects/intervals are withheld.

## Exact single-analysis tables

| ID | Content | Primary source |
|---|---|---|
| **ST01** | Observation selection, annotators/training, agreement, synchronization, night observation, mounting and protocol facts | Frozen study metadata and supplied annotation records; unresolved fields stay pending |
| **ST01b** | Coverage stages, duration denominators, complete totals versus known subtotals, deduplication issues | `audit.json` and recording summaries |
| **ST02** | Generated feature definitions, valid statistics and temporal support | `feature_definitions.csv`, configuration |
| **ST03** | Individual, cohort and collar/deployment records | Animal metadata CSV; original string identities preserved |
| **ST04** | Sensor duration, animal and annotation-run support by class | `audit.json` |
| **ST05** | Outer training/test support, class-window counts and missing training classes | `split_summary.json`, `split_manifest.csv` |
| **ST06** | Class precision/recall/F1, AUC/AP, support and conditional intervals | `metrics_summary.json`, OOF predictions |
| **ST07** | Aggregate performance for each held-out animal | `metrics_summary.json` |
| **ST07b** | Animal-by-class metrics and support | `metrics_summary.json` |
| **ST08** | Outer-fold metrics, inner selection score and selected parameters | `metrics_folds.json` |
| **ST08b** | Class metrics/support within each outer fold | `metrics_folds.json` |
| **ST09** | Pooled and per-animal matched classifier differences | `paired_comparisons.json` |
| **ST10** | Signed sensor-family permutation results | `importance_raw.csv` |
| **ST10b** | Per-fold positive-only normalized importance shares | `importance_normalised.csv` |
| **ST10c** | Equal-fold descriptive importance means and defined-fold counts | Aggregated recorded importance; generated only when available |
| **ST11** | Measured computational workloads, timings and host fields | `timings.csv`, environment |
| **ST12** | Environment, analysis source fingerprints and actual configuration | `environment.json`, `software_manifest.json`, `config.json` |
| **ST13** | Search-space bounds with analysis-source verification | The actual engine suggestion function and its recorded checksum; an absent/different original checksum yields a pending current-code reference |
| **ST14** | Complete inner-trial history and parameters | `tuning_trials.csv` |
| **ST15** | Exact confusion counts, true-class support and row percentages | `metrics_summary.json` |
| **ST16** | Exact plotted ROC coordinates/thresholds and full-curve indices | OOF probabilities; at most 2,000 observed vertices/class/model |
| **ST17** | Exact plotted PR coordinates/thresholds, prevalence and full-curve indices | OOF probabilities; at most 2,000 observed vertices/class/model |
| **ST18** | Exact plotted signal excerpt and timestamps | `sensor_excerpt.csv`; generated only when a valid excerpt is available |
| **ST19** | Supplied recording, behavior and agreement metadata records | Annotation CSV, retaining record types and denominator fields |
| **ST20** | Retained test-window coverage by animal | Audit and OOF windows |
| **ST20b** | Feature-building, boundary and exclusion diagnostics | `feature_diagnostics.json` |
| **ST21** | Model/release/manuscript provenance checklist | Saved model manifest and supplied metadata; no DOI is invented |
| **ST22** | Executed outer/inner partition, window/filter-support and gap checks | `partition_isolation.json`; pending for older runs lacking that record. New processing isolation does not establish upstream provenance or biological independence |
| **ST23** | All 22 additional Reviewer 1 requests, original source anchors, shared paragraph edit IDs and pending decisions | Frozen `additional_review_readiness.json` and `additional_review_findings.json` |
| **ST24** | Seven supplement/version findings, exact source references and remaining author checks | Frozen document audit; these are documentary findings, not newly fitted results |
| **ST99** | All 32 reviewer comments, generated/pending evidence and remaining author work | Actual manifest items; every reviewer decision starts as pending author review |

### Importance interpretation

The signed panel retains negative drops and centers its diverging color scale at zero. A negative score is not silently discarded from the primary signed result. The share display separately clips a fold/class/family's mean drop to zero before normalizing by the positive total. If the positive total is zero, the share is undefined. The aggregate plot averages the available fold values equally; it is not a new pooled permutation experiment or an uncertainty interval. Perturbed feature combinations and correlated predictors constrain causal interpretation.

### Annotation-duration accounting

Only `recording_summary` rows enter duration totals. Repeated camera-hours are deduplicated by `video_id`; focal-animal quantities by `(video_id, animal_id)`. Matching duplicates count once. Conflicting durations, missing keys, incomplete values or an unknown video-duration denominator leave the full total pending. Unambiguous complete records can still provide a clearly labeled known subtotal. `behavior_summary` and `agreement_assessment` rows remain documentary records and are never added again to recording totals.

The UI fields `video_hours`, `video_duration_unit`, `labelled_hours` and `labelled_hours_includes_other` are preserved. A supplied 185-h number without a supported camera/focal denominator is not treated as a qualified total. Whether the 30.4-h statement includes Other is not inferred. `annotators`, `inter_rater_reliability`, `time_sync_method` and `time_sync_error` are documentary facts; a free-text timing error is not silently reinterpreted as milliseconds. An agreement value requires its named metric.

## Exact campaign tables

| ID | Content | Source |
|---|---|---|
| **CT01** | Frozen requested/deduplicated configurations, actual completion status, errors, warnings, aliases and filter policy | Campaign result and plan |
| **CT02** | Native-window model metrics and conditional intervals | `scenario_metrics.csv` |
| **CT03** | Native-window behavior metrics and support | `scenario_class_metrics.csv` |
| **CT04** | Native-window performance by animal/configuration | `scenario_animal_metrics.csv` |
| **CT05** | Original-time coverage by configuration/model | `scenario_coverage.csv` |
| **CT06** | Pairwise common support, excluded samples/time and pairing eligibility | `support_comparisons.csv` |
| **CT07** | Each pair's baseline/scenario common-time metrics | `common_support_metrics.csv` |
| **CT08** | Behavior metrics on each pair's common annotated times | `common_support_class_metrics.csv` |
| **CT09** | Animal metrics on each pair's common annotated times | `common_support_animal_metrics.csv` |
| **CT10** | Paired model-level scenario effects and conditional intervals | `paired_effects.csv` |
| **CT11** | Paired behavior-level scenario effects, intervals and valid draws | `paired_class_effects.csv` |
| **CT12** | Class coverage before and within each intersection | `common_support_class_coverage.csv` |
| **CT13** | Full timing/workload rows with evaluation/deployment phases | `campaign_timings.csv` |
| **CT14** | Frozen plan, input fingerprint, projection rule and comparison scope | `experiment_plan.json`, `comparison_manifest.json` |
| **CT15** | Model-specific time totals by scenario and phase | Actual CT13 rows, excluding shared preprocessing |
| **CT16** | Shared preprocessing counted once per scenario/fold/phase | CT13 rows; conflicting duplicate values stay pending |
| **CT17** | Four-arm magnetometer/VeDBA design, effective flags, generated candidate-feature counts and native performance; fold-specific all-missing removals remain in feature diagnostics | Frozen scenario configurations and `scenario_metrics.csv` |
| **CT18** | Behavior-specific removal effects, conditional intervals and common-time pairing provenance | `paired_class_effects.csv` and `support_comparisons.csv` |

T01_full accompanies these tables. Baseline ST tables are included in the combined report without changing their original data files. The campaign generates a fresh ST99 so the evidence index includes both baseline and comparison outputs.

## All 32 reviewer comments: evidence and what still needs judgment

`R01`–`R18` correspond to the 18 major comments. `R19`–`R32` correspond to the 14 minor comments, in their original order. The more detailed response and before/after wording remain in [the response matrix](reviewer-response-matrix.md) and [manuscript revisions](manuscript-revisions.md).

| ID / original comment | Main evidence in this pack | Remaining work that a chart cannot perform |
|---|---|---|
| **R01 / M01 — Reproducible data and code** | ST12–ST14, ST21, CT01/CT14; source/config/split/model artifacts | Check permissions, external access, versioned archive and actual DOI; a local manifest is not publication. |
| **R02 / M02 — Independent animals or substantial blocks** | F05, S04/S05, ST05/ST07/ST08; CT01/CT04/CT09, optional S24 | Verify identities, sessions and the intended generalization target. Shared herd/site conditions still constrain independence. |
| **R03 / M03 — Nested tuning** | F05, S12, ST08/ST13/ST14, CT01/CT14 | Rerun the identified study data. Historical outer-test-tuned scores cannot be rebranded as independent. |
| **R04 / M04 — Filtering at split boundaries** | F05, S04, ST02/ST05/ST20b, CT01/CT06/CT14 | Establish original raw/preprocessed provenance and timing; earlier smoothing cannot be undone by a new plot. |
| **R05 / M05 — Single-sample windows and 49 features** | F02, ST02/ST18/ST20b, S14/S15/S16, CT01 | Verify the actual feature-support and filtering settings; single observations do not estimate variability. |
| **R06 / M06 — Window-duration sensitivity** | S13/S14/S19/S20/S22, T01_full, CT01–CT12 | Interpret coverage and common-time effects together; choosing a winner needs independent follow-up evaluation. |
| **R07 / M07 — Low-rate acquisition** | S15/S16/S19/S20/S21, ST02/ST11, CT01/CT05/CT06/CT10/CT13–CT16 | Supply raw input for acquisition sensitivity. Software decimation/host timings do not measure firmware, alias-free acquisition or battery benefit. |
| **R08 / M08 — Fair RF tuning** | F05, S09/S10/S12, T01, ST08/ST09/ST11–ST14, CT01/CT02/CT13–CT16 | Run both algorithms with the recorded comparable budget. Equal trials do not make search difficulty identical. |
| **R09 / M09 — Replace the dependent-fold t-test** | S09/S19, ST09, CT06/CT07/CT10 | Use fixed-prediction conditional intervals and effect sizes with their limits; no replacement p-value is fabricated. |
| **R10 / M10 — Ecological meaning of differences** | F04/F06, S05/S06/S08/S09/S13–S16/S19/S22, class and animal tables | Judge behavior-specific costs and the actual use case, particularly false rare-class detections. |
| **R11 / M11 — Imbalance/superiority claims** | S09/S19, ST09/ST21, CT02/CT06/CT07/CT10 | Revise claims to match the measured comparison and sampling support. |
| **R12 / M12 — 185 h versus 30.4 h** | F02, S01–S03/S11/S20, ST01/ST01b/ST03/ST04/ST19/ST20, CT05 | Reconcile source observation denominators, selection, exclusions, day/night coverage and inclusion of Other. |
| **R13 / M13 — Rare-class support** | F04/F06, S02/S03/S05/S06/S08/S14/S16/S20/S22, ST04–ST08b, CT03/CT05/CT08/CT09/CT11/CT12 | Establish the biological bout definition and add genuinely independent rare observations where needed. |
| **R14 / M14 — Sample size in abstract** | S01/S03, T01/T01_full, ST01/ST04 | Update the actual abstract with verified animals, captive female context and correctly defined annotated hours. |
| **R15 / M15 — Transfer limits** | F01, S05/S17, ST03/ST07/ST21, CT04/CT09, optional S24 | Independent sites, sexes, deployments or species need actual data; diagrams do not validate them. |
| **R16 / M16 — Magnetometer shortcuts** | F03, S17, ST02/ST10/ST10b/ST10c, CT01/CT02 | Treat sensor ablation as evidence to inspect, not automatic proof of a heading shortcut or guaranteed invariance. |
| **R17 / M17 — Pitch and roll** | F01/F02, S17/S18/S19, ST02/ST03/ST18, CT01–CT03/CT10 | Verify mounting, calibration and physical axis interpretation before anatomical conclusions. |
| **R18 / M18 — Other policy** | F04/F06, S01/S03/S06/S11/S14/S16/S19/S20/S22, ST01b/ST04/ST06/ST20, CT01–CT12, optional S23 | Verify historical labels and the intended deployment label set; closed-set accuracy is conditional on retained behavior. |
| **R19 / m01 — S2 smoothing conflict** | ST02/ST12/ST22/ST24, CT01 | S2 is supplied and the contradiction is confirmed. Verify the native rate and intended processing stage before changing the historical 20-sample statement. |
| **R20 / m02 — Annotators and synchronization** | F02/S01, ST01/ST01b/ST18/ST19 | Supply measured agreement, training, night-observation method, clock alignment/drift and residual uncertainty, or state that these were not measured. |
| **R21 / m03 — Accuracy equation** | F04, T01/T01_full, ST15, CT02 | Correct the printed equation in the manuscript. Accuracy uses all correct predictions, not TP alone. |
| **R22 / m04 — Complete metrics and uncertainty** | F04/F06, S05–S08, T01/T01_full, ST06–ST08b/ST15–ST17, CT02/CT03 | Report averaging conventions, eligible class/draw counts and conditional uncertainty honestly. |
| **R23 / m05 — Define normalized importance** | F03, ST10/ST10b/ST10c | Confirm the new procedure/caption, repetitions and subset; do not equate it with an unverified historical SHAP analysis. |
| **R24 / m06 — Importance text versus figure** | F03, ST10/ST10b/ST10c | Write the actual Results paragraph from the final plotted values; sensor importance is not causation. |
| **R25 / m07 — Runtime and choosing 1 s** | S10/S15/S21, ST11/ST12, CT02/CT13/CT15/CT16 | Justify a deployment compromise using measured accuracy, coverage and workload. Do not reinstate an unsupported 100-fold claim. |
| **R26 / m08 — Precision/recall statement** | F04/F06, T01/T01_full, ST06/ST15 | Replace erroneous text using the exact completed class rows; no blanket >0.94 statement is inserted. |
| **R27 / m09 — Duration conclusion** | T01_full, S13/S14, CT02/CT03 | Describe actual class trajectories across all tested durations; do not assume every metric changes monotonically. |
| **R28 / m10 — Define feature duration earlier** | F02/F05, S11/S13/S14, ST02/ST20/ST20b, CT01 | Integrate acquisition, retained rate, smoothing, feature width and stride definitions before Results. |
| **R29 / m11 — Specific research gap** | ST21, ST99, linked paragraph decisions | Revise the novelty and comparative-literature claims; this is editorial/scientific reasoning, not a computable chart. |
| **R30 / m12 — HMM terminology** | ST21, ST99, linked paragraph decisions | Correct the actual supervised-model list and qualify the use of label information. |
| **R31 / m13 — Citations and references** | ST21, ST99; this original/proposed figure crosswalk | Audit the Word bibliography, missing supplements and final figure/table numbering. |
| **R32 / m14 — Cohort identity / recollaring** | F01, ST01/ST03/ST21 | Verify distinct animal identities, deployment dates and collar assignments from the records. |

## Statistical and provenance limits retained in the reports

The uncertainty summaries resample whole animals' **fixed OOF predictions**. They are conditional on those animals and fitted models; they do not refit the entire nested training procedure. They do not remove shared-herd/site dependence or establish transfer to unobserved populations. A seven-animal study provides limited population-level information. The actual contributing animal count is retained in the source metrics and tables.

Class intervals omit resamples with undefined denominators and report eligible draw counts. They are marginal descriptive intervals, not simultaneous familywise inference across all classes, settings and models. Test-fold and annotation-run counts do not become independent biological replication. No naive independent-fold t-test or invented p-value is produced.

At low sampling rates, point subsampling can alias and a software experiment cannot reproduce a different sensor's firmware or physical response. The campaign records whether filter support is preserved approximately in seconds or fixed in sample count. The latter changes physical filter duration and therefore confounds that aspect of the comparison. A processed-input diagnostic is explicitly labeled and does not undo previous high-rate processing.

The generator reads trusted, frozen source assets supplied by the application and the automatic sensor excerpt. File paths embedded inside imported study text are not treated as instructions to read arbitrary server files. Analysis artifacts and source fingerprints remain separate from publication-rendering provenance. ST13 confirms the original run's search bounds only if the recorded analysis engine checksum matches the actual suggestion function; otherwise its current-code reference stays pending.

## Developer export contract

The implementation is split into [publication.py](../validation_studio/publication.py), [publication_campaign.py](../validation_studio/publication_campaign.py), [publication_metadata.py](../validation_studio/publication_metadata.py) and [publication_support.py](../validation_studio/publication_support.py).

```python
generate_publication_bundle(result, config, artifacts_dir,
                            demo=False, metadata=None) -> manifest
generate_campaign_publication(campaign_result, artifacts_dir) -> manifest
```

These functions render completed analysis artifacts; they do not refit models or choose a winning scenario. A single-run metadata payload contains `study`, `animals`, `annotations`, `validation` and `source_files`, plus trusted optional source-asset paths. Campaign rendering adopts the baseline publication manifest and prefixes its files with the baseline scenario directory.

Every manifest figure/table has `id`, `title`, `caption`, `status`, `reason`, `reviewer_ids`, `reviewer_numbers`, `source_files` and `files`. `formats` aliases `files`. Figure files use `png`, `svg` and `pdf`; table files use `csv`, `md`, `tex` and `html`. Paths are relative to the run artifact root. The top level provides `report_html`, `figure_atlas_pdf` (also `atlas_pdf`), `manifest_path`, all 32 `reviewer_evidence` records, limitations and output checksums.

Report-only regeneration rebuilds publication files from a completed immutable analysis and updated documentary metadata; it does not constitute a rerun of the validation. Publication generation is transactional within its output folder, so an ordinary rendering exception preserves the previous completed pack.

## Validation of the exporter

[test_publication.py](../tests/test_publication.py) uses explicit synthetic OOF observations with known confusion counts and accuracy, undefined classes, literal IDs, signed importance and separate pairwise common-time baselines. It checks exact CSV values, missing-data behavior, deduplicated recording totals, unsafe configuration-path handling, analysis-source checks, all 32 mappings, 300-dpi PNG metadata, vector/PDF files, PDF text/captions, offline HTML and synthetic watermarks. It also checks that timing aggregation counts shared preprocessing once and that invalid campaign configurations acquire no metric or plot point.

These are software/export checks. A successful test or a synthetic gallery does not certify revised scientific performance; the real identified recordings, final author facts, completed prespecified analysis and actual manuscript edits remain necessary.
