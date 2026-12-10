# Verification record

Checked on December 10, 2026. All fitted examples in this verification used synthetic data. Their scores are not estimates of performance on the red-deer study.

## Current integrated verification

All **70 test cases and 10 subtests** were verified for this extension. The integrated run passed 69 test cases and all 10 subtests; its optional offline Chromium case initially received a package-directory path where Node's ES-module importer requires the concrete entry file. Repeating that case with `STUDIO_CHROMIUM_MODULE` pointing to `@sparticuz/chromium/build/index.js` passed. No application-code change was needed for that harness configuration error. Existing dependency deprecation warnings remain non-failing.

The current checks cover outer/inner held-out perturbation invariance, 15-second block assignments and exclusions, all four actual Mag/VeDBA feature combinations, missing-magnetometer mappings, frozen old plans, matched campaign support, exact signed CT18 values and pairing hashes, generated ST22/ST23/ST24 evidence, source-aware reviewer counts, live CSP, offline decision persistence and JSON/HTML export restoration. The complete four-arm browser run and its report-only integrity checks are detailed below. These are synthetic/software checks; the identified study data still need to be analyzed.

## Earlier automated checks — historical baseline

The earlier reviewer-workflow baseline passed **55 tests**: 14 engine cases, five service integration cases, 12 campaign cases, seven author-metadata cases, 12 publication cases, three command-line cases and two report-integrity cases. That combined run completed in approximately 102 seconds in the recorded environment. This is a historical count, before the separate Mag/VeDBA controls and fixed-interval additions described below.

```bash
python -m pip install -r requirements-studio-dev.txt
python -m pytest tests -q
```

The engine checks cover literal string IDs (including `001` and `NA`), animal and inner-fold isolation, boundary filtering, skipped samples in lower-rate inputs, singleton statistics, training-only imputation, missing classes and undefined metrics, strict timestamp reconstruction, invalid configurations, cancellation, final-model fitting and unlabeled inference.

The service checks execute a real Random Forest worker and test upload errors, the preflight gate, local-session protection, completed ZIP exports, explicit inclusion of the input CSV, cancellation, interrupted-run handling, artifact path boundaries, synthetic provenance and the 32 pending reviewer decisions. They also generate the publication package, open its HTML through the inline route, upload revised author records and regenerate the report. Prediction bytes, tuning-trial bytes and the original configuration remain unchanged after this refresh. Run archives include source-file fingerprints, configuration and dataset hashes.

Campaign checks cover baseline reuse, the browser's integer-versus-float configuration equivalence, raw-rate provenance, filter-duration reporting, invalid/skipped requests, workload estimates, temporal-holdout scope and actual multi-scenario fitting. Common-support checks verify original sample labels, canonical time ordering, literal animal IDs and pair-specific coverage. A separate four-scenario RF check completed baseline, two-second windows, five-hertz input and acceleration-only features under seven-animal holdouts, totaling 84 fits with the reduced verification budget.

Publication checks compare exported numeric values with their source artifacts and check null handling, animal IDs, importance normalization, metadata duration deduplication, incomplete/conflicting records, search-space provenance, exact output formats, offline report content and PDF text/embedding. Reporting-only tests reject changed or missing analysis files while allowing verified author-record updates. Command-line checks prevent missing campaign files from silently becoming single runs, protect saved results, and permit a preflight-only directory to be refreshed without starting model fitting.

A separate full synthetic analysis completed seven leave-one-animal-out folds with both XGBoost and Random Forest, two grouped inner folds, one tuning trial per algorithm/fold, held-out sensor-family importance, animal-cluster bootstrap intervals and separate final-model fits. The one-trial budget is a software verification setting; the default study configuration uses 20 trials per algorithm in each outer fold. No production-quality hyperparameter search or real-data replication is claimed by this check.

## Earlier browser verification — historical baseline

An actual Chromium 158 browser completed the seven-step flow against the local Python service. The checked interactions included loading the labeled synthetic dataset, auditing all seven animals, changing settings and invalidating stale checks, previewing animal holdouts, running both estimators, showing the resulting metrics, downloading the ZIP, restoring a run after reload, rendering at 390 px width without horizontal page overflow, and opening the manuscript decision interface.

The browser test is available in `tests/browser_flow.cjs`. Start the Studio first, then run it with Node.js and Playwright in a separate terminal:

```bash
npm install --no-save playwright
npx playwright install chromium
node tests/browser_flow.cjs
node tests/reviewer_browser_flow.cjs
```

The test accepts `STUDIO_URL`, `PLAYWRIGHT_MODULE`, `STUDIO_CHROMIUM_MODULE` and `STUDIO_SCREENSHOTS` environment variables for an existing test runtime. A completed browser verification produces real synthetic runs in the selected local data directory.

The new reviewer workflow test completed two actual Random Forest scenarios, each with all seven animal holdouts. It checked metadata templates/uploads, exact string IDs, the full-review importance default, blocked processed-input acquisition requests, exact workload counts, stale-plan launch protection and preserved campaign choices after reload. All 22 generated figure previews loaded successfully; the gallery exposed 45 table slots and ten explicitly pending outputs for that deliberately limited campaign. Representative SVG, PDF, CSV, LaTeX and HTML files, the full report, PDF atlas and ZIP downloaded successfully. Report-only regeneration preserved every scenario's metric record and all model-file SHA256 values. Chromium recorded zero JavaScript errors, zero failed figure-preview responses and no page overflow at 390 px.

The screenshots in `docs/images/reviewer-publication-gallery.png` and `docs/images/reviewer-campaign-plan.png` are from that live synthetic workflow. They do not present study findings.

JavaScript syntax, Python compilation, shell-launcher syntax and whitespace checks also passed. Documentation links and citation/release metadata parse checks passed.

## Fixed temporal intervals and Mag/VeDBA verification

The December 10 extension was exercised in an actual Chromium browser against the local service. It used the generated seven-animal dataset, real API requests, and real Random Forest fitting. No study-data analysis or production-quality parameter search is claimed.

### Controls, validation scope, and saved configurations

The browser verified the **15-second default fixed temporal interval** and the separately stored **3-second boundary gap**. Both controls accepted decimal changes independently. A real blocked-time preview returned three outer folds with shared animals in training and testing. Changing the interval invalidated the previous preview. The interface distinguishes this recording-period test from **leave-one-animal-out, or LOOCV over animals**, and states that a fixed interval is not a verified biological bout or proof of temporal independence.

Magnetometer and recomputed VeDBA were switched independently. Disabling magnetometer use removed the requirement for its three column mappings; an actual dataset audit then succeeded with those mappings empty. Enabling it again restored the mapping requirements. Selecting the accelerometer family overrode effective magnetometer use, while returning to the axis-wise family restored the saved inclusion preference. The displayed processing explanation distinguishes new partition-local smoothing from upstream processing that a later split cannot undo.

The configuration download included both component flags and all three ablation requests. An actual JSON import representing an older plan without `sensor_ablations` kept that list empty, preserving its former workload. Explicitly enabling the new group restored the three removal comparisons. The server blocked the full comparison when its baseline lacked magnetometer features; the visible baseline control restored both components, invalidated the old plan, and produced exactly four eligible configurations.

The temporal controls and four-arm table rendered at **390 px without horizontal document overflow**. The wide comparison table remains scrollable within its own container. Draft choices survived reload, and the browser recorded zero JavaScript errors in the completed fitting workflow.

### Actual four-arm animal holdouts

The completed synthetic campaign evaluated:

| Arm | Magnetometer | Recomputed VeDBA |
|---|---|---|
| Prespecified baseline | Included | Included |
| Remove magnetometer | Excluded | Included |
| Remove VeDBA | Included | Excluded |
| Remove both | Excluded | Excluded |

Every arm used seven leave-one-animal-out folds, two grouped inner folds, one Random Forest tuning trial per outer fold, and 50 conditional bootstrap repetitions. Held-out importance and final all-data deployment fitting were disabled for this software check. Those reduced choices are not recommendations for the final study analysis.

For each completed arm, the browser downloaded `pipeline_manifest.json` and checked that `mag_*` and `vedba__` predictors appeared only when their corresponding effective flags were enabled. All four arms exported `partition_isolation.json`. The campaign and all resulting plots were marked as synthetic demonstrations.

### Publication refresh and immutable analysis evidence

The saved campaign was reopened in a fresh browser and its publication package regenerated without requesting model training. The Results page displayed the in-progress refresh status while retaining the completed analysis. Every scenario's stored metric record and model-file SHA256 values remained unchanged. A separate comparison against the immutable original analysis manifest confirmed unchanged hashes for **all 12** feature-definition, pipeline-manifest, and partition-isolation files across the four scenarios.

The regenerated package contained generated **S25** (overall four-arm performance), **S26** (class F1 effects), **CT17/CT18** (their exact numeric/design tables), and **ST22** (outer and inner partition-isolation evidence). The real browser downloaded the PNG/SVG/PDF figure formats and CSV/LaTeX/HTML table formats. Both new figure previews loaded, and the gallery remained within the document width at 390 px. The native S25/S26 PNGs were also visually inspected: titles, arm labels, class labels, legend/colorbar, numeric labels, and synthetic-data notices were not cropped. CT01 includes the effective component switches and block/gap settings; CT18 includes the actual common-time support counts, row hash, pairing eligibility, and matched-group fields.

The final focused browser check also verified generated **ST23/ST24**, the frozen baseline `additional_review_findings.json`, and **22 additional reviewer items whose decisions all remained pending**. The linked `/additional-review.html` loaded through the live service with its Content Security Policy, executed its interface, rendered 22 pending shared paragraph drafts, and fit within the document width at 390 px. The completed report-and-link harness recorded zero browser JavaScript errors. Generated analysis evidence does not automatically accept any of these editorial decisions.

The focused checks are available as:

```bash
node tests/sensor_ablation_browser.cjs
STUDIO_RUN_ID=YOUR_SYNTHETIC_RUN_ID STUDIO_NEW_REVIEW_PATH=/additional-review.html node tests/sensor_publication_browser.cjs
```

These scripts accept the same browser/runtime variables as the earlier tests. `STUDIO_BROWSER_REPORT` writes a machine-readable result; `STUDIO_SCREENSHOTS` selects the screenshot directory. The publication script requires an existing synthetic four-arm campaign and performs report-only regeneration. It does not launch another training campaign.

## Recorded test environment

| Component | Version |
|---|---|
| Python | 3.12.16 |
| NumPy | 2.5.5 |
| pandas | 2.2.3 |
| SciPy | 1.18.1 |
| scikit-learn | 1.8.0 |
| xgboost-cpu | 3.4.1 |
| Optuna | 5.1.0 |
| joblib | 1.5.3 |
| FastAPI | 0.141.1 |
| Uvicorn | 0.52.1 |
| python-multipart | 0.0.32 |
| PyYAML | 6.0.4 |
| Matplotlib | 3.10.8 |
| pytest | 9.2.0 |
| httpx | 0.28.1 |
| Chromium | 158 |

`requirements-studio.txt` specifies compatible version ranges. Each actual analysis writes its installed versions to `environment.json` and exact source hashes to `software_manifest.json`; archive those records with the final study release.

## Scope still requiring study evidence

The newly identified seven-animal study CSV was not available for this implementation check. The original manuscript's performance, duration comparisons, sensor-feature comparisons and figures therefore still require the final study-data analysis. Annotation selection, observer agreement, synchronization error, calibration/recollaring details and data-release permissions require author records. A DOI and public/reviewer access require a deliberate external release.

Browser execution was tested on Linux with Chromium. The Windows launcher and Firefox workflow have not been executed on the user's computer. The included launcher and browser code use portable interfaces, but this record does not claim tests on platforms that were not used.
