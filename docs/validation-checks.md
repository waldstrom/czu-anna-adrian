# Verification record

Checked on December 10, 2026. All fitted examples in this verification used synthetic data. Their scores are not estimates of performance on the red-deer study.

## Automated checks

The combined Python suite passed **55 tests**: 14 engine cases, five service integration cases, 12 campaign cases, seven author-metadata cases, 12 publication cases, three command-line cases and two report-integrity cases. The final combined run completed in approximately 102 seconds in the recorded environment.

```bash
python -m pip install -r requirements-studio-dev.txt
python -m pytest tests -q
```

The engine checks cover literal string IDs (including `001` and `NA`), animal and inner-fold isolation, boundary filtering, skipped samples in lower-rate inputs, singleton statistics, training-only imputation, missing classes and undefined metrics, strict timestamp reconstruction, invalid configurations, cancellation, final-model fitting and unlabeled inference.

The service checks execute a real Random Forest worker and test upload errors, the preflight gate, local-session protection, completed ZIP exports, explicit inclusion of the input CSV, cancellation, interrupted-run handling, artifact path boundaries, synthetic provenance and the 32 pending reviewer decisions. They also generate the publication package, open its HTML through the inline route, upload revised author records and regenerate the report. Prediction bytes, tuning-trial bytes and the original configuration remain unchanged after this refresh. Run archives include source-file fingerprints, configuration and dataset hashes.

Campaign checks cover baseline reuse, the browser's integer-versus-float configuration equivalence, raw-rate provenance, filter-duration reporting, invalid/skipped requests, workload estimates, temporal-holdout scope and actual multi-scenario fitting. Common-support checks verify original sample labels, canonical time ordering, literal animal IDs and pair-specific coverage. A separate four-scenario RF check completed baseline, two-second windows, five-hertz input and acceleration-only features under seven-animal holdouts, totaling 84 fits with the reduced verification budget.

Publication checks compare exported numeric values with their source artifacts and check null handling, animal IDs, importance normalization, metadata duration deduplication, incomplete/conflicting records, search-space provenance, exact output formats, offline report content and PDF text/embedding. Reporting-only tests reject changed or missing analysis files while allowing verified author-record updates. Command-line checks prevent missing campaign files from silently becoming single runs, protect saved results, and permit a preflight-only directory to be refreshed without starting model fitting.

A separate full synthetic analysis completed seven leave-one-animal-out folds with both XGBoost and Random Forest, two grouped inner folds, one tuning trial per algorithm/fold, held-out sensor-family importance, animal-cluster bootstrap intervals and separate final-model fits. The one-trial budget is a software verification setting; the default study configuration uses 20 trials per algorithm in each outer fold. No production-quality hyperparameter search or real-data replication is claimed by this check.

## Browser verification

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
