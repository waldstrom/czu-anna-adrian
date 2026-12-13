# Continuous-context extension: verification record

Date: 12 December 2026. Source branch base:
`e50f7fb24717853120f2717c2a7efae3054a4e06` (revision dataset uploaded).

## Verified implementation

The revised importer, scientific feature/validation engine, seven-stage queue,
local-service integration, reports and JavaScript interaction contracts were
checked together. The gate passed **236 Python tests and 10 subtests** in
200.37 seconds. The two warnings concern installed test-framework deprecations;
there were no test failures. **25 JavaScript interaction checks passed.**
Python compilation and JavaScript syntax checks passed.

```sh
python -m pytest -q tests/test_revision_data.py tests/test_revision_lab_api.py tests/test_revision_lab.py tests/test_continuous_context_engine.py tests/test_context_figures.py tests/test_engine.py tests/test_engine_resume.py tests/test_multitemporal_features.py tests/test_multitemporal_queue.py tests/test_overnight.py tests/test_publication.py tests/test_report_integrity.py tests/test_server.py tests/test_study_api.py tests/test_overnight_retirement_api.py
node tests/overnight_ui_contract.cjs
python -m compileall -q validation_studio
node --check validation_studio/static/app.js
node --check validation_studio/static/overnight.js
```

## Scientific checks

- Authoritative workbook mapping, integral float parsing, Other/0 conversion,
  unknown/fractional-code rejection, precise timestamps and DT identity across
  multiple files.
- Streaming input, source hashes, retained overlap/clock-reset audit, safe ZIP
  paths, canonical CSV identity and source-mutation detection.
- Real TXT importer → audit → seven-animal fixed plan → feature extraction.
  A separate two-recording smoke test retained 1,000 unlabelled context rows and
  produced 80 labelled targets with 140 features.
- Unlabelled sensor context remains available without becoming targets, model
  classes, training weights or evaluated observations.
- Feature construction matches annotation-blind inference and does not cross
  animal, session, gap, outer or inner partition boundaries.
- Quarter-second phase augmentation applies only in training. Original one-second
  held-out targets remain fixed. Mild weights use original training counts and
  preserve each class's intended total mass across added phases.
- Pooling follows original seven-class target-purity checks. Its comparison uses
  the same test centers and six labels on both sides, with raw partition hashes.
- The 140-feature raw-motion sensitivity retains exactly the first 104 filtered
  predictors and all target identities. An impulse test verifies preservation of
  the sharp input in the 36 raw-motion additions. Both motion sources pass the
  inference and outer/inner isolation checks.
- A small real nested XGBoost run exports saved models, fold predictions,
  training-balance metadata and signed importance. Group importance retains all
  rare held-out examples; individual-feature support is disclosed.
- Feature-importance tests retain negative effects, deduplicate global scores
  repeated on class rows, and separate sensor-family, scale and feature outputs.
- Confusion labels use compact K/M/B counts without changing exact CSV values;
  advanced-workspace tooltips retain exact counts.

## Lifecycle and UI checks

The tests cover background import/preparation, current-source verification,
duplicate-start idempotence, repository/upload selection, single-worker queueing,
CSRF, progress after reload, version compatibility, pause/resume, cancellation,
report-only retries, source/code/plan guards and corrupt-evidence withholding.
Completion requires all seven distinct DT1–DT7 holdouts and raw-fold hashes.
Cancellation during final publication retains complete numerical evidence while
marking the queue cancelled. Revised inputs are kept out of the original
Overnight source selection; old runs and reports remain readable.

The interactive page has a Playwright smoke-test script at
`tests/revision_lab_browser_flow.cjs`. It could not be rendered here: the bundled
browser is absent and the system Chromium launcher points to a missing binary.
The 25 JavaScript checks exercise DOM interactions and mocked API contracts;
they are not a claim of a rendered browser check.

## Figures and measured limits

CM01–CM07 were generated in PDF/SVG/PNG and visually inspected. CM01/CM02 are
explicit diagrams; CM03–CM05 contain the supplied report values; CM06 uses a
provenance-bound real DT2 excerpt. CM07 is an analytic filter illustration,
not Running data or a measured improvement. The seven-page PDF atlas combines
the vector PDFs. Source values and captions accompany every figure.

A 100,000-row synthetic streaming import took 2.74 seconds in this executor.
This is a bounded importer check, not an overnight runtime estimate. The full
approximately 592 MB revised source was not downloaded or fitted here. No new
study performance, completed seven-stage experiment or live workstation result
is claimed. The queue contains 3,577 planned fits plus feature extraction and
importance work, with a soft 12-hour session and saved-fold resumption.
