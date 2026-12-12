# Progressive workbench verification

This record covers the Studio 0.6.0 workflow update. It records software checks,
not new performance estimates for the deer study.

## Numerical and scientific checks

The combined targeted gate passed **99 Python tests**:

```bash
python -m pytest -q tests/test_screening.py tests/test_workbench.py \
  tests/test_workbench_api.py tests/test_workbench_reports.py \
  tests/test_revision_lab_api.py tests/test_startup_static.py \
  tests/test_continuous_context_engine.py
```

These checks cover deterministic coverage-based screening cohorts, one fixed
fit without Optuna, training-only augmentation, unchanged evaluation targets,
raw partition isolation, context-only Other/0, signed importance, matched
six-class comparisons, old reviewer configurations on revised data, scheduler
actions, source/configuration/checksum guards, partial reports, HTML escaping,
asynchronous preparation and retained legacy API behavior. The run produced two
installed-dependency deprecation warnings, with no failing tests.

After the final integration fixes, the **23-test workbench/API subset** passed
again. It includes new cases for using the original paired-model XGBoost result
as an ablation baseline when the local reference is absent, preferring local
when both exist, and updating decision notes in saved HTML and downloaded ZIPs
after a run is paused or complete. The checks confirm that an idle report refresh
waits for the worker's run lock, launches no fitting process, preserves refused
evidence links and leaves numerical result bytes unchanged.

Two additional end-to-end checks used small synthetic recordings, labeled as
demonstration evidence, through the real revised TXT/workbook importer:

1. **All seven new hypotheses:** seven actual fixed-parameter XGBoost fits;
   the same two held-out animals for every comparison; all seven HTML pages;
   six matched comparison records; verified numerical artifact inventories.
   Automatic CV was disabled for this first check to inspect phase separation.
2. **Screening followed by nested CV:** the local reference with one tuning trial,
   two inner folds and all seven outer animal folds. This performed 22 real
   fits: one screen plus `7 × (1 × 2 + 1)` nested fits. Every saved outer fold
   produced a partial HTML report. The completed run passed phase verification
   and a repeat execution performed no new fits. This check reduced importance
   and bootstrap repetition budgets; the existing rich PDF publisher was
   replaced by a stub so the check targeted the new numerical/checkpoint/HTML
   integration, not the unchanged full publication pipeline.

The real integration checks do not benchmark runtime on the full recordings.
The seven-fit screen still needs import, feature extraction, predictions,
grouped importance and rendering. Its fit-count reduction is not a claimed
wall-clock speedup.

## Interface and service checks

```bash
node tests/workbench_ui_contract.cjs
node tests/overnight_ui_contract.cjs
```

- **16 new workbench interaction scenarios passed**, executing the actual
  client script against a DOM/API test harness.
- **25 retained overnight interaction scenarios passed.**
- JavaScript syntax, Python compilation and `git diff --check` passed.

The interaction checks cover the one-button seven-hypothesis action, phase
controls, automatic CV, ordering, saved decisions, data-specific reruns,
partial evidence, temporal terminology, incompatible-source/version handling,
visible backend errors and launcher/session identity. They also verify that an
active earlier worker is identified with an explicit supported pause control,
and that the overview refreshes only when evidence changes while a selected
detail page stays stable.

`tests/workbench_browser_flow.py` provides a Playwright fixture test for a real
Chromium installation. It was not run successfully in this environment because
the installed Chromium launcher has no underlying browser binary. No browser
pixel/layout verification or screenshots are claimed.

## Scope and deployment

The full revised study and the user's Windows workspace were not run here.
No study score, accepted hypothesis, gain in rare-behavior recognition or
completion deadline is inferred from these software checks.

Pause an existing numerical run at a saved boundary before updating its files
and restarting the launcher. This numerical version starts a fresh compatible
workbench plan. Earlier reports and provenance remain available; changed
numerical code must not silently reuse earlier-version checkpoints.
