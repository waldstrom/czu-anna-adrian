# Deer Studio documentation

| Task | Start here |
|---|---|
| Set up a laptop or workstation | [Install and troubleshoot](install.md) · [Compute and memory examples](field-engine.md#resource-use) |
| Read collar data | [Supported formats, timing and splitting](recordings.md) · [Example and archived sources](../example_data/) |
| Apply or train a model | [Desktop workflow and exports](field-engine.md) · [Four study fits](../models/) |
| Interpret the results | [FULL cross-validation](full-cv.md) · [Performance data](../models/evaluation.json) · [Example predictions](../models/paper_example.csv) |
| Repeat the study | [Source and run checks](full-cv.md#reproduce-the-evidence) · [Experiment workbench](quick-workbench.md) · [Historical DT5 screen](paper-screen-dt5.md) |
| Understand the predictors | [Feature hypotheses](feature-hypotheses.md) · [Multitemporal features](multitemporal-features.md) · [Magnetic indices and pruning](magnetometer-pruning-experiment.md) |
| Recover earlier runs | [Validation Studio](validation-studio.md) · [Overnight queue](overnight-revision.md) · [Standalone inference bundles](inference-bundles.md) |
| Inspect review evidence | [Table and figure catalogue](reviewer-output-catalog.md) · [Review matrix](reviewer-response-matrix.md) · [Additional audit](additional-review-audit.md) · [Draft revisions](manuscript-revisions.md) |
| Check earlier data and methods | [Whole-second clock reconstruction](training-data-ID.md) · [Earlier figure atlas](figures/) · [Historical verification](validation-checks.md) |
| Follow development | [Version history](../CHANGELOG.md) · [Tests](#software-checks) · [Release checklist](../templates/release_checklist.json) |

## Software checks

From the root of a development checkout in a Python 3.12 environment, run

```sh
python -m pip install -r requirements-studio-dev.txt
python -m pytest -q
```

The optional browser acceptance check starts a separate service with a temporary data directory. It runs the included TXT, checks the downloaded bouts after reloading the app, imports two synthetic recordings at different frequencies, splits one between animals, fits and fine-tunes a local classifier, applies it and checks the evaluation views. It also verifies the mobile layout and hardware probe.

```sh
python -m pip install playwright
python -m playwright install chromium
python tests/field_browser_flow.py
```

Set `STUDIO_CHROME` to use an installed Chromium browser. The older offline review smoke test uses the separate Node variables described in `tests/test_additional_review.py`. Run `python -m scripts.build_preview` to regenerate the opening screen’s saved prediction preview with the local CPU model.

## Historical scripts

[Preprocessing and inference](../pipeline_scripts/README.md), [random-split evaluation](../cv_scripts/README.md) and [historical tuning](../tuning/README.md) remain available for compatibility. Reproducing those random-split experiments requires the explicit setting `CZU_ALLOW_LEGACY_RANDOM_SPLIT=1`. Their test-set reuse and lack of animal separation prevent interpretation as independent transfer performance. See the [source audit](validation-studio.md#what-the-source-code-audit-established).
