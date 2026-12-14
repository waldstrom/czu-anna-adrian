# Deer Studio documentation

| Task | Start here |
|---|---|
| Set up a laptop or workstation | [Install and troubleshoot](install.md) · [Compute and memory examples](field-engine.md#resource-use) |
| Read collar data | [Supported formats, timing and splitting](recordings.md) · [Original data by animal and legacy archives](../example_data/) |
| Apply or train a model | [Desktop workflow and exports](field-engine.md) · [Four study fits](../models/) |
| Interpret the results | [FULL cross-validation](full-cv.md) · [Performance data](../models/evaluation.json) · [Example predictions](../models/paper_example.csv) |
| Repeat the study | [Source and run checks](full-cv.md#reproduce-the-evidence) · [Experiment workbench](quick-workbench.md) · [Historical DT5 screen](paper-screen-dt5.md) |
| Understand the predictors | [Feature hypotheses](feature-hypotheses.md) · [Multitemporal features](multitemporal-features.md) · [Magnetic indices and pruning](magnetometer-pruning-experiment.md) |
| Recover earlier runs | [Validation Studio](validation-studio.md) · [Overnight queue](overnight-revision.md) · [Standalone inference bundles](inference-bundles.md) |
| Revise the manuscript | [Motion-6 methods, results and reviewer questions](motion-6-manuscript.md) |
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

### Verification on 14 December 2026

The v2.2 Chromium tests on Linux compared embedded labels and a separate interval CSV, changed confidence and animal filters, checked exported time ranges and tested a local model on a fresh selection. A further browser run with `032_DT1.txt` displayed the first 507 predictions during processing. The completed explorer loaded all 555 bouts and zoomed to an individual bout beyond the first 300. The local holdout illustration uses DT1, DT3 and DT4. Its 7,974 scored seconds cover 14.13% of the 56,430 complete seconds across those sessions.

#### Prior archive and deployment checks

On Linux, a fresh Git archive containing all 19 original study and historical files passed **627 tests** in five batches, plus 10 subtests. The Chromium workflow above also passed, including loading DT3 directly from the bundled recordings, a nested folder with missing IDs, repeated content and an invalid TXT, reopening a saved import, applying the locally fine-tuned model and exporting a held-out study timeline.

We verified all 19 files against the original Git blobs. Reassembling the 15 TXT recordings with the event workbook reproduced the [FULL input checksum](full-cv.md#reproduce-the-evidence). Rebuilding the result tables, individual timelines, four model packages and companion metadata from the saved run reproduced all 20 generated files byte for byte. This verification used the saved fits. It did not repeat the nested search.

In a separate end-to-end check, we imported a 144 MB synthetic recording with 1,000,050 samples at a declared 10.4 Hz. The browser automatically prepared two parts. With no launcher flags, the NVIDIA installation ran inference on the GPU, preserving one continuous recording and producing all 96,158 complete seconds. The [15-file study folder](field-engine.md#resource-use) completed both inference and grouped training.

We requested CUDA twice for the six-class Motion example. The GPU installation used a Tesla V100. The CPU-only installation reported why CUDA was unavailable and completed the job on CPU. Both returned the same 4,749 window times and labels, with 287 bouts. The largest absolute difference in class probability was 0.00000012.

Windows and macOS setup logic was tested with simulated platform settings. Native launches on those systems and checks of [binary layouts](recordings.md#wildbyte-and-ddmt-binary-files) against field recordings remain outstanding. For the separate scientific validation on unseen animals, see the [FULL results](full-cv.md).

## Historical scripts

[Preprocessing and inference](../pipeline_scripts/README.md), [random-split evaluation](../cv_scripts/README.md) and [historical tuning](../tuning/README.md) remain available for compatibility. Reproducing those random-split experiments requires the explicit setting `CZU_ALLOW_LEGACY_RANDOM_SPLIT=1`. Their test-set reuse and lack of animal separation prevent interpretation as independent transfer performance. See the [source audit](validation-studio.md#what-the-source-code-audit-established).
