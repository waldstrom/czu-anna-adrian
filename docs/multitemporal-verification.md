# Multitemporal extension verification

Checked December 12, 2026. All fitted data used for these software checks were
synthetic. The full deer dataset and the 854-fit additional study comparison were
not run in this workspace. The supplied validation reports informed the rationale
and the updated German/Czech summaries; they are not new context-model results.

## Automated gates

| Gate | Observed result |
| --- | --- |
| Integrated `python -m pytest tests -q` | **212 passed, 1 skipped, 10 subtests passed**, 211.71 s. |
| Final reporting/manuscript gate | **17 passed**, including **two additional new tests** for context-aware generated wording, 9.81 s. The union is 214 distinct passed Python tests, not 229. |
| `node tests/overnight_ui_contract.cjs` | **11 interaction scenarios passed**. |
| Python compilation, Node syntax and `git diff --check` | Passed after the final edits. |

The optional real-browser check was not completed. `/usr/bin/chromium` was only a
wrapper and its executable target `/usr/lib/chromium/chromium` was missing. No
working cached browser was found. The actual browser regression script was
updated, but the successful JavaScript checks are interaction-contract checks,
not rendered-browser validation. Dependency deprecation warnings from AnyIO and
Starlette were non-failing.

## New scientific and lifecycle cases

The extension adds **33 Python regression cases**: 13 for the representation,
18 for orchestration and scientific exports, and two for generated prose.

Feature checks use direct numerical overlap-weighted oracles, including unequal
sample counts per source second and a constant offset of `1e12`. They verify
population dispersion, vector/direction summaries, clipping, the 55-column
addition, unchanged local 49 values and center eligibility, mixed-label neighbor
inclusion, labels/bouts independence, complete raw support, missing-ordinal and
recording boundaries, excluded-Other holes, and outer/inner held-out perturbation
invariance. Unsupported modes fail closed.

An actual three-animal nested XGBoost fixture used one tuning trial and two inner
folds, then saved a final model. Loading that model for label-free `predict_csv`
verified candidate feature order and coverage metadata. Supplying arbitrary
annotations at inference did not change the features or predictions. The reduced
fixture budget is solely a software check, not a recommendation to reduce the
fixed study budget or evidence of a study-performance gain.

Queue tests cover complete-parent gating, pause/failure/restart behavior,
single-worker dispatch, repeated-click idempotency, frozen parent lineage,
changed-data/software rejection, a fresh compatible child after a software
update, publication retries without refitting, exact held-out matching, and
withholding an effect when identities or raw folds disagree. Cancellation of an
inherited worker keeps both the queue and ZIP download locked until the OS lock
is released. Partial manuscript drafts describe the planned protocol rather than
claiming both analyses already completed.

The final prose checks ensure that automatic Methods and manuscript passages
name the 49 + 55 candidate features and centered 3/10/30-second context, retain
the existing `Other` policy, distinguish new duration weighting from unchanged
local processing, and disclose offline support rather than one-second latency.

## Bounded feature-construction benchmark

One synthetic continuous run of **100,000 samples and 10,000 one-second centers**
produced all 55 context columns in **0.336 s**, with **101.4 MiB process peak RSS**
in this workspace. This measures only `build_context_features`, including its
imports and surrounding Python process for the memory figure. It excludes CSV
preparation, the existing local features, model tuning, fitting and publication
exports. It is not an estimate of the full study's runtime on another machine.

The method uses duration prefix integrals for directions and stable weighted
central-moment range queries for dispersion. The benchmark supports the narrow
claim that context construction itself is practical on this synthetic workload.
The fixed study comparison still requires 854 model fits and has a soft 12-hour
session budget with fold-boundary checkpoints.

## Evidence available for review

- [Scientific specification and references](multitemporal-features.md)
- [104-column feature dictionary](multitemporal-feature-definitions.csv)
- [Feature and inference tests](../tests/test_multitemporal_features.py)
- [Queue and paired-output tests](../tests/test_multitemporal_queue.py)
- [Generated Methods tests](../tests/test_reconstructed_reporting.py)
- [Generated manuscript tests](../tests/test_manuscript.py)
- [UI interaction contracts](../tests/overnight_ui_contract.cjs)
- [Real-browser regression script](../tests/overnight_browser_flow.cjs)
