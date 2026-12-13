# Overnight recovery: withdrawal, Windows writes and report completion

Checked December 12, 2026. The original withdrawal and Windows-write repair was
compared with PR #73's implementation at
`543fedeb4ebb7f2e132bfdd2448065049103515b`. The report-completion follow-up below
was compared with that repair at `e42a96de088563234747fc06791ecf7b94719639`.

## Scope

The study team withdrew the 0.1-second output sensitivity after a reported
Windows `PermissionError: [WinError 5]` while atomically publishing `status.json`.
The failure message identifies status-file replacement; it does not establish a
numerical XGBoost failure or identify which process or filesystem permission
prevented replacement.

The overnight plans tested on December 12 contained eight stages, with 2,318
core model fits and 3,599 fits including secondary checks. The advanced reviewer
preset also omitted the 0.1-second output case. Native sensor inputs and the
primary 1-second analysis retained their definitions.

[Current overnight plans](overnight-revision.md#the-fixed-priorities) have six
stages. The original eight-stage requirement below still applies when recovering
an older nine-stage run with the 0.1-second output withdrawn.

## Verified behavior

- Atomic status/request/result JSON and revision-packet text publication retry
  only Windows error codes 5, 32 and 33. Eight attempts use at most 2.575 seconds
  of scheduled backoff. The temporary file is closed before replacement, and
  retries use that same completed file.
- An existing destination is never deleted to work around a failed replacement.
  Persistent errors retain their original exception type, Windows code and
  source/destination paths. Temporary cleanup does not mask the primary error.
- **Finish without 0.1-second test** uses the existing exclusive worker lane.
  The API checks the local session token and refuses an active external writer.
  Repeated clicks do not start duplicate workers.
- Report-only finalization verifies the source CSV, frozen request/plan,
  retained stage settings, analysis manifests, full requested fold/model support
  and processing-isolation evidence. It never calls model fitting.
- All eight retained analyses must be complete and intact. A missing manifest,
  changed data/prediction, incomplete fold or changed frozen design blocks
  recovery. Presence-only UI eligibility is explicitly distinguished from the
  worker's full integrity checks.
- The original request and plan remain byte-identical. The withdrawn stage's
  prior record and files are preserved. A separate scope amendment records the
  decision, original hashes, retained configuration hashes and reporting source.
- Missing reports can be regenerated without refitting. Final packet status
  describes the finished or still-incomplete recovery accurately.
- The UI displays eight completed requested stages and one historical
  withdrawal. The withdrawal supplies no numerical result and does not certify
  that the relevant reviewer wording has been resolved.
- A temporal-context child remains waiting until the eight retained stages,
  their reports and revision packet are complete. Only the specific recorded
  0.1-second withdrawal is accepted; arbitrary skipped or withdrawn stages,
  invalid amendments and report errors continue to block it.
- Normal numerical resume retains its source/software checks. The separate
  report-only operation permits a newer reporting implementation because it
  does not reuse an incomplete numerical checkpoint under changed code.

## Follow-up: eight analyses complete, final package still running

The reported screen showed eight completed analyses, one withdrawn output test,
and a running parent that still displayed the last report-verification message.
Code inspection identified an expensive unreported step after that message:
three paired sensor comparisons, each using 1,000 whole-animal bootstrap
resamples of saved predictions. The old loop concatenated all sampled windows
and called the classifier metrics again for each resample and each model.
The screen alone cannot prove whether the user's worker was still calculating
or had stopped; no access to that Windows process was available.

### Computational equivalence

Both the paired and ordinary animal-cluster bootstraps now precompute each
animal's class supports, predicted supports and true positives. Summing these
integer counts with each sampled animal's multiplicity gives the same metric
inputs as repeating that animal's observations. The random generator, animal
draws, seed, number of resamples, percentile calculation, observation matching
and output schema are unchanged. Macro F1 still averages only classes present
in the resampled truth. Predictions of unobserved classes still count as errors.

Reference tests retain the original observation-level implementation and compare
results across unequal animal sizes, absent/rare classes, repeated draws,
predicted-only classes, numeric/string labels and multiple seeds. Intervals and
scores agree within an absolute tolerance of `1e-15`; the representative
10-resample benchmark output was exactly equal. This is a computation change,
not a different uncertainty estimate or a new model fit.

A synthetic benchmark used **107,014 windows, seven animals and seven classes**:

| Implementation | Bootstrap resamples | Measured time |
| --- | ---: | ---: |
| Previous observation-level loop | 10 | 6.5137 s |
| Count aggregation | 10 | 1.3593 s |
| Count aggregation | 1,000 | 1.3502 s |

These are individual measurements in the development environment. Initial
sorting and pooled/per-animal summaries dominate the new timing; the small
difference between its 10- and 1,000-resample measurements is timing variation.
The old 1,000-resample run was **not measured**, so no full-run speedup ratio is
claimed. CSV loading, artifact hashing, report generation and network-drive
performance are outside this benchmark. It is not a runtime guarantee for the
user's study or workstation.

### Completion and recovery behavior

- Status identifies evidence verification, stage-report checking, sensor
  comparison and revision-packet writing separately. Comparison messages include
  the comparison number and completed bootstrap resamples. Updates come from
  actual work callbacks; they are throttled to avoid excessive file replacement
  on a network share. Phase transitions are also written to the worker log.
- The interface distinguishes **eight analyses complete** from **package
  pending**, displays phase progress and timestamps with seconds, and labels
  report-only pause as **Pause after the current step**.
- Pause and cancellation requests are checked at file/report boundaries and
  every 25 bootstrap iterations. A single file read, hash or report render may
  finish before the next check. The request does not require another model fold.
  Completed comparisons are published individually, and retained analysis
  artifacts remain intact.
- The service observes an inherited worker's output lock. If that previously
  observed worker exits without a terminal status, a later poll reconciles the
  abandoned running/pausing state as a recoverable failure. A recorded terminal
  status or a new worker's launch window is not overwritten as a failure.
- A parent is marked complete only after the retained reports, comparisons and
  revision packet have been processed successfully. The temporal-context child
  continues to wait for the actual completion record. Existing pairing failures
  remain explicitly unavailable; they are never converted into effect estimates.
- Source and plan integrity checks remain in place, and report completion never
  refits a saved model. The metric implementation changes the numerical software
  identity, so an unfinished older child can require **Prepare new compatible
  test**. Normal training/resume compatibility checks remain strict.

### Follow-up verification

The focused Python gates exercised the new count-aggregation equivalence tests,
report-only progress and pause/cancel/resume behavior, preserved frozen files,
parent/child completion gating and inherited-worker status reconciliation. The
final integration gate passed **116 cases in 93.96 seconds**, including the small real
XGBoost/Random Forest execution test:

```bash
python -m pytest -q tests/test_overnight.py tests/test_metrics_cluster_counts.py tests/test_overnight_retirement_api.py tests/test_multitemporal_queue.py tests/test_revision_packet.py tests/test_server.py tests/test_atomic_runtime.py
```

A separate metrics/publication/engine-resume run passed **31 cases**. These gates
overlap and their counts must not be added.

`node tests/overnight_ui_contract.cjs` passed **17 interaction scenarios**,
including explicit report phases, fractional comparison progress, phase-aware
pause wording, withheld package readiness and waiting-child behavior. JavaScript
syntax and whitespace checks passed. These are client-logic tests against a DOM
adapter, not a rendered-browser test. The full deer study and the user's Windows
run were not executed here.

## Original withdrawal-repair test results

The targeted integration command covered atomic publication, overnight execution
and recovery, its API, the revision packet, temporal-child gating, the local
server and experimental-preset generation:

```bash
python -m pytest -q tests/test_atomic_runtime.py tests/test_overnight.py tests/test_overnight_retirement_api.py tests/test_revision_packet.py tests/test_multitemporal_queue.py tests/test_server.py tests/test_experiments.py
```

This completed with **104 passed** and one outdated test expectation: the
advanced preset previously expected twelve unique scenarios and now correctly
contains eleven. Its workload assertions were updated to eleven scenarios,
3,080 tuning trials, 9,240 inner fits and 9,394 total fits; the corrected case
passed on its focused rerun. Thus **all 105 relevant cases passed across the
integration run and corrected-case rerun**. No implementation was changed after
that integration run. Dependency deprecation warnings were non-failing.

At the original repair, `node tests/overnight_ui_contract.cjs` passed **14 interaction scenarios**,
including the recovery button, duplicate-click prevention, incomplete retained
analysis handling and the final eight-plus-one display. Python compilation,
JavaScript syntax checks and whitespace checks also passed.

The tests include small synthetic model fits. They do not rerun the deer study.
Windows errors were injected on Linux: an actual Windows machine, mapped `W:`
drive and the user's saved run were not available here. The bounded retry
handles transient replacement failures; it cannot repair permanent access
restrictions. JavaScript contracts exercise the actual client logic against a
DOM adapter; they are not a rendered-browser test.

## Recovery instructions

See [Finish an older run without the 0.1-second test](overnight-revision.md#finish-an-older-run-without-the-01-second-test).
