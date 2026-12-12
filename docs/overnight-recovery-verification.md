# Withdrawal of 0.1-second outputs and Windows status-write recovery

Checked December 12, 2026, against PR #73's preceding implementation at
`543fedeb4ebb7f2e132bfdd2448065049103515b`.

## Scope

The study team withdrew the 0.1-second output sensitivity after a reported
Windows `PermissionError: [WinError 5]` while atomically publishing `status.json`.
The failure message identifies status-file replacement; it does not establish a
numerical XGBoost failure or identify which process or filesystem permission
prevented replacement.

New overnight plans contain eight stages, retain 2,318 core model fits and have
3,599 fits including the secondary checks. The advanced reviewer preset also
omits the 0.1-second output case. Native sensor inputs and the primary 1-second
analysis retain their definitions.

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

## Test results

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

`node tests/overnight_ui_contract.cjs` passed **14 interaction scenarios**,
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
