# Original overnight manuscript revision

From Deer Studio open **Validation Studio**. The [original TXT recordings, event codebook and historical ZIPs](../example_data/README.md) ship with the project. Use the TXT set for the paper comparison.

The [experiment workbench](quick-workbench.md) is the recommended route for
the six- and seven-class paper comparisons. This page describes the separate
fixed seven-class revision queue and its saved runs.

The overnight page runs a fixed, prioritized revision plan. It preserves the
paper's XGBoost approach and generates the evidence needed to answer the main
reviewer concerns. You choose the input and an available running time. The
statistical design is fixed before test scores are available.

Open **`/overnight.html`** in the running Validation Studio. Start the recommended
plan, leave the workstation running, and return to the same page to inspect its
status or resume unfinished work. The advanced experimental pages remain
available for separate research; their settings do not silently change this plan.

## Start on a workstation

Use the normal repository launcher to create/activate the environment and start
Validation Studio. On the overnight page, use the complete study CSV or the
supported study ZIP. For the known ID dataset, the combined CSV is
`merge_train_data_ID/XGB_all_logger.csv`; do not combine it with its component
logger files, which would duplicate the data. See
[the source-data audit](training-data-ID.md) for the established identity and
timestamp decisions.

For a headless run from the repository root in the configured environment:

```bash
python -m validation_studio.overnight --data study.csv --output overnight --hours 12
```

Resume the same saved campaign:

```bash
python -m validation_studio.overnight --resume overnight --hours 12
```

The hours setting is a soft budget: finish the current outer fold, including all
requested models, save its checkpoint, then pause before the next fold. It is not
a promise of completion by a particular clock time; a long fold can extend beyond
the budget. A paused stage resumes its verified fold checkpoints. Completed-stage
reports are written immediately, and partial folds are not reported as main
evidence. Leave the machine powered on and prevent operating-system sleep. A
resumed run uses its frozen data and settings; it does not silently adopt later
UI choices.

## The fixed priorities

| Order | Stage | What it supplies |
| --- | --- | --- |
| 1 | **Primary 1-second XGBoost and Random Forest** | Leave-one-animal-out evaluation, identical held-out observations, nested grouped tuning, complete per-class and per-animal results, and the matched classifier comparison. |
| 2 | **No magnetometer** | The reviewer's requested sensor contribution test, retaining acceleration and its derived VeDBA. |
| 3 | **15-second temporal blocks** | A prespecified test on held-out time chunks within represented individuals. |
| 4 | **60-second temporal blocks** | A longer-block sensitivity to the temporal sampling choice. |
| 5–6 | **2-second and 3-second epochs** | Lower-priority supplementary results, run after the core evidence. |

The queue contains **six stages**, with **1,891 core fits** and **2,745 fits**
including all secondary checks. All stages recompute VeDBA from acceleration
inside each partition. A separate VeDBA column is optional. New plans omit the
VeDBA-removal and acceleration-axes-only studies. Existing plans retain their
original stages for reproducibility. The 0.1-second output sensitivity remains
withdrawn and the input sensor sampling configuration is unchanged.

The primary stage compares both classifiers. Sensitivities use XGBoost. Each
configured model uses **20 hyperparameter trials and three grouped inner folds**.
The primary model is fixed; the queue never picks a new headline scenario because
its outer test accuracy is highest.

The first task gives the largest revision benefit: an independent animal test and
a fair RF comparison. Later tasks add evidence without delaying the saving of
completed earlier work. A lower independent accuracy is still a valid result and
must be reported. There is no acceptance threshold or automatic favorable-result
filter.

## Finish an older run without the 0.1-second test

An older nine-stage plan may stop at **0.1-second output intervals**, including
after a Windows `PermissionError: [WinError 5]` while replacing `status.json`.
Once the worker has stopped, close the launcher, update the branch and restart
the normal launcher. Open the saved overnight run. Its main button becomes
**Finish without 0.1-second test** when all eight retained analyses have saved
completion records.

This is a report-only recovery operation. It checks the source CSV hash, frozen
stage settings, completion manifests, complete folds/models and processing
isolation before reusing any result. It completes missing reports and the
revision packet, without fitting a model or resuming an incomplete fold. A
missing or corrupted retained analysis blocks recovery and is named explicitly.

The original `request.json`, `overnight_plan.json`, stage artifacts and old
0.1-second evidence remain preserved. `artifacts/scope_amendment.json` records
the team decision, original plan identity, retained stage settings and prior
status/error. The interface displays **8 / 8 stages complete · 1 withdrawn**
after successful recovery; withdrawal is never counted as a completed analysis.
The optional temporal-context child may then start, provided its own recorded
software remains compatible. If its interface offers **Prepare new compatible
test**, use that separate action to retain the earlier child evidence.

Report-only recovery can use a newer reporting implementation because no
numerical fitting occurs. Ordinary numerical resume still checks its original
software identity. No source-compatibility check is disabled for training.

Status/report JSON and revision-packet text publication retry short Windows
replacement locks with a bounded delay while preserving the existing file.
This addresses transient access/sharing failures; persistent file/share
permissions still produce an explicit error. Do not delete saved run folders or
checkpoint files to recover from the reported status-write failure.

### When all eight analyses are complete but the package is still running

**8 / 8 analyses complete** means the numerical analyses are saved. The remaining
work verifies their artifacts, checks the stage reports, calculates the three
paired sensor comparisons from saved predictions, and writes the final revision
brief and tables. The additional temporal-context test waits for that work to
finish before it can start.

The earlier recovery implementation performed 1,000 animal-bootstrap resamples
for each sensor comparison while still showing its last report-check message.
It could therefore look stuck after every stage was marked complete. The current
implementation uses per-animal count tables to calculate the same bootstrap
scores efficiently, with the same animal draws, metric definitions and number
of resamples. It does not change or refit the completed models.

The page now shows **Finishing the revision package**, a named completion phase,
and comparison/bootstrap progress where applicable. Its progress bar describes
the current completion phase, while the stage count describes saved analyses.
**Package pending** remains visible until finalization succeeds. A ready local
service means the browser can contact Studio; it does not itself establish
worker progress. The status timestamp and phase messages come from work updates.

After installing this fix, **Pause after the current step** stops report-only
recovery at the next safe checkpoint. Checks occur between verified files,
between reports, and every 25 bootstrap iterations; a file operation or report
render already in progress may finish first. Resume the same saved run to
continue verification and report completion. Saved analyses and already
published comparison files remain available. Do not start another full study run
to finish this package.

**An older worker already in memory still uses the old implementation, which
does not honor this soft pause during finalization.** To install the fix while
that report-only step is still active:

1. Press **Ctrl+C in the current launcher console** and wait for the service to
   finish shutting down. Normal shutdown stops workers launched by that service.
2. Update this feature branch and restart the normal launcher.
3. Select the existing saved run and use **Finish without 0.1-second test**.
   The eight completed analyses are verified and reused.

A worker inherited from an earlier launcher is not owned by the current service
and can survive its shutdown. If that specific old report-completion worker
still holds the run lock, close the launcher and use the following targeted
PowerShell fallback for the reported run. It matches a Python worker with the
exact module and complete run path; it stops nothing on zero matches and refuses
more than one match.

```powershell
$deerRunPath = 'W:\dev\czu-anna-adrian\.validation_studio\runs\db37d66998c7467199e7d96e57be86ce'
$deerPathPattern = [regex]::Escape($deerRunPath)
$deerWorkerPattern = '(?:^|\s)-m\s+validation_studio\.worker\s+(?:"' + $deerPathPattern + '"|' + $deerPathPattern + ')\s*$'
$deerWorkers = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine -match $deerWorkerPattern })
if ($deerWorkers.Count -gt 1) {
    throw 'More than one worker matched this run. No process was stopped.'
}
if ($deerWorkers.Count -eq 1) {
    Stop-Process -Id $deerWorkers[0].ProcessId -Force -ErrorAction Stop
    Write-Host 'Stopped the matching report-completion worker. Saved analyses remain on disk.'
} else {
    Write-Host 'No matching visible worker found. No process was stopped.'
}
```

Restart the updated launcher and finish the same saved run. No run folders or
checkpoint files need to be deleted. If the worker's command line cannot be read
or the lock remains held, use the run log to investigate rather than stopping
unrelated Python processes.

With the new service, an inherited worker that disappears without finishing is
reported as a recoverable failure once its previously observed output lock is
released. Its saved run and diagnostic log remain available. The optional child
may offer **Prepare new compatible test** after the software update; its
existing evidence is preserved.

See the [recovery verification record](overnight-recovery-verification.md) for
equivalence tests, the synthetic timing measurements and their limits. The
reported screen alone cannot establish whether a particular Windows worker is
still computing or has stopped.

## Data choices already made

The study's author-defined `DT` suffix identifies the biological individual.
Numeric prefixes identify reused logger hardware. The workflow exports the actual
crosswalk, keeps source identifiers for audit, and excludes animal, logger and
annotation identifiers from predictors.

The authorized timestamp approximation is unchanged: distribute each displayed
second's rows uniformly within that second using the bucket's actual row count,
in original within-bucket order. Retain repeated/overlapping records and labels;
record their source lines. Whole source seconds remain in one partition. These
are **assumed fractional timestamps, not recovered measurements**. New smoothing,
static-acceleration estimation, feature construction and learned transforms
respect the assigned partitions and recording gaps.

VeDBA is derived again from the selected acceleration signals during new
partition-local processing. A supplied historical VeDBA column is not reused.
The main epoch duration is one second. Mixed-label window exclusions and
insufficient or unsupported observations remain visible in the audit.

The revision plan excludes `Other` from model fitting and evaluation, preserving
the seven-core-behavior scope. The known export contains no `Other` rows, but that
does not establish when the historical filtering happened. The author team still
needs to make the manuscript's description consistent.

## What to open in the morning

### Optional temporal-context comparison after the queue

Below the overnight controls, **Additional temporal-context test** adds a separate
two-stage XGBoost experiment. You can queue it while the parent is running. It
waits until all of that parent's requested stages and reports have completed.
The explicitly recorded withdrawal of the older 0.1-second test is respected;
other paused or unsuccessful stages must first be completed. It does not consume fitting resources
concurrently with the overnight worker or alter its frozen plan.

The child refits the one-second local reference and compares it with the same
49 features plus 55 duration-weighted features from centered 3-, 10- and 30-second
contexts. Seven classes, seven held-out animals, three inner animal-grouped folds
and twenty Macro-F1 tuning trials remain fixed. The total additional budget is
854 model fits. Context can include later sensor observations, so this is an
offline sensitivity test. It has its own status, controls, download and comparison
report; it never automatically changes the primary manuscript result.

Complete a running overnight analysis before updating the repository and
restarting the launcher. A completed older run can serve as the parent; old
unfinished checkpoints keep their source-compatibility checks. See the
[multitemporal feature specification](multitemporal-features.md) for the exact
formulas, literature, timing assumptions and matched-comparison design.

### The original revision brief

Start with **`overnight/artifacts/revision/index.html`** (or **Open the revision brief** in the browser). It is an offline report with stage
status, the primary summary and links to existing publication figures and tables.

| File under `revision/` | Use |
| --- | --- |
| `README_FIRST.md` | Completion criteria, interpretation and morning review sequence. |
| `manuscript_changes.md` | Focused Methods and Results draft, limitations and the author checklist. It does not modify either supplied Word manuscript. |
| `reviewer_evidence.csv` | Reviewer comment IDs mapped to completed evidence or outstanding facts. |
| `primary_metrics.csv` | Pooled out-of-fold metrics and equal-animal averages, kept distinct. |
| `primary_per_animal.csv` | Metrics and test-window support for each biological individual. |
| `primary_per_class.csv` | Precision, recall, F1, AUC where defined, and support for each behavior. |
| `paired_classifier_differences.csv` | Recorded matched XGBoost/RF differences and available conditional uncertainty. |
| `paired_sensor_differences.csv` | Strictly matched sensor comparisons, in the direction candidate XGBoost minus primary XGBoost; unavailable pairs retain their reason and no effect estimate. |
| `sensitivity_metrics.csv` | Prespecified alternative settings; never a ranking or automatic winner table. |
| `source_counts.csv` | Actual imported counts and duration basis from the audit, when available. |
| `input_animal_behavior_coverage.csv` | Imported sample, duration and annotation-bout support by animal and behavior. |
| `stage_status.csv` | Completed, running, paused, failed and pending work with diagnostic explanations. |

Numerical Results text and evaluation tables use only completed stages with all
recorded folds, requested model summaries and passed new-processing isolation
checks. Partial metrics are withheld. The status file preserves failed or
interrupted work. Empty cells mean **undefined, unavailable or pending**, never
zero. Synthetic demonstrations are prominently labeled and are not study evidence.

Each detailed stage report supplies the richer publication bundle, predictions,
split manifests, timings, provenance and audit artifacts already supported by
Validation Studio. The revision packet links these existing files rather than
recomputing models or inventing missing figures.

## Interpretation rules for a defensible revision

**Independent animals and temporal blocks answer different questions.** Animal
holdouts estimate transfer to observed but unseen individuals. Blocked tests use
new time chunks within represented animals. Neither 15 nor 60 seconds guarantees
whole-bout independence when behaviors last longer. Keep those claims separate.

**Pooled and equal-animal results have different weights.** Pooled scores count
each held-out window equally, so animals with more data contribute more. The
equal-animal summary averages estimable animal metrics. Macro F1 uses classes
present in the relevant test set; AUC requires positive and negative examples.
Report denominators and rare-class support. An absent class stays absent.

**Sensitivities are not automatically paired.** Removing features, changing
epochs or changing temporal splits can change eligible test support. The packet
does not subtract cross-stage scores and label the result a paired effect. The
engine's matched primary classifier comparison is exported as paired evidence.
For the magnetometer comparison, a separate table reports paired sensor
differences when the runner has strictly verified
identical held-out window identifiers and labels. The direction is candidate
XGBoost minus primary XGBoost. An unavailable match keeps its reason and no effect
estimate. Earlier plans also retain the paired sensor studies specified at the
time. Temporal and epoch-duration scenarios remain descriptive.

**Intervals are conditional.** Where available, the existing animal-cluster
bootstrap resamples fixed out-of-fold predictions. It does not refit the models
or account for all training-sample uncertainty. Seven animals and shared training
observations limit inference. The report does not reinstate the old naive
repeated-split t-test or a McNemar claim of temporal stability.

**One-second epochs do not establish 1-Hz acquisition.** Current source timing and
upstream processing are not sufficiently verified to turn the overnight plan
into a raw acquisition-rate experiment. Keep the interpretation at the feature
epoch/output level. A later 1-Hz acquisition test requires verified raw signals,
decimation before all preprocessing, and recomputation of derived quantities.
Remove unverified logger battery-life claims for this revision instead of
relabeling a one-second output experiment.

**Historical short-epoch claims still require explicit qualification.** The
0.1-second output sensitivity is withdrawn; it is not pending work in the new
queue. Under genuine 10-Hz
sampling, a 0.1-second epoch has only one sample; mean, median, minimum and maximum
coincide, and higher moments are undefined or uninformative. Under the adopted
reconstructed clock, inspect the actual window sample counts. Do not describe all
49 statistics as equally informative at every duration.

## Minimal manuscript changes and remaining author work

The intended edits are localized: replace the validation paragraph, update the
headline and per-class results, repair the RF comparison, add sensor/temporal
sensitivities to the supplement, and narrow unsupported generality and sampling
claims. The classifier family, target behaviors and central application remain.
The runner does not alter historical Word manuscripts or force new results to
match their reported accuracy.

Some facts cannot be recovered by running the model. Complete the checklist in
the packet before submission: the historical 185 camera-hours to 30.4 labeled
hours, selection/day-night annotation, observer agreement, synchronization,
upstream smoothing, the `Other` exclusion stage, references and reviewer access.
Computed sensor duration has a different denominator from camera time. No
historical manuscript total is inserted as a newly measured value.

The reviewer also requests a versioned archive of code, input/labels and trained
model with a DOI. The workflow supplies reproducibility outputs; author review,
release visibility and DOI publication are separate final actions. It does not
publish data or claim a DOI exists.

### Reviewer sources used to fix this plan

The supplied `Pliska_LT_review(1).txt` and embedded comments in
`Manuscript with reviewer comments(1).docx` establish the priorities:

- C20/C28/C30: smoothing isolation, independent partitions and inner-only tuning.
- C41 and C52/C54/C65: magnetometer ablation, matched RF tuning and dependence.
- C43/C44/C58/C60: single-sample epochs and genuine raw-rate testing.
- C17/C18/C19: observation provenance, annotation and `Other`.
- C34/C38/C39/C40/C45/C46/C50/C51/C63: complete metrics, feature interpretation,
  rare-class support and measured computation costs.
- C1/C2/C16/C59/C67/C68: sample/identity scope, references and reproducibility.

The proofread and revision manuscript files and `additional_file_1_XGB(1).docx`
provide historical context, not performance targets. Pitch/roll, redesigned
heading-invariant features and additional classifier families are outside this
focused overnight plan.

## Next experiments with the continuous revised data

Use the separate **Next experiments** section below the existing additional
context test. **Start the seven fixed tests** performs import, workbook validation,
source audit and queue preparation in the background. The source card identifies
the revised files, and progress names the current import phase or test, outer
fold and tuning trial. A repeated click reuses the active preparation or saved
compatible queue. One model worker runs at a time, so existing active work can
finish first. The browser may close while the local launcher remains open.

The fixed source is `example_data/revision-dataset/*.txt` with
`example_data/explanation_revision_data.xlsx`; manual TXT+XLSX or ZIP upload is
available in the same section. OTHER/7 and unlabelled/0 rows supply neighboring
sensor context only, never targets. Float-formatted integer codes are validated
exactly, and DT1–DT7 are the animal groups across all source files.

The seven tests use 49, 104 and 140 features, then isolate mild weighting,
rare-class temporal phases, Running/Trotting pooling, and unsmoothed motion
features. Pooling is compared to seven-class predictions collapsed into the
same six labels, not to seven-class Macro F1. The raw-movement test compares
against the otherwise identical 140-feature motion stage. It answers the new
Savitzky–Golay peak-attenuation hypothesis without changing the 104 established
features. The 0.1-second output sensitivity remains withdrawn.

There are 24 inner tuning trials per fold, three inner animal folds and seven
outer held-out animals per test: 3,577 planned fits in total. The 12-hour soft
session budget and pause/resume controls apply. Each complete stage saves
publication tables and signed multiscale permutation importance. The next-test
comparison report links matched changes, exact class/animal metrics and measured
importance figures. Partial results remain explicit.

Before updating the numerical code, finish current numerical work and close its
launcher. Resume checks cannot silently mix software versions. Relaunch the
updated branch and use the new panel for these revised-input experiments;
previous saved reports and the original revision package remain available.

Read [the complete scientific specification](context-next-tests.md) and
[the paper-figure captions and source evidence](figures/README.md).
