# Quick experiments and background validation

The experiment workbench separates an initial comparison of the new hypotheses
from the more expensive estimate of performance across all seven animals. A
quick result is useful evidence for discussion with the study team. It is not
automatically a confirmed hypothesis or a replacement for the manuscript's
original primary analysis.

## Default route

Start the new hypothesis tests from the workbench. The service imports or reuses
the revised source, freezes the analysis settings and the screening holdout, and
attempts a quick pass of every selected hypothesis before beginning any of their
full CV runs. Each completed quick analysis receives a readable HTML page and
exact downloadable tables. The overview updates as results become available.

The seven default hypotheses remain:

| Test | Predictors | Matched comparison |
| --- | ---: | --- |
| Local reference | 49 | Reference on the same revised source |
| Full recording context | 104 | Context versus local reference |
| Movement and sensor direction | 140 | Added movement features versus context |
| Mild class weights | 140 | Weighted versus unweighted movement model |
| Extra rare-behavior training alignments | 140 | Extra training phases versus weighted model |
| Running + Trotting pooled | 140 | Six-class model versus seven-class predictions mapped to the same six labels |
| Raw movement peaks | 140 | Raw versus filtered acceleration for the 36 added motion predictors |

The raw-motion sensitivity keeps the original 104 local and context predictors
filtered. It does not replace those original predictors or imply that earlier
sensor/export filtering can be reversed. Both sides retain the same target
eligibility and feature count.

After the quick pass, the service automatically starts the selected full CV
analyses in the background. The browser may be closed; the local launcher and
computer must remain running. Expensive fitting takes place on that computer,
not on a remote service.

## What the quick pass measures

The default screen uses one fixed cohort split, normally two complete animals
held out together and the remaining five used for training. It fits each model
once using an explicit fixed parameter set. There is no Optuna search and no
inner validation loop. The saved screening record contains the actual animal
IDs, fixed settings, source checksum and evaluation scope.

Holdout selection uses the revised data's class coverage, not classification
scores. It first requires every observed target class to remain represented in
the training raw annotations, then favors coverage of held-out behaviors and useful Running,
Trotting and Vigilance support. Support used for ranking is capped so one very
long recording does not dominate indefinitely. Ties are deterministic. If the
requested number of held-out animals would remove the only training examples
of a behavior, the selector can use a smaller feasible cohort. The actual cohort
and missing or weakly represented test classes must be read alongside the
scores. Eligible-window support is checked after extraction; raw annotation
presence alone does not guarantee that a class has usable pure target windows.

All seven hypotheses use the same frozen screening cohort. Their test targets
remain on the original one-second grid. Extra rare-behavior alignments and
class weights are computed only in training. Added phases share the original
class's effective mass and do not create new independent animals or behavior
bouts. Imputation and removal of entirely missing predictors also use only the
training partition.

Quick pages show the confusion matrix, class precision/recall/F1 and support,
animal coverage, paired changes where target identities match, and measured
runtime. An absent test class has unavailable class-specific estimates. It is
not evidence of successful recognition or zero recall.

Quick permutation diagnostics use joint feature groups and a small repetition
budget. They retain signed losses and class support. Individual-feature and
repeated permutation results are completed by the longer analyses. Importance
describes the fitted model's reliance on its inputs; correlated sensor features
and artificial permuted combinations limit causal interpretation.

No confidence interval is presented as independent confirmation from the quick
screen. A cohort of one or two animals is especially weak evidence about
animal-to-animal variation. Training on five animals also differs from the
six-animal training sets used in full leave-one-animal-out CV. A preview rank can
therefore change during CV.

## What full CV adds

The full animal validation holds out DT1 through DT7 separately. Within each
outer-training set, three animal-grouped inner folds and 24 tuning trials select
model settings. The fitted outer model then predicts the animal that did not
participate in its fitting or inner selection.

For the seven XGBoost hypotheses, the existing full budget is
`7 × 7 × (24 × 3 + 1) = 3,577` planned model fits. A quick cohort pass adds seven
fixed-parameter fits. This is a comparison of fit counts, not a wall-clock
speedup: import, feature extraction, predictions, permutations and rendering
also take time. Additional requested model comparisons add their own fits.

Quick evidence and tuned CV evidence are separate phases with separate files.
A quick model is never counted as a completed tuned outer fold. A partial CV
report must identify the completed folds and animals. Only all seven requested
animal holdouts constitute the completed LOAO design.

Where generated, CV uncertainty resamples whole animals' saved predictions. It
is conditional on the already fitted models, omits refitting uncertainty, and
does not make the overlapping training sets independent. Seven animals remain
seven sampled animals, regardless of the number of sensor rows or bootstrap
draws.

## Scientific and execution controls

The main workbench keeps each experiment's quick and CV states, available report
links, and execution controls together. The one-button route runs the default
hypothesis set; the individual controls support a different documented plan.

- **Pause and resume:** stop at a safe computation boundary and reuse verified
  completed work. A model fit or fold already in progress can continue until
  that boundary. Closing a browser tab does not pause the worker.
- **Skip or enable CV:** change which queued analyses should receive the
  expensive phase. A skipped result remains visible with its status and prior
  evidence. A skipped comparator means no matched difference can yet be
  calculated against it.
- **Run or rerun an analysis:** create a separate run on the selected source.
  Earlier reports remain tied to their own data and settings. A new-data rerun
  is not a continuation of an old-data checkpoint.
- **Inspect earlier analyses:** retain the completed revision and context
  comparison as historical evidence. Their scores are not silently combined
  with revised-input scores.

Numerical settings, source fingerprints and evaluation identities are frozen
for each run. Scheduler decisions are recorded separately. Changing source,
features or numerical settings creates new evidence; it must not rewrite the
provenance of completed fits. Integrity checks reject missing or altered saved
artifacts rather than silently mixing them into a valid comparison.

## Earlier reviewer tests on revised recordings

The local-feature reviewer analyses can use the revised precise timestamps and
context-only Other/0 rows. This includes sensor ablations, two-/three-second
output intervals and 15-/60-second blocked-time sensitivities.

The target window must still contain only eligible labeled behavior. Signal
processing operates inside each raw partition and continuous recording segment.
Removed test rows and embargoes create real processing boundaries, so filters
and derived signals do not cross them. Original recording anchors retain the
window phase. Other/0 can supply signal context but never becomes a supervised
behavior merely to make a rerun compatible.

Blocked-time tests answer a different question from animal holdouts: they assess
held-out recording intervals, potentially within animals represented in training.
Their block duration is not a verified independent behavior-bout duration. The
quick version of such a test retains that within-animal interpretation; it is
not mislabeled as a new-animal screen. The richer context, motion, extra-phase
and pooling experiments retain their stricter one-second animal-holdout rules.

## Interpreting hypothesis decisions

Use the initial pages to identify useful directions, failures and insufficient
support. Consider both precision and recall for Running and Trotting, Vigilance
performance, errors introduced in common classes, and the number of supported
animals/bouts. A rare-class recall gain accompanied by many new false positives
is not an unqualified improvement. Do not compare a six-class Macro F1 directly
with a seven-class Macro F1.

All proposed hypotheses, negative results and manual exclusions remain in the
record. Automatic background CV is not an automatic selection of the best
screening score. If the team changes feature choices or selects a winner after
seeing these animals' outcomes, re-running CV on the same animals does not erase
that selection history. Treat those findings as exploratory sensitivity results;
independent confirmation requires an appropriately untouched evaluation or a
selection procedure nested within its own evaluation.

The primary manuscript analysis remains the originally specified analysis until
the authors make and document an explicit scientific decision.

### Methodological references

- Cawley, G. C., & Talbot, N. L. C. (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research*, 11, 2079–2107.
- scikit-learn. [Nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).
- scikit-learn. [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html), including grouped evaluation and test-set reuse.
