# Continuous context: the next fixed experiments

This document describes the additional revision experiments implemented after
examining the supplied multitemporal report on 12 December 2026. **XGBoost and
the one-second prediction target remain unchanged.** These are exploratory
experiments motivated by results already seen. They do not replace the saved
primary analysis, and a higher score is not guaranteed.

The source of truth for the fixed queue is
[`revision_lab.py`](../validation_studio/revision_lab.py). Feature definitions
come from [`features.py`](../validation_studio/features.py),
[`multitemporal_features.py`](../validation_studio/multitemporal_features.py)
and [`motion_features.py`](../validation_studio/motion_features.py). Each
completed stage exports its resolved `feature_definitions.csv`. The two fixed
[filtered-motion](continuous-context-feature-definitions.csv) and
[raw-motion](raw-motion-feature-definitions.csv) dictionaries are also supplied
for review before fitting.

## What the latest result actually says

The supplied 104-feature context report evaluates 107,014 one-second windows,
using seven outer animal holdouts, three inner animal splits and 20 trials.
Its accuracy is **0.741239** and Macro F1 **0.630756**. The earlier local-feature
report gave 0.640813 and 0.565641. That is a descriptive accuracy difference of
10.04 percentage points and a Macro F1 difference of 0.065115. The companion
fresh local-reference child report and paired uncertainty were not supplied,
so these differences are not presented as a matched inferential comparison.

| True class | Earlier local recall | Latest context recall | Latest precision | Latest F1 | Latest support |
| --- | ---: | ---: | ---: | ---: | ---: |
| Foraging | 88.4% | 86.5% | 86.5% | 0.865 | 23,395 |
| Resting | 65.8% | 75.1% | 80.4% | 0.777 | 49,670 |
| Running | 18.5% | 13.1% | 32.4% | 0.187 | 275 |
| Sleeping | 37.5% | 63.4% | 50.1% | 0.560 | 9,604 |
| Trotting | 71.7% | 74.3% | 60.4% | 0.666 | 470 |
| Vigilance | 25.0% | 49.5% | 47.4% | 0.484 | 14,293 |
| Walking | 81.9% | 88.4% | 87.1% | 0.877 | 9,307 |

Earlier recalls are rounded values from page 2 of
`Deer_Validierung_Vergleich_2026-12-12.pdf`; current values come from tables
T01/ST06/ST07b/ST15 of
`multitemp-context - Red deer validation_ reviewer figures and tables.htm`.
The [figure evidence JSON](figures/context_evidence.json) records filenames,
SHA-256 hashes, exact supplied metrics and comparison limits. These reports
predate the revised continuous input and use the earlier reconstructed clock.
The within-animal 15/60-second block scores answer a different validation
question and are not used to rank new-animal performance.

**Running needs a targeted test.** Of 275 true Running windows, 155 are called
Trotting, 56 Walking and only 36 Running. DT1 supplies 187 of the 275 windows
(68%). Denser sampling offers additional temporal alignments, but cannot add
independent animals or new observed running bouts. Dehghani et al. [1] found
that apparent overlap benefits depended strongly on validation design;
subject-independent evaluation did not justify assuming a general gain.

**Vigilance is not simply too rare.** It has 14,293 evaluated windows and 14,930
positive predictions. Its main true-class errors are Resting (4,507) and
Foraging (1,791). Performance differs substantially by animal: DT1 recall is
43.1% with precision 85.0%, whereas DT5 recall is 83.7% with precision 17.7%.
A blanket large weight could exchange one error pattern for another. Sensor
direction stability and changes at several scales are plausible features,
but sensor orientation is not calibrated anatomical posture.

## Revised input and label policy

The importer reads the adjacent explanation workbook and validates the mapping
against all files. The uploaded workbook currently specifies:

| `Marked event` code | Meaning | Use |
| ---: | --- | --- |
| 0 | Unlabelled | Sensor context only |
| 1 | Vigilance | Supervised target |
| 2 | Walking | Supervised target |
| 3 | Running | Supervised target |
| 4 | Foraging | Supervised target |
| 5 | Resting | Supervised target |
| 6 | Trotting | Supervised target |
| 7 | Other | Remapped to 0; sensor context only |
| 8 | Sleeping | Supervised target |

`5.000000` is the integer code **5: Resting**. Codes are parsed as exact decimal
numbers and must be integral; a value such as `5.4` is rejected rather than
truncated. Raw codes, original file/line provenance and retained millisecond
timestamps remain auditable. Multiple files for DT1, for example, remain one
biological animal for validation, while their recording identities remain
separate. Pre-smoothed channels in the exports do not substitute for raw axes.

Only labelled, eligible target centers supply the supervised loss and evaluation
denominators. Code 0 is not an eighth predicted class and is not a feature.
Context uses available sensor measurements across annotation changes and code-0
intervals. It stops at a different animal, recording/session, true gap or
validation partition, rather than at a behavior-bout boundary. This aligns the
representation with offline inference on an unlabelled continuous recording.
Inner and outer splits occur before preprocessing, sampling and fitting [2,7].

Milliseconds improve timing precision; they do not establish perfectly uniform
cadence or a higher sampling rate. The observed cadence and gaps are audited.
All context here is centered, so it describes **offline** predictions and is not
a one-second-latency real-time claim.

## Seven comparisons, one fixed order

| Order / stage | Candidate features | Training weights | Additional training phases | Labels | Main contrast |
| --- | ---: | --- | --- | ---: | --- |
| 1 `local` | 49 | Off | Off | 7 | New-data local reference |
| 2 `context` | 104 | Off | Off | 7 | Context versus local, on the revised source |
| 3 `motion` | 140 | Off | Off | 7 | Added movement and direction features |
| 4 `weighted` | 140 | Mild, capped | Off | 7 | Effect of class weighting |
| 5 `rare-phase` | 140 | Same mild rule | Running/Trotting, 0.25 s stride | 7 | Effect of additional temporal alignments |
| 6 `pooled` | 140 | Same mild rule | Same training phases | 6 | Directly fitted Fast locomotion versus collapsed seven-class predictions |
| 7 `raw-motion` | 140 | Off | Off | 7 | New motion features from unsmoothed acceleration versus `motion` |

All stages retain one-second evaluation windows, seven outer animal holdouts,
three inner animal-group splits, 24 tuning trials per outer fold in every stage, the same expanded
search space and the same revised dataset. Eligible held-out target identities
and fold assignments are verified before a paired comparison is produced.
Every requested result, including deteriorations, is retained.

The six-class stage combines Running and Trotting as **Fast locomotion** after
target purity has been checked on the original labels. Its reference is the
preceding seven-class model's predictions mapped into the **same six-class
space**, using identical test targets. Seven-class Macro F1 and six-class
Macro F1 are not interchangeable. For illustration only, merely collapsing the
old context confusion matrix yields Macro F1 0.733259 without changing a single
prediction: this is an easier label definition, not new learned performance.

The final `raw-motion` diagnostic was added in response to the study team's
question about Savitzky–Golay smoothing and short Running peaks. It compares
directly with `motion`: the 36 movement features use unsmoothed acceleration
and its corresponding partition-local static estimate, while the original
104 features, labels, sample weights, phase sampling, splits and tuning budget
match. It retains seven classes, with weights and additional phases off.
The first six tests retain their order.

Savitzky–Golay smoothing has a frequency-dependent response and can attenuate
short transients; its coefficients do not preserve every peak's amplitude [11].
Whether this harms Running classification here is **an untested hypothesis**.
The earlier local and context variants used the same five-point quadratic
filter. Attenuation could therefore limit both; by itself it does not explain
why Running recall decreased when context features were added.
Raw signals may retain useful bursts and also retain more noise. A five-sample
filter has a duration that depends on the measured cadence; millisecond timestamp
precision alone does not establish that duration. This isolated sensitivity
changes the motion source rather than removing filtering from the entire
paper's established representation.

## The 36 movement additions

The previous 104 candidates are retained: 49 original local statistics and 55
context statistics at centered 3/10/30-second widths. The new `motion_v1`
adds **36 candidates**, for **140 in total**. A candidate may be unavailable
or removed by training-only all-missing-column selection; the run records its
actual fitted features.

| Family | Statistics | Widths | Columns |
| --- | --- | --- | ---: |
| Acceleration magnitude and bursts | IQR; 95th percentile minus median; range; coefficient of variation | 1, 3, 10 s | 12 |
| Dynamic acceleration | RMS magnitude; maximum divided by RMS (crest ratio) | 1, 3, 10 s | 6 |
| Actual-time change rate | RMS and 95th percentile of adjacent acceleration-vector difference divided by elapsed time | 1, 3, 10 s | 6 |
| Sensor direction change | Mean and 95th percentile of adjacent static-acceleration direction angle divided by elapsed time | 1, 3, 10 s | 6 |
| Short-window direction stability | Static-acceleration unit-vector dispersion; static-vector RMS deviation | 1 s | 2 |
| Periodicity | Dominant band frequency; peak power divided by total non-DC power | 3, 10 s | 4 |
| **Total** | | | **36** |

These choices target intensity, short bursts, repetition and stable versus
changing orientation. Animal-sensor studies support investigating these types
of descriptors and behavior-dependent temporal scales [3–5]. They do not
establish that these exact scales, quantities or hyperparameters are optimal
for deer. Magnitudes and relative direction changes reduce some dependence on
absolute sensor orientation, while collar movement and calibration differences
can still affect them.

The static estimate remains partition-local and two seconds wide. The default
motion variants use filtered acceleration; `raw-motion` uses raw acceleration
only for its 36 motion additions and their static estimate. Jerk and
direction-change rates use actual adjacent timestamp differences. Quantiles
describe the distribution of recorded samples; they are not duration-weighted
quantiles. Motion features require at least 80% physical-window coverage and
adequate samples. Undefined directions, zero denominators and insufficient
coverage remain missing; training-only median imputation handles usable columns.
Coverage and class labels are metadata, never predictors.

Periodicity uses an explicit 10 Hz interpolation grid **within a continuous
partition**, without extrapolation or bridging gaps, followed by a demeaned,
Hann-tapered FFT of dynamic-acceleration magnitude. It is defined only for the
3- and 10-second windows, with at least 80% of their nominal uniform-grid
samples. The searched band is 0.3 to `min(4, 0.45 / p95_native_dt)` Hz. The
frequency resolution still depends on actual window duration, and millisecond
timestamp precision does not improve it by itself [8]. These features describe
periodicity in the exported, filtered signal; they are **not validated stride
frequency or gait measurements**. Missing or weak evidence is not filled with
a plausible-looking frequency.

## Additional temporal phases and mild weights

An eligible Running/Trotting one-second target may contribute training windows
at 0.25-second offsets. This is performed within each inner and outer training
partition. Inner validation and outer test retain their original one-second
grid and natural support. Windows must pass the same original-label purity
rules; extra phases may not turn a mixed Running/Trotting target into a pure
pooled target. The phase experiment is a controlled change in temporal
alignment, not a claim of four times more independent information [1,7].

Let `n_c` be the unaugmented training count in class `c`, `N_c` its augmented
count and `n_max` the largest unaugmented class count. The mild multiplier is

`m_c = min(2, sqrt(n_max / n_c))`.

Set `Z = sum_c(n_c m_c) / sum_c(n_c)`. Each augmented row in class `c` receives

`w_i = (m_c / Z) × (n_c / N_c)`.

Thus all phases for a class share its original weighted mass. The 0.25-second
sampling does not silently multiply a class weight by four. Counts and weights
come only from that training partition, and all effective class totals are
recorded. The square-root rule and cap of two are fixed engineering choices,
not a proven optimum. XGBoost receives per-observation `sample_weight`; a
binary-only positive-class scalar is not substituted for multiclass weights [9].

## Hyperparameter budget and overnight behavior

The expanded XGBoost search varies tree count (200–1,000 in steps of 100), depth
(2–8), learning rate (0.02–0.2, log), row subsampling (0.65–1), column subsampling
(0.5–1), minimum child weight (0.5–20, log), L1 penalty (0.00001–5, log), L2
penalty (0.1–30, log) and split penalty gamma (0–5). The objective remains inner
Macro F1. Outer test scores do not pick hyperparameters or feature subsets.

The planned count is `7 × 7 × (24 × 3 + 1) = 3,577` model fits before any
retries. Each stage gets the same budget. A 12-hour session is a soft pause
budget checked before the next outer fold; an already-running fold may finish
later. Saved folds support resumption. Larger continuous input and measured
importance add real work, so the interface does not promise all stages by a
fixed morning time. The fixed order saves interpretable comparisons as early
as possible.

## Importance that answers a defensible question

Importance is enabled for every stage. The primary analysis jointly permutes
predefined sensor families and temporal-scale groups on **all held-out rows**,
three repetitions per fold. One shared donor ordering permutes a whole group,
preserving relationships among columns within it. Individual features also
receive three repetitions, with a uniform cap of 5,000 held-out observations
and explicit class-support metadata.

Export signed Macro F1, class recall and class F1 decreases, including negatives;
do not rely on positive-only percentages. Family and scale groups overlap and
cannot be summed into a 100% contribution. Correlated alternatives can hide an
individual feature's importance, motivating groups [6,10]. Permutation measures
reliance of the fitted model under the stated perturbation, not causation or
unique information. Arbitrary row permutations can disrupt temporal structure;
three repetitions quantify permutation variability, not population uncertainty.

The figure generator averages repeats within each fold, then displays fold
values and equal-fold descriptive means. It does not treat repeated class rows
as separate Macro F1 experiments. Undefined class rates remain missing. Group
plots use the full held-out class support; individual-feature rare-class values
may be unstable when few positive windows fall in the uniform subsample.
Outer-test importance is reported for interpretation, not used to choose a
feature subset and re-label its evaluation as independent confirmation.

The supplied completed 104-feature run had importance **disabled**. Its current
accuracy cannot be converted into importance. New plots appear only after
recorded permutation outputs exist:

```sh
python scripts/build_context_paper_figures.py \
  --importance-csv PATH_TO_RUN/importance_raw.csv \
  --output-dir PATH_TO_RUN/context_figures
```

## Paper figures and readable confusion matrices

See the [figure catalog](figures/README.md) for editable SVG, vector PDF and
300 dpi PNG outputs. The mechanism and split-policy figures are explicitly
illustrative. The observed-score figures use the supplied report values.
A separate DT2 figure uses an attributed 701-row raw excerpt spanning an
unlabelled-to-Sleeping annotation transition; it is a recorded signal example,
not a prediction or representative sampling claim.

Confusion annotations show small counts exactly and use one decimal with
K/M/B suffixes for large counts (`41,236 → 41.2K`). Row-normalized cells use one
decimal. Numeric CSV/JSON exports retain exact counts; this is a presentation
change, not rounded model evidence.

## Sources

1. Dehghani et al. (2019). *A Quantitative Comparison of Overlapping and
   Non-Overlapping Sliding Windows for Human Activity Recognition Using Inertial
   Sensors.* Sensors 19:5026. [DOI](https://doi.org/10.3390/s19225026).
2. Wilson et al. (2025). *Practical guidelines for validation of supervised
   machine learning models in accelerometer-based animal behaviour
   classification.* Journal of Animal Ecology 94:1322–1334.
   [DOI](https://doi.org/10.1111/1365-2656.70054).
3. Dunford et al. (2024). *Identifying animal behaviours from accelerometers:
   Improving predictive accuracy of machine learning by refining the variables
   selected, data frequency, and sample duration.* Ecology and Evolution
   14:e11380. [DOI](https://doi.org/10.1002/ece3.11380).
4. Chakravarty et al. (2019). *Behavioural compass: animal behaviour recognition
   using magnetometers.* Movement Ecology.
   [DOI](https://doi.org/10.1186/s40462-019-0172-0).
5. Studd et al. (2019). *Behavioral classification of low-frequency acceleration
   and temperature data from a free-ranging small mammal.* Ecology and
   Evolution 9:619–630. [DOI](https://doi.org/10.1002/ece3.4786).
6. Au et al. (2022). *Grouped feature importance and combined features effect
   plot.* Data Mining and Knowledge Discovery 36:1401–1450.
   [DOI](https://doi.org/10.1007/s10618-022-00840-5).
7. imbalanced-learn. [Common pitfalls and recommended practices](https://imbalanced-learn.org/stable/common_pitfalls.html).
8. SciPy. [Periodogram and its sampling-frequency parameter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html);
   NumPy. [Real-FFT frequency bins](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfftfreq.html).
9. XGBoost. [Python classifier API and sample weights](https://xgboost.readthedocs.io/en/stable/python/python_api.html).
10. scikit-learn. [Permutation feature importance, evaluation data and correlated features](https://scikit-learn.org/stable/modules/permutation_importance.html).
11. Schmid, Rath and Diebold (2022). *Why and How Savitzky–Golay Filters Should
    Be Replaced.* ACS Measurement Science Au.
    [DOI](https://doi.org/10.1021/acsmeasuresciau.1c00054).
