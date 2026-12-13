# Multitemporal XGBoost sensitivity: `context_v1`

This supplementary experiment asks whether the **same one-second behavioral
target** becomes easier to classify when XGBoost also receives short and longer
sensor context. It retains the seven behavior classes and the paper's classifier.
The complete candidate vector has **104 columns: the existing 49 local features
and 55 additional context features**. This is a fixed exploratory test motivated
by the already examined validation reports. It is not an independently
preregistered confirmation. The subsequently supplied context report shows
accuracy 0.741239 and Macro F1 0.630756 on the earlier study input; its comparison
with the earlier baseline is descriptive. See
[the latest diagnosis and fixed next tests](context-next-tests.md) for the
recorded class-specific results and the revised continuous-input experiment.

The [104-row feature dictionary](multitemporal-feature-definitions.csv) is
generated from the implemented feature specification. Each completed analysis
also exports `feature_definitions.csv` with its resolved settings and sensor units.

## Why this is the next test

The supplied one-second animal-holdout report gives XGBoost Accuracy 0.640813 and
Macro-F1 0.565641. The three-second output variant gives 0.685141 and 0.595777,
but retains a different set of eligible observations. The newly supplied
15-second blocked report gives 0.878436 and 0.730760; the 60-second blocked report
gives 0.865588 and 0.707594. Those two blocked designs retain the same individuals
in training and testing. Their higher scores do not establish transfer to a new
animal and are not evidence that a 15-second feature window is optimal.

These numbers come from the corresponding supplied *Red deer validation:
reviewer figures and tables* reports, Tables T01/ST06/ST05, including
`temporal15s - Red deer validation_ reviewer figures and tables.htm`. They motivate
an additional temporal representation while preserving the stricter animal
holdout evaluation. They are not results of `context_v1`.

Most misclassifications in the existing animal-holdout analysis occur among
Resting, Sleeping and Vigilance. A short quiet interval can look similar across
those classes. The proposed features describe whether low activity persists,
whether the sensor direction stays stable, and whether movement changes across
a longer neighborhood. This is a testable explanation, not proof that these
states are identifiable from the available sensors.

## Scientific basis and what is our design choice

| Evidence | Consequence for this implementation | Limit of the inference |
| --- | --- | --- |
| Studd et al. (2019) examined behavior-dependent window lengths and showed that window choice changes inferred behavior durations. [1] | Keep the one-second target and add several context scales simultaneously. | Their squirrel study does not establish optimal deer windows or validate this vector. |
| Qasem et al. (2012) defined and evaluated vectorial dynamic body acceleration. [2] | Summarize recomputed VeDBA and acceleration vector magnitudes. | Activity summaries are not calibrated energy expenditure for these deer. |
| Williams et al. (2017) and Chakravarty et al. (2019) examined magnetic vector changes as movement information complementary to acceleration. [3,4] | Add magnetic directional dispersion and relative changes instead of adding more absolute heading columns. | Magnetic disturbances, calibration errors and collar movement remain possible explanations. |
| Dunford et al. (2024) compared acceleration representations, smoothed activity summaries and signal variability. [5] | Include activity level and variability, and distinguish local from longer context. | We use our own duration-weighted definitions, not their exact feature pipeline or reported performance. |
| Wilson et al. (2025) examined validation practices and explain individual holdouts and separate model selection. [6] | Keep outer animal holdouts, inner animal grouping and partition-local processing. | Seven animals still provide limited independent replication. |

**Three, ten and thirty seconds are fixed engineering choices.** Three seconds
adds nearby movement information while remaining close to the previously examined
short windows; ten seconds adds an intermediate scale; thirty seconds describes
more persistent activity and direction. These are total context widths, not
thirty seconds on either side. The literature supports considering time scale
and these feature families. It does not prove this particular combination is
optimal. Do not repeatedly change these widths in response to outer test scores
and then describe the best result as an unbiased confirmatory estimate.

## Input and target remain explicit

The initial implementation is intentionally restricted to the study's
`uniform_within_second` timing policy, one-second non-overlapping target windows,
combined acceleration and magnetometer axes, recomputed VeDBA, and no additional
row thinning. The supplied whole-second timestamps are reconstructed by placing
each second's actual exported rows evenly within that second. Repeated records
are kept and flagged. This remains an assumption about within-second timing,
not a recovered acquisition clock or evidence of a constant physical 10 Hz rate.

The existing partition-local five-sample, order-two Savitzky–Golay filtering and
two-second static-acceleration estimate are unchanged. The local 49 features
remain mean, median, sample SD, minimum, maximum, skewness and excess kurtosis
for each of the three acceleration axes, three magnetic axes and VeDBA. Existing
rules for unavailable statistics and mixed-label **target** windows remain in
force. The seven labels are Foraging, Resting, Running, Sleeping, Trotting,
Vigilance and Walking. This test does not merge Running and Trotting.

Within the input retained by the unchanged `Other`-exclusion policy, the
additional features use the full available sensor sequence inside each
continuous assigned run. A neighboring mixed-label second still supplies sensor
context. Its labels are neither read by the context calculation nor used to
decide which neighboring sensor observations to include. Annotation bouts do not
define the context width, alignment or boundary. The existing exclusion of
`Other` occurs upstream and removed rows create processing boundaries; the
overall pipeline remains conditional on that annotated class-selection policy.

## Exact temporal geometry and weighting

Let the center target be the half-open interval `[t, t + 1 s)` with midpoint
`c = t + 0.5 s`. For total width `W` in `{3, 10, 30}` seconds, the requested
context is `[c − W/2, c + W/2)`. Intersect this interval with the continuous
processing run that contains the target. Never cross a different animal,
deployment/session, recording gap, missing ordinal, excluded row or fold
boundary. No synthetic padding or interpolation fills missing context.

Each reconstructed sample occupies `[s_i, e_i)`. Its weight in an interval `I`
is the duration `w_i = length([s_i, e_i) ∩ I)`. Weighted averages use
`E_I(z) = sum(w_i z_i) / sum(w_i)`. This makes a second with more exported rows
contribute the same total duration as a second with fewer rows. Repeated records
still affect the signal and its within-second reconstruction; duration weighting
does not deduplicate them or establish that they are independent observations.

The signal is treated as piecewise constant on each reconstructed sample interval
for this integration only. Prefix integrals and stable weighted-moment range
queries make the calculation efficient; a
context is not calculated by rolling over already selected pure-label windows.
The existing local features and static estimate retain their original definitions
for a controlled comparison. Only the new context summaries are duration
weighted.

Context can use samples before and after the target. This is an **offline**
analysis of a recorded sequence; its one-second output is not a claim of
one-second latency, independent per-second decisions or real-time prediction.
The full influence interval additionally includes the existing static and SG
filter support, which can be wider than the nominal context.

## The 55 additional features

Write `a_i` and `m_i` for the partition-filtered acceleration and magnetometer
vectors and `v_i = ||a_i − static_i||` for the existing recomputed VeDBA.
All norms below are Euclidean norms. Use the same duration weighting for scalar
and vector means.

For a scalar `z`, define the population dispersion
`SD_I(z) = sqrt(E_I[(z − E_I(z))²])`. For a vector `x`, define
`RMSdev_I(x) = sqrt(E_I[||x − E_I(x)||²])`. These are within-context dispersion
features, not standard errors or sampling uncertainty estimates. They differ
from the sample SD (`ddof=1`) retained in the original local feature family.

For nonzero vectors, define `u_i = x_i / ||x_i||` and
`D_I(x) = 1 − ||E_I(u_i)||`. This directional dispersion lies between zero
(constant direction) and one (the mean unit vector cancels). Define
`angle(p,q) = acos(clip((p·q)/(||p|| ||q||), −1, 1))`, reported in degrees.
Angles with an undefined zero-length mean direction are missing, not zero.
Numerically, angles are evaluated with the equivalent stable expression
`atan2(||u × v||, u·v)` for normalized vectors, avoiding avoidable precision loss
near zero or 180 degrees.
The implementation treats a vector norm at or below `1e-12` in its input sensor
units as undefined. Such samples are omitted and weights renormalized for
directional dispersion only. This is a numerical zero guard, not a behavior or
movement threshold.

| Feature family, for each context width | Definition | Count per width |
| --- | --- | ---: |
| Activity level and variation | `E(v)`, `SD(v)` | 2 |
| Acceleration magnitude | `E(||a||)`, `SD(||a||)` | 2 |
| Acceleration vector variation | `RMSdev(a)` | 1 |
| Magnetic magnitude | `E(||m||)`, `SD(||m||)` | 2 |
| Magnetic vector variation | `RMSdev(m)` | 1 |
| Directional stability | `D(a)`, `D(m)` | 2 |
| Center versus context direction | Angle between the one-second mean vector and the context mean vector, for acceleration and magnetometry | 2 |
| Change across context halves | Angle between early-half and late-half mean vectors, for acceleration and magnetometry | 2 |
| Change in activity across context halves | Late-half mean VeDBA minus early-half mean VeDBA | 1 |
| **Subtotal** | **15 features × 3 context widths** | **45** |

The exported names use `ctx_{3,10,30}s__` followed by `vedba_mean`, `vedba_std`,
`acc_magnitude_mean`, `acc_magnitude_std`, `acc_vector_rms`,
`mag_magnitude_mean`, `mag_magnitude_std`, `mag_vector_rms`,
`acc_direction_dispersion`, `mag_direction_dispersion`, `acc_center_angle`,
`mag_center_angle`, `acc_half_angle`, `mag_half_angle`, or `vedba_half_change`.
Contrast columns use `ctx_3s_minus_{10,30}s__` with the five suffixes listed below.

Early and late halves are split at the original target midpoint `c`, including
at recording boundaries; they are not re-centered after clipping. If a required
half or usable direction has no support, the corresponding value is missing.
The remaining ten columns are the **3-second minus 10-second** and **3-second
minus 30-second** differences of five quantities: mean VeDBA, VeDBA SD,
acceleration vector RMS deviation, acceleration directional dispersion and
magnetic directional dispersion. Differences retain the units of the underlying
quantity; there are no unstable small-denominator ratios or hand-picked activity
thresholds.

Magnitude features retain their input sensor units, directional dispersion is
dimensionless, and angles use degrees. Vector norms, dispersions and relative
angles are invariant to a fixed orthogonal rotation of an entire sensor sequence.
They are not invariant to changing collar orientation, scale errors or magnetic
offsets. Acceleration directions include motion and are sensor-frame quantities;
do not interpret them as measured anatomical posture. Magnetic relative angles
are not calibrated compass headings.

No FFT, dominant frequency, physical angular velocity, jerk or spectral power
features are added. Those would require stronger assumptions about the sample
clock and, for some quantities, sensor calibration. Frequency information can
be reconsidered if genuine acquisition timestamps become available.

## Boundaries, missing values and reproducibility

Keep every target window eligible for the local reference. At a true recording
boundary, use the available portion of each context; do not discard fifteen
seconds at both ends of every run. Export actual context duration and coverage,
raw support bounds and conservative full processing support. Coverage values,
row numbers, animal IDs, session IDs, labels, bout IDs and timestamps are audit
metadata only. They never enter the predictor matrix.

Clipped contexts have a different amount of information from complete contexts.
That limitation must be examined in the coverage tables, particularly for rare
classes. Even without an explicit coverage predictor, signal values and missing
features can be associated with recording boundaries and the annotation sampling
process. This experiment does not resolve selection bias in the annotated data.

Missing derived values follow the existing training-only preprocessing: columns
with no finite training values are excluded from that fold, and remaining
missing values receive that training partition's median. Validation and test
values do not determine imputation or column retention. The configured vector has
104 columns; a fitted fold can use fewer if some are entirely undefined in its
training data. The saved model records feature definitions and fitted order.

## A fair comparison and automatic execution

Use **Additional temporal-context test** below the overnight controls. One click
adds an independent child run. It waits until every stage in the selected
overnight run has completed, then enters the same single-worker queue. A paused,
interrupted or failed parent leaves the child waiting until that parent is
successfully completed. Closing the browser does not cancel the queue.

The child contains two fixed stages:

1. Refit the local one-second XGBoost reference with the 49 existing features.
2. Refit XGBoost with the same local features plus `context_v1`.

Both stages use the same source input, seven outer animal holdouts, three
animal-grouped inner folds, random seed, and twenty hyperparameter trials per
outer fold, optimizing Macro-F1. Fitted hyperparameters may differ because each
representation gets the same opportunity for inner selection. The budget is
`2 × 7 × (20 × 3 + 1) = 854` model fits. This is a count, not a wall-clock
completion estimate. No additional final deployment fit is requested.

The child validates central held-out window identities, labels and raw split
provenance before reporting paired differences. It does not compare an augmented
model on a favorable subset with the old reference's full score. The reference
is fitted again under the child protocol and software so the comparison does not
depend on reusing an incompatible historical model.

The existing parent plan and primary result are preserved. The child has its own
checkpoints, source/data identity, reports and download. Its output is an
additional sensitivity analysis. A higher outer score never automatically
replaces the manuscript's primary scenario. Publication reports provide the
feature definitions, source support, prediction-level evidence, model metrics and
per-class/per-animal performance for each stage; the child report provides the
paired comparison and focused manuscript wording.

The comparison package is under `artifacts/temporal_context/`:

| File | Purpose |
| --- | --- |
| `index.html` | Offline overview, both results, progress and links to the full stage reports. |
| `overall.csv`, `per_animal.csv`, `per_class.csv` | Directly usable performance tables for both representations. |
| `context_coverage.csv` | Available context duration and clipping by animal, behavior and scale. |
| `matching.json` | Exact central-window and raw-fold matching audit; a mismatch withholds the paired effect. |
| `paired_comparison.json` | Context-minus-local differences, per-animal effects and conditional animal-bootstrap intervals. |
| `manuscript_draft.md` | Protocol and completed numerical results; partial output is explicitly labeled. |
| `methods.md`, `feature_definitions.csv` | This scientific specification and the 104-column reference dictionary. Resolved per-stage dictionaries are also retained. |

After a numerical software update, the page offers **Prepare new compatible
test** for an incompatible saved child. This creates a separate fixed comparison
and retains the earlier child's evidence. Repeated clicks for the same current
plan reuse its existing child instead of scheduling duplicate fits. It is not
necessary to repeat a completed parent overnight run just to make this additional
comparison.

**Updating a running workstation:** let the current overnight worker finish with
its existing code before updating the checkout and restarting Validation Studio.
Completed old runs can be used as parent evidence. Incomplete checkpoints from a
different numerical implementation retain their source-identity protection;
they must not be silently relabeled as compatible with this update.

## How to interpret the outcome

Assess pooled Macro-F1 alongside Accuracy, per-animal differences and classwise
recall/F1. Specifically inspect Resting, Sleeping and Vigilance, and verify that
Running and Trotting are not lost while common quiet classes improve. Compare
context coverage by class and animal. A large pooled gain driven by one
well-sampled animal is weaker evidence than a consistent benefit across animals.

There is no guarantee that sensor context solves the confusion. Labels can be
uncertain, behavior can be physically indistinguishable in these sensors, and
animal/collar differences can remain. Overlapping contexts also make neighboring
predictions dependent; do not treat the number of one-second windows as the
number of independent biological replicates. Any conditional uncertainty from
the existing engine excludes uncertainty from retraining and does not turn seven
animals into a large independent sample.

If the extra test helps, report it as an additional feature representation with
unchanged XGBoost and animal-holdout design. If it does not, retain and report the
result as evidence that this particular context formulation did not solve the
observed limitation. A future change chosen after examining these results would
be another exploratory experiment.

## Suggested manuscript Methods addition

> Following inspection of the initial validation results, we conducted an
> exploratory temporal-feature sensitivity analysis while retaining XGBoost and
> the original seven behavior classes. The existing 49 features for each
> one-second target window were augmented with 55 duration-weighted descriptors
> of acceleration, recomputed VeDBA and magnetometry within centered contexts of
> 3, 10 and 30 seconds. These descriptors summarized magnitude, variability,
> relative direction and changes across temporal scales. Context construction
> used sensor observations within continuous recording segments of each assigned
> partition and did not use neighboring behavior labels. Context was clipped at
> recording and partition boundaries, and its available duration was recorded.
> The local and augmented representations were fitted separately using identical
> outer animal holdouts and inner animal-grouped tuning budgets, and were
> compared on matched one-second test windows. Centered context was used for
> offline classification; the analysis does not establish real-time performance.

Add the appropriate feature citations from [1]–[5] and validation citation [6].
The run-specific output supplies numerical Results wording only after both
stages and the matching checks finish. This addition does not require a new
classifier architecture section.

## References

1. Studd EK et al. (2019). Behavioral classification of low-frequency acceleration
   and temperature data from a free-ranging small mammal. *Ecology and
   Evolution*, 9, 619–630. <https://doi.org/10.1002/ece3.4786>
2. Qasem L et al. (2012). Tri-Axial Dynamic Acceleration as a Proxy for Animal
   Energy Expenditure; Should We Be Summing Values or Calculating the Vector?
   *PLOS ONE*, 7, e31187. <https://doi.org/10.1371/journal.pone.0031187>
3. Williams HJ et al. (2017). Identification of animal movement patterns using
   tri-axial magnetometry. *Movement Ecology*, 5, 6.
   <https://doi.org/10.1186/s40462-017-0097-x>
4. Chakravarty P et al. (2019). Behavioural compass: animal behaviour recognition
   using magnetometers. *Movement Ecology*, 7, 28.
   <https://doi.org/10.1186/s40462-019-0172-6>
5. Dunford CE et al. (2024). Identifying animal behaviours from accelerometers:
   Improving predictive accuracy of machine learning by refining the variables
   selected, data frequency, and sample duration. *Ecology and Evolution*, 14,
   e11380. <https://doi.org/10.1002/ece3.11380>
6. Wilson O, Schoeman D, Bradley A, Clemente C (2025). Practical guidelines for
   validation of supervised machine learning models in accelerometer-based
   animal behaviour classification. *Journal of Animal Ecology*, 94, 1322–1334.
   <https://doi.org/10.1111/1365-2656.70054>
