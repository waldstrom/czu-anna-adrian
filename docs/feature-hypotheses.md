# Feature hypotheses on continuous red deer recordings

These comparisons hold the one-second targets, stride, label-purity rule, signal preprocessing and animal splits fixed. The longer windows summarize sensor context around each target. Their use of future samples makes this an offline classification procedure. A continuously recorded sample can inform a predictor even when it has no behavior label. Labels never determine how a neighborhood is summarized.

## Planned contrasts

| Configuration | Candidate columns | Interpretation |
|---|---:|---|
| Local | 49 | One-second statistics of filtered acceleration, magnetic axes and derived VeDBA |
| Context | 104 | Local plus duration-weighted 3-, 10- and 30-second context and scale contrasts |
| Motion | 140 | Context plus 36 movement and stability features |
| Motion, short context | 120 | Omit all 15 features at 30 seconds and all 5 contrasts using 30 seconds |
| Motion, no magnetometer | 99 | Omit all 21 local magnetic statistics, 18 magnetic context summaries and 2 magnetic contrasts |

Short and long refer to the largest context summary, 10 or 30 seconds. The physical support also includes filter support and may be clipped at recording boundaries. The target duration remains one second for both. The no-magnetometer run can read a file with the three magnetic columns entirely absent. It still derives VeDBA from dynamic acceleration. Neither model uses a supplied VeDBA column.

These are candidate counts. Within each fit, columns that are entirely unavailable in training are dropped. The imputer learns its remaining medians only from that fit's training partition.

## Optional additions to Motion

The first three candidates test whether local direction changes separate quiet behaviors, whether short raw peaks and rhythm improve discrimination of fast movements, and whether combining them improves on either addition alone.

**Relative posture** adds eight predictors, giving 148 candidates. At both 3 and 10 seconds, normalize the static acceleration vector at each sample to a unit direction. Omit vectors with norm at most 1e-12. Form three means of these directions from the one-second center, the earlier flank and the later flank. The flanks exclude center samples. Calculate four statistics at each scale.

1. Angle of the center mean to the equally weighted average of the two flank means.
2. Angle between the two flank means.
3. One minus the norm of the mean unit direction across the entire window.
4. Fraction of filtered dynamic acceleration energy parallel to the local static direction, using valid directions. This is the sum of squared scalar projections divided by the sum of squared vector norms.

Each direction mean needs at least two usable samples. Angles involving a zero direction and ratios with zero denominators are undefined. Directions are sensor measurements. Anatomical interpretation would require independent calibration.

**Relative posture without magnetometry** adds the same eight acceleration-derived predictors to the 99-column Motion reference without magnetic inputs. The matched comparison therefore has 107 vs 99 features. This follow-up was motivated by the exploratory DT5 screen. Its effect remains exploratory in the paper table.

**Raw gait peaks and rhythm** adds ten predictors, giving 150 candidates. The existing 140 predictors continue to use filtered inputs. At both 1 and 3 seconds, calculate four sample statistics.

1. Maximum norm of the difference between successive raw acceleration vectors, divided by the elapsed time of that pair. Both samples must fall inside the window.
2. Maximum norm of the raw acceleration vector minus the filtered static estimate.
3. Root mean square norm of the residual between raw and filtered acceleration.
4. Maximum minus median raw acceleration magnitude.

Two more predictors describe the 3-second spectrum. Linearly interpolate each raw axis at 10 Hz within the continuous run, demean each axis, apply a Hann taper, and sum the three axis periodograms. The eligible band runs from 0.3 Hz to the smaller of 4 Hz and 0.45 divided by the 95th percentile of native sample spacings in seconds. Record the frequency of maximum eligible power and the fraction of eligible power at or above 2 Hz. The latter needs bins on both sides of 2 Hz. Require 24 or more interpolated samples and nonzero band power. The frequencies describe measured acceleration and do not establish anatomical stride rates.

**Combined** includes both additions for 158 candidates. The 18 added statistics are invariant to a fixed rotation of the three acceleration axes. The underlying Motion model still contains sensor-axis values and is not itself rotation invariant.

All additions require at least 80% of their nominal physical window and at least two recorded samples. They retain the base model's one-second target grid even at incomplete edges, with missing values for unavailable statistics. A new recording, missing row ordinal or validation boundary splits the signal before filtering, interpolation and window construction. The same definitions apply to six and seven classes. In the six-class analysis the original Running and Trotting targets are pooled only after eligibility is established.

Implementation flags under `features` are `context_max_seconds` (10 or 30), `include_magnetometer`, `relative_posture` and `raw_gait`. Omitting them retains the original full-length magnetic representation with both additions disabled. The new arms require recorded elapsed time, animal-held-out validation and the corresponding Context or Motion configuration. The gait arm requires a declared raw input. Each run exports the detailed predictor definitions in `feature_definitions.csv`.

## Reuse within one validation run

The exact-clock, context-only, leave-one-animal-out workflow can reuse deterministic feature extraction for a complete animal. This optimization excludes shifted training windows and temporal splits. Each partition must consist of complete, ordered animal slices identical to the original imported rows, including sensor values, labels and segment boundaries. Any mismatch causes ordinary partition-local extraction. Every inner, outer and final partition still undergoes raw-row and feature-support checks.

One in-memory cache belongs to one model configuration and one invocation. It stores per-animal features and target metadata only. All training-dependent operations, including dropping unavailable columns, fitting the imputer, estimating class weights and tuning models, stay within their respective training partitions. Feature preparation times include each animal's initial extraction when first requested. Later folds may reuse that work.
