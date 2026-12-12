# Red deer feature correlation atlas

Descriptive analysis of the 104 candidate `context_v1` predictors on **40,300 one-second center windows**, derived from **420,000 sensor rows** sampled from seven revision logger TXT files representing all seven deer. This is not the labeled training feature table or an exhaustive analysis of the 15 revision files. The 96 MB combined labeled training archive could not be retrieved through the connector. The revision exports were available as line slices; one deterministic 60,000-line block per animal was selected. Blocks are not randomized or proportional to recording length. Exact source commit, line ranges, timestamps and retained counts: [sample_manifest.json](sample_manifest.json).

## Global and intra-domain correlation figures

| Domain | Pooled | Within animal |
|---|---|---|
| All 104 features | [Global](global_pooled.svg) | [Global](global_within_animal.svg) |
| Acceleration (43) | [ACC](acceleration_pooled.svg) | [ACC](acceleration_within_animal.svg) |
| Magnetometry (41) | [MAG](magnetometry_pooled.svg) | [MAG](magnetometry_within_animal.svg) |
| VeDBA (20) | [VeDBA](vedba_pooled.svg) | [VeDBA](vedba_within_animal.svg) |

[Sensor and temporal scale summary](domain_and_scale_summary.svg) · [Individual sensor-domain comparison](individual_domain_summary.svg).

## Calculation

Original acceleration and magnetic axes; fractional times intentionally ignored to reproduce the documented uniform-within-source-second timing. All source rows retained before five-sample order-two Savitzky–Golay filtering (interpolated endpoints); recomputed VeDBA using a centered 2 s static acceleration mean; seven local statistics for seven channels; duration-weighted 3, 10 and 30 s context statistics and ten signed contrasts. Contiguous runs split at missing/backwards whole seconds or invalid rows; 19 seconds removed from each run edge to avoid effects of arbitrary sample boundaries. The revision excerpts were not class-filtered, so no mixed-label target or Other exclusion. The calculations are an independent numerical reproduction of the documented formulas, **not an execution of the Python validation pipeline**. Minor numerical and boundary differences are possible.

Pairwise finite Pearson correlations with at least three observations and nonzero variance; no median imputation. Within-animal correlation pools pairwise covariance and variances after removing pairwise animal means, weighted by available windows. It is not an arithmetic mean of seven individual correlations. No significance tests are reported, because overlapping context and autocorrelation make the windows non-independent.

## Outputs and findings

- [Pooled matrix](pearson_pooled.csv), [within-animal matrix](pearson_within_animal.csv), [pairwise counts](pairwise_n.csv), [all feature pairs sorted by absolute pooled r](strongest_pairs.csv).
- [Sensor blocks](sensor_domain_summary.csv), [temporal blocks](temporal_scale_summary.csv), [individual matrices](animals/).
- [Machine-readable numerical result](sample_results.json), with lower triangles in the original feature order and per-animal support.

| Animal | Input rows | Center windows |
|---|---:|---:|
| 032_DT1 | 60000 | 6058 |
| 168_DT2 | 60000 | 5707 |
| 172_DT3 | 60000 | 5707 |
| 182_DT4 | 60000 | 5707 |
| 168_DT5 | 60000 | 5707 |
| 172_DT6 | 60000 | 5707 |
| 182_DT7 | 60000 | 5707 |
| **Total** | **420000** | **40300** |

81 of 5356 finite off-diagonal pairs have |r| ≥ 0.90. The strongest cross-domain association is 3 s acceleration vector RMS versus 3 s mean VeDBA (r = 0.983). Mean absolute cross-domain r is 0.292 for ACC/VeDBA, 0.148 for ACC/MAG and 0.132 for MAG/VeDBA; within-animal values are 0.288, 0.120 and 0.096 respectively. These are measures of linear association, not estimates of independent predictive information. Feature pruning would need to be tested inside animal-grouped training folds, and rare behavior classes may warrant separate analysis. This descriptive revision-data sample should not substitute for correlations on the actual eligible LOAO training matrices.
