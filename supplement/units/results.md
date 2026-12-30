# Matched scoring units

Post hoc estimates for AKT minus sparseKT, in AUC points. Brackets give paired learner 95% percentile intervals from 2,000 draws conditional on the observed fits. Each model contributes one training seed per fold. AKT used 3407 and sparseKT used 42. The intervals do not quantify training variability.

## Coverage

| Dataset | Test attempts | Matched | Excluded | Learners | KC targets | Sibling targets |
|---|---:|---:|---:|---:|---:|---:|
| Algebra 2005 | 93595 | 92747 | 848 | 114 | 133835 | 41088 |
| EdNet | 133974 | 131442 | 2532 | 937 | 296652 | 165210 |

## Native scores

These endpoints use each original scoring population. First KC uses the expanded-input rescore. Question uses the toolkit’s exported late mean.

| Dataset | All KC rows | First KC | Question |
|---|---:|---:|---:|
| Algebra 2005 | +0.72 | -0.76 | -0.10 |
| EdNet | +0.47 | +1.35 | +1.91 |

## Same complete attempts

The question route verifies an identical input prefix across the targets of each occurrence. The expanded route preserves prior sibling answers for later targets. Its fusions only describe those saved scores. The two rows labeled equal mass and arithmetic mean respectively average pairwise ranking contributions and average scores before ranking.

| Input | Scoring | Algebra 2005 | EdNet |
|---|---|---:|---:|
| Pre-answer | All KCs | +3.70 [+3.10, +4.36] | +0.93 [+0.58, +1.30] |
| Pre-answer | Equal mass per attempt | +1.36 [+1.00, +1.72] | +1.28 [+0.94, +1.60] |
| Pre-answer | First KC | -0.76 [-1.14, -0.40] | +1.34 [+0.93, +1.70] |
| Pre-answer | First KC weighted by k | +0.12 [-0.21, +0.43] | +1.32 [+0.94, +1.67] |
| Pre-answer | Arithmetic mean | -0.12 [-0.43, +0.15] | +1.93 [+1.54, +2.27] |
| Pre-answer | Mean weighted by k | +1.38 [+1.04, +1.69] | +0.31 [-0.26, +0.85] |
| Pre-answer | Sibling targets alone | +6.85 [+5.60, +8.13] | -0.90 [-1.37, -0.43] |
| Pre-answer | Exported late mean | -0.12 [-0.43, +0.15] | +1.93 [+1.54, +2.27] |
| Pre-answer | Exported vote | +1.49 [+1.10, +1.91] | +2.75 [+2.47, +3.00] |
| Pre-answer | Exported unanimity rule | -0.26 [-0.59, +0.03] | -0.35 [-0.97, +0.23] |
| Expanded | All KCs | +0.71 [+0.53, +0.88] | +0.48 [+0.38, +0.58] |
| Expanded | Equal mass per attempt | -0.15 [-0.44, +0.11] | +0.89 [+0.66, +1.10] |
| Expanded | First KC | -0.76 [-1.14, -0.40] | +1.34 [+0.93, +1.70] |
| Expanded | First KC weighted by k | +0.12 [-0.21, +0.43] | +1.32 [+0.94, +1.67] |
| Expanded | Arithmetic mean | -0.27 [-0.57, +0.002998] | +0.57 [+0.31, +0.79] |
| Expanded | Mean weighted by k | +0.37 [+0.16, +0.55] | +0.15 [+0.05, +0.26] |
| Expanded | Sibling targets alone | +0.35 [+0.29, +0.42] | +0.01 [+0.01, +0.01] |

## Changes in the model gap

Each change is the second gap minus the first on shared resamples. Weighting and combination are separate steps. The final transition compares the mean of rounded components with the separately rounded late mean.

| Route | Transition | Algebra 2005 | EdNet |
|---|---|---:|---:|
| Pre-answer | All KCs to equal mass | -2.34 [-2.74, -1.98] | +0.34 [+0.17, +0.48] |
| Pre-answer | Equal mass to mean | -1.49 [-1.82, -1.22] | +0.65 [+0.51, +0.79] |
| Pre-answer | All KCs to first | -4.46 [-5.30, -3.72] | +0.41 [+0.03, +0.73] |
| Pre-answer | First weighted by k to first | -0.88 [-1.04, -0.72] | +0.02 [-0.17, +0.16] |
| Pre-answer | Mean weighted by k to mean | -1.50 [-1.77, -1.25] | +1.61 [+1.35, +1.86] |
| Expanded | All KCs to equal mass | -0.86 [-1.00, -0.74] | +0.41 [+0.27, +0.53] |
| Expanded | Equal mass to mean | -0.12 [-0.19, -0.06] | -0.33 [-0.41, -0.22] |
| Expanded | All KCs to first | -1.47 [-1.73, -1.24] | +0.86 [+0.54, +1.14] |
| Expanded | First weighted by k to first | -0.88 [-1.04, -0.72] | +0.02 [-0.17, +0.16] |
| Expanded | Mean weighted by k to mean | -0.64 [-0.77, -0.53] | +0.42 [+0.26, +0.55] |
| Pre-answer | All pre-answer KCs to late mean | -3.82 [-4.53, -3.23] | +0.99 [+0.79, +1.18] |
| Pre-answer | Component mean to late mean | -4.19e-05 [-8.678e-05, +9.291e-06] | -6.506e-06 [-3.932e-05, +2.804e-05] |

## EdNet history comparison

The history panel retains 130958 attempts from 937 learners. The same first target is scored under three conditions. Compaction changes both position and available context. The model was not retrained.

| Condition | Model gap | Change from expanded first |
|---|---:|---:|
| Expanded first | +1.35 [+0.95, +1.71] | Reference |
| Question first | +1.35 [+0.95, +1.71] | -2.771e-05 [-8.373e-05, +2.285e-05] |
| Compacted first | -5.96 [-6.67, -5.31] | -7.31 [-7.96, -6.66] |

No compacted Algebra counterpart or compacted question fusion is available. Neither archive contains early-fusion scores.

## Limits from scoring coverage and rounding

These outer limits for the model gap do not describe sampling uncertainty. The first range uses displayed precision on retained attempts. The second also allows arbitrary pair ordering for missing source targets. The README gives the assumptions.

| Dataset | Pre-answer scoring | Matched limits | Full-source limits |
|---|---|---:|---:|
| Algebra 2005 | All KCs | +3.53 / +3.91 | +0.93 / +6.32 |
| Algebra 2005 | Equal mass | +1.25 / +1.50 | -0.77 / +3.46 |
| Algebra 2005 | First KC | -0.80 / -0.72 | -2.77 / +1.28 |
| Algebra 2005 | Arithmetic mean | -0.16 / -0.09 | -2.15 / +1.91 |
| Algebra 2005 | Exported late mean | -0.16 / -0.08 | -2.15 / +1.91 |
| EdNet | All KCs | -1.38 / +3.30 | -5.66 / +7.49 |
| EdNet | Equal mass | +0.47 / +2.10 | -3.19 / +5.67 |
| EdNet | First KC | +1.30 / +1.38 | -2.38 / +4.97 |
| EdNet | Arithmetic mean | +1.90 / +1.96 | -1.81 / +5.53 |
| EdNet | Exported late mean | +1.89 / +1.96 | -1.82 / +5.53 |

## Four-model orderings on matched attempts

These are descending point estimates. For paired uncertainty on each adjacent or nonadjacent comparison, see contrasts.csv.

| Definition | Algebra 2005 | EdNet |
|---|---|---|
| expanded_rows | simpleKT 92.463, AKT 92.002, DTransformer 91.741, sparseKT 91.289 | AKT 94.240, DTransformer 94.137, simpleKT 94.008, sparseKT 93.760 |
| expanded_equal | simpleKT 88.686, sparseKT 87.692, DTransformer 87.667, AKT 87.542 | AKT 86.868, DTransformer 86.605, simpleKT 86.326, sparseKT 85.976 |
| expanded_first | simpleKT 83.133, sparseKT 82.448, DTransformer 81.860, AKT 81.688 | AKT 72.102, DTransformer 71.628, simpleKT 71.015, sparseKT 70.761 |
| expanded_first_k | simpleKT 83.821, AKT 83.083, sparseKT 82.964, DTransformer 82.770 | AKT 72.329, DTransformer 71.897, simpleKT 71.289, sparseKT 71.007 |
| expanded_mean | simpleKT 89.972, DTransformer 89.164, sparseKT 89.078, AKT 88.807 | AKT 90.173, simpleKT 90.008, DTransformer 89.852, sparseKT 89.606 |
| expanded_mean_k | simpleKT 94.235, DTransformer 93.765, AKT 93.678, sparseKT 93.305 | simpleKT 97.522, AKT 97.470, DTransformer 97.327, sparseKT 97.320 |
| expanded_siblings | AKT 99.998, simpleKT 99.985, DTransformer 99.949, sparseKT 99.648 | AKT 100.000, DTransformer 100.000, simpleKT 99.999, sparseKT 99.988 |
| question_rows | AKT 79.543, simpleKT 78.294, DTransformer 76.834, sparseKT 75.841 | AKT 61.806, sparseKT 60.873, DTransformer 60.873, simpleKT 60.812 |
| question_equal | simpleKT 79.545, AKT 79.330, DTransformer 78.169, sparseKT 77.966 | AKT 65.561, DTransformer 64.736, sparseKT 64.284, simpleKT 64.277 |
| question_first | simpleKT 83.133, sparseKT 82.448, DTransformer 81.859, AKT 81.688 | AKT 72.102, DTransformer 71.628, simpleKT 71.015, sparseKT 70.761 |
| question_first_k | simpleKT 83.821, AKT 83.083, sparseKT 82.964, DTransformer 82.770 | AKT 72.329, DTransformer 71.897, simpleKT 71.289, sparseKT 71.007 |
| question_mean | simpleKT 82.030, sparseKT 81.035, AKT 80.913, DTransformer 80.698 | AKT 67.749, DTransformer 66.586, sparseKT 65.821, simpleKT 65.801 |
| question_mean_k | simpleKT 81.938, AKT 81.885, DTransformer 80.686, sparseKT 80.503 | AKT 65.463, sparseKT 65.151, simpleKT 65.002, DTransformer 64.947 |
| question_siblings | AKT 76.365, simpleKT 73.034, DTransformer 70.225, sparseKT 69.515 | sparseKT 57.291, simpleKT 56.964, AKT 56.390, DTransformer 56.058 |
| late_mean | simpleKT 82.030, sparseKT 81.035, AKT 80.913, DTransformer 80.698 | AKT 67.749, DTransformer 66.586, sparseKT 65.821, simpleKT 65.801 |
| late_vote | simpleKT 80.949, AKT 80.576, DTransformer 79.148, sparseKT 79.090 | AKT 66.171, DTransformer 64.644, sparseKT 63.426, simpleKT 63.322 |
| late_all | simpleKT 81.907, sparseKT 80.925, AKT 80.668, DTransformer 80.171 | DTransformer 65.845, sparseKT 65.776, simpleKT 65.759, AKT 65.424 |

All score definitions, all model pairs, fold values, coverage partitions, target multiplicities, interval diagnostics and additive decompositions are in the accompanying CSV files.
