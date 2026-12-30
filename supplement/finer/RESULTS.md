# Results for the bundled skill file

This is a post hoc comparison of the first bundled split and training seed. The earlier fits are kept separate. An AUC point is 0.01 on the unit scale.

## Earlier scores

| Archived path | Validation epoch | Native AUC | All rows | Omit first positions |
|---|---|---|---|---|
| fixed | 19 | 0.8089799 | 0.8088697 | 0.8107016 |
| fixed_oof | 22 | 0.8123286 | 0.8120944 | 0.8139193 |
| official | 18 | 0.8943324 | 0.8942501 | 0.8967092 |
| dkt | 22 | 0.8094761 | 0.8091015 | unavailable |
| official_oof | 22 | 0.9032806 | 0.9031462 | 0.9056004 |

Source `archive.csv`, fields version, epoch, main, all, later. SHA-256 `15cbdd65e1e40b3ee72eb63756b8c68ac079df6153b1c633ebe07595f4551c1f`.

The archived fixed path is the earlier repair. The two cross-fitted paths change the training tree as well. DKT has no trend lookup. Only aggregate comparisons are possible with these archived fits.

## Newly scored pair

| View | Positions | Reuse AUC | Public removal AUC | Difference in points | Paired percentile interval |
|---|---|---|---|---|---|
| main | 100051 | 0.8930176 | 0.8078675 | +8.51502 | [+7.95315, +9.09890] |
| all | 101419 | 0.8929950 | 0.8077667 | +8.52283 | [+7.93680, +9.10805] |
| later | 99938 | 0.8954890 | 0.8095309 | +8.59581 | [+8.02837, +9.17684] |

Source `subgroups.csv`, fields view, group=any, model, n, auc. SHA-256 `36c47eb2506ef4512754592dfb7712c024c82bc1de7169402fe7643983da392e`.


Source `intervals.csv`, fields view, points, lower, upper. SHA-256 `781efcc38fceb6741620a7a8abfc6e57a3426eb0456383c392767cfbadfd4434`.

The paired interval reflects test-sequence sampling for the two validation-selected models. It excludes training and split uncertainty. The first view uses the native test loop. The other two use the all-row prediction function.

## Same weights, different repairs

| View | Fit | Matched positions | Unequal | Above 0.000001 | Largest absolute difference |
|---|---|---|---|---|---|
| main | reuse | 100051 | 0 | 0 | 0.0 |
| main | adapter | 100051 | 0 | 0 | 0.0 |
| all | reuse | 101419 | 0 | 0 | 0.0 |
| all | adapter | 101419 | 0 | 0 | 0.0 |
| later | reuse | 99938 | 0 | 0 | 0.0 |
| later | adapter | 99938 | 0 | 0 | 0.0 |

Source `probabilities.csv`, fields view, group=any, contrast, n, unequal, moved, maximum. SHA-256 `6d68e60d5111030f141e813d5cb0ae08343da16c56f06378a004a45605c355ac`.

The comparison substitutes the earlier repair and the public adapter at the same weights. Neither fit was selected on these comparisons. See `synthetic.csv` for the constructed cases and `lookup.csv` for the input-level comparison.

## Guard and branch counts

| File | View | Slots per path | Reuse zeros | Earlier zeros | Public zeros | Exposed | Activated | Reuse vs public changes | Earlier vs public changes |
|---|---|---|---|---|---|---|---|---|---|
| train | all | 706736 | 28060 | 26580 | 26580 | 49021 | 36599 | 36599 | 0 |
| valid | all | 190136 | 9419 | 9136 | 9136 | 13394 | 9961 | 9959 | 0 |
| test | all | 405676 | 21390 | 20572 | 20572 | 28188 | 20698 | 20697 | 0 |
| test | main | 400204 | 21083 | 20265 | 20265 | 27923 | 20517 | 20516 | 0 |
| test | later | 399752 | 21390 | 20572 | 20572 | 28188 | 20698 | 20697 | 0 |

Source `support.csv`, fields split, view, arm, slots, zero, exposed, fired. SHA-256 `bf07bbe2e3b59b6da623195c0660bf132a927ecf1d7a37aaca88d5185540c197`.


Source `lookup.csv`, fields split, view, contrast, any. SHA-256 `c51ca82913950c89c65a44db2827fe4bc87f610e2e013b9b426dcd10fe2da9fb`.

Activation is defined by the skill and response codes. It need not change the returned values. The guard is shared and its activation depends on the lookup. No unguarded model was evaluated.

## Native test loop and all-row predictor on the same complete batches

| Fit and lookup | Strict check | Unequal scored probabilities | Above 0.000001 | Class flips | Largest absolute difference | AUC difference |
|---|---|---|---|---|---|---|
| adapter_adapter | FAIL | 28535 | 0 | 0 | 5.662441253662109e-07 | -4.4365577878124896e-10 |
| adapter_historical | FAIL | 28535 | 0 | 0 | 5.662441253662109e-07 | -4.4365577878124896e-10 |
| adapter_reuse | FAIL | 28151 | 0 | 0 | 5.662441253662109e-07 | -5.3238693453749875e-09 |
| reuse_adapter | FAIL | 31994 | 36 | 0 | 5.036592483520508e-06 | -2.2182790049285472e-09 |
| reuse_historical | FAIL | 31994 | 36 | 0 | 5.036592483520508e-06 | -2.2182790049285472e-09 |
| reuse_reuse | FAIL | 27858 | 33 | 0 | 5.036592483520508e-06 | -4.6583857882254165e-09 |

Source `scorer.csv`, fields model, original_assertion, unequal, moved, flip, maximum, auc_error. SHA-256 `80639e33ec7f3d3084e3e1c107507c45bef4aa4528c42b0dba5fb0170166448f`.

| Fit and lookup | Filtered vs auxiliary | Failed batches | Unequal scored values | Largest difference | Auxiliary vs prefix unequal |
|---|---|---|---|---|---|
| adapter_adapter | FAIL | 8 | 11 | 1.1920928955078125e-07 | 28529 |
| adapter_historical | FAIL | 8 | 11 | 1.1920928955078125e-07 | 28529 |
| adapter_reuse | FAIL | 10 | 12 | 5.960464477539063e-08 | 28144 |
| reuse_adapter | FAIL | 9 | 13 | 5.960464477539063e-08 | 31985 |
| reuse_historical | FAIL | 9 | 13 | 5.960464477539063e-08 | 31985 |
| reuse_reuse | FAIL | 10 | 17 | 5.960464477539063e-08 | 27848 |

Source `scorer.csv`, fields model, filtered_auxiliary_assertion, failed_batches, aux_native_unequal, aux_native_maximum, aux_prefix_unequal. SHA-256 `80639e33ec7f3d3084e3e1c107507c45bef4aa4528c42b0dba5fb0170166448f`.

The AUC difference is the all-row predictor restricted to complete batches minus the native score, on the unit scale. The original strict check includes padding in the auxiliary-to-prefix array comparison. The within-call check compares the filtered metric inputs to the auxiliary probabilities at answered positions. The earlier interrupted comparison is preserved in `first.json`.

## Accuracy conditional on the first two responses

Each row counts the third answer in consecutive same-skill triples in the native batches. Repeated skills cannot establish repetition of the original question. These estimates cannot verify question-specific accuracy.

| History | Positions | Sequences | Reuse correct | Reuse accuracy | Public correct | Public accuracy |
|---|---|---|---|---|---|---|
| b00 | 8805 | 740 | 8605 | 0.9772856 | 5814 | 0.6603066 |
| b01 | 9258 | 905 | 6605 | 0.7134370 | 6621 | 0.7151653 |
| b10 | 7019 | 795 | 4638 | 0.6607779 | 4692 | 0.6684713 |
| b11 | 19118 | 915 | 18917 | 0.9894863 | 15060 | 0.7877393 |

Source `conditions.csv`, fields view=main, pattern, model, n, sequences, correct, accuracy. SHA-256 `adb2f5303963eb7cf7d290ae46f6d5333e0cc79fc10b0e672242d7184b457b9b`.

The full table includes the other scoring views and every cross-scored path. Three-bit patterns additionally condition on the target. Only two-bit patterns describe the pre-answer history.
