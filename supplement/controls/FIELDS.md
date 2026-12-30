# Reading the tables

All changes refer to absolute probability differences. Raw comparison counts include repeated cuts. Controls are grouped by model variant and input profile. A scored position is defined by the code of its scorer. No user, event, row or prediction identifiers are needed to count crossings.

| File | Unit | Interpretation |
|---|---|---|
| `archive.csv` | Profile × model × seed × redraw × check | Historical comparison count and maximum, with the original batch and cut support. The scored status is unknown even if a valid output crossed. |
| `original.csv`, `candidate.csv` | Same key plus artificial batch | All five probes on both positive and reference models, including unrequested crossings. The names refer to the study drivers. |
| `pairs.csv` | View × model × profile | Conditions and expected checks tallied across batches. The archive has only a tensor view. Synthetic views use the audit's valid outputs, its outputs restricted to selected changed pairs, and the native scorer on the same selected changed pairs. |
| `validation.csv` | Fitted inference path × probe | Aggregated native validation results with both batch and position support. |
| `support.csv` | Entire fitted diagnostic | Fold and selected segment sizes. The row count is a count of sequence rows, which can include multiple rows for one learner. |
| `coverage.csv` | Historical library × dataset | Prior native and same-implementation counts. The difference concerns the difficulty-feature edit. |
| `earlier_validation.csv` | Historical main KeenKT budget × version × probe | Validation run counts. Its full-sequence prefix includes position zero. The original mask was not reapplied to every comparison. |
| `cache.csv` | FINER dataset × version × feature treatment × mode | Exposed draws and detected draws from the prior adapter. Scored localization is unknown. |
| `original_augmentation.csv`, `candidate_augmentation.csv` | Training-view construction and inference probe | Count of changed entries in the first two augmented slots and change on selected outputs after swapping only those fields. |
| `timing.json` | Artificial counterexample | Counts and maxima from exact rational arithmetic. |
| `summary.json` | Recount | Denominators, differences and observed checks, rebuilt by `check.py`. |

## Synthetic details

* `rerand` is the condition indicator. `redrawn` counts tensors that changed at construction. `repeat` compares identical inputs. `loader_rebuilt` is the largest change on valid positions when rebuilding the unedited tensors. `readout_gap` compares the actual scorer and the audit adapter on selected positions.
* `tensor`, `scored` and `excluded` partition valid comparisons into all, selected and omitted. Suffixes `n`, `cross`, `max` give the comparison count, count at or above threshold and maximum. `max_selected` describes only the first maximizer in row-major cut order. The decision searches all eligible selected positions. Ties and a larger excluded maximum can make the first maximizer misleading.
* `edited_pairs` counts row–cut pairs with a change to a model input. `scored_pairs` also requires a common selected comparison. `witness_pairs` requires a selected crossing. `effective` restricts the comparison counts and maximum to selected positions in edited pairs. `native_cross` and `native_max` evaluate those comparisons using the native scorer. `cross_disagreements` counts unequal threshold classifications. These input checks do not prove which tensor element caused a response.
* In `pairs.csv`, the letters a through e count conditions with at least one response, with strict history response for c. `planned`, `met`, `missed` and `unmeasured` count primary checks. The separate truncation expectation and any other changes stay visible in the letter columns. `with_passing_reference` and `met_with_passing_reference` condition on the reference passing in the same setting. The complete-pair count uses all required conditions.
* Each synthetic profile has the same planned grid across the two drivers. Byte comparison includes every aggregate field. Class differences refer to crossing indicators grouped over both batches. A difference at a nonmaximizing position need not change that indicator.

## Fitted validation details

* `cuts` is the number of requested row–cut pairs. `changed` counts row inputs actually edited. `paired` counts these edits with a common selected output. `cross_pairs` counts pairs with a crossing on at least one such output. `batches` and `batches_cross` give the same coverage at batch level. `missing_replacements` counts suffix occurrences left unchanged for d, including potentially partial endings.
* The `valid`, `scored` and `excluded` fields concern edited row inputs only. The `interior` subset excludes possibly truncated target occurrences. `partial` counts such targets among requests, before filtering by actual changes. Empty maxima are blank. The raw `cross` columns include equality for all checks. The history-response indicator in the summary uses strict inequality.
* `b_first` and `b_later` split the main b comparisons by the observed repeat flag. Their position counts sum to the b count. A question can contribute to both sets of row–cut counts. `b_alone` is the separate one-row edit. `b_end_full` and `b_end_padded` are separate end-of-row probes over the target occurrence and are excluded from the main b total.
* `repeat_max` includes the return to the factual batch after the edits. `readout_max` is the largest absolute difference between adapter and native predictions on selected slots. `adapter_cross` is the adapter tally and `classification_differences` counts discordant paired decisions. A repeat at or above the threshold, readout gap above it, or classification disagreement marks the corresponding batch invalid. Unsupported comparisons are unmeasured. Eligibility counts are provided separately from crossings.
* The first 64 rows' selection count checks agreement with the older handoff record. Matching counts alone do not prove historical membership or equal probabilities. The historical validation input digest, run keys and saved states were checked separately.
