# Which score does one attempt receive?

This post hoc check revisits the Algebra 2005 comparison of AKT and sparseKT and the EdNet diagnostic. It uses existing scores for the four models in the scoring-unit table. All contrasts are descriptive. A positive model gap favors the left model. See `results.md` for the paired comparisons and `contrasts.csv` for full precision.

## Check the supplement

From the artifact root, run this offline command with Python 3.12 and NumPy.

```sh
python -IB supplement/units/check.py
```

The command checks the file inventory, aggregate identities and synthetic examples of repeated attempts, slot recovery, order, compacted histories, ties, unequal target counts and paired learner sampling. It does not use study records. The section on authorized replay explains how to recompute the aggregate tables.

## Reading the results

* Start with `support.csv`. Within each dataset, the source is the complete test sequence before chunking. The matched panel is the intersection of complete attempts across both scoring routes, all four models and all five folds. The history panel further requires the compacted input score in EdNet. Counts are unique attempts within a dataset, never multiplied by fits. Breakdown rows overlap except within the four-way completeness partition and the three excluded groups. Use `peers.csv` for the distribution of the number of other knowledge components (KCs) attached to the same target. A target with k KCs contributes k rows and k minus one sibling rows. The last count is the number of slots with at least one preceding answer from this same attempt on the expanded route.
* `native.csv` gives native AUC fractions for the original fits. For the original all-KC and question columns use native_K and question_level. The other columns distinguish the KC rescore, first KC, later KCs, sibling fraction and compacted input. `alignment.csv` gives fit-specific counts. Full, partial and none refer to scored slots relative to the original k. The export difference column counts attempts whose mean of displayed components differs from the displayed late mean. Reversed nonpalindromes count exports where reversal changes the list of KC identities.
* `contrasts.csv` gives all six model pairs in AUC points. For the primary comparison read the rows with left = akt and right = sparsekt. `estimates.csv` and `folds.csv` give model estimates and the underlying fold values, also in points. `changes.csv` gives after minus before for each model and for the AKT minus sparseKT gap. Compare paired changes directly. Overlap of separate intervals does not test a change.
* `decomposition.csv` adds the signed changes between the native endpoints. The unit path starts at the original all-KC value, passes through the stored rescore, restricts to matched attempts, changes weights and targets, then connects to the exported question score and restores its native coverage. The first and history paths isolate the corresponding changes of coverage. These paths are accounting identities whose individual terms depend on the order of operations.
* `bounds.csv` describes identification under missing targets and finite export precision. Its limits are distinct from sampling intervals. `design.csv` gives the sample design and the unsupported comparisons.

## Score definitions

Within each attempt the **question** route uses the same verified pre-answer prefix for each target KC. Its rows versus equal comparison changes only the total influence of a multi-KC attempt, holding all stored scores fixed. Equal versus mean changes how the targets are combined. AUC is nonlinear, so equal mass on several scores need not give the AUC of their mean.

The **expanded** route uses the original sequence of KC scores. Later KCs have preceding slots containing this attempt's answer. Reweighting preserves those inputs. Its mean is a diagnostic computed from exposed scores. The expanded and question routes are separate scoring executions, even when their first targets have identical preceding tokens.

| Score suffix | Targets and mass |
|---|---|
| rows | Every KC has weight one. |
| equal | Every KC has weight 1/k, giving each attempt total mass one. |
| first | Only the first KC in the source occurrence has weight one. |
| first_k | That same score has weight k. |
| mean | One arithmetic mean per attempt has weight one. |
| mean_k | That same mean has weight k. |
| siblings | Only slots after the first have weight one. Single-KC attempts contribute nothing. |

For the question route the displayed component scores are stored to four decimals. Their arithmetic mean uses integer ten-thousandths before division. The toolkit exports late_mean separately after rounding its mean of the underlying values to four decimals. The two quantities can differ. We check a per-attempt discrepancy of at most 0.0001 plus floating-point tolerance. Late_vote averages the scores at or above 0.5 when at least half clear that cutoff and averages the lower scores otherwise. Late_all uses the high group only if every score clears the cutoff. We use the two archived exports directly. The early-fusion header has no values in these runs.

The history panel retains the same attempts for expanded_first, question_first and compact_first. The last score uses the original first KC after removing earlier sibling inputs within each existing chunk and padding it again. This changes the history length and input positions jointly. Training is unchanged. The archive does not supply a compacted Algebra condition or a compacted question-fusion condition. Neither test identifies which earlier answers were available at presentation time in an EdNet bundle.

## Linking attempts

1. The full expanded file supplies a unique slot ID (cidxs). Within a learner, is_repeat equal to zero starts an occurrence even when consecutive question IDs, answers and timestamps coincide. This gives the learner and occurrence index. The file-wide zero-based occurrence counter gives qidx. The question-level sequence independently checks learner order, questions, timestamps, labels and occurrence counts.
2. For each scored KC the explicit row and slot key must resolve through a validated chunk to one source slot. The script checks all nonpadding inputs, masks, original chunk boundaries and any discarded short tail. It rejects duplicate slot keys and truth or repeat-flag conflicts. Chunk starts have no preceding prediction.
3. For the question inputs the original row, qidx and number of remaining KCs identify each target. The script compares each scored prefix with the original chunk up to the first KC, including question and KC tokens, responses, repeat flags and times. Every target from that occurrence must have the same prefix and a distinct input sequence. The toolkit gathers completed sequences in reverse order before grouping. For each keyed question the code verifies the complete reversed component vector and restores source order with its scores. This is important for the first target. A disagreement stops the run.
4. The compacted file retains the original chunk's whole cidxs vector. It cannot be indexed directly at a compacted position. The script uses the learner and that vector to recover the original chunk, verifies the deletion and padding for every relevant field, then maps compacted slots to the surviving source IDs.
5. A partial occurrence stays in native checks but cannot enter the matched panel. A wrong key, duplicate, unexpected score, conflicting truth or unverified source stops replay. No predictions are imputed.

## Intervals and bounds

The training seed is fixed within each model across its five folds. AKT and DTransformer used 3407. sparseKT and simpleKT used 42. The primary comparison has no common numerical training seed. Other runs with additional seeds lack the required paired model and scoring routes. For example, additional seeds 1 and 2 for EdNet included AKT and simpleKT but lacked the corresponding sparseKT runs. Five folds on the same test learners do not supply independent training-seed replicates.

For each panel, draw as many learners as contribute, with replacement. The learner's multiplicity applies to every attempt, model, definition and fold. The learner order follows first appearance in the full test file. Each draw computes weighted AUC with half credit for ties within each fit, subtracts paired scores and averages folds equally. Point estimates use each learner once. We use 2,000 draws and the linear 2.5th and 97.5th percentiles of finite values. A draw lacking either class in a required score is invalid and is not replaced. Counts below, equal to and above zero describe the finite draws. Intervals condition on these fits and the observed learner population. There is no adjustment for multiple comparisons and no training-seed inference.

For a given definition, let r be the retained positive weight divided by full positive weight times the analogous negative fraction. Full weights count all source occurrences under that definition. When the retained AUC lies in [a,b], the full AUC must lie in [r a, r b + 1 − r] if missing scores could take any value in the unit interval. This assigns all unobserved pairs their worst or best possible ordering. We use opposite endpoints for the two models. The resulting outer bound need not be sharp. It describes hypothetical scores on unscored targets and does not claim such predictions existed. To bound four-decimal question components and late means on retained attempts, shift positives and negatives in opposite directions by half the decimal unit with numerical tolerance, clip to the probability range, and recompute. The other bounds concern the stored scores. An entirely absent comparison has only the logical difference range of −100 to +100 points.

## Authorized replay

Only a holder of the original, already scored files with permission to use both datasets can run the following command. It needs Python 3.12, NumPy and a C++17 compiler named g++. The implementation uses CPU operations. Use a private working area with sufficient space for derived records and a new destination outside the artifact. Keep the manifest, original files and derived arrays private.

```sh
python -IB supplement/units/rebuild.py MANIFEST NEW_DIRECTORY --workers 4
```

The manifest is a local JSON object with exactly two dataset keys, algebra2005 and ednet. Each maps to inputs and fits. Each file reference is an object with file (a path accessible to the holder) and sha256 (its full lowercase digest from the holder's verified inventory). The script checks digests before reading. No network service, checkpoint, model package or training is needed.

| Manifest key | Required file or value |
|---|---|
| inputs.expanded | Full KC test.csv with one record per learner and global cidxs |
| inputs.questions | test_quelevel.csv with one slot per question |
| inputs.chunks | Plain test_sequences.csv including masks and cidxs |
| inputs.targets | Plain test_question_sequences.csv including orirow, qidxs and rest |
| inputs.shortened | EdNet only, compacted test_sequences.csv produced from the original chunks |
| fits | Keys of the form model.fold for akt, sparsekt, simplekt and dtransformer and folds 0 through 4 |
| Each fit's config | Training config.json with params for dataset_name, model_name, fold and seed |
| Each fit's scores | Non-pickled numeric array with five rows in order of chunk index, slot index, score, truth and repeat flag. Indices start at zero. |
| Each fit's fusion | The corresponding gzipped, tab-delimited ordinary question export with orirow, qidx, questions, concepts, concept_preds, late_trues, late_mean, late_vote and late_all |
| Each fit's compact | EdNet only, analogous five-row compacted input score array |
| Each fit's native | Object of numeric reference fields keyed by the column names in native.csv for that model and fold. Use kc_all for native_K. Supply kc_rescore, kc_no_sibling, sibling_only, sibling_share, question_level and, for EdNet, kc_dedup_input. |

The checks compare the stored scores to the original summaries before matched analyses. The KC rescore can differ from the original all-KC value by at most 0.0002. Recomputed score summaries must agree with their own references to 1e−10. The program writes the data-derived tables in the tables subdirectory and sensitive intermediates under private. The design table, narrative and checksums describe the supplied edition. File hashes establish byte identity against a trusted inventory and cannot independently authenticate a holder's data or training history.

The code in this directory is original audit code. The artifact's license applies to author contributions. No rights to third-party software or data are conveyed.
