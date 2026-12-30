# Estimands, simulation error and audit limits

## Populations and pairing

The earlier registration defines a learner resample with replacement over the full test-file roster. For each dataset we sorted unique learner keys in the same order as the historical reader. The KC roster uses all fold −1 test rows. The question roster uses the union of the learner keys from the chunked question rows and the full test rows. Empty contributions, if present, stay in the sampling population. In this replay every roster member contributed at least one retained event.

| Comparison | Learners | Retained events | Aligned fits |
|---|---:|---:|---:|
| KeenKT, either contrast, AS2009 | 770 | 61,904 | 45 |
| KeenKT, either contrast, AS2015 | 3,818 | 134,592 | 45 |
| DenoiseKT, QIKT then AKT or simpleKT, AS2009 | 770 | 52,272 then 52,150 | 30 per pair |
| DenoiseKT, QIKT then AKT or simpleKT, NIPS34 | 983 | 270,970 then 270,113 | 30 per pair |
| DenoiseKT, QIKT then AKT or simpleKT, EdNet | 937 | 132,515 then 131,688 | 30 per pair |
| sparseKT, AS2015 | 3,818 | 134,592 | 45 |
| sparseKT, NIPS34 | 983 | 270,947 | 45 |
| AT-DKT, Algebra 2005 | 114 | 92,945 | 30 |
| AT-DKT, Bridge to Algebra 2006 | 229 | 352,370 | 30 |
| AT-DKT, NIPS34 | 983 | 270,947 | 30 |

Each comparison includes five folds with three fixed fits per arm. KeenKT uses the joint intersection across the original, repair and AKT fits for both differences. The unused KeenKT arm has coefficient zero and still participates in alignment. DenoiseKT uses a separate intersection of its main fits and the comparator's fits for each pair. The question-level AKT and simpleKT inputs use late-mean predictions. The KC AKT arm is a separate set of fits. For sparseKT we average the soft and top-k arm means with weights 0.5 each, then subtract SAKT. AT-DKT subtracts DKT. A common event count in two separate panels by itself gives no proof of identical memberships.

* KC events use the exact row in the fold-filtered file and the position. For the corrected AS2015 anchor, the text reader aligns labels to selected nonnegative responses after position zero. It skips discordant sequences and stops above 0.1% of sequences. Sequence losses in the fold file count fit-sequences, including repeated losses across fits. The replay requires agreeing labels on the final KC intersection.
* Question events use learner and within-learner ordinal. For chunked predictions the ordinal is 200 times the number of preceding chunks for that learner plus the saved position. For late fusion it is the global question index minus the prefix length before the original full row. The first question identifier in the fused field supplies the question check. The two full-file learner orders must agree.
* Duplicate event keys stop the replay. For each fit, compare its question and label with the first aligned fit. Stop above 0.1% discordant questions or 0.5% discordant labels. Drop the union of discordances across fits if within tolerance. None occurred here. The raw-to-common losses in `folds.csv` include nonshared events. `overlap.csv` compares the actual keys across the two KeenKT contrasts and all comparator pairs within each DenoiseKT dataset before discarding those keys.
* The independent reader checks the full-event AUC of every included fit against the corresponding recorded value within 0.0002. Missing, conflicting or nonfinite inputs stop the relevant replay. The program requires the complete inventory for this particular historical analysis. It cannot promote a new incomplete run to a completed reading.

## Estimator and random streams

For a roster of size L, each replicate draws L independent uniform indices with replacement. Let w(i) count the appearances of the owner of event i. Every fit and arm in a contrast uses the same multiplicities. Learners have equal selection probability. The AUC uses weighted events, so a learner with many retained responses can contribute more pairs.

For each fixed fit, sum w(i)w(j) over positive i and negative j where the score of i exceeds that of j, adding half the product for a tie. Divide by the product of total positive and negative event weights. The comparison includes pairs from the same learner. The observed estimate uses unit weights. Within each fold, average fit AUCs separately by arm, apply the contrast coefficients, then average the five fold differences equally. There is no seed matching requirement and no score pooling across models. The three score columns in `folds.csv` follow the seed order in [Authorized replay](AUTHORIZED.md).

Each stream uses NumPy default_rng with SeedSequence([seed, stream number]). The numbers in `streams.json` are the unsigned CRC32 values of the original UTF-8 stream names. The original seed is 2027. Within each dataset, the two KeenKT contrasts share one stream, as do all three DenoiseKT contrasts. The primary anchor streams are model-specific. The parallel anchor reading draws common NIPS34 weights for sparseKT and AT-DKT, keeping the other cells. The primary IR reading here means the corrected model-specific version. In the initial family the AS2015 slot had no estimate and contributed 1 to Holm. Only the corrected version fills that slot from the later authorized KC scores. Both versions appear with and without the alternate stream. The three unchanged cells in the parallel corrected calculation use the original model-specific distributions.

The post hoc DenoiseKT streams use seeds 202701 and 202702 with the same dataset-specific stream numbers. Both have 25,000 draws per contrast, without stopping or selecting cells by interim results. The pooled analysis concatenates the two new streams. All four versions of this family rerank their nine raw probabilities.

## From private draws to public checks

The direct pass accumulates twice the concordant pair count at sorted scores. For tied scores a negative contributes once before and once after the positives. A separate grouped score calculation checks the observed model and the first and last resampled rows in each direct pass. For DenoiseKT, a reverse pass tabulates twice the wins between the learners owning negative and positive events. Per contrast the signed sum M of the 15 matrices in one arm minus the 15 in the other gives the numerator wᵀMw. The denominator is 30 times the weighted positive count times the weighted negative count. The reduction is valid because both arms share the event support and each fold has three fits per arm. All original DenoiseKT draws and observed values were checked for the same sign and agreement within 1e-12 between these two algorithms. The new streams use the matrix form with direct re-evaluation of the first and last draws and any value within 1e-12 of zero. Integer ranges are checked before contraction in binary64.

If either class has zero total weight, omit that contrast's replicate without replacement and report the count. If no finite draw remains, stop. Endpoints use the linear 0.025 and 0.975 empirical quantiles on the finite draws. With m finite draws, use one-based index 1+(m−1)q, interpolating between its floor and ceiling. The stored adjacent values are compared to their signed histogram bins. Each bin is floor(10000 times the AUC difference), a width of 0.01 AUC points. Exact zero has a separate sign. Negative, zero and positive frequencies independently give the two inclusive sign counts. Compute min(1, 2 min(count ≤ 0, count ≥ 0) / m). Do not add a pseudocount. An interval strictly above zero is positive, one strictly below is negative, and all other intervals include zero.

Holm sorts ascending with fixed family order for ties. At rank j in a family of size h, use the running maximum through j of (h−j+1) times the current raw value, capped at 1. Restore cell order for reporting. The family orders are original KeenKT then repair, each AS2009 then AS2015, the DenoiseKT order in the README, and the anchor order in the table above. Labels are independent of the adjusted column.

## Simultaneous simulation bounds

The simulation model treats independent resamples as identically distributed conditional on the saved fits, mappings and observed test data. Conditional on the finite count, each inclusive sign count has a binomial marginal. The confidence statement concerns idealized resampling probabilities. A deterministic generator is an implementation of that model. No independence across cells, tails, pooled analyses or versions is needed.

The inventory has 18 original distributions, two additional NIPS34 anchor distributions and three sets of nine extended distributions. Bound both signs of all 47 distributions. Use a two-sided Clopper–Pearson interval for each of the 94 probabilities with error 0.05/94. The union bound gives simultaneous coverage of at least 95%. The discrete grid spacing is 1e-8. For count k out of m, the lower endpoint L satisfies Pr_L(X ≤ k−1) ≥ 1−0.05/188, and the upper endpoint U satisfies Pr_U(X ≤ k) ≤ 0.05/188, with endpoint conventions L=0 at k=0 and U=1 at k=m. Directed decimal rounding certifies the inequalities outward. For large counts use complement symmetry.

Take twice the lesser endpoint for the two signs separately at the lower and upper limits, capping at one. Apply Holm to the entire lower and upper vectors separately, sorting afresh. This works even when ranks move. For a given hypothesis, its adjusted value equals the maximum over all subsets containing it of the subset size times the smallest raw value in that subset, capped at one. Each subset expression is coordinatewise nondecreasing, and so is the maximum. Thus the two transformed vectors enclose every admissible adjusted value simultaneously. The internal missing value stays at one. The limits quantify Monte Carlo error only. They do not measure uncertainty from training, scorer choice, sampling new cohorts or the coverage of percentile endpoints.

## Evidence boundary

`archive.py` binds each snapshot by SHA-256 through its companion manifest. The comparison uses the boot records, per-fold differences, counts, position summaries, raw and adjusted probabilities and local labels. It retains both initial and corrected anchor records. A hash verifies consistency with a particular file. It cannot establish historical custody by itself.

The private replay used the original opened-file lists, ledgers and scoring records. The archived structure and quantization checks were repeated on 60 rescored DenoiseKT and QIKT files. Those checks exempt grid-boundary positions and do not establish bitwise equality of floating-point vectors. For other fits, historical file lists, associated records and full-event checks do not prove that each prediction byte is unchanged. Original prediction digests established during this replay are private integrity checks for subsequent use. There were no archived ordered draws for an independent historical byte comparison.

A sequential vector plus known simulated multiplicities can expose individual contributions. Consequently this directory contains only aggregate scores, binned frequencies and the four endpoint neighbors per distribution, without replicate indices or participant keys. These suffice to reconstruct the reported statistics but cannot authenticate an unobserved join. Keep all manifests, ordered arrays, learner mappings and diagnostic files from the private route confidential.
