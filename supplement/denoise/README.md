# DenoiseKT under different configurations and scoring rules

This post hoc audit asks whether the observed differences persist on the same questions. The primary setting, a transfer of released parameters and a restricted validation search all use the same three default opponents. We found no comparable-budget validation search for the opponents in the admitted runs. These comparisons measure configuration sensitivity. They cannot settle the published ranking. The original nine direction labels and their correction family remain unchanged.

From the package root, with Python, NumPy and SciPy available, run

```sh
python -B -I supplement/denoise/check.py
```

This offline command checks the file digests, reconstructs the descriptive tables and bounds, checks denominators, tail calculations and the historical Holm adjustment, and exercises the rank calculation on synthetic observations. No network, study files or model code are needed. The aggregate tables cannot reproduce learner resamples on their own. See HOLDER.md for the separate private-input interface. No model was trained here.

## Scores and evidence

Each gap is DenoiseKT minus the control in AUC points. A positive value favors DenoiseKT. The primary question-level comparisons below use the intersection across all 15 fits on each side. The last column recomputes the same comparison after intersecting all 60 fits across the four models. Brackets are unadjusted 95% paired learner intervals conditional on the fitted models. See `paired.csv` and `common.csv` for full precision.

| Dataset | Control | Published gap | Pair events | Primary plain gap [interval] | All-model events | Primary plain gap [interval] |
|---|---|---:|---:|---:|---:|---:|
| NIPS34 | QIKT | +0.02 | 270970 | −0.164 [−0.246, −0.089] | 270113 | −0.162 [−0.243, −0.087] |
| NIPS34 | AKT | +0.13 | 270113 | −0.130 [−0.241, −0.026] | 270113 | −0.130 [−0.241, −0.026] |
| NIPS34 | simpleKT | +0.11 | 270113 | −0.126 [−0.210, −0.046] | 270113 | −0.126 [−0.210, −0.046] |
| AS2009 | QIKT | +0.20 | 52272 | +0.342 [+0.049, +0.637] | 52150 | +0.347 [+0.057, +0.639] |
| AS2009 | AKT | +0.45 | 52150 | +0.560 [+0.328, +0.806] | 52150 | +0.560 [+0.328, +0.806] |
| AS2009 | simpleKT | +1.54 | 52150 | +1.259 [+0.997, +1.523] | 52150 | +1.259 [+0.997, +1.523] |
| EdNet | QIKT | +0.82 | 132515 | +1.355 [+1.136, +1.591] | 131688 | +1.358 [+1.138, +1.591] |
| EdNet | AKT | +6.32 | 131688 | +5.191 [+4.709, +5.713] | 131688 | +5.191 [+4.709, +5.713] |
| EdNet | simpleKT | +7.54 | 131688 | +7.056 [+6.591, +7.482] | 131688 | +7.056 [+6.591, +7.482] |

The primary direction differs from the published direction on NIPS34 under both intersections. On AS2009 and EdNet the primary intervals are positive under both intersections. These are precisely the local comparisons for which we recovered both sets of predictions. The EdNet restricted arm uses all the same fits as the primary arm. Its three plain comparisons reuse those results and add no independent replication.

The table below uses each fit's recorded score on its own full support. Each entry is the **range of marginal gaps across the three controls**, in points, rounded to three decimals. These ranges describe differences among opponents. They are not intervals for sampling error.

| Dataset | Configuration | Plain | Window |
|---|---|---:|---:|
| NIPS34 | Primary | −0.164 to −0.121 | −0.237 to −0.171 |
| NIPS34 | Transfer | +0.164 to +0.207 | +0.178 to +0.243 |
| NIPS34 | Restricted | −0.144 to −0.102 | −0.214 to −0.149 |
| AS2009 | Primary | +0.342 to +1.231 | +0.463 to +1.425 |
| AS2009 | Transfer | +0.600 to +1.489 | +0.764 to +1.726 |
| AS2009 | Restricted | +0.315 to +1.204 | +0.460 to +1.422 |
| EdNet | Primary | +1.355 to +7.063 | +1.646 to +7.769 |
| EdNet | Transfer | +1.628 to +7.336 | +1.900 to +8.023 |
| EdNet | Restricted | +1.355 to +7.063 | +1.646 to +7.769 |

On NIPS34 all nine fixed slot combinations per contrast retain the sign of that configuration's marginal gap under each scorer. The same-command replacement readings for transfer and restricted settings retain those signs with the controls held fixed. On AS2009, the marginal ranges across slots cross zero against AKT in both primary and restricted settings under both scorers. The primary paired plain range against AKT also crosses zero there. On EdNet, all marginal slot ranges are positive. This analysis does not vary the search itself or resample a training population.

## What was compared

* The IJCAI 2025 article, Table 2, supplies the targets. Its experimental section reports Bayesian tuning across methods. A context length of 200 does not determine the evaluator. A collaborator reply in pyKT issue 272 identifies `window_testauc`. The source record in `supplement/posthoc/sources.json` identifies that reply and the search-space evidence. That attribution does not prove the event mapping or the exact published training and scoring code.
* **Primary** used fold-zero validation over learning rates 0.001, 0.0001 and 0.00001 crossed with dropout 0.05, 0.1, 0.2 and 0.3. The selected dropout on AS2009 and NIPS34 was 0.05, below the reported grid. EdNet used 0.1. The local width was 256, also above the reported maximum of 128. The original absolute-score rule uses window AUC. The registered gain rule uses plain AUC and reports an unpaired window point.
* **Transfer** uses the ten model parameters, first seed and batch size from each dataset and fold of the released `Parameter` file at revision `2499805`, with two additional seed slots. Its batch size was 64. Width was 64 on all NIPS34 folds, 256 on all AS2009 folds and 64 or 256 on EdNet. The transfer changed several settings at once. It did not reconstruct the original training or search. The source identity is the archived release extraction record, checked against the realized local parameters.
* **Restricted** used learning rates 0.001, 0.002 and 0.0001 in that order, each crossed with dropout 0.1 through 0.5 in steps of 0.1. The selection rule maximizes fold-zero validation AUC at seed 3407, with earlier order resolving ties. Selection was restricted to these two dimensions. Other settings retained the local defaults including width 256 and batch size 256. We checked the selected configurations and reuse map without reopening withheld validation scores. No test score was used to select a configuration here.
* **Controls** used pyKT defaults with first seeds 3407 for QIKT and AKT and 42 for simpleKT. Subsequent slots were 1 and 2 for every arm. Only the seed varied deliberately within the control conditions. The default check covers recorded numerical arguments and the embedding type at the identified driver versions. It cannot establish equal search effort. There is no test-based choice of a winning configuration in this supplement.

## Event and uncertainty checks

A key is the learner and original within-learner question position. We checked question identity and response against the canonical sequence. Question outputs use selected positions after the first input. Late fusion uses the original row and file-wide question index. Each input mask was mapped to the same question order. A repeated question at another position is another event. Duplicate keys and label conflicts invalidate pairing. All 180 admitted plain vectors met the original 0.0002 AUC tolerance. The 60 rescore files also passed the historical structural and quantized-content check. The initial CPU-only evidence failed for the 30 QIKT files. The accepted historical evidence combines a device-matched QIKT record with the CPU DenoiseKT record. That check omits ambiguous score bins and does not certify exact floating-point identity.

On NIPS34 the primary question stream had 270970 plain events and the late-fusion stream had 270947. Their intersection loses 857 and 834 events respectively. The two window input routes agree on 271833 candidate events with matching labels. Their counterparts on AS2009 and EdNet agree on 52378 and 133037. All plain candidate keys are consistent with the saved plain vectors. Archived window vectors were unavailable. For question models the historical prediction call passed a path into the relation slot of the evaluation function. The wrapper also discarded window text outputs. Plain scores for the alternative configurations lack verified event vectors except for the EdNet reuse. The external adjacency generator and mapping for DenoiseKT remain unverified, so no new checkpoint replay was attempted. Input masks alone cannot certify the actual scored events or supply a paired window interval.

For each of 2000 draws we resample the full original roster with replacement and share learner multiplicities across fits and arms within a dataset. We use the historical seed 2027 and dataset substream implemented in `paired.py`. Within each fold we average the three weighted AUCs on each side, subtract, then average the five differences. Score ties receive half weight. The 2.5th and 97.5th percentiles use finite draws only. No redraw replaces a one-class sample. The roster sizes are 983, 770 and 937 for NIPS34, AS2009 and EdNet. Denominators, retained learners and both signs are explicit in the tables.

The empirical two-sided tail doubles the smaller non-strict crossing proportion, capped at one. The original nine comparisons alone carry their historical Holm values. With zero crossings out of 2000, the two-sided 95% Clopper–Pearson upper endpoint for that individual crossing probability is about 0.001843. These bounds describe Monte Carlo precision for each tail. They are neither simultaneous intervals nor new decisions. The all-model intersection is a separate post hoc check without a new multiple-testing claim.

## Files and interpretation

| File | Scope |
|---|---|
| `coverage.csv`, `settings.csv`, `defaults.csv` | Fit counts, availability and reuse, ten DenoiseKT parameters by fold, and driver defaults against actual parameters. The seed default is compared only at the first slot. |
| `fit_scores.csv` | Fold and slot aggregates on the 0–1 scale. The historical primary plain score used saved predictions for slot zero. The parallel record-only reading uses the actual logged score field for every slot. Their largest marginal difference is under 0.00000009 points. Both readings are retained. |
| `reference.csv`, `contrasts.csv` | Published targets, historical bands, previous and record-only differences, observed changes and availability for all 54 combinations. Plain and window scores come from the question AUC fields in HOLDER.md. |
| `sensitivity.csv`, `repeats.csv` | All nine fixed slot pairs, additional-slot mean, and each omitted fold. A slot pair fixes one slot per arm across folds. Repeat coverage is 15/15 per transfer dataset and 14/15, 15/15 and 0/15 for restricted AS2009, NIPS34 and EdNet. Repeat means and band margins use 0–1 units. Replacement contrasts keep the original controls. Cases retain the historical band classifications. Zero replacements supply no repeat evidence. |
| `masks.csv`, `support.csv` | Counts before and after folding concept rows into questions, class balance, overlap with saved plain keys, scorer-specific and cross-scorer intersections. Window counts derive from inputs only. |
| `paired.csv`, `common.csv` | Pair-specific replay and all-model intersection. New gains, intervals and slot summaries are in points. The fields le and ge count draws at or below and at or above zero. Tail bounds are per-tail probabilities. Missing estimates remain NA. |
| `conditional_bounds.csv` | Descriptive bounds under explicit assumptions about supports. The same-scorer target is the two-arm intersection. The cross-scorer target additionally intersects the other scorer's keys. |
| `derive.py`, `paired.py`, `weighted.cpp`, `check.py` | Aggregate reconstruction, private-input checks and bootstrap, optional rank acceleration, and the offline test. `SHA256SUMS` covers all other regular files in this directory. |

For the bounds, assume a fit scored exactly the stated support and its recorded AUC is exact. For missing alternative plain vectors, assume the same keys and labels as the observed primary route. For window scores, assume the input masks exactly describe the scored events. If the subset contains fraction f of the full positive–negative pairs, a full AUC A constrains subset AUC to [max(0,1+(A−1)/f), min(1,A/f)]. All other pairs contribute between zero and one. Average endpoints over fits and subtract opposite endpoints between arms. Equal supports can collapse this conditional bound to a marginal point. This gives no information about the paired sampling covariance. For example, on NIPS34 the transferred window gap against AKT is +0.178 points, yet its conditional range on the joint plain/window subset is −1.101 to +1.462. Without verified support or these assumptions, a defined difference has only the logical range −100 to +100 points. If the intersection lacks a class, AUC is undefined.
