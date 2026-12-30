# Details moved from the paper

The paper summarises the points below. This file keeps the longer text of the version of 20 December 2026, almost word for word: macros are
replaced by their values and citations are left out. Section and table numbers inside the quoted text are those of that version. Its
table rows, labels and Holm bounds are in `tests/expected/manuscript_tables.tex` and are rebuilt by `scripts/make_tables.py`; the
captions are at the end of this file. Codes such as G1R are listed in `ARCHIVE.md`.

The text moved here on 22 December 2026. No registered output, decision or number changed.

1. [KeenKT: scoring, recipes, training loop and retuning](#1-keenkt-scoring-recipes-training-loop-and-retuning) (now Section 3, Appendix C)
2. [KeenKT: paths, numerical checks and training variation](#2-keenkt-paths-numerical-checks-and-training-variation) (now Section 5.2 and Appendix C)
3. [FINER: settings](#3-finer-settings) (now Section 3)
4. [FINER: exposure counts, scoring rows, guard and port](#4-finer-exposure-counts-scoring-rows-guard-and-port) (now Section 5.2)
5. [DenoiseKT: configurations and NIPS34 margins](#5-denoisekt-configurations-and-nips34-margins) (now Sections 3 and 5.1, Appendix C)
6. [IR anchors: settings and first reading](#6-ir-anchors-settings-and-first-reading) (now Sections 3 and 5.1)
7. [Environment](#7-environment) (now Section 3)
8. [Score bands and run variation](#8-score-bands-and-run-variation) (now Section 5.1)
9. [Prefix audit: rules, sampling and faults](#9-prefix-audit-rules-sampling-and-faults) (now Section 4, Appendix A)
10. [Prefix audit: results](#10-prefix-audit-results) (now Section 5.3)
11. [Scoring units](#11-scoring-units) (now Section 5.4)
12. [Seed SD, learner bootstrap and simulation bounds](#12-seed-sd-learner-bootstrap-and-simulation-bounds) (now Appendix A)
13. [Reruns, rerun cases and vector checks](#13-reruns-rerun-cases-and-vector-checks) (now Appendices A and B)
14. [Order of readings and amendments](#14-order-of-readings-and-amendments) (now Appendix B)
15. [Comparability](#15-comparability) (now Appendix C)
16. [Captions of the archived tables](#16-captions-of-the-archived-tables)

## 1. KeenKT: scoring, recipes, training loop and retuning

Full-input scoring scores up to 128 rows together. Zeroed-input scoring expands a single row into copies, one per scored position; at the same weights, it keeps the current question and KC, zeros the current answer and all later questions, KCs and answers, and updates masks. The length and mean denominator stay fixed, but zero replacements can still change the gate. A separate matched-layout probe flips only the current answer. The gate-only repair replaces the whole-row mean by a cumulative mean through the current position. The joint repair also zeros the first output of strictly past attention, following AKT. Without an admissible key, the released routines ignore the padding switch and assign uniform attention over the sequence. The input-edit effect, full-input minus zeroed-input AUC, therefore combines input and layout changes. The retraining effect instead compares the original with the jointly repaired model across separately trained pipelines.

The release-based recipe adapts the released code, the paper-informed recipe uses settings informed by the paper, and an extended release preset covers Algebra, Bridge and NIPS34 (G1R, G1P and G1X in the tables and supplement). The two main recipes select rates from {10^−2,10^−3,10^−4} per version and dataset by fold-0 validation AUC at seed 42. Evaluation uses seeds 42, 1 and 2, retaining that fit. Both use double-precision binary cross-entropy on selected slots. We checked our training loop against the patched release on validation data (Appendix C). The earlier budgets (first two rows of Table 3) substituted KCs for missing question IDs and disabled contrastive learning, also removing diffusion.

At launcher rate 10^−4 and seed 3407, both drivers chose epochs 127 and 121 over 137 and 131 epochs on AS2009 (default) and AS2015, respectively. Validation AUC differed by at most 8.7×10^−9 (unit scale). Neither run provides a default test score. In the latter dataset's G1R grid, switching from the launcher rate to 10^−3 raised original validation AUC from 85.68 to 94.17 and lowered repaired AUC from 72.62 to 72.52 (`supplement/keenproof/selection.csv`). G1R originals and the AS2009 repair selected 10^−3, the AS2015 repair 10^−4 and all G1P arms 10^−3.

G1R scales contrastive and diffusion weights 0.02 and 0.08 by 0.02 to 0.0004 and 0.0016. G1P uses 0.04 and 0.15 directly, width and batch size 128, and AS2009 noise 0.20 on AS2015. Both omit difficulty there.

For retuning we used fold 0, seed 42 for repaired KeenKT and 3407 for AKT. KeenKT crossed the two width/hidden-width/dropout profiles 256/512/0.2 and 128/256/0.3 with {10^−2,10^−3,10^−4}. Both datasets selected the first profile, at 10^−3 and 10^−4. AKT used {10^−2,3×10^−3,10^−3,3×10^−4,10^−4,3×10^−5} and selected 10^−4 and 3×10^−5. Pairing retuned KeenKT with default AKT, then G1R repair with retuned AKT, gives −0.56, −0.57 points on AS2009 and −0.64, −0.60 on AS2015. See `supplement/comparability.md`.

## 2. KeenKT: paths, numerical checks and training variation

The whole-row gate and the first attention row both admit later information. The gate-only repair still triggers checks (a) and (b) in all six initialisation conditions on both datasets. Under the initial budget, gate-only and joint AUCs were 78.78 and 78.78 on AS2009 and 72.06 and 72.02 on AS2015, and flipping the current answer after the gate-only repair moved predicted probabilities by up to 0.031 on AS2009 and 0.027 on AS2015.

For the release-based recipe, the original activated (a), (b), (d) and (e) in 15/15 validation runs per dataset. The joint repair activated none, with (c) responsive. Its input-edit effects of 3.85 and 40.86 points measure joint input and layout sensitivity. Both meet the registered “reads future answers” criterion, but neither isolates future answers.

The retraining effect, original minus jointly repaired AUC across separate fits, was 2.27 and 20.56 points (seed-specific five-fold means 2.09–2.44 and 19.60–21.41). AS2015 selected a lower rate after repair; with a different recipe, the paper-informed recipe gave 16.17 points at a common 10^−3 (Table 3). Neither repair's effect is isolated. KC margins over AKT shifted from +1.69 and +19.92 (published +1.32 and +9.32) to −0.57 and −0.64. On AS2009, question rankings from pre-answer histories remain open, and the paper-informed recipe and the extended preset lack AKT comparisons.

All 15 jointly repaired release-based fits per dataset met the isolated current-answer criterion (maximum absolute probability change below 10^−6). In the registered descriptive check, which also changes the batch layout, 0 of 15 fits per dataset stayed below that threshold, with peak changes of 1.71×10^−5 and 2.04×10^−5 and post hoc per-fit AUC shifts of at most 2.55×10^−6 and 2.10×10^−5 points. These differences are consistent with floating-point arithmetic under a changed layout: on AS2009, 11/645 final slots whose input was unchanged also crossed it (post hoc).

Before repair, single-seed margins over AKT spanned +1.15 to +2.48 and +18.91 to +20.82 points on AS2009 and AS2015. Post hoc, all 5 AS2009 fold means of jointly repaired KeenKT minus default AKT were negative, omitting one fold at a time gave −0.65 to −0.53 points, and across the nine seed pairs, which combine three seeds per arm, the repaired AS2009 margin ranged from −1.18 to +0.28; all 3 positive margins used AKT seed 2.

After the initial comparison, we retuned both arms on validation data alone (6 settings and one seed each, Appendix C). On AS2009, the repaired model scored below default AKT (−0.57 [−0.76, −0.38] points) and remained below after retuning (−0.56 [−0.76, −0.36]). On AS2015 the corresponding gaps were −0.64 [−0.75, −0.53] and −0.60 [−0.72, −0.49]. The retune reused 15/15 AS2009 and 0/15 AS2015 AKT fits. Single-seed ranges were −1.11 to +0.25 and −0.64 to −0.56. The learner intervals condition on these selections.

## 3. FINER: settings

FINER retrieves performance trends from a trie of item–answer sequences. The paper describes a trie over all students, whereas the release builds it from training rows, which allows self-retrieval during training. In Table I, Assist09 AUC is 83.23 for FINER and 75.49 for DKT, an arithmetic difference of +7.74 points. CaRe-KT's 79.31 uses another split. The bundled AS2009 data contain 4,151 learners, 110 skill IDs and 325,637 records; five training/validation folds share one test file. On the bundle we used Adam, batches of 32, weight decay 5×10^−5 and 25 epochs. The README rate of 0.01 exceeds the paper's 0.005 maximum. The paper reports 60/20/20% allocations per fold and 5 seeds, but the memberships are unknown. Our AS2009 and AS2017 port uses pyKT question IDs, Adagrad and batches of 128.

We compare reuse with its removal, called shortcut-free in the records, each with and without out-of-fold (OOF) lookup. OOF excludes the held-out training learners from each trie, changing both self-inclusion and size. Validation and test use the full training trie. DKT uses the bundled pipeline. All FINER arms share a padding guard for zero total frequency, which assigns unit weight to the first entry. This selects the padding index in the log-frequency embedding and leaves both lookup probabilities at zero. No unmodified comparison establishes the guard's effect. Bundled scoring includes position zero and drops the last incomplete batch.

## 4. FINER: exposure counts, scoring rows, guard and port

The released branch reuses a retrieved trend on the third identical item–answer code in succession. Hence, if three successive skill IDs coincide and the first two answers agree, the current answer decides whether to reuse. On bundled AS2009, 28,188 of 101,419 test positions are exposed (27.79%) and 20,698 trigger reuse (20.41% overall, 73.43% of exposures). Flipping the current answer, with rows regrouped into probe batches, changed predictions by more than 10^−6 at 99.97% of exposed positions on average and at no unexposed position, although every position was regrouped in the same way (`frozen_outputs/p2_stats3/g2/result.json`).

Post hoc, the native scoring retains 1,472 of 1,481 rows per fit, whereas the probe covers all rows. The gaps are 8.629 points on scored batches, 8.632 on all rows and 8.700 excluding position zero on all rows. Across splits and repeated fits, the guard handles 872,544 of 19,538,220 trend entries with reuse (4.466%) and 834,249 without (4.270%). Split counts and exact position keys are absent from the summaries.

On bundled AS2009, removing reuse reduces the margin over DKT from +8.44 to −0.19 points (within 3 DKT seed SDs). With the configuration in FINER's code, the original scored 8.61 points above the shortcut-free version (five folds, one seed, descriptive). CaRe-KT does not identify its repair. Retraining bundled fold 1, seed 1 with the public adapter gave a reuse-minus-removal gap of 8.515 AUC points (paired 95% sequence interval 7.953 to 9.099), against 8.535 in the archived run (post hoc). Its scoring paths differed by at most 1.19×10^−7 within a call and 5.04×10^−6 across calls in predicted probability; native metrics were recovered exactly and no classification at 0.5 changed.

Cross-fitting raises AUC without reuse from 80.77 to 81.19 on the bundle and from 66.25 to 77.09 in the AS2017 port. Neither component therefore shows the decline required by the registered trie hypothesis, although cross-fitting also changes trie size. On AS2009 the port scores 55.19 with reuse and 55.17 without, close to the chance level of 50 AUC points, and cross-fitting raises the latter to 72.40; the trie verdict does not depend on this cell, since the bundled component already rises. In the port, same-question triples account for 34.3% of AS2017 positions (60,646/176,717) and none on AS2009 (0/51,398). Holding OOF construction fixed, the gap is 12.74 points on AS2017 (67.8 seed SDs) and 9.12 on bundled AS2009 (descriptive). Both KeenKT paths and FINER's reuse therefore reach the answer: after both repairs and separate rate selection, KeenKT's concept-row margins over AKT were −0.57 and −0.64, and FINER without reuse was within 3 DKT seed SDs of DKT.

## 5. DenoiseKT: configurations and NIPS34 margins

DenoiseKT reports question AUCs of 78.98, 80.46 and 73.53 on AS2009, NIPS34 and EdNet. The study describes Bayesian tuning for every method, including QIKT, AKT and simpleKT. We tuned DenoiseKT alone, against default comparators, so our comparison checks directions under these settings and cannot adjudicate the published rankings. A pyKT collaborator's reply in issue #272 supports window AUC, although a context length of 200 alone cannot identify the scorer. The absolute labels use window AUC and the paired gain labels plain AUC, and we keep window point estimates separate from paired intervals on plain scores. QIKT and DenoiseKT score questions directly, whereas AKT and simpleKT use late means. We selected learning rate and dropout by fold-0 validation AUC at seed 3407 from {10^−3,10^−4,10^−5} crossed with {0.05,0.1,0.2,0.3}, choosing (10^−4,0.05),(10^−3,0.05),(10^−4,0.1) for AS2009, NIPS34 and EdNet. The first two dropouts lie below the published minimum of 0.1. Two further configurations, a restricted rate–dropout grid (B) and transferred released fold settings (D), are described in Appendix C. We could not verify the question–concept tensor inputs, split or mapping. We neither repeated the published search nor chose a configuration by test score.

The DenoiseKT check is bounded by design. We tuned only DenoiseKT on validation data, which may have favoured it in the 6 positive comparisons; all 3 NIPS34 differences were negative despite that opportunity. The tuning effect on test scores is unknown.
On NIPS34 the paired plain gaps against all three baselines are negative (Table 2); under the transferred settings the unpaired gaps turn positive (post hoc; other supports in Appendix C). The NIPS34 direction therefore depends on configuration; these margins establish neither a paired reversal nor a ranking against tuned baselines.

The DenoiseKT primary grid and the restricted rate–dropout grid (B) both used width and batch size 256 (published maximum width 128). B reused 1 earlier AS2009 fit and all 15 primary EdNet fits. `supplement/denoise/` lists B's grid, D's fold settings, seeds and comparator defaults.

On NIPS34 the primary plain gaps against QIKT, AKT and simpleKT were −0.164, −0.130, −0.126 points on pairwise support. Post hoc, all three remained negative on 270,113 shared events, and omitting one fold at a time gave [−0.154, −0.118] points against AKT. On NIPS34, both scorers gave negative marginal gaps against all three defaults for primary and restricted settings but positive gaps for transferred settings (post hoc, unpaired, each scorer's events). Post hoc DenoiseKT means in dataset order are 78.94, 80.41, 73.44 (window) and 78.71, 80.18, 73.09 (plain) with release seeds, 78.91, 80.39, 73.43 and 78.69, 80.15, 73.07 including extra seeds. The AS2009 primary paired plain gain over AKT spanned −0.13 to +1.59 points across seed pairs (post hoc; vector checks and missing pairs in Appendix B).

## 6. IR anchors: settings and first reading

sparseKT reports gains of its soft and top-K variants over SAKT on AS2015 and NIPS34, and AT-DKT reports gains over DKT on Algebra 2005, Bridge 2006 and NIPS34. All anchors use defaults, three seeds per fold and question-level late means. The KC serves as the question on AS2015. We average the sparseKT soft (ratio 0.8) and top-K (K=5) gains over SAKT. For AT-DKT we used the pyKT question and concept inputs with the pyKT cache loader, a device-transfer shim and both auxiliary tasks, all three loss weights 0.5 and start index 50. A fixture verified nonzero auxiliary terms and their weighted removal. The original input reconstruction and scorer are unverified. We did not repeat the paper's per-fold Bayesian search.

The first reading matched four directions; an argument error left AS2015 sparseKT without KC prediction files, and the registered erratum reread gave +1.38 [1.21,1.56] points against SAKT, compared with +3.26 in the conference paper and +0.97 in the preprint. All conference IR scores miss their bands. The AS2015 shifts for soft and top-K (−1.97, −3.08) exceed SAKT's (−0.65) in magnitude. Even against the preprint, the AS2015 top-K difference of −0.101 exceeds the half-width of 0.079 in magnitude. Default fits cannot isolate tuning effects.

## 7. Environment

Training used Python 3.12.16, PyTorch 2.11.0, CUDA 12.8, cuDNN 91900 and pyKT 0.0.38. We patched device handling and pandas strings in four files at ccbaf37b. We disabled cuDNN benchmarking. Including failures, 2,154 GPU attempts took 885.2 task hours in total (see `results/environment.csv`).

## 8. Score bands and run variation

Table 1 groups 8 local band checks by 6 targets; both KeenKT targets occur twice, once for each main recipe. Only the release-based recipe on AS2009 falls inside, with the published unit unresolved; 7 bands exclude the reference, including the release-based recipe on AS2015 and the paper-informed recipe on both datasets. Post hoc, fixed tolerances of 0.1, 0.5 and 1.0 points admit 1, 4 and 5 of 8, respectively (Table 1, bottom).

FINER's Table I and Table IV (100%) give 83.23, but its scalability text gives 89.49. We retain Table I. Our band [89.26, 89.54] excludes the Table I target but includes the prose value (post hoc, discrepancy unresolved). The DKT subtraction is descriptive, and we did not assess the reported 20.82% relative error reduction against QIKT.

No available replacement changed a registered label. Window checks of the transferred settings on NIPS34 and EdNet had sensitive margins, and the KeenKT–AKT rerun coverage was 25/30 fits per contrast and dataset (Appendix B, `supplement/crosscheck/`). KeenKT's AS2015 target of 82.14 lies outside the observed 84.48–95.28 range over 30 executions. On AS2009, 86.06 lies inside 85.53–86.62. Spearman correlations between full-input AUC and the input-edit effect are 0.769 on AS2009 and 0.935 on AS2015. The two quantities share full-input AUC and include repeat pairs, so they cannot identify a cause. DenoiseKT's published minus local plain gain spans −0.53 to 1.13 points. Directions thus mostly reproduced; published scores mostly did not.

## 9. Prefix audit: rules, sampling and faults

We compare predictions at a cut u before and after each edit below. A constant predictor fails the history control (c), which must change the prediction. Later IDs can reveal an outcome if it determines the next question.

Across six conditions, (c) must respond strictly above 10^−6 and every other prefix maximum must stay below 10^−6. Execution failure, unresponsive controls and missing measurements are reported separately. In the batch check (f) we restore the reversed outputs, change odd rows while measuring even rows, and isolate the first two rows together. We flag max |Δp|≥10^−5 and separately >10^−4. Neither flag affects prefix passing.

At initialisation in evaluation mode we sample 20 test batches of 16 sequences on AS2009 and NIPS34. Each row of length L≥6 receives three random cuts in 2,…,L-3 (zero-based). The registered test omits boundaries and changes only strictly positive future IDs. Validity masks need not equal scoring masks. Three seeds each run in two modes, as built and with zero-initialised parameters randomised (six conditions), exposing otherwise inactive difficulty paths in 20 model files.

We inject label, next-step, future-mean, sequence-mean and table-side signals into logits, and a separate indexing fault shifts predictions by one step regardless of strength. We use AKT, simpleKT, sparseKT, DKT, SAKT, DTransformer, IEKT and QIKT on both datasets. Known-path controls shift AKT and simpleKT attention, make DKT bidirectional or retain one or both KeenKT paths. The KeenKT control uses a 2-block hybrid with question embeddings and augmentation off, whereas the release-based recipe uses 4 blocks, stochastic embeddings and augmentation.

Cached features can already contain the answer, so we compare cached and recomputed FINER trends. GKT uses test concept order without labels. DIMKT holds difficulty fixed for the main ID edit but recomputes it for native validation. We cannot isolate the effects of these static inputs.

For the injected faults, clean (a) and (b) must pass with responsive (c), and the injection must move (a) or (b) by at least 10^−6. Only strengths 1, 10^−2 and 10^−4 count, although we also report 10^−6; the indexing fault ignores these settings. Of the registered passes N_G4, N_val also requires readout validation by current-question sentinel and shifted-answer injection, N_up also matching upstream assets, and N_nat further native row edits including the last position of full and padded rows. Effective coverage requires a changed input for every claimed check. The current-answer counts overlap, and the archive lists 0 early-position witnesses (replayable current-answer changes at early positions) among implementations on both pass lists. The repaired KeenKT comparison requires equal learning-rate grids and selection rules. The paper-informed recipe has separate registered labels, and D, B and the IR anchors' absolute scores receive descriptive band checks only.

Post hoc, in synthetic inputs, flipping the last answer changed 16/16 entries at early positions of the augmented views KeenKT builds for training, and changing only these views moved 0/406 inference outputs across threshold; training effects remain open.

## 10. Prefix audit: results

The routes in RQ2 were tested model by model, so we ask whether a generic prefix audit would find them, and apply it to 32 pyKT implementations, ten of them from IR, web and data-mining venues. Under the registered plan, an audit of trained weights becomes mandatory only if a known-path control misses. All 12/12 controls fired on valid outputs at initialisation (6 variants on two datasets), so trained weights were not audited, and training could hide a path. Coverage at scored positions in those runs is unknown.

On the injected faults, strengths of 10^−4 and above are detected except for the cached table (Table 5). The off-by-one case repeats 16 settings and cannot measure sensitivity to strength. No scaled fault is detected at 10^−6. Opposite logit shifts of that size differ in probability by at most 5×10^−7. A post hoc synthetic sweep first detects label and next-step faults at 2×10^−6, future mean and a scaled indexing fault at 10^−5, and sequence mean at 3×10^−5.

On each dataset, 27 of 32 implementations passed native checks. Of the 30 that passed the registered rule with a validated readout, three used placeholder assets (hcgKT, cgmKT) or an unverified asset (DenoiseKT); the remaining 27 had verified upstream assets and effective coverage of 27, and 26 of them, all but DIMKT, pass with the same edit implementation (post hoc). Current-answer tests covered 27 single-KC implementations, 3 with multiple KCs in one slot and 24 with expanded first slots (Appendix A). We could not build cdfKT or run five text-dependent models.

At fixed weights, each single KeenKT repair still triggered checks in the sampled batches when we flipped all copies of the target answer. Across 64 model–dataset pairs, 7 reached 10^−5 and 5 exceeded 10^−4 in batch checks (192 maxima). A synthetic check of KeenKT's training views is in Appendix A. Both FINER modes used the same AS2017 cuts for (b). All eight adapter cells matched expectations. AS2009 had no port exposures.

Nine of the ten implementations from IR, web and data-mining venues pass the audit; pyKT's SKVMN, which fails only (d) and (e), is the exception. In a diagnostic run, copying a tensor before an in-place write reduces changes of up to 0.063 to zero, but the cause remains unconfirmed, and we did not test original SKVMN code. ATKT fails (a), (b), (d) and (e), while ATKTfix passes. The audit thus detected the internal controls, including both KeenKT paths, but not the cached table.

The hcgKT and cgmKT graph placeholders contain no answers. These checks cannot establish how the models would respond with the upstream graphs (`results/audit/structures.md`).

## 11. Scoring units

An implementation that passes the prefix audit can still receive the answer through sibling rows. Siblings account for 56.0% of KC test positions on EdNet, 30.9% on Algebra 2005, 15.6% on AS2009, 1.2% on NIPS34 and 0.4% on Bridge 2006. We rescore single-seed checkpoints of AKT, simpleKT, sparseKT and DTransformer. We require the all-position AUC to match the recorded fold score within 2×10^−4.

On EdNet, KC AUC exceeds question AUC by 26.61–28.31 points (93.85–94.32 against 65.78–67.71). Excluding siblings from scoring leaves 4.38–5.23 points. The original gaps are 10.31–11.13 on Algebra 2005, 5.63–6.76 on AS2009, 0.24–0.53 on NIPS34 and at most 0.10 on Bridge 2006. Excluding siblings leaves at most 1.5 points on these datasets. Siblings alone yield 99.0–100.0 on AS2009, Algebra and EdNet (Table 6).

Also removing siblings from the input changes padding and history length. EdNet scores fall to 62.85–68.83 (combined intervention, no replacement check). On AS2009, scoring first KCs leaves release-based KeenKT ahead of AKT by 2.52 [2.22, 2.85] points and the joint repair behind by 0.70 [0.45, 0.97] (descriptive).

On matched attempts, EdNet KC–question gaps were 26.49–28.21 points and the Algebra AKT–sparseKT margin changed sign after late fusion with fixed pre-answer histories (final interval spans zero, post hoc, one seed per model). The concept–question gap is largest where siblings are most frequent, and most of it disappears once siblings are excluded from scoring.

## 12. Seed SD, learner bootstrap and simulation bounds

Seed SD is the square root of the mean within-fold sample variance across seeds. The local band is the mean of the fold means ±2 seed SDs. It measures training variation conditional on these folds. Each absolute check uses its own local fits. The three-SD rules use full-input KeenKT for A−B, FINER without reuse for the trie test, DKT for the DKT comparison, and removal with OOF for the AS2017 cost. DenoiseKT's primary seed SDs span 0.045–0.093 points across datasets and scorers.

Each of 2000 draws samples learners with replacement from the complete test roster. Each learner's multiplicity weights all their events in both arms and every fit. Learners with more observed responses contribute more positive–negative pairs. We compute event AUC with half credit for ties, average within fold and arm across seeds, then average paired fold differences. Intervals condition on these fitted models. Single-seed checks hold one seed per arm across folds. For KeenKT versus AKT, 770 and 3,818 learners supply 61,904 and 134,592 common KC positions, respectively. Across Table 2, 114 to 3,818 learners contribute per contrast. We reuse the test roster across folds.

Labels use linearly interpolated, unadjusted 95% percentile intervals excluding one-class draws. We double the smaller nonpositive or nonnegative fraction, cap at one and apply within-family Holm adjustment. With no draw in the smaller tail, the one-sided 95% upper limit is 1−0.05^1/2000≈0.00150. Doubling before rounding gives a marginal simulation bound below 0.003 per comparison. The displayed bound multiplies by at most the family size; this multiplier gives neither simultaneous coverage nor exact probabilities.

## 13. Reruns, rerun cases and vector checks

Same-command, same-seed reruns flag label changes and sensitive margins (case definitions in Appendix B). Earlier same-seed AS2015 differences motivated three deterministic rerun pairs. Of these, three matched bitwise in selected model state and at recorded precision in epoch losses and validation AUC; none differed and none remained unverified. The earlier differences remain unexplained (`results/rerun/rsd/`).

Each available fit is replaced once. No coverage or a missing verdict gives case 4; otherwise, a changed label gives case 1. For unchanged labels, use case 2 if |m|≤2|m'−m| for original and replacement margins m,m', case 3 otherwise (status only if undefined). Partial coverage alone determines no case. Primary DenoiseKT and IR gains, early KeenKT budgets, audit and controls lack registered replacements.

CPU checks failed for 30 QIKT files. Device-matched QIKT and CPU DenoiseKT checks admitted all 180 plain vectors (registered tolerance 0.0002 AUC). Window vectors were missing for 270 arm–fit slots. Among 54 comparisons, 9 had direct pairs, 3 reused EdNet fits and 42 lacked pairs (post hoc).

Replacements, G3 status and costs are in `supplement/crosscheck/`, `results/rerun/` and the `g3/result.json` files.

## 14. Order of readings and amendments

The chronology in `supplement/chronology.md` distinguishes file access, numerical exposure, human inspection and designated analysis. On 10 December 2026 (US Eastern), the window draft (17:14) followed plain results. At 18:22, means, seed SDs and scaled gaps from 10 window runs per dataset (seeds 1 and 2) preceded the 20:22 rule. This partial exposure precludes a claim of a fully prospective rule. From 13 December, the registry lists DigiCert RFC 3161 and OpenTimestamps records by digest; the receipts are not included. The designated analysis followed on 11 December. D and B followed primary results.

FINER logs already showed 0.89–0.90 AUC. Before the trie rule was recorded, the port had shown that cross-fitting raises AUC without reuse, so the two-part trie hypothesis could no longer be met while the bundled part was pending; we treat it as a diagnostic. The accounts give 18:15 for the port reading and 18:22 for the report. Software parsed 53 audit files without extracting AUC. First human access is often unknown. Early evidence relies on file times. There was no public registration.

The sparseKT erratum followed the incomplete reading and preceded rescoring. Correction 1E-S8-1 followed the 04:54:52 reading of the DKT comparison. On 13 December the scripted DenoiseKT gain reading stopped at a key check before any estimate and resumed after a dated amendment the same morning (`supplement/chronology.md`). First human inspection is unknown.

## 15. Comparability

Beyond Section 3: KeenKT's conference paper and preprint agree on both targets, and on AS2015 the KC also supplies the question ID; FINER's port uses pyKT splits, with no learner map from either split to the published evaluation; DenoiseKT's transferred settings do not establish the published window membership or baseline budgets; sparseKT's conference and preprint targets differ, and its search procedure and scoring unit remain unverified; AT-DKT's conference and preprint gains agree.

## 16. Captions of the archived tables

**Table 1.** Local seed bands, in AUC points. R and NR: reproduced and not reproduced under the named configuration. †: published scorer or corpus source unverified, so no row verifies the publication protocol. Gap is published minus local in seed SDs. Baselines list band hits. Rerun: = label and margin stable on a same-seed rerun, =^2 label unchanged with a sensitive margin, n/c no check (Appendix B). G1R and G1P are the release-based and paper-informed recipes; D and B are DenoiseKT's transferred settings and restricted grid. CL off also drops diffusion. Bottom, post hoc comparison by published target: h and w are half and full band widths, Δ local minus published, |Δ| absolute error.

**Table 2.** Local paired plain gains in AUC points with unadjusted 95% learner intervals. DR and OD: direction reproduced and opposite direction. Holm families cover KeenKT with repairs (4), IR (5) and DenoiseKT (9). <0.03: no crossing or tie in the smaller tail of 2000 draws (bound in Appendix A). § sign varies by seed pairing; † published scorer or corpus source unverified; ‡ unverified training inputs. Rerun as in Table 1, with replaced KeenKT fits. The incomplete entry uses a Holm placeholder. IR references are conference (preprint) gains. Below left, descriptive sparseKT gains over SAKT by variant. Below right, unpaired NIPS34 DenoiseKT arm-mean differences on each scorer's support (post hoc).

**Table 3.** KeenKT interventions in AUC points with 95% learner intervals. Input edit (A−B): full-input minus zeroed-input scoring at fixed weights, measuring joint input and layout sensitivity; RF denotes the registered “reads future answers” criterion. Retrained (O−C): the original minus the separately trained joint repair. Holm families are separate by contrast and configuration, with two datasets each or three for the extended preset G1X (`results/keenkt/paths.csv`, rows 2–21). For every contrast with an interval, no draw of 2000 reached zero in the smaller tail (Holm p<0.03 within each family, Appendix A). *Seed-42 fold models (3 × 5 means 2.28, 1.81, 10.96, 5.70). Flip gives the range of run maxima. G1X gives local then published AUC and published minus local in SD.

**Table 4.** FINER AUC points (mean ± seed SD, 3 seeds × 5 folds). All local FINER arms share a padding guard. The port uses questions, the bundle skills. The last column gives differences from bundled DKT in points and DKT seed SDs. W3 means within 3 SDs. *Post hoc from archived cross-check fits (`crosscheck`).

**Table 5.** Random initialisation at length 200. Faults show detections per evaluable setting over eight backbones and three strengths. Off by one repeats 16 settings three times. Internal controls use six conditions each (KeenKT on AS2009 and AS2015). Pass counts are nested: N_G4 registered rule, N_val also validated readout, N_up also upstream assets, N_nat also native row edits (Appendix A). Native checks use two fold-0 validation batches at seed 0 in both modes, none for the other 4 conditions; strict-suffix evidence comes from one run. `results/audit/models.csv` gives individual outcomes. `posthoc/derived/batch.csv` adds both native indicators.

**Table 6.** AUC points across four models (5-fold means, single-seed checkpoints). No sib. excludes siblings from scoring. Dedup. also removes them from history. Lower panel covers the release-based KeenKT recipe and AKT, 3 × 5, descriptive.

## Moved on 28 December 2026

The paper was shortened and reordered on this date. No registered output, decision or table value changed. These statements were shortened or removed; all stay valid.

- Reruns: the 2,154 GPU attempts, failed ones included, took 885.2 task hours. Case definitions and coverage of the same-seed reruns are in `supplement/crosscheck/`.
- Order of access: FINER logs had already shown AUCs of 0.89 to 0.90 when the FINER rules were written. A correction of wording followed the reading of the FINER-DKT margin. AI reviews informed plan amendments and post hoc checks. We checked source digests, tested synthetic cases and compared derived statistics with frozen readings.
- Audit of trained weights: training could hide a path. The registered plan required an audit of trained weights only if a known-path control was missed, and none was.
- hcgKT and cgmKT: their placeholder graphs contain no answers, so their passes in the library audit do not cover the upstream graphs.
- Registered verdicts: Tables 2 to 4, 6, 7 and 11 of the paper hold them; Appendix A gives the rules and statistics and Appendix C the DenoiseKT grids.
- Score misses: the three larger ones, +5.98, +6.17 and +10.35 points, all occur in models with a confirmed path to the answer.
- Item types: FINER's paper calls the 110 item types questions. In the bundled data, which appear to hold the same types, they are skill identifiers.
- Anchors: the sparseKT preprint reports lower scores on ASSISTments 2015 than the conference paper, and our runs lie closer to the preprint. How AT-DKT's training inputs were built is open.
- Recommendation logs: scoring each row separately gives decisions with more components more weight, and averaging component scores also changes the ranking rule. The paper illustrates this for KT only.
- Source versions: the paper cites FINER by commit cdc5dc6684cec30cd1f531a5f8416be0b196c994. On 28 December 2026 we hashed the public repository at that commit, and its 23 files equal `frozen/finer_tree.sha256`. `FROZEN.json` was written before this check and describes the copy without a commit.
