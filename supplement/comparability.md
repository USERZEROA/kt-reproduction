# Publication targets and executed settings

This is a post hoc evidence review. The historical Tier 2 count defaulted to zero because the registered input for comparability was absent. The separate field review identified no fully verified original protocol. Neither finding resolves what the original authors would have obtained in our setting.

`comparability_posthoc.csv` keeps the registered cell ids and the previous descriptive classes. The `target_id` column groups repeated published targets. The eight absolute comparisons cover six targets. Sixteen further rows concern the direction of gains. An unavailable source field is recorded as unknown. A local comparison that would require additional experiments is described as unperformed. Our configuration keys refer to this study throughout.

## 1. KeenKT, FINER, DenoiseKT

|  | KeenKT | FINER | DenoiseKT |
|---|---|---|---|
| Published cell | AAAI-26 Table 2 (= arXiv v1) | arXiv 2508.08019, Table I | IJCAI'25, Table 2 |
| Code version | commit 911e4e46 | copy without commit id (README file time 9 December 2026); source-tree hash 26bd5a4d (`FROZEN.json`) | commit 2499805 |
| Primary run | G1R: 256/512, 4 blocks, batch 64, noise 0.3, weights 0.02/0.08 scaled again by 0.02 | README plus zero-frequency adaptation, Adam, lr 0.01, batch 32, 25 epochs | selected lr, dropout; batch 256 |
| Additional settings | G1P, paper-informed, 128/256, batch 128, noise 0.2, MSE 0.15 and NCE 0.04 | — | D transfers release settings, B restricts the search |
| Unit, metric | KC; full-input | skill ID, bundled test procedure | question; window, plain |
| Differences | our training loop (limited validation check); code vs paper: no κ, other attention form, temperature 1; test AUC needs code changes | port: Adagrad, batch 128 | dropout 0.05 off-grid on AS2009 and NIPS34 |

## 2. IR anchors

Our anchor runs use question-level late fusion; on AS2015 the KC id is the question.

|  | sparseKT | AT-DKT |
|---|---|---|
| Published cell | SIGIR '23, Table 1 (arXiv revision differs) | WWW '23, Table 2 (= arXiv) |
| Arms, data | soft, top-K, SAKT; AS2015, NIPS34 | AT-DKT, DKT; AL2005, BD2006, NIPS34 |
| Selection | pyKT defaults, no tuning (paper: search procedure not stated) | pyKT defaults, no tuning (paper: per-fold Bayesian search, Section 5.3) |

Per arm (registration: addendum 1f part 2, 10.3.3 and 1F-IRA-2):

| Arm | pyKT emb_type | Default seed | Runs |
|---|---|---|---|
| sparseKT top-K | qid_sparseattn, k_index 5 | 42 | 5 folds x seeds {42, 1, 2} |
| sparseKT soft | qid_accumulative_attn, sparse_ratio 0.8 | 42 | 5 folds x seeds {42, 1, 2} |
| SAKT | script default | 42 | 5 folds x seeds {42, 1, 2} |
| AT-DKT | qiddelxembhistranscembpredcurc (l1 = l2 = l3 = 0.5, start 50) | 3407 | 5 folds x seeds {3407, 1, 2} |
| DKT | script default | 42 | 5 folds x seeds {42, 1, 2} |

The conference papers supply the references. Both sparseKT versions appear in
`results/published_values.csv`. Neither source establishes the scoring unit.
In the archived Tables 1 and 2, † means published scorer or corpus source unverified.
In the archived Table 2, ‡ also flags unverified AT-DKT training inputs. The archived tables are those of
`tests/expected/manuscript_tables.tex`; the README maps them to the numbers of the paper. The pyKT learner test set is fixed.

## 3. Cell-by-cell mapping of the 24 registered cells

Published values and their sources: `results/published_values.csv` (the paper and table of each value are given there).
"Results" names the summary file and row that carry our value and the registered label.

| # | Cell | Published cell | Configuration we ran | Unit, metric | Results |
|---|---|---|---|---|---|
| 1 | KeenKT AUC, AS2009 (V1) | AAAI-26 Table 2 | G1R, original, lr 1e-3, 3 seeds x 5 folds | KC, full-input plain AUC | `results/keenkt/reproduction.csv` G1R assist2009 |
| 2 | KeenKT AUC, AS2015 (V2) | AAAI-26 Table 2 | G1R, original, lr 1e-3 | KC, full-input plain AUC | `results/keenkt/reproduction.csv` G1R assist2015 |
| 3 | KeenKT AUC, AS2009, paper-informed configuration (P1) | AAAI-26 Table 2 | G1P, original, lr 1e-3 | KC, full-input plain AUC | `results/keenkt/reproduction.csv` G1P assist2009 |
| 4 | KeenKT AUC, AS2015, paper-informed configuration (P2) | AAAI-26 Table 2 | G1P, original, lr 1e-3 | KC, full-input plain AUC | `results/keenkt/reproduction.csv` G1P assist2015 |
| 5 | FINER AUC 83.23 (V4) | arXiv 2508.08019 Table I | bundled replication, README settings plus zero-frequency adaptation, bundled folds and test file, 3 seeds x 5 folds | skill ID, released scorer with adapted trends | `results/finer/versions.csv` own official; `results/finer/labels.csv` |
| 6-8 | DenoiseKT AUC, AS2009 / NIPS34 / EdNet (V5-V7) | IJCAI'25 Table 2 | registered: lr and dropout selected on fold-0 validation, batch 256 | question, window AUC (primary), plain | `results/denoisekt/absolute.csv` registered |
| 9-10 | KeenKT minus AKT, AS2009 / AS2015 (GN1, GN2) | AAAI-26 Table 2 | G1R original vs pyKT-default AKT, common positions | KC, plain AUC | `results/keenkt/keenkt_minus_akt.csv` original |
| 11-19 | DenoiseKT minus QIKT / AKT / simpleKT on AS2009, NIPS34, EdNet | IJCAI'25 Table 2 | registered DenoiseKT vs pyKT-default baselines, same split and question unit, model-specific first seeds | question, plain AUC (window as point estimate) | `results/denoisekt/gains.csv` |
| 20-21 | sparseKT (mean of soft and top-K) minus SAKT, AS2015 / NIPS34 | SIGIR '23 Table 1 | part 2 above | KC = question on AS2015; question, late fusion on NIPS34 | `results/ir_anchors/gains.csv` (AS2015: erratum reread) |
| 22-24 | AT-DKT minus DKT, AL2005 / BD2006 / NIPS34 | WWW '23 Table 2 | part 2 above | question, late fusion | `results/ir_anchors/gains.csv` |

Selected learning rates (G1R): 1e-3 for both versions on AS2009; 1e-3 for the original and 1e-4 for the
gate and first-row fix on AS2015; seeds 42, 1, 2. G1P: 1e-3 in all four cells. DenoiseKT (registered):
lr 1e-4 / 1e-3 / 1e-4 and dropout 0.05 / 0.05 / 0.1 on AS2009 / NIPS34 / EdNet; the authors' released
parameter files use batch 64.


## 4. How to interpret the field review

The original post hoc classes are retained solely for traceability. There were no I rows, three II rows and 21 III rows. II marks the earlier assessment that D transferred a released configuration. This provides no verified rerun of the original evaluation. III includes unaddressed changes as well as unknown details. Neither class certifies equivalence. A stated value, an inference about a scorer, an observed configuration change and a field without evidence are distinct.

| Published target | What the local comparison establishes | Open protocol issue |
|---|---|---|
| KeenKT, AS2009 | G1R 86.11 versus 86.06 is the sole local agreement. G1P misses. | The publication unit is unknown. The release training driver emits no test score. |
| KeenKT, AS2015 | G1R and G1P miss. The published point falls outside the observed repeat range. | The distribution across future executions and original scoring are unknown. |
| FINER, bundled AS2009 | Table I and the 100% row of Table IV report 83.23, outside the band. The separate scalability prose gives 89.49, inside the same band. | Identical experiments and a source error are both unestablished. Split, rate, seeds, numerical changes and row inclusion differ or remain uncertain. |
| DenoiseKT, AS2009 | Primary and B window bands miss. D's window band contains the paper value. | Release settings use a different search history and a local training loop. |
| DenoiseKT, NIPS34 | The same band pattern holds. Default-baseline margins change sign across arms. | Both the original event set and equal tuning budgets remain unresolved. |
| DenoiseKT, EdNet | The same band pattern holds under an in-grid primary dropout. | Equal dataset counts do not establish identical learners or scoring windows. |

The six comparisons above use `posthoc/derived/absolute.csv`. The sixteen direction labels can be traced through the cell ids in the CSV and the gain tables in `results/`. The five IR directions agree locally while their conference absolute bands all miss. Equal baseline values can suggest a common protocol but cannot identify its test positions.

### Three accounts of DenoiseKT

The paper reports a context limit and Bayesian search. The pyKT issue 272 reply by a collaborator identifies `window_testauc`. This is evidence for the scorer, separate from the statement about context length. The release contains fold-specific settings, including widths beyond the paper grid. We transferred them into pyKT with a released-seed slot and two further slots. The release search and training loop have not been reconstructed. B is a restricted validation search. The original primary grid, folds and ordinary-AUC paired results remain unchanged. D in a historical cell id such as `D-NIPS34-QIKT` denotes Table D, not the transferred arm.

For all three datasets see `posthoc/derived/denoise_by_seed.csv` for the released-seed and full D means, and `denoise_margins.csv` in the same folder for the two scorers against all default baselines. Differences of arm means can diverge from a mean of paired differences on common events. Comparable validation-only search for all arms and aligned bootstrap contrasts for the alternative scoring sets were not conducted. The ranking in the publication remains unresolved.

### Mechanisms and source checks

The release locations at KeenKT 911e4e46 are `KeenKT_Code/models/KeenKT.py` lines 17–30 for sequence gating and lines 441 and 478 for the attention path. The corresponding local repairs are in `study/kt16d_keenkt.py` at causal_se (line 171), _zero_first_row (line 187), uattention_zp (line 192) and attention_zp (line 202). The location digest and the article and issue evidence are in `posthoc/sources.json`. The fixed-length edit B zeros the current answer and future question, concept and answer fields. A–B keeps the checkpoint, sequence length and mean denominator. O–C includes retraining. Neither contrast assigns a magnitude to an individual path. `posthoc/derived/validation.csv` provides the separate perturbations. `results/keenkt/paths.csv` and `posthoc/derived/tails.csv` give family-specific numerical detail.

FINER's bundled 110 identifiers are skills. Its port uses question ids. The local learning rate exceeds the reported search maximum. The test partition is shared in the bundle. A per-fold allocation does not tell us whether the publication rotated that partition. `official` refers to the reuse branch with the numerical adaptation. The out-of-fold contrast changes the training trie size as well as self-inclusion. The old CaRe-KT label is a historical name for a conjunction about this intervention. No link between our patch and that paper's repair has been established.

## 5. Field status per model, added 22 December 2026 (post hoc)

Table 13 of the paper summarises the review by model. It was compiled from `comparability_posthoc.csv` and the published papers after all results were known. *Same*: the paper states the field and our runs follow it. *Differs*: the paper states it, but the release or our runs differ. *Inferred*: the paper does not state it, and matching baseline values or an issue reply suggest it. *Open*: unknown.

| Field | KeenKT | FINER | DenoiseKT | sparseKT | AT-DKT |
|---|---|---|---|---|---|
| Number of folds | same | same | same | open | same |
| Test learners | open | differs | open | open | open |
| Scoring unit | open | open | inferred | inferred | inferred |
| Model settings | differs | differs | differs | open | differs |
| Baseline settings | open | differs | differs | open | differs |
| Seeds | open | differs | differs | open | open |

| Model | Published statement | Release or our runs |
|---|---|---|
| KeenKT | arXiv 2512.18709v1, p. 5: student-level five-fold cross-validation, embedding 128, hidden size 256, batch 128, rate 1e-3 (best of 1e-2, 1e-3 and 1e-4). Test learners, scoring unit, seeds and AKT's settings are not given. | The release sets 256, 512 and batch 64, and its training driver reports no test AUC. We ran a release-based and a paper-informed recipe with three seeds, and AKT with pyKT's defaults. |
| FINER | arXiv 2508.08019v2, p. 9: five folds with 20% test, 20% validation and 60% training sequences in each, learning rates of at most 5e-3, five seeds. The scoring unit is not given. | The release has one test file for all folds. In fold 1 it has 2,291, 630 and 1,230 learners for training, validation and test (55, 15 and 30%, `finer/support.csv`). Its README uses rate 0.01 and batch 32. We used both, for FINER and DKT, with three seeds. |
| DenoiseKT | IJCAI-25, p. 9624: 20% of the sequences for testing, five folds on the rest, an exhaustive search for all baselines, and the seed (42 or 3407) searched with the other settings. A collaborator's reply to pyKT issue 272 names the window score. | We tuned rate and dropout of DenoiseKT on validation data, kept pyKT's defaults for the baselines and used three seeds. |
| sparseKT | arXiv 2407.17097v1, pp. 2-3: refers to pyKT's preprocessing and protocol. Folds, tuning, seeds and scorer are not given. Its SAKT values equal pyKT's question-level values. | pyKT's defaults, question-level late fusion, three seeds. |
| AT-DKT | arXiv 2302.07942v1, p. 6: five-fold cross-validation with a Bayesian search in each fold. Seeds and scoring unit are not given. Its DKT values equal pyKT's question-level values. | pyKT's defaults, question-level late fusion, three seeds. |

## Clarifications added 16 December 2026 (post hoc)

* G1R starts from the release. Its inner NCE and MSE weights of 0.02 and 0.08 receive a common factor of 0.02, giving 0.0004 and 0.0016. G1P uses NCE 0.04 and MSE 0.15 directly. “Paper configuration” in historical outputs refers to this paper-informed hybrid. Turning off contrastive training also removes the diffusion loss. See `keenproof/selection.csv` and `validation_loop.csv`. The launcher check covers validation only.
* A local band is the mean plus or minus twice the pooled within-fold seed SD. `crosscheck/derived/targets.csv` supplies widths, both endpoints, signed and absolute differences, tolerances and unresolved fields. Its sign is local minus reference. The old gap column in the upper part of the archived Table 1 uses reference minus local, divided by the local SD. The lower part identifies repeated targets.
* Across the 16 registered gains, 13 directions match and three differ. The nine DenoiseKT cells keep their registered labels and Holm family. Only DenoiseKT was tuned, which may have favoured the six matching directions; the three opposite NIPS34 signs arose despite that opportunity. A first seed can differ by baseline, and transfer D can change it by fold. Recorded arm means in `denoise/contrasts.csv` use each scorer's own support. The historical plain intervals use matched exported scores. The three restricted EdNet comparisons reuse the original fits. No paired window interval is available. These comparisons do not rank DenoiseKT against tuned baselines. For transfer, the [conditional bounds](denoise/README.md) leave either sign possible against AKT on the NIPS34 plain/window intersection.
* `crosscheck/derived/ir_scores.csv` and `ir_pairs.csv` keep conference and preprint targets separate. Absolute SDs are based on the source scoring population. Recomputed seed SDs in `crosscheck/paired_seed_sd.csv` describe precisely the supports of the paired gain table. A direction on those scores cannot verify the original split, tuning or numerical precision.
* The historical summary maps all 24 comparisons to unresolved status when the comparability input is missing. The post hoc protocol assessment independently found no verified match. It does not supply a replacement input to that calculation.

## FINER adapter evidence added 19 December 2026 (post hoc)

The statements about missing validation in the original wrappers and in the third-party inventory describe the earlier distribution. Their historical source identities remain unchanged. The later comparison is in [finer/RESULTS.md](finer/RESULTS.md), with the checks and limits in [finer/README.md](finer/README.md). It adds no authorisation to redistribute the external implementation or its data.

* The archived Table 4 (Table 6 of the paper) uses the original archive. Across the 15 fits per arm, the native reuse-minus-removal gap was 8.629 points, compared with 8.632 on all rows and 8.700 after excluding each chunk's first position. The 90.31 ± 0.101 entry comes from the 15 archived reuse-plus-OOF fits. The historical aggregate for the designated fold and seed alone gives 8.535 points.
* On bundled AS2009, fold 1, seed 1, two saved CPU fits used reuse and public removal. Matching initial tensors and input order, complete validation traces and first-best epochs 20 and 16 were checked. Under each set of weights the earlier removal function and the public adapter gave identical lookup arrays, guard masks and tested probabilities. The native fitted contrast was 8.515 points [7.953, 9.099] under a paired sequence bootstrap. All rows gave 8.523, or 8.596 after excluding chunk starts. The 95% interval conditions on the two selected fits. No agreement on untested fits, inputs, historical processes or the question-ID port follows.
* Comparing scoring calls asks a different question. The filtered sigmoid evaluated on answered logits and the block sigmoid evaluated in the same call disagreed in all six cells. The other strict check also failed in all six. It requires identical codes, exact equality between the auxiliary block and the all-row prefix including padding, and absolute native-to-prefix AUC difference below 1e-10. No classification flipped. The native metrics recomputed from the filtered vectors matched exactly. See `finer/scorer.csv` and `finer/first.json`. Both failed comparisons remain visible when the arithmetic check succeeds.
* Each answered position contributes four lookup slots. `finer/support.csv` reports slot and position counts separately by split and view. `finer/lookup.csv` separates exposure, triggering and an actual change. On native test batches, 20,517 of 27,923 exposures triggered reuse and 20,516 produced a changed lookup. On unexposed positions the ordering was reversed. The shared guard and assignment to the strata depend on the lookup. The probe regrouped every position into probe batches in the same way; no unexposed position changed by more than 1e-6 (`frozen_outputs/p2_stats3/g2/result.json`, `label_flip_probe.official.other_positions`).
* Table III of the cited article stratifies the third response to a repeated question by its observed outcome after two correct answers. `finer/conditions.csv` uses consecutive occurrences of one skill within a chunk. Two-bit patterns use only previous answers. Three-bit patterns further stratify by the observed target. The separate AS2009 question-ID port has no eligible triples. Tables I and IV agree on 83.23. The scalability prose gives 89.49, which is a separate descriptive comparison. The tabular reference governs the historical decision.

## KeenKT's update of 24 December 2026, added 28 December 2026 (post hoc)

All KeenKT results use the release 911e4e46. After our experiments the maintainers confirmed the gate problem in issue #4 and updated the code (49ca058). The new version pools the gate over past and current states, sets the first attention row to zero and gives the concept rows of one attempt a common history. It reports no new scores. We read the code and did not run it. See the replies to [issue #4](https://github.com/HubuKG/KeenKT/issues/4).
