# Rules, codes and further checks

This file accompanies the [README](README.md). It explains the labels, codes and older table numbers used in the archive and lists what each check covers.

`supplement/details_moved_from_paper.md` keeps descriptions and numerical checks that the paper no longer prints.

The archive was written before the paper was restructured and uses older table numbers. `tests/expected/manuscript_tables.tex` holds the tables of 20 December; "archived Table" below refers to them.

| This paper | 20 December | Script docstrings, `registration/`, `frozen_outputs/` |
|---|---|---|
| 2, 12 | 1 | 2 |
| 3 | 2 | 3 |
| 4, 11 | 3 | 4 |
| 6 | 4 | 5 |
| 7 | 5 | 6 |
| 8 | 6 | 7 |
| 10 | 7 | 1 |

## Registered rules

The rules were recorded internally from 10 December 2026 onwards, without public registration. The documents are in Chinese and are not included; `registration/README.md` lists them with dates and digests. This section summarises the rules behind the paper's labels.

Three definitions apply throughout (addendum 2, 4.4 to 4.7). The seed SD is the square root of the mean, over the five folds, of the sample variance across three seeds. The learner interval comes from 2,000 bootstrap draws of test learners: a learner's weight is the same for both arms and all fits, AUC counts ties as one half, fits are averaged, and the limits are the 2.5th and 97.5th percentiles. Labels use this unadjusted interval, with Holm-adjusted p-values reported beside it. A comparison with a missing run or an unresolved duplicate gets no label ("incomplete").

| Claim | Rule | Labels | Source |
|---|---|---|---|
| Published score | The published value lies within our mean ± 2 seed SDs. Unit, metric and published value must be the same and all 15 fits present. | reproduced; not reproduced under the named settings; incomplete | addendum 2, 4.7 |
| Published gain | Our paired gain has the published sign and the learner interval excludes 0. | direction reproduced; not separated; opposite direction | addendum 2, 4.7 |
| Baseline shift | Our baseline minus the published one. | described only | addendum 2, 4.7 |
| KeenKT input edit | Normal scoring exceeds edited scoring by more than 3 seed SDs of the original, and the interval lies above 0. | reads future answers; criterion not met | criteria, 2; addendum 2, 4.5 |
| Repaired KeenKT against AKT | Position of the interval relative to 0; four tests in one Holm family. | above; not separated; below | addendum 1c, 7.3 |
| FINER trie hypothesis | Without reuse, out-of-fold lookup lowers AUC by more than 3 seed SDs on the bundled data, and the ASSISTments 2017 port agrees in direction. | met; not met | criteria, 2; addendum 1a, R1-G2-6 |
| FINER without reuse against DKT | The margin exceeds 3 seed SDs of DKT. | gain remains; within 3 SDs | addendum 1d, 8.1 |
| Audit | Edit (c) moves a prediction by more than 1e-6 and (a), (b), (d) and (e) stay below 1e-6 in all six conditions. Edit (f) is reported separately. | pass; fail; (c) unresponsive; incomplete | addendum 2, 4.8; addendum 1c, 7.6 |
| Planted fault | Detected in all 48 settings: eight backbones, strengths 1, 1e-2 and 1e-4, two datasets. | detectable; misses listed | criteria, 2; addendum 2, 4.9 |
| Known path | The expected edits respond by 1e-6 or more in all six conditions. A miss would make an audit of trained weights mandatory. | flagged k of 12 | addendum 1a, R1-G4-3; addendum 1c, 7.6 |

The criteria also fix the wording: "prefix-invariant" and never "leak-free", and no statement about what authors intended.

### Chinese labels

Outputs in `frozen_outputs/` and the columns of `results/` whose names end in `_registered` keep the labels in Chinese. The dictionary `LABELS` in `scripts/extract_summaries.py` gives the English version of the labels in the tables of `results/`, and the other columns use it. One value is not in the dictionary: 不通过（b） in `results/audit/finer_adapter_s7.csv` means that check (b) is expected to fail. The tables in `results/audit/` give the outcomes of the audit in English. The full audit record, `frozen_outputs/p2_stats3e/g4e/result.json`, has further status words. The most frequent are 计入 (counted), 排除 (excluded), 未决 (undecided, for example because the source of a change above the threshold is not clear), 已测 (tested), 穷举完整 (all eligible positions were tested), 零合格 (no eligible position of this kind), 计分状态未核 (not checked whether the position is scored) and 沿用 init0 (value taken from the run `init0`). Longer remarks in the outputs and comments in `study/` are not translated, because these files have fixed digests.

In `results/rerun/labels.csv`, `L` is the label from the original runs and `L_prime` the label after rerun cells replaced the original ones. A label counts as sensitive if its margin is at most twice the shift of the margin in the rerun. The column `text` contains these phrases:

| `case` | Chinese | English |
|---|---|---|
| 2 | 该判定对 GPU 非确定性敏感（余量 m，重跑位移 d） | The label is sensitive to GPU nondeterminism (margin m, shift d in the rerun) |
| 3 | 在一次同命令重跑中保持 | The label was kept in one rerun with the same command |
| 3 | 该判据没有余量定义 | The criterion defines no margin |
| 3 | 部分重跑（k/n 格替换） | Partial rerun, k of n cells replaced |
| 4 | 不可复核（重跑覆盖 0/n） | Could not be checked, because the rerun covers none of the n cells |

### Amendments and readings

Times are US Eastern in December 2026, from file times; external timestamps exist from 13 December. `supplement/chronology.md` gives every earlier exposure to results, and `registration/timeline.md` the designated reading of each label.

| Recorded | Document | What it sets | Known or read by then |
|---|---|---|---|
| 10, 00:25 | criteria | base rules | written before the queued KeenKT, FINER, DenoiseKT and planted-fault results were opened |
| 10, 18:08 | addendum 2 (editorial erratum 18:34) | seed SD, bootstrap, Holm families, score and gain rules, audit pass rule | |
| 10, 20:22 | addendum 1a and erratum | release-based KeenKT recipe as the main one, paper-informed recipe as the second, FINER runs, audit sampling, window AUC for DenoiseKT's scores | earlier KeenKT budgets; a summary of 10 DenoiseKT window runs per dataset |
| 10, 20:22 | addendum 1b | DenoiseKT with its released settings and with a restricted grid | DenoiseKT's primary plain results and part of its window results |
| 11, 00:53 | addendum 1c | labels for KeenKT against AKT; FINER against the published 83.23; audit pass over six conditions | KeenKT path results; FINER logs with AUC of 0.89 to 0.90; out-of-fold lookup had raised AUC in the port, so the trie hypothesis could no longer be met |
| 11, 01:00 | addendum 1d | FINER without reuse against DKT; reuse with out-of-fold lookup | earlier FINER results |
| 11 | | | read: the eight score checks, KeenKT against AKT, FINER, DenoiseKT's two further configurations |
| 12, 15:58 | addendum 1f, part 1 | extended release preset of KeenKT on Algebra, Bridge and NIPS34 | earlier KeenKT results |
| 12, 17:09 | addendum 1e, part 1 | extra audit runs: readout, edits to the data rows, every position of two batches | |
| 12, 17:10 | addendum 1f, part 2 | sparseKT and AT-DKT as anchors; use of reruns | |
| 13, 07:41 | addendum 1f, part 5 | retuning of repaired KeenKT and of AKT on validation data | KeenKT against AKT |
| 13, 09:29 | addendum 1e, part 2 | two tiers for every label (item 1E-PL-11), audit pass counts, placement of outputs | the eight score checks. Under the base rule, a score check with an unverified unit or metric would have been labelled incomplete. |
| 13, 09:29 | addendum 1f, parts 3 and 4; G5 erratum | deterministic reruns; conference values of the published papers; reading of the DenoiseKT gains | earlier rerun differences |
| 13, 10:23 | | | read: the audit |
| 13, 11:19 | G5 erratum, revision 4 | device used in the content check of the baseline files | the first attempt had stopped at this check, before any estimate; read by 11:47: the DenoiseKT gains |
| 13, 12:28 | addendum 1f, part 6 | reading gates and scripts for the extended preset and the anchors, with disclosures D-1 to D-6 | read at 13:10 and 13:35: the extended preset and the anchors |
| 13, 14:56 and 15:19 | addendum 1f, parts 7 and 8 | rescoring of sparseKT and SAKT on ASSISTments 2015 | the first reading had lacked their prediction files; read again at 15:45 |
| 13, 18:41 | written decision | inputs of the count generator | all of the above |

The paper of 22 December adds summaries of archived results, marked post hoc. No registered label, decision or number changed.

## Names and codes

The paper uses names; files, rows and older notes use codes.

| Paper | Archive |
|---|---|
| KeenKT: release-based recipe, paper-informed recipe, extended release preset | G1R, G1P, G1X |
| KeenKT: initial budget, paper budget (no contrastive learning) | kt16 budget, P2-05 ("paper budget, CL off") |
| normal scoring, scoring with the current answer and everything later zeroed, input-edit effect | A, B, A-B |
| gate-only repair, joint repair | `causal`, `causal_zp` |
| retraining effect | O-C |
| "reads future answers" | RF |
| DenoiseKT: our tuning, released settings, restricted grid | registered (primary), D, B |
| DenoiseKT gains | table D, cell ids `D-<dataset>-<baseline>` |
| FINER: reuse, no reuse, out-of-fold | `official`, `fixed` (also "shortcut-free"), `_oof` (also "cross-fitted") |
| FINER: reuse with out-of-fold lookup on the bundled data | S12 |
| bundled data, port to pyKT | own, port |
| within three seed SDs of DKT | W3 |
| reproduced, not reproduced; same direction, opposite direction | R, NR; DR, OD |
| local tier, publication tier | Tier 1, Tier 2 |
| score checks: KeenKT release-based, KeenKT paper-informed, FINER, DenoiseKT | V1 and V2, P1 and P2, V4, V5 to V7 |
| gain checks: KeenKT over AKT, anchors | GN1 and GN2, IR1 to IR5 |
| audit passes: registered rule, with validated readout, with verified assets, with edits to the data rows | N_G4 (30), N_val (30), N_up (27), N_nat (27, the paper's count) |
| known network paths flagged | I1 |
| outcome of a rerun | cases 1 to 4 (`supplement/crosscheck/README.md`) |
| concept, late mean | KC, late fusion |

## Interpreting the counts

The 24 registered comparisons cover eight score checks against six targets and sixteen gain directions. One reference score fell inside its local band. With DenoiseKT's released settings, specified after the primary results and outside this count, its three published scores lie inside the window-AUC band and outside the plain-AUC band. Both original KeenKT directions and all five default IR directions matched, including the AS2015 sparseKT erratum after an incomplete first reading. With only DenoiseKT tuned, six of its nine directions matched on AS2009 and EdNet. All three reversals shared one NIPS34 configuration. The original families are unchanged. Missing comparability inputs left all 24 unresolved at the publication level. A separate post hoc field review verified no full match. The released settings also turned the three NIPS34 differences positive (post hoc, unpaired), so the DenoiseKT ranking is not settled. Matching signs are not magnitude agreement, and the 24 unresolved cells are not failures.

Start with `supplement/chronology.md` for prior access. It supersedes the “Program read” heading in the shorter timeline. See `registration/timeline_correction.md`. Descriptions printed by the original label reader, including “reproduced”, retain their historical local meanings.

## What the core check covers

`tests/run_tests.sh` runs `tests/test_repo.py`, `scripts/check_supplement.py` and `scripts/paper_rows.py --check` and returns a nonzero exit code on a failed check. The table describes the checks implemented in the code. It is not a certification that every environment or optional fixture has passed.

| Layer | What the command checks | What remains supplied |
|---|---|---|
| Inputs and extraction | SHA-256 for all 54 files under `results/`, the listed public copies under `frozen_outputs/` and the source file lists. The 38 designated extraction paths must agree in both directions and match byte for byte. | Copied records, curated inputs and separately produced results are indexed in `supplement/coverage.tsv`. The source-tree check hashes lists. It does not download the upstream trees. |
| Decisions | 24 registered local comparisons and four other KeenKT labels. Holm recalculation for the four KeenKT/AKT, five IR and nine DenoiseKT gains. Comparison of the abstract count mapping and macros. | Original fitted statistics and bootstrap intervals, absolute target sources, training variability, path classifications beyond those four labels, and most secondary decisions. |
| Archived tables | Rebuild 89 body rows and internal rules of the archived Tables 1–6 against `tests/expected/manuscript_tables.tex`. The archived Table 5 reads each dataset’s control matrix separately. The archived Table 2 counts contributing prediction runs. | This check excludes the archived Table 7 (verdict rules), captions, headings, prose, layout, submission display changes and the six additional control rows in the archived Table 5. |
| Current paper | Rebuild the rows of Tables 2 to 9, 11 and 12, the values of both figures and the values used in the text, and compare them with `tests/expected/paper_rows.tex`. Values shared with the archived tables must agree. | The archived summaries and intervals are inputs. Tables 1, 10 and 13, captions and prose are text. |
| Audit | Reconcile the G4 ledger and bindings. Recount the hierarchy from historical outcomes, supplied readout, asset and native flags. Report same-implementation coverage separately. | Original perturbations, exact witness positions, native-edit validation, asset production and effective-coverage flags. Fresh executions never enter the historical hierarchy. |
| Post hoc reports | Rebuild and compare the exact derived set in `supplement/posthoc/`. Exercise asymmetric controls, two distinct IR streams, missing and extra paths, the frequency-index operation, a paired learner example, the order of G1X scores and driver path checks. Two DenoiseKT dry commands use a temporary directory without trainers or data. The IR and retune fallbacks are inspected statically. | Scored aggregates, documentary facts and run digests are inputs. The diagnostic examples use synthetic events. They do not recreate the original fits. |

The IR checker uses the corrected model-specific stream, including the four earlier readings. It verifies the link to the abstract interface and uses an absolute tolerance of 1e-12 for the Holm calculation. The alternative shared stream is diagnostic. Ordinary registered interval labels use unadjusted learner intervals. See `supplement/posthoc/README.md` for sign-tail counts, simulation uncertainty and the exact scope of the post hoc reports.

### Individual entry points

The first six commands need Python's standard library and nothing else. `reader_fixtures.py`, `run_audit.sh --fixtures` and `posthoc_eps_sensitivity.py` below need the packages of `requirements-reader.txt`.

    python -I tests/test_repo.py
    python -I -X utf8 scripts/paper_rows.py --check
    python -I scripts/make_tables.py --check
    python -I scripts/make_tables.py
    python -I -X utf8 scripts/recompute_verdicts.py
    python -I scripts/check_supplement.py
    python -I scripts/reader_fixtures.py
    bash run_audit.sh --fixtures

The table generator writes `tables/`, including in check mode. Use a disposable copy. The following optional, earlier post hoc commands can rewrite their named local outputs. They are separate from the default checks.

    python -I scripts/posthoc_denoisekt_differences.py
    python -I study/posthoc_eps_sensitivity.py --out results/audit/posthoc_eps_sensitivity.csv

### Optional synthetic tests

`bash tests/run_tests.sh --audit-fixtures` also runs the CPU perturbation fixtures. The audit entry point writes the six predictor results and the separate numerical-boundary cases to `results_local/fixtures/`. NumPy and CPU PyTorch are required.

`python -I scripts/reader_fixtures.py` runs the suites listed in `supplement/reader_suites.tsv` on synthetic input, without data or a GPU. It probes imports and symbolic links first and reports passes, skips and failures separately. Any failure, an unclassified suite or zero completed suites is an error. Suites that import PyTorch or pyKT are skipped without them. To run all suites on Linux with Python 3.12, start in an empty working folder with `ART` set as in step 2:

    python3.12 -m venv reader && . reader/bin/activate
    pip install -r "$ART/requirements-reader.txt"
    cp -r "$ART" p2_copy
    git clone https://github.com/pykt-team/pykt-toolkit p2_copy/pykt-toolkit
    git -C p2_copy/pykt-toolkit checkout ccbaf37b07e3e7ff7b2415475b2faacb967d54ea
    git -C p2_copy/pykt-toolkit apply "$ART/patches/pykt_ccbaf37b.diff"
    pip install --no-deps -e p2_copy/pykt-toolkit
    (cd p2_copy && python -I scripts/reader_fixtures.py)

On Linux with four CPU threads the commands took nine and a half minutes; the last line of the reader suites was `Reader suites 29 passed 1 skipped 0 failed`, and all other checks passed. On Windows, where symbolic links need a privilege, an earlier revision without pyKT gave 18 passes and 12 skips.

The hardware-specific A5000 fixture is archival only. The IR sequence fixture covers Q1–Q5 and excludes the private scheduler check Q6. Optional packages and symlink support affect coverage. Standalone calls use `python -I` followed by the file listed in the suite table.

#### G5 identity fixture (post hoc packaging repair)

An earlier Linux run stopped at T11 because both the reader and the test file for each of versions 2 and 3 were missing. The four files in `tests/fixtures/g5_history/` ending in `.py.txt` come from those sources. We checked the source SHA-256 values and MD5 prefixes against the G5 erratum and addendum 1e part 2. The accompanying `index.json` links each source digest to the distributed text digest. The index records provenance claims. It cannot authenticate the original files independently.

The text normalizes study labels, paths and the cluster-specific baseline filename. Each line starts with a comment marker. The older programs supply identity inputs only. T11 checks the index and text hashes, copies these inert bytes into a temporary directory under the historical filenames and computes their full MD5 values for the synthetic history. These values identify the distributed texts, separate from the eight-character source prefixes. The texts have no entry in the study compatibility map. Version 2 appears in the history table. Version 3 also supplies the older pair in the four combinations. The version 4 entry still makes every admission decision. The original registration, gates, assertions and CPU suite list are unchanged.

## Additional offline checks (post hoc)

Run each command from the package root. Use a fresh writable copy and keep assertions enabled. The earlier post hoc extractor can write a separate directory from the historical aggregates. Use a new output location.

    python -I scripts/evidence.py --out rebuilt_evidence

The following pair uses standard Python and historical aggregates.

    python -I -B supplement/crosscheck/replay.py
    python -I -B supplement/crosscheck/check_counts.py

The optional command `python -I -B supplement/crosscheck/replay.py --out checked_posthoc` creates a new directory after checking all twelve derived tables. It refuses an existing destination. `check_counts.py` compares 30 displayed counts and recalculates matched-support seed SDs for the 38 nonzero arm contributions. Its local TeX excerpt carries the count definitions. The optional source comparison is documented in `supplement/crosscheck/README.md`.

The next checks also use standard Python. The second one binds five result snapshots.

    python -I -B supplement/draws/check.py
    python -I -B supplement/draws/check.py --archive frozen_outputs
    python -I -B supplement/keenproof/check.py

Use Python 3.12 and NumPy for the synthetic rank and same-attempt checks. Installations running both DenoiseKT checks also need SciPy. No command here installs packages.

    python -I -B supplement/keenproof/measure.py
    python -B -I supplement/denoise/check.py
    python -B -I supplement/denoise/derive.py
    python -IB supplement/units/check.py

These two standard-library checks use synthetic examples or aggregates. Use Python 3.12 or later for the controls and 3.11 or later for FINER. The latter verifies the recorded scoring-path differences and the arithmetic checks.

    python -IB supplement/controls/check.py
    python -IB supplement/finer/checks.py

| Question | Public evidence and principal limit |
|---|---|
| What changed in the tables? | `supplement/crosscheck/derived/targets.csv`, `ir_pairs.csv` and `bundle.csv` feed the target and variant panels and the S12 cell of the archived tables. `supplement/denoise/contrasts.csv` supplies the marginal panel. The V4 ratio comes from the archived g2 reader. The generator checks their separate pins alongside unchanged historical inputs. Frozen generator rows retain their empirical zero-tail markers. The archived Tables 2 and 3 display a conservative Holm bound of <0.03 for these contrasts. The single-comparison 95% simulation limit before adjustment is below 0.003. It does not give simultaneous coverage. For rule D the paper restores the registered wording “reads future answers / criterion not met”. The historical generator output remains in `tests/expected/manuscript_tables.tex`. |
| Can the gain intervals be checked? | `supplement/draws/` reconstructs 18 percentile intervals from adjacent order statistics, the observed contrasts from fold scores, and both inclusive sign tails from unordered frequency tables. Earlier `supplement/posthoc/derived/tails.csv` instead inverts historical empirical values. Path rows outside the gain table have no new draw replay. Neither procedure can authenticate an unseen event join. See `draws/AUTHORIZED.md` inside `supplement/` for the separate authorised workflow. |
| What was paired? | `supplement/denoise/` distinguishes nine direct, three reused and 42 unavailable setting–metric–opponent pairs. A matching input mask supplies no missing window scores. Transfer D changes the NIPS34 marginal signs under both scorers. The [four-model orderings](supplement/units/results.md#four-model-orderings-on-matched-attempts) cover AKT, simpleKT, sparseKT and DTransformer on Algebra 2005 and EdNet at one seed per model, including expanded, pre-answer and late-fusion scores. The private workflow does not supply a multi-seed ordering or matched D/B window intervals. |
| Did the KeenKT repair pass? | `supplement/keenproof/` separates validation probes, same-layout current-answer flips and joint edits. All 15 jointly repaired G1R fits per dataset met the isolated current-answer criterion (below 1e-6). The registered descriptive joint-edit check also changes the batch layout. Its largest probability changes were 1.71e-5 and 2.04e-5, and per-fit AUC shifts were at most 2.55e-6 and 2.10e-5 points. These differences are consistent with floating-point arithmetic under a changed layout; on AS2009, 11 of 645 final slots whose input was unchanged also crossed 1e-6. |
| Did the internal edits reach scored predictions? | See `supplement/controls/README.md` for the archived outputs and separate fixed-weight validation sample. Archived records localise all required detections for 0 of 12 controls. Synthetic replay met all 12 on scored outputs. An unlocalised crossing remains unknown. |
| What does the FINER comparison verify? | The [public adapter check](supplement/finer/RESULTS.md) covers bundled fold 1, seed 1 only. The reuse gap was 8.515 [7.953, 9.099] points against 8.535 in the archived cell. Native metrics were recovered exactly. The two scoring paths differed by at most 1.19e-7 within a call and 5.04e-6 across calls in predicted probability, with no classification change at 0.5 (bitwise records in `supplement/finer/RESULTS.md`). The separate G2b code configuration has a descriptive paired original-minus-fixed gap of 8.61 points over five folds and one seed (registered summary, line 16, SHA-256 e7c1e1adcd9a44b00f51b2fc4aaad5bfe674bb0605d5a2131faaef01fdba15c7). Its scoring set need not match the README configuration. |

The comments in the original FINER adapter describe validation at the time of packaging. The later [scope note](supplement/comparability.md#finer-adapter-evidence-added-19-december-2026-post-hoc) qualifies that account. The original wrappers and licence terms remain unchanged.

## Reading the results

Start with `supplement/comparability.md` and its CSV for the six absolute targets, sixteen gain directions and unresolved protocol fields. `supplement/chronology.md` records the scope of prior access. `registration/` and `frozen_outputs/` preserve earlier readings and corrections. `supplement/source_changes.tsv` records changes to public code. `supplement/authorized_workflow.md` describes the separate private-data route. The map from tables to files is in the README. The archived tables also read `results/finer/labels.csv`, `results/denoisekt/baseline_bands.csv`, `results/keenkt/own_answer_flip.csv` and `results/rerun/labels.csv` (reruns: `p2_rerun_summary.py` and `p2_rerun_summary2.py`).

The archived Table 2 also uses `supplement/posthoc/derived/rerun_coverage.csv`. The denominator is 30 contributing runs for a selected KeenKT–AKT comparison. All 15 KeenKT and 10 of 15 AKT runs were substituted, leaving AKT seed 3407 in all folds. The ledger's 88/98 describes files. The archived Table 5 additionally reads the injection matrix from `frozen_outputs/p2_stats2/p2_stats2.json`. The post hoc reports keep both the historical 27 native passes per dataset and the 26 using the same edit implementation.

## Provenance of the curated items

The venue map in `results/audit/ir_venue_models.csv` uses `refs_evidence/venue_pykt_models.txt` and `venue_crossref_records.tsv` in the same evidence folder. The asset descriptions in `results/audit/structures.md` are documented in addendum 1e, section 9.2.10. Published targets in `results/published_values.csv` cite the paper and table. The task-hour ledger summary in `results/environment.csv` comes from historical scheduler accounting. Those accounting records are not distributed. The deterministic-repeat note `results/rerun/rsd/README.md` describes the frozen diagnostic. These five files receive hash checks. Nine frozen copies have separate checks only where listed above. The two earlier post hoc results have separate entry points.

## Public copies and integrity limits

`FROZEN.json` binds the historical inputs and file lists. `frozen_outputs/MANIFEST.tsv` maps the supplied redacted bytes to source digests. `study/MANIFEST.tsv` identifies public Python and configuration copies. Its original MD5 values refer to historical files. For compatibility the readers map a listed public SHA-256 to the corresponding historical identifier through `_reg_md5`. This is a lookup, not independent proof that the public and historical programs are equal. For changed adapters and drivers the older digest is a lineage identifier only. See `supplement/source_changes.tsv` for the changes. The manifests are distributed with the archive and do not constitute a trusted signature or timestamp.

Fresh work belongs in private output trees. The public wrappers do not recreate the private job queue, supply missing records, verify original timestamp receipts or establish end-to-end repeatability. The public copies do not prove an unchanged historical run. The checks neither modify prior decisions nor award new publication-level labels.

## Reporting checklist

1. State the scoring unit, metric, item mapping, split and tuning budget for each arm. Give one score per interaction alongside any expanded-row score.
2. Test future and current inputs with a responsive history control, both at initialization and after training. State tolerance and coverage. Check the scoring mask at each witness.
3. Rebuild input-dependent lookups on changed inputs. Record graph provenance and assess information available at prediction time.
4. Report learner-clustered uncertainty separately from variation across seeds, settings and repeated executions. Give the number of draws and crossing counts.
5. State which evidence was accessible when each rule was recorded. Keep the original reading visible beside any correction.

## The "48 missing" in `results/audit/g4e/ledger.md`

The ledger of the g4e reading reports "G4 files ...: 48 missing". These 48 are not missing data. The frozen
ledger function counts only rows with certain roles when it fills its expected-name grid, and the 48 audit
files are entered with role `audit_file`, which that function does not count; so every expected key appears
as missing although the file is present (the reading script says so in its header, `study/p2_stats3e_v3.py`,
lines 24-25). The completeness check of this reading is the slot binding (`results/audit/g4e/binding.json`):
125 slots, all bound, and the reading stops if any slot has no file. `tests/test_repo.py` (check 4) confirms
that the 48 keys listed as missing are exactly the 48 `audit_file` rows of the same ledger and that each of
those files is bound.
