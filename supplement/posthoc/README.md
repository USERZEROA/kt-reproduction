# Post hoc reporting from scored aggregates

These reports were designed after the registered readings. No registered label, family, threshold or reading order changes. The core replay uses Python's standard library and no network or new predictions.

    python -I scripts/check_supplement.py

For a separate copy of the tables, give `python -I scripts/evidence.py --out NEW_DIRECTORY` an empty output directory. `inputs.sha256` binds inputs relative to the repository root. `derived.sha256` binds paths relative to `derived/`. The script regenerates the 16 outputs there, including the evidence macros. The verification command compares whole path sets and digests, recounts the published audit hierarchy from supplied indicators and exercises synthetic regression cases.

`denoise_runs.csv` contains 45 scored fold/seed summaries under D and `finer_runs.csv` contains 60 bundled summaries. The latter covers reuse, removal and their two out-of-fold counterparts. Each row identifies the digest of its original aggregate record. The source files, learner predictions and event keys are not distributed. A reader can recompute these summaries' consequences but cannot authenticate the source files from the digests alone. `sources.json` records documentary inputs and digests, including the scorer reply, publication settings and chronology. AUC values in the run files are on the original unit scale. Derived scores and gaps are in AUC points unless explicitly labelled otherwise. Changes in probability use the unit scale throughout.

## Guide to the derived files

| File in `derived/` | Interpretation and limit |
|---|---|
| `absolute.csv` | Use `registered_absolute=1` for the eight registered local checks. Six publication targets are involved. The other rows are sensitivities. Fixed tolerances of 0.1, 0.5 and 1 point show dependence on scale. They have no inferential or selection role. |
| `denoise_by_seed.csv` | Score by slot, with the release's fold-specific seed in `rel`. The combined mean includes the extra slots. Each row reports both the fold seeds and fitted widths. |
| `denoise_margins.csv` | Arm means minus default-baseline means for every dataset, configuration and scorer. No event alignment or paired intervals. Use `results/denoisekt/gains.csv` for registered plain paired contrasts. |
| `finer_summary.csv` | Zero counts and trend slots pooled across splits and fits. Main scoring drops a partial batch. The all-row and no-first-position columns use the alternative populations defined below. |
| `finer_census.csv` | Positions with positive QA code, reuse eligibility, actual triggers and possible trend slots by split. Shared test rows appear once. No per-split zero counts were logged. |
| `batch.csv` | Three maxima across the original audit conditions per model/dataset. Both boundaries are explicit, at least 1e-5 and strictly above 1e-4. Prefix coverage is separate. The two native indicators distinguish acceptance of the native check from the same implementation of the edit. |
| `ukt_precision.csv` | Paired by initialization only. The maximum can move to another event across precisions. |
| `validation.csv` | Separate KeenKT perturbation checks from the existing validation summaries. These do not decompose the A–B test-score contrast. |
| `support.csv` | Common scored positions, available pre-alignment ranges and losses. Missing pre-alignment or mismatch details are unavailable, not measured zeros. No common-attempt join between different scoring pipelines. |
| `folds.csv` | Fold-specific gaps and leave-one-fold-out means where available. Training folds overlap and share a test population. |
| `single_seed.csv`, `leave_seed.csv` | Paired choices of one seed per arm across folds and omissions by arm where supported. These are sensitivity summaries, not independent repeated samples. |
| `rerun_coverage.csv` | One row per contributing arm, dataset, comparison, fold and seed. The AKT slot 3407 is reused in each fold. A ledger's file count includes tuning and auxiliary outputs. |
| `tails.csv` | Every gain and path row with family, input source, unadjusted interval, simulation counts and raw and adjusted empirical values. |
| `algebra.csv` | Single-seed rankings from all KC rows, first KCs and whole-question late fusion. First-KC scoring leaves expanded history in place. Input deduplication instead changes history. |
| `evidence_macros.tex` | Values used in the revised text, with source file and SHA-256 comments. The manuscript additionally defines the issue and path-row locators. |

## What can and cannot be inferred

The registered paired gain averages per-fit AUCs across seeds within fold and then averages fold differences. For each bootstrap replicate the arms and fitted models share learner weights on common events. A learner interval conditions on those models. It cannot be used as uncertainty for training from a new seed. The marginal analysis keeps the original support of each arm. On NIPS34 the primary paired range is −0.16 to −0.13, compared with −0.16 to −0.12 from the ordinary-score marginal analysis. The default-baseline margins switch direction under D. B and the primary arm remain on the other side under both scorers. The evidence does not establish the publication's ranking.

For the bundled FINER data, reuse is eligible if the same item occurs three times with the first two answers equal. The third answer determines whether the branch fires. A zero sum of trend weights would give an undefined logarithmic embedding index. In every arm the wrapper sets the first weight to one on these entries and leaves probabilities unchanged. The small example tests the numerical indexing operation alone. An unmodified end-to-end failure, equivalence of patched and original predictions and per-pattern common support were not evaluated. The main batches cover 1,472 of 1,481 test rows. The probe includes all 101,419 non-padding positions. Removing reuse changes AUC by 8.629 points on main batches, 8.632 on all rows and 8.700 after also excluding position zero. The exact main position denominator cannot be recovered from these summaries. No split-specific rates or common-support estimate are imputed.

With 2,000 draws the smaller inclusive sign-tail count is recovered as B times the saved two-sided empirical value divided by two. Every value here is below one, and the script checks the integer reconstruction against the saved value. The displayed Monte Carlo standard error for a nonempty tail is the binomial plug-in approximation on that single tail. With zero crossings the one-sided 95% upper limit on the simulated tail probability is 1 − 0.05^(1/B), approximately 0.00150. It is neither a two-sided bound nor a Holm-adjusted bound. A starred zero records zero observed crossings. It cannot establish an adjusted probability below 0.001. The three gain families are separate. Each path contrast and configuration defines its own family across datasets. The unadjusted interval labels are preserved. The initial and corrected IR readings are in `results/ir_anchors/gains.csv`. The corrected five-row model-specific family governs the IR summary, with the shared stream retained only as a diagnostic.

The unadjusted analysis and the sensitivity analyses answer different questions. A band reflects local seed variation. Native edit checks cover only the documented validation batches. The off-by-one injection ignores strength. Repeated settings and related controls do not establish sensitivity to arbitrary trained leaks. The batch maxima lack matched witnesses and row-associated random draws. The original records do not justify attributing a signal to precision or cross-learner leakage.
