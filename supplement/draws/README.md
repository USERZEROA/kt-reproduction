# Rechecking paired gains from saved predictions

This post hoc supplement covers the primary gain table. It keeps the original fits, test rosters, event definitions, unadjusted interval labels and multiplicity families. It adds a replay of the learner resamples and a separate simulation study. There was no new training.

## Check without study data

Run from the root of the repository with standard-library Python 3.10 or later.

    python -I -B supplement/draws/check.py

The command verifies file digests, checks the fit and fold inventory, reconstructs the observed contrasts from fold-by-arm scores and the percentile intervals from adjacent order statistics, counts both sign tails from unordered histograms, and repeats Holm and the simulation bounds. A failed check exits nonzero. The final lines give the stream, contrast, order in Holm, smaller tail count, adjusted value, simultaneous limits and relation to 0.05. To bind the comparison to the five distributed historical snapshots as well, run

    python -I -B supplement/draws/check.py --archive frozen_outputs

The data-free check takes the membership and the summarized replicates as inputs. A wrong learner join cannot be ruled out by those summaries alone. [Authorized replay](AUTHORIZED.md) explains how to check them from the saved predictions and mapping tables. [Methods](METHODS.md) specifies the estimators, error bounds, source fields and privacy limits.

## What the replay found

All 18 primary estimates, their five fold differences, percentile endpoints, unadjusted directions, raw probabilities and Holm values agreed with the historical readings within an absolute tolerance of 1e-12. All 36,000 primary contrast draws were finite. The original ordered draws were unavailable for comparison. The replay counted crossings directly and compared the resulting probabilities with the records. It did not invert the historical probabilities.

KeenKT was above AKT before repair and below it after repair in both datasets. The first anchor reading lacked the AS2015 sparseKT comparison. Its place in Holm carried an internal value of 1. The corrected reading included that comparison and all five local gains were positive. Both the model-specific and shared-stream versions are retained. The original publication scorers remain uncertain.

DenoiseKT gains were positive on AS2009 and EdNet and negative on NIPS34 for all three comparators. The learner rosters coincided within each dataset. The QIKT contrasts retained 122, 857 and 827 more events, respectively in AS2009, NIPS34 and EdNet, than either other comparator. AKT and simpleKT had the same retained events within each dataset. These are plain question-level contrasts conditional on the main fits.

## Simulation sensitivity across all DenoiseKT contrasts

Each table entry gives the smaller inclusive sign count followed by the adjusted empirical probability. The original column preserves the historical 2,000-draw analysis. The new streams each used 25,000 draws. Their pool excludes the original draws. Zero observed crossings leave nonzero uncertainty.

| Dataset | Comparator | Original | Stream A | Stream B | Pool |
|---|---|---:|---:|---:|---:|
| AS2009 | QIKT | 27 / .032 | 339 / .02784 | 320 / .02608 | 659 / .02696 |
| AS2009 | AKT | 0 / 0 | 1 / .00032 | 0 / 0 | 1 / .00016 |
| AS2009 | simpleKT | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| NIPS34 | QIKT | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| NIPS34 | AKT | 16 / .032 | 174 / .02784 | 163 / .02608 | 337 / .02696 |
| NIPS34 | simpleKT | 0 / 0 | 19 / .00456 | 16 / .00384 | 35 / .0042 |
| EdNet | QIKT | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| EdNet | AKT | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| EdNet | simpleKT | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

NIPS34 versus AKT and AS2009 versus QIKT retained ranks eight and nine in ascending raw probability. Ranks among the remaining comparisons changed as small counts appeared. See `decisions.csv` for the full order, ties and bounds. In the original family the simultaneous simulation envelopes for all nine adjusted probabilities included 0.05. The largest upper endpoint was 0.07393734. The maxima of the upper endpoints were 0.03588788 and 0.03389684 in A and B, and 0.03240812 in the pool. The adjusted empirical values remained below 0.05 in all versions. The envelopes address finite simulation error conditional on the fitted models. The original direction labels continue to use unadjusted learner intervals.

## Files and units

All machine-readable AUCs and differences are on the unit scale. Multiply differences by 100 for AUC points. The printed table above rounds floating-point representations. Original unrounded historical values are in `history.csv`.

| Files | Contents |
|---|---|
| `fit_index.csv`, `streams.json` | One aggregate record per fit, an ordinal into a file list and deterministic stream identifiers. No participant index. |
| `support.csv`, `overlap.csv` | Roster and contributing counts, retained classes, alignment exclusions, independent numerical checks and intersections of comparator supports. |
| `folds.csv` | Scores for each fitted model on the aligned events, arm means, coefficients, fold differences, pre-alignment sizes and losses. |
| `histogram.csv`, `ranks.csv` | Unordered frequencies by signed bin, invalid counts and the adjacent observations for both percentiles. |
| `history.csv`, `distributions.csv`, `decisions.csv` | Snapshot comparisons, recomputed finite counts and tails, intervals, rank and adjustment calculations and Monte Carlo envelopes. |
| `check.py`, `archive.py`, `precision.py` | Standalone recount, historical binding and simultaneous bounds. |
| `prepare.py`, `inputs.py`, `replay.py`, `kernels.py`, `rank.cpp`, `summarize.py`, `test_synthetic.py` | Private-input workflow and an optional synthetic check. |
| `SHA256SUMS` | Digests of the other files in this directory. |

The scope excludes intervention contrasts, retuning, the window scorer and alternate DenoiseKT configurations. The data-free check grants no access to the underlying data. The terms in the repository's `LICENSE` apply. No dataset, prediction vector, model, upstream implementation or access credential is distributed here.
