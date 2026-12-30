# Checking comparisons on archived aggregates

All results in this folder are post hoc. From the package root with standard Python 3.10 or later, run

    python -I -B supplement/crosscheck/replay.py
    python -I -B supplement/crosscheck/check_counts.py

The first command reads only the distributed aggregates and manifest records. It checks the 32 named inputs against the pinned list, the two tree manifests, the original 24 identifiers and labels, the historical comparability default, the target fields, the rerun rule and all twelve output tables. It compares the entire set of derived files byte for byte. Add `--out NEW_DIRECTORY` to write a fresh copy. The second command verifies 30 count definitions copied from the manuscript and compares the calculated paired seed SDs with `paired_seed_sd.csv`. If the manuscript source is separately available, add `--tex-dir DIRECTORY` to compare its four relevant TeX files directly.

| Files | How to read them |
|---|---|
| `derived/ledger.csv` and `counts.csv` | Each historical comparison occurs once. IR1 uses the erratum after the initial incomplete reading. The original missing comparability input and the post hoc field review are separate. The additional four KeenKT labels are outside the 24. |
| `derived/targets.csv` | Eight fits against six published targets. The lower panel of the archived Table 1 orders the release-based and paper-informed fits together. Local minus published, absolute gap and both widths are in points. Membership uses unrounded values. The tolerance sweep changes no label. |
| `derived/seeds.csv` | Thirteen paired 3 by 3 grids. Fix one seed on one side across all five folds, average its three partners or omit that seed and average the other six combinations. Both sides are listed. All seeds and folds share test learners. |
| `derived/retune.csv` | RK and RA are retuned repaired KeenKT and AKT. GK is the original-budget G1R joint repair and DA is default AKT. The mixed comparisons and the reused AKT fits separate changes of comparator from changes of focal fit. No independent repeat of selection is implied. |
| `derived/coverage.csv` and `replacements.csv` | Selected KeenKT comparisons use 25 replacements among 30 fits. The historical 88/98 is a file inventory. Case 4 means no replacements or no replacement verdict. Case 1 requires a changed label. Case 2 flags a stable label with an absolute original margin no larger than twice the absolute shift. Case 3 includes status-only comparisons. Partial substitution does not by itself set the case. |
| `derived/negative.csv` | G1R joint-edit negative controls at the original and replacement readings. Further evidence is in `../keenproof/`. |
| `derived/ir_scores.csv` and `ir_pairs.csv` | The record and preprint targets, original scorer means, and paired support differences. Retain both sparseKT variants and their separately reported mean. |
| `derived/bundle.csv` and `bundle_differences.csv` | The historical bundled FINER arms, using all 15 matched fits per arm. The S12 cell of the archived Table 4 (Table 6 of the paper) uses the archived reuse-with-OOF observations. No public-adapter result replaces that cell. |
| `display.tex` and `paired_seed_sd.csv` | Counts copied from named TeX definitions, plus means and seed SDs in points for 38 nonzero arm contributions across 18 comparisons. Each SD is the square root of the mean of the five within-fold sample variances. The two sparseKT variants have separate arm records. Zero-coefficient KeenKT arms are excluded. |

The paired file uses `../draws/folds.csv`. Its matched populations and exported precision may differ from native full-support scores. No event-level records, model states or new fits are required. The count check does not authenticate an unseen manuscript or a private archive. See `../draws/README.md` for the independent interval and simulation checks.
