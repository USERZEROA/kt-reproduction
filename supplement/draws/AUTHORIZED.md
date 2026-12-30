# Authorized workflow for the primary gain table

## Prerequisites

Use this route only with permission for the saved predictions, historical test mappings and derived computations. No data download is provided. The input is an existing set of scores from the original fixed fits. Fresh training or a new split would answer a different question.

The tested CPU route used Linux, CPython 3.12.16, NumPy 2.5.5, pandas 2.3.3 and GNU C++ 15.2.0. The public recount needs only the Python standard library. Use trusted local inputs, a private output location, one thread per numerical library and up to four worker processes. Use a fresh output directory on every attempt. Build the small shared library from the supplied source on the same machine on which it will run. The implementation does not load model code or checkpoints.

## From the package root

Set `ROOT` to a read-only, authorized project mirror in the relative layout of the public file lists. Set `PRIVATE` to a new, private, writable directory name outside both the package and the input tree. The shell commands below assume those two variables have already been set. Do not share the private directory or its logs.

    set -eu
    umask 077
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    S=supplement/draws
    mkdir "$PRIVATE"
    g++ -O3 -std=c++17 -march=native -fPIC -shared "$S/rank.cpp" -o "$PRIVATE/rank.so"
    python -I -B "$S/test_synthetic.py" "$PRIVATE/rank.so"
    python -I -B "$S/prepare.py" --root "$ROOT" --archive frozen_outputs --out "$PRIVATE/input"
    python -I -B "$S/replay.py" --root "$ROOT" --inventory "$PRIVATE/input" --library "$PRIVATE/rank.so" --work "$PRIVATE/work" --workers 4
    python -I -B "$S/summarize.py" --work "$PRIVATE/work" --archive frozen_outputs --out "$PRIVATE/aggregate"
    python -I -B "$S/check.py" --tables "$PRIVATE/aggregate" --archive frozen_outputs

The synthetic command exercises unequal event counts, silent learners, tied scores, one-class draws, sign ties, percentile interpolation, question conflicts and the missing-slot rule on generated examples. It needs no archive. The last three commands are for authorized inputs only. The summarizer first checks against the historical outcomes and then compares the re-created tables with this release. The final equality check is deliberately strict for the tested environment. Floating-point serialization differences across builds can still fail it. Keep the first differing tables and examine full precision.

## What the preparation step binds

The companion manifest locates five snapshots by the digests in `archive.py`. In `fit_index.csv`, `file_index` is the zero-based position in the selected snapshot's `opened_files` array. It indexes a file for one model fit. It never indexes an individual, event or random draw. Each `score` is the recorded scalar AUC on all scored events before intersection. The index names 90 KeenKT comparison files, 180 DenoiseKT comparison files, 135 first-reading anchor files and 45 later KC files. The additional parallel snapshot supplies the historical shared-stream reference. The index is checked against all prediction-file entries in these four score inventories. The historical question-view prefix resolves to the corresponding original files. The workflow needs no private view links.

The paired KC comparisons use fold −1 rows of `test_sequences.csv` for AS2009 and AS2015. The question panels use `test_sequences_quelevel.csv`, `test.csv` and `test_quelevel.csv` for AS2009, NIPS34, EdNet, Algebra 2005 and Bridge to Algebra 2006. These 17 files are under the dataset subdirectories of `pykt-toolkit/data` in the mirror. Only learner keys, fold, question, response and selection fields required by that panel are read. Preserve the original row order, typing, chunk size and zero-based positions. The archive must contain trusted numeric arrays or scoring text in the historical format.

| Input kind | Required fields and scoring rule |
|---|---|
| KeenKT compressed array | The original or repair block with row, position, prediction and binary label. Use the original full-input or repaired full-input test score. |
| Rescored AKT KC or two question models | Numeric arrays named row, pos, p, y. Compare against the recorded test AUC. |
| Main-seed question arrays | The first four arrays give row, position, score and label in order. |
| Compressed late-fusion text | Tab-separated orirow, qidx, questions, late_trues and late_mean. Compare with the recorded late-mean AUC. |
| Corrected AS2015 KC text | Rows of numeric lists. Elements at zero-based offsets 3 and 4 hold labels and scores. Compare with the recorded KC AUC. |

If the input has been relocated, create equivalent private manifests from the source inventory using the authorized new relative paths. Use the header `dataset,arm,fold,seed,score,path,sha256` for `fits.csv` and `dataset,kind,path,sha256` for `maps.csv`. Copy the five fit fields from the index. The mapping kind is the original basename. Compute each SHA-256 locally over its file bytes. Relative paths must stay inside the input root and resolve directly to ordinary files. The reader requires exactly the expected unique keys and distinct files. Do not invent a missing fit, change a recorded score or bypass a failed provenance check.

The three score slots are ordered as 1, 2, 42 for the original and repaired KeenKT arms, 3407, 1, 2 for AKT KC and AT-DKT, and 42, 1, 2 for the remaining anchor arms. DenoiseKT and its comparators use base, 1, 2. Base denotes the selected main run for DenoiseKT and the default run for the comparator. Within each fold the average is invariant to the ordering of those slots.

## Checks and limits

The historical review of source eligibility and selection took place before this replay. The authorized route starts from the identified fits. It neither reruns historical selection nor recreates timestamp receipts, scoring jobs or the original eligibility system. The freshly calculated private SHA-256 values guard against changes between inventory and replay. They cannot independently authenticate a file as the original historical copy. Compare your source provenance against your own authorization records first.

The released preparation route was exercised against the authorized original layout. Its 450 predictions and 17 mappings matched the independently constructed private manifest. The private comparison found the same values for the observed points, 90 fold differences, 36,000 primary contrast draws, 4,000 additional shared-stream draws and 450,000 new contrast draws. Pooling reuses the latter. The eight regenerated tables matched byte for byte. This compares two reconstructions. Historical verification separately compares reported summaries because the old ordered replicates were unavailable.

All learner keys, paths, ordered replicate arrays, prediction bytes and checksums of private inputs must stay private. The package supplies no historical extraction authority or data licence. Reproduction of archive summaries cannot establish equivalence to the protocols or scorers of the original publications.
