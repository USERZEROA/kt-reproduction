# Scoring with authorized inputs

The offline check in README.md uses aggregate and synthetic inputs only. The commands below are for holders who already have the right to use the private files. Work in a private directory. Retain read-only originals. Keep learner records, predictions, mappings, training artifacts and absolute paths out of any shared results.

## Establish provenance before scoring

1. Match each run to a completed, scored record with dataset, exact version, validation rule, model, fold, slot, numerical seed, checkpoint configuration, batch and both score fields. Check the independent record of files actually used in the earlier analysis. Reject smoke tests, conflicts, ambiguous matches and any unverified alternate run. Record source digests privately. A local digest establishes file identity only.
2. Reconcile the exact split, canonical question order, mapping, concept expansion, scored files and masks for that run. For DenoiseKT, the constructor uses an external sparse question–concept tensor. Establish the input partition, mapping and tensor dimensions, inspect the authorized generator and retain byte digests for the generator, its inputs and its product. The historical generator and split provenance were not established here. This supplement does not distribute the tensor or attempt a substitute. It requires no training.
3. Locate the original scored vectors. For a new authorized replay, obtain outputs for each matching checkpoint through the audited evaluator, record the execution environment, and persist both scorers' event keys, probabilities and labels explicitly. Check the evaluation signature. For question models the fourth positional argument to `evaluate` is the relation argument. Use `save_path=` explicitly where supported and verify the resulting observations. For late fusion use the question evaluator's mean field. Never substitute a concept score or the last per-chunk position for the full target list. Separately retain the original scalar AUC for each fit. Do not infer an event list from it.
4. Construct the canonical roster from the question file before scoring. Verify learner order against the source used by the late-fusion reader. Map a plain question output by original learner, consecutive chunk offset and selected position after the initial input. For sliding windows map by the verified window start and position. Compare the complete unpadded question and response sequence with the original slice. A question repeated at another position remains a distinct event. For late fusion use the original row and subtract the cumulative question count of preceding learners from the file-wide question index. Confirm that all component rows refer to the same question and response before reducing to one mean score. Test for unique keys, matching labels, full class support and agreement with the run's recorded question AUC. Never join on a question identifier alone.
5. Keep every roster member, including those with no retained events, in the original resampling order. Use a fresh dense integer index from zero. Apply exactly the same mapping to all groups. Compare versions within the same dataset. Neither a common seed label nor coincident test scores certify common fits.

## Normalized private inputs

Use one isolated directory per dataset and version. Write all arrays as one-dimensional numeric NumPy arrays in NPZ files without object arrays. Do not use this normalized input as a public export.

* `roster.npz` stores `offsets` (a nondecreasing integer array beginning at zero, one boundary per learner plus the end), and concatenated `question` and binary `label` arrays in original attempt order. Repeated offsets allow empty learners. The historical resampling order used the sorted learner union.
* Each fit uses `DATASET_ARM_METRIC_FOLD_SLOT.npz`. The dataset is `nips_task34`, `assist2009` or `ednet`. The arms are `primary`, `transfer`, `restricted`, `qikt`, `akt` and `simplekt`. The metric is `plain` or `window`. Folds run from 0 through 4 and slots from 0 through 2. The first slot means the arm's own original seed for that fold. Each file stores `learner`, within-learner zero-based `position`, `question`, `label` and `score` between zero and one. The position refers to the full original sequence.
* Supply `index.json` keyed by the exact basenames above, including the roster. Each entry has `sha256` for the normalized file. Each fit entry also has `reference`, the original full-support question AUC on the 0–1 scale. For QIKT and DenoiseKT use `testauc` or `window_testauc`. For AKT and simpleKT use `oriauclate_mean` or `windowauclate_mean`. Never derive the reference from the normalized vector itself. Only index files that passed the preceding provenance checks. The utility cannot authenticate the index or certify its source, training history or release permissions.

Run from the package root with PRIVATE set to the isolated directory. Example commands for NIPS34 are

```sh
python -I supplement/denoise/paired.py "$PRIVATE" nips_task34 qikt
python -I supplement/denoise/paired.py "$PRIVATE" nips_task34 all
```

The first command reports pair-specific results and intersections across the three configurations for each scorer and across all six versions when complete. Repeat it with `akt` and `simplekt`. The second command requires all three controls together per configuration and metric. Missing fits leave the corresponding groups unavailable. Invalid supplied files stop processing. The script fails on duplicate or out-of-range keys, mismatched questions or responses, nonfinite probabilities, discrepancies over 0.0002 AUC, empty support or an undefined full-sample AUC. It cannot detect a coherent but incorrect reassignment of all input keys. The mapping and chain of custody require independent checking.

The NumPy implementation is sufficient. For an optional CPU speedup on a system with a C++17 compiler and OpenMP, build only the supplied implementation into the private work area and pass its path explicitly. Do not load an untrusted shared library.

```sh
g++ -O3 -std=c++17 -fopenmp -shared -fPIC supplement/denoise/weighted.cpp -o "$PRIVATE/weighted.so"
OMP_NUM_THREADS=4 python -I supplement/denoise/paired.py "$PRIVATE" nips_task34 all --library "$PRIVATE/weighted.so"
```

Compare the two implementations on small synthetic ties, missing classes and unequal support before using acceleration. Report all prespecified cells and failures. Do not rank configurations by these output scores. An equal-budget study would additionally need a locked search budget and space for each arm, matching splits and validation-only choices, complete training provenance and matched scored events. The fits audited here do not supply that study.
