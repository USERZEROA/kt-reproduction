# Authorized CPU execution

The standard-library check in the README is the default entry. The following optional commands need separately authorized resources. Run from the artifact root in a private CPU-only environment with write access only to a fresh output area and temporary storage. Do not run with optimizations that disable assertions. Use isolated Python. The commands make no network requests.

## External code

Supply the patched pyKT checkout specified in the artifact and the two independently obtained KeenKT model files from the version in the third-party notice. Set `PYKT` to the pyKT root and `KEEN` to a directory containing `KeenKT.py` and its adjacent `utils.py`. Set `OUTPUT` to a new private parent for results. The engine checks the 101 Python files under pyKT, its model defaults file, three launcher files, both KeenKT sources, and the study scripts before using them. It imports checked dependencies from an isolated temporary copy. The accepted hashes identify byte versions. They convey no rights to third-party code. They were taken from the study's copy, in which `pykt/models/que_base_model.py` has Windows line endings. A checkout made as the main README describes has Unix line endings there, and the engine rejects it with "unrecognized bytes". Restore them in the private checkout first:

```sh
sed -i 's/$/\r/' "$PYKT/pykt/models/que_base_model.py"
```

We used CPython 3.12.16, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.9.1 and PyTorch 2.11.0 with a CUDA-enabled build running exclusively on CPU. The CPU environment of the main package, `requirements-reader.txt` with PyTorch 2.11.0+cpu, also runs `synthetic.py`. Use one numerical thread per worker. Last-bit changes across builds or hardware can affect threshold comparisons.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -IB supplement/controls/synthetic.py --pykt "$PYKT" --keen "$KEEN" --out "$OUTPUT/artificial"
```

Match `controls.csv` to `candidate.csv` and `augmentation.csv` to `candidate_augmentation.csv`. On 23 December 2026 we ran the command twice on one thread of an Intel Xeon E5-2640 v4, with the CUDA-enabled build and in the CPU environment. Each run took 68 minutes and gave the same comparison. `augmentation.csv` was byte-identical. In `controls.csv` 658 of the 1,200 rows were equal. In the others the maxima differed by up to 3.5e-6 and the counts of changes above the threshold by up to 5. No count moved between zero and a positive number, so every check had the same outcome. A holder of the original study drivers can add `--original-study "$ORIGINAL_STUDY"` and use another new output directory. It must contain the original audit, validation and KeenKT driver files. This path corresponds to `original.csv` and `original_augmentation.csv`. It does not use any training or test rows. For the historical audit the aggregate records are the starting point. The new command does not replay the old study's test inputs.

## Previously scored fits

This entry only accepts the two specific files, their saved configurations and the combined training/validation source bound to this check. Holders must verify the study's original records independently before supplying them. Confirm the default AKT re-score status, model, dataset, seed, fold, absence of dropped rows and recorded file checksum. For KeenKT, confirm the selected epoch file in the release-loop comparison and identical selected and handed-off state digests. Check the original validation input digest and dataset dimensions. Do not substitute retrained models, cached dataset objects, unverified files or new splits.

Point `VALIDATION` to the authorized sequence CSV, `AKT_MODEL` and `KEEN_MODEL` to the two approved states, and `AKT_CONFIG` and `KEEN_CONFIG` to their run configurations. No such inputs are in the artifact.

```sh
python -IB supplement/controls/native.py \
  --pykt "$PYKT" --keen "$KEEN" --validation "$VALIDATION" \
  --akt-fit "$AKT_MODEL" --akt-config "$AKT_CONFIG" \
  --keen-fit "$KEEN_MODEL" --keen-config "$KEEN_CONFIG" \
  --out "$OUTPUT/fitted"
```

Compare `validation.csv` and `support.csv` to the distributed files. The default is one worker. On a compatible Linux CPU allocation, `--workers 4` uses four processes with one numerical thread each. The archived study definitions were used for fitted inference. Their selected scoring and edit definitions agree with the supplied versions at the syntax-tree level. The optional original-study argument accepts the archived scripts under their own digest checks.

The driver checks SHA-256 before reading the two approved state files. It reads only numbered tensor storages and the byte-order marker from the KeenKT archive, using model geometry and verifying the handoff content hash. For AKT it also checks the historical file checksum and uses restricted weights-only loading on CPU. Both paths require strict key, shape, type, finiteness and final-state checks. No general pickle loading or cached dataset reads are needed. The input digest covers the full CSV. The analysis uses only fold zero and constructs a compact in-memory CSV with synthetic row indices for the selected batches. A checksum failure, unsupported archive layout, unexpected mask, ambiguous state or aborted run must remain a failure. Keep all diagnostics private.

## Locations in the supplied code

* `engine.py` pins source versions, reads the selected model states, captures actual scorer selections and compares the study adapter.
* `synthetic.py` calls the study driver's original batch audit, reconstructs its comparison order independently and checks the mapping against the recorded calls.
* `native.py` builds question occurrences, applies the validation edits and aggregates to the model and probe level. The diagnostic observes selected outputs in memory. It never saves predictions or computes a study test metric.
* `timing.py` needs only the standard library. Its example exposes the consequences of holding an answer-dependent feature constant. 
* In the artifact's `study/` directory, the relevant functions are `audit_batch`, `build_any`, `build_keenkt`, `predict`, `predict_keenkt`, `variant_patch` and `rerandomize` in `kt19c_audit.py`, `draw_cuts`, `g4_record_positions` and `encode_rows` in `kt19d_validate.py`, and `new_model`, `add_uncertainty_aug`, `predict`, `auc_standard` and `iso_checks` in `kt16d_keenkt.py`. The historical cached and rebuilt treatments are documented in `kt19f_finer_audit.py`. The full third-party implementations remain external.
