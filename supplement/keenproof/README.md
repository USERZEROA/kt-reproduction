# KeenKT after the joint repair

This post hoc audit separates a fitted-model negative control from the sampled validation probes, the current-answer test and the original-versus-retrained comparison. It leaves every historical decision unchanged. Scores and score differences are in **AUC points** (100 times AUC). Probability differences use the original 0–1 scale.

## Start here

From the root of the repository, run the following command with standard Python 3.10 or newer. It needs no dataset, model, network access or installation.

```sh
python -I -B supplement/keenproof/check.py
```

This verifies the bundled digests and checks counts, rank identities, bounds, seed arithmetic, validation selections and synthetic contrasts against one another. It cannot authenticate a private archive, reproduce training or establish a cause. The optional commands below support more extensive checks. Keep assertions enabled.

## What the fitted models show

The primary recipe uses validation-selected release settings. The alternative combines paper-reported and release settings. Each row covers the 15 repaired fits for one recipe and dataset. The pass criterion is strict. A fit passes when its largest absolute full-versus-edited probability difference is below 0.000001. The final two columns give the mean signed and maximum absolute **within-fit** AUC changes, respectively.

| Recipe | Dataset | Joint test pass | Validation pass | Current flip pass | Largest absolute probability change | Mean A−B | Largest absolute A−B |
|---|---|---:|---:|---:|---:|---:|---:|
| Release-based | AS2009 | 0/15 | 15/15 | 15/15 | 1.711e−5 | −1.245e−7 | 2.546e−6 |
| Release-based | AS2015 | 0/15 | 15/15 | 15/15 | 2.038e−5 | −5.740e−8 | 2.096e−5 |
| Paper-informed | AS2009 | 0/15 | 15/15 | 15/15 | 5.242e−5 | +2.226e−7 | 1.019e−6 |
| Paper-informed | AS2015 | 1/15 | 15/15 | 15/15 | 6.199e−6 | +4.261e−6 | 1.299e−5 |

The primary failures involve 3,157 of 928,560 scored fit–position pairs on AS2009 and 2,125 of 2,018,880 on AS2015. The largest discrepancies occur at fold 0, seed 42 and fold 4, seed 42, respectively. Absolute changes never reach 0.0001 in either recipe. Exact ranking changes do occur. Opposite-signed changes can cancel in a mean.

### Why the checks differ

* Full scoring (A) batches up to 128 rows in order. For B, the scorer repeats one row once for each scored position. Each copy keeps the current item and concept, sets the current answer and all subsequent answers and IDs to zero, and supplies a prefix mask. The tensor length stays 200. A and B differ in both content and execution context.
* The separate current-answer check compares a full copy with its flip at the same position, using the same expanded batch layout and full mask. The maximum recorded change for the repaired fits is zero. The archive contains the absolute flip difference, with no separately saved full-copy reference score.
* The validation routine samples three cuts per eligible row. It tests future-answer flips and future-ID substitutions through the cut, a current-answer flip at the cut, and suffix removal through the cut. It also checks that changing the past affects the score. The sampled validation and the matched flip results cannot certify the stricter test comparison. The latter was a registered descriptive control.
* The repaired gate uses a cumulative mean. The repair also zeroes the first attention row when no earlier key exists. In the supplied model version the scoring mask selects external positions. The model reads the supplied sequence mask for contrastive pooling during training. Its evaluation attention uses an internally constructed triangular mask. A combined A−B difference alone cannot establish which input, if any, caused it.

### What can be identified without weights

The original scoring driver retained its validation-best state in memory, restored it for scoring and exported summaries and arrays. The selected-file records provide no authenticated fitted state for replay. Current archive digests were computed during this post hoc check. Agreement with the recorded summaries and file lists cannot by itself establish byte identity back to the original evaluation. A different run or a validation-only state cannot stand in for a missing fit. The saved values identify the total change at every position and the separate absolute current flip. They leave the full-copy score in the edited batch, and hence the contributions of individual suffix changes, unidentified.

A further post hoc check was specified after the overall error summaries, before examining any of these strata. It partitions **every** scored position by the last tensor slot versus all earlier slots and by the current answer. At the last slot (index 199), there is no suffix. If the current answer already equals zero, the scored copy has identical reconstructed IDs and answers in A and B. Other rows, order, layout and execution can still differ. These counts give an empirical lower bound on discrepancies that require no edit to the scored copy’s content.

| Recipe | Dataset | Last slot, current zero | Nonzero differences | At least 0.000001 | Maximum |
|---|---|---:|---:|---:|---:|
| Release-based | AS2009 | 645 | 511 | 11 | 5.662e−6 |
| Release-based | AS2015 | 180 | 87 | 0 | 1.788e−7 |
| Paper-informed | AS2009 | 645 | 366 | 0 | 4.768e−7 |
| Paper-informed | AS2015 | 180 | 49 | 0 | 1.788e−7 |

The last slot with answer one permits only a current-answer change on that copy. Its separate matched flip is zero, yet the primary AS2009 comparison has 25 threshold crossings there. The other three recipe–dataset cells have zero such crossings. Earlier slots can still have unobserved suffix differences. The four categories sum exactly to the counts in each fit. None of these strata identifies a batch-size or roundoff effect in isolation.

### Ranking arithmetic and error bounds

For each fit, the reader checks the order, uniqueness, positions and labels of both arrays, and checks that all fits use identical keys and labels for the dataset. Each positive–negative pair earns one win for a strict ordering and half for a tie. With P such pairs and doubled win counts U and V, the signed change is 50(U−V)/P points. Rank sums and the signed tally of order transitions must agree.

Let R count strict reversals, B broken ties, C created ties and ε the fit's largest absolute probability change. The absolute AUC change is at most 100(R + (B+C)/2)/P. A pair more than 2ε apart under A cannot change order. Counting all pairs within that distance gives the looser bound 100 times their fraction. These are deterministic bounds for the archived score change. They say nothing about unseen fits or the effect of any one input channel.

## CPU comparison with synthetic inputs

The original model and the scoring functions are pinned by SHA-256. The model weights are newly initialised, with seed 42, four blocks, the two repairs and release dimensions. The synthetic questions and concepts use vocabulary sizes (17,737, 123) for the first case and concept-only size 100 for the second. These names indicate dimensions only. No learner inputs are used here.

The mixed batch has 128 rows of length 200. The first four have 6, 33, 129 and 200 valid slots. All 364 scored positions in these rows are used in the same order. First the full pass is compared with a reconstruction with identical reconstructed sequences and masks. Next the same unedited rows are expanded into batches of 5, 32, 128 and 199 copies and repeated unchanged. Within each expanded batch the script then zeroes or flips the current answer, zeroes later answers, zeroes later question and concept IDs, changes only the mask, makes the joint edit with the full mask, and makes the joint edit with the prefix mask. It also compares the original mixed and edited outputs. The historical capture functions independently check the combined edit and flip.

Every contrast is repeated after promoting the same float32 parameters and buffers to float64. This changes calculation precision while retaining the initial quantisation of the parameters. The columns `at_max32` and `at_max64` follow the first maximum of the respective cross-batch joint differences at exactly the same synthetic positions in all contrasts, including the other precision.

All 44 contrasts gave zero maximum within-precision difference and zero AUC shift, including the identical-input cross-batch comparison, both joint edits and every single-channel edit. With all differences tied, the first synthetic position serves as the witness in each precision. This is a negative result for these CPU inputs and initial weights. It does not show that float32 and float64 produce identical scores to one another. It also fails to reproduce the historical discrepancy, so the cause of the fitted-model residuals remains open.

On 23 December 2026 the same command was run on an Intel Xeon E5-2640 v4. Of the 44 rows, 42 were equal to `synthetic.csv`. The other two are float32 comparisons on the AS2015 shape, the mixed batch against the expanded one and against the joint edit. There 2 of the 364 predictions changed by up to 6e-8, the spacing of float32 numbers between 0.5 and 1, and the AUC did not change. The zeros in the table therefore hold for the processor of the archived run and not for every processor.

There is no retrained substitute. A four-core timing run used three full synthetic training steps per dataset shape with 64 rows, augmentation, auxiliary losses, backpropagation and Adam. The first step warmed up the implementation. Using the faster subsequent step, 48 and 193 historical steps per epoch, and the 200-epoch allowance gives a combined projection of 205.77 hours before validation or inference. This projection exceeded the one-day limit, so no real-data training was started. This projection does not predict when early stopping would occur.

## Configuration and uncertainty

The upstream launcher defaults to AS2009, fold 0, seed 3407 and learning rate 0.0001. Selecting AS2015 requires a dataset argument. Both study recipes instead use seeds 42, 1 and 2. Each arm selects a learning rate separately by validation AUC on fold 0, seed 42 from 0.01, 0.001 and 0.0001. All selected rates are 0.001 except the release-based AS2015 repair, which selects 0.0001. `selection.csv` shows the complete validation grid, including matched-rate original and joint results. No unselected test contrast is inferred.

| Parameter | Release-based | Paper-informed |
|---|---:|---:|
| Embedding / feed-forward width | 256 / 512 | 128 / 256 |
| Batch size | 64 | 128 |
| Noise level | 0.30 | 0.20 |
| Inner contrastive / diffusion weights | 0.02 / 0.08 | 0.04 / 0.15 |
| Outer multiplier | 0.02 | 1 |
| Effective contrastive / diffusion weights | 0.0004 / 0.0016 | 0.04 / 0.15 |

The launcher passes the inner weights to the model. The released training loop multiplies the whole auxiliary output by the contrastive weight again. With contrastive training disabled this loop drops both auxiliary terms. The paper-informed recipe adds the model's auxiliary output directly and transfers the AS2009 noise value to AS2015. Both recipes use double-precision binary cross-entropy on selected training slots. The official-loop comparison at the launcher rate and seed used validation only, with a patched training driver. Its AS2015 best epoch was 121 for both loops. It provides no AS2015 default-launcher test score. The archived grid does not supply a matched four-arm test with the gate alone and the first row alone.

The original-minus-retrained estimate compares two selected pipelines. On AS2015 the primary 20.56-point change therefore includes the change in selected learning rate. The primary five-fold gaps by seed range from 2.09 to 2.44 points on AS2009 and from 19.60 to 21.41 on AS2015. The corresponding paper-informed ranges are 1.71 to 1.79 and 15.77 to 16.83. These contrasts do not isolate either repair or explain the published discrepancy.

The repaired primary margins over AKT average −0.57 and −0.64 points. Pairing each training seed with each baseline seed gives ranges of −1.18 to +0.28 and −0.69 to −0.57. The retuned ranges are −1.11 to +0.25 and −0.64 to −0.56. The first dataset spans zero in both comparisons. These nine pairings per comparison share fits. The learner intervals condition on the fitted models. Neither the intervals nor the ranges quantify uncertainty from rerunning selection and training.

## File guide

| Files | Contents |
|---|---|
| `overview.csv`, `positions.csv`, `fits.csv` | Per-recipe summary, pooled absolute errors and individual repaired fits. Quantiles use linear interpolation. `ge6` and `ge4` count absolute changes at least 0.000001 and 0.0001. `maximum` refers to a probability. `gap` is signed A minus B in points. `movement_bound` and `distance_bound` are the two bounds above. |
| `partitions.csv`, `bounds.csv` | The four exhaustive categories per fit and their pooled counts and maxima. Empty maxima use NA. |
| `probes.csv`, `seeds.csv`, `selection.csv` | Validation maxima, responsive-history share, separate test flip, test scores, active loss coefficients, five-fold seed averages and matched-rate validation results. The probe columns `later_answers`, `current`, `later_ids` and `removed` are validation maxima. `history_share` and `test_flip_share_gt4` use strict greater-than. |
| `ranking.csv`, `combinations.csv` | Mean margins, original 95% learner intervals and seed ranges. Individual primary pairings average five saved fold gaps. Retuned endpoints come directly from the archived retuning summary. |
| `validation_loop.csv`, `timing.csv` | Validation-only agreement at launcher defaults and separate synthetic CPU step durations in seconds. Validation differences use the 0–1 scale. |
| `synthetic.csv` | All 11 computational contrasts for both shapes and both precisions. The AUC columns describe synthetic labels only. |
| `measure.py`, `archive.py`, `probe.py`, `check.py` | Pair counter, authorised archive reader, optional original-model synthetic check and offline self-check. |
| `fingerprint.json`, `SHA256SUMS` | Digest of the scored collection and checksums of the supplement files. Neither authenticates the original training process. |

## Optional checks for authorised holders

Run from the package root. The numerical checks used CPython 3.12.16, NumPy 2.5.5, PyTorch 2.11.0 and scikit-learn 1.9.1 on CPU. A CUDA-capable library build was present, with no visible device. Use only materials you already have permission to access. The audit supplies no datasets, predictions, model implementation, checkpoints or access rights to them.

1. With NumPy, independently test the pair counter on all small order transitions and random cases using `python -I -B supplement/keenproof/measure.py`.
2. With NumPy and all 60 authorised repaired archives, set `ARCHIVE` to their common root and `MAP` to a private JSON object mapping aliases to relative file names. Then run the following command.

```sh
python -I -B supplement/keenproof/archive.py --directory "$ARCHIVE" --mapping "$MAP"
```

Aliases follow `RECIPE_DATASET_FOLD_SEED.npz`, for example `release_AS2009_0_42.npz`. If those aliases already name the files, omit the mapping. The collection hash is SHA-256 over concatenated binary SHA-256 digests, with recipe (release, informed), dataset (AS2009, AS2015), fold (0–4) and seed (42, 1, 2) nested in that order. Only the original scored bytes qualify. The reader rejects changed bytes, links, unexpected members and object loading. It compares the fit, pooled and partition tables byte for byte. Other tables require their respective historical summaries.

3. With NumPy, PyTorch, scikit-learn and a separately obtained authorised copy of `KeenKT.py`, set `MODEL` to that file and allocate four CPU cores. The following command prints the synthetic table. It took 27 minutes on an Intel Xeon E5-2640 v4. Floating-point results can vary with hardware and libraries.

```sh
python -I -B supplement/keenproof/probe.py --model "$MODEL"
```

The external file is the release model at commit `911e4e460b0e2ddb25142fb3c7e46123c1043690`, SHA-256 `5e7d417bcb432a0d17d41af5892ed3b14c78e2b910ff1bb77f60ffaf84ab03a9`. The bundled scoring driver is `study/kt16d_keenkt.py`, SHA-256 `c7e9f63b50ce09047f52bd35df7829e50a575a6754b8387bbef05f6d9a69f4e1`. The probe excludes one statically unused relative import from the external syntax tree, uses the driver's model and repair functions on CPU, and avoids its training entry point. The archive checks require no external model code. The package licence covers the study additions. The external model remains subject to its own Apache 2.0 licence.
