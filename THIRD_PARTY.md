# Third-party material and limits of reuse

The top-level licence covers the study authors' own contributions to the extent they may license them. It does not grant rights to data, external implementations or other third-party materials. A public repository alone does not establish permission to redistribute its contents.

| Component | Source and terms | What this package contains |
|---|---|---|
| KeenKT | HubuKG/KeenKT, commit 911e4e460b0e2ddb25142fb3c7e46123c1043690, Apache License 2.0 | Modified `KeenKT_Code/train/wandb_train.py` as `study/wandb_train_p2s3.py`, with a change notice and the licence in `licenses/KeenKT-Apache-2.0.txt`. The model and its data are external. |
| pyKT | pykt-team/pykt-toolkit, commit ccbaf37b07e3e7ff7b2415475b2faacb967d54ea, MIT | `patches/pykt_ccbaf37b.diff` includes upstream context. Preserve `licenses/pyKT-MIT.txt` with the patch and adapters. No full checkout. |
| FINER | hyLiu1994/FINER, commit cdc5dc6684cec30cd1f531a5f8416be0b196c994, files listed in `frozen/finer_tree.sha256` | No explicit repository licence file found. No upstream module or bundled dataset included. The study's wrapper requires an authorized checkout. |
| AKT | arghosh/AKT, commit 01b7e8d7d7c862cabc9467108e3e7f2555653a88, MIT | Counts from its ASSISTments 2009 files with question ids (`supplement/siblings/`). No code or data included. |
| DenoiseKT | cuiying-111/DenoiseKT, commit 2499805f3e789dab20be2f70086d9c07cc712609 | No explicit repository licence file found. A packaging classifier alone leaves the grant uncertain. The study records numerical settings, with an adapter to the separately obtained pyKT implementation. No code from the release fork or graph files included. |

`study/kt16b_keenkt.py`, `kt16c_keenkt.py`, `kt16d_keenkt.py`, `kt16d_s3.py` and `kt19c_audit.py` replace KeenKT's gate and attention functions at run time. The replacements follow the signatures and formulas of `KeenKT_Code/models/KeenKT.py` and are changed as described in the paper; the Apache licence above applies to them. `study/kt19b_audit.py`, `kt19c_audit.py` and `kt19d_validate.py` contain short parts of pyKT's evaluation code (MIT).

The modified KeenKT training driver handles the training return type, loads the checkpoint that was saved and removes references to undefined variables. The wrapper instruments validation, checkpoint selection and comparisons. The release root inspected at the stated commit had a licence and no separate NOTICE. The pyKT patch changes tensor placement and timestamp-column conversion. The package does not grant permission to fetch restricted material or to use external code beyond the rights supplied by its owner.

The public FINER adapter for the shortcut-free branch checks the SHA-256 of `Utils/LearningPatternTrie.py` in the user's authorized checkout against the recorded source. In memory it disables a single conditional at line 164 of that version. The external file stays unchanged. This distribution choice avoids including the upstream lookup method. On bundled fold 1 with seed 1, the adapter and the study's repair gave identical lookup arrays and identical predictions at the same weights (`supplement/finer/RESULTS.md`). Other folds and seeds were not compared. The reported scores always come from the original frozen summaries. The common zero-frequency adaptation is described separately.

`refs_evidence/` holds published values and bibliographic records with their sources. No participant records, model checkpoints or timestamp receipts are part of the repository. Consult the relevant custodians' terms before using any external dataset. Do not redistribute private outputs created by the optional data-dependent workflow.
