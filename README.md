# Reproducing Three Knowledge Tracing Models

Code, a summary of the registered rules and aggregate results for the paper [Reproducing Three Knowledge Tracing Models](https://arxiv.org/abs/2612.48888). It reproduces KeenKT, FINER and DenoiseKT from their released code, with sparseKT and AT-DKT as anchors from IR venues, and traces three routes by which the answer being predicted can reach its own prediction: through the network, through a lookup built before the forward pass, and through sibling rows of one attempt.

![Three routes from an answer to its own prediction, and the lead of each model before and after the route is closed](figures/figure1.png)

Figure 1 of the paper, in AUC points. Retrained with both network paths closed, KeenKT goes from 19.92 points above AKT to 0.64 below on ASSISTments 2015; its maintainers have since closed both paths. Retrained without the dependence on the current answer in its lookup, FINER goes from 8.44 points above DKT to 0.19 below on its bundled ASSISTments 2009 data. On EdNet, scoring every concept row instead of each question once raises AUC by 26.61 to 28.31 points, mostly because the rows repeat the answer. The paper also covers DenoiseKT, the two anchors and a prefix audit of 32 pyKT implementations.

| You want to | Go to |
|---|---|
| check the numbers of the paper, without data or a GPU | [step 1](#1-check-the-papers-numbers-no-data-no-gpu) |
| fit one fold of KeenKT and FINER with and without the repair, and of DenoiseKT | [steps 2 to 4](#2-keenkt-one-fold-before-and-after-the-repair) |
| audit a pyKT model for access to later answers | [step 5](#5-the-prefix-audit-on-two-models) |
| find the source of a table or figure | [table below](#where-the-tables-and-figures-come-from) |
| read the rules, codes, labels and further checks | [ARCHIVE.md](ARCHIVE.md) |

## Quick start

### 1. Check the paper's numbers (no data, no GPU)

Use Bash and Python 3.10 or newer; the standard library is enough. Work in a copy, because the table generator writes to `tables/`.

    bash tests/run_tests.sh

The script takes a few seconds and exits with code 0 if every check passes. It verifies the hashes of the 54 result files, extracts 38 of them again from the archived readings, recomputes the 24 registered labels, rebuilds the rows of Tables 2 to 9, 11 and 12 and the values of both figures, and recomputes the post hoc values that stand only in the text. To print the rows:

    python3 -I -B -X utf8 scripts/paper_rows.py

### 2. KeenKT, one fold before and after the repair

This step trains two models. It needs Linux, one CUDA GPU, Git and Python 3.12. Start in an empty working folder and set `ART` to the absolute path of this repository. Packages, pyKT and KeenKT come first:

    python3.12 -m venv env && . env/bin/activate
    pip install -r "$ART/requirements.txt"

    git clone https://github.com/pykt-team/pykt-toolkit pykt
    git -C pykt checkout ccbaf37b07e3e7ff7b2415475b2faacb967d54ea
    git -C pykt apply "$ART/patches/pykt_ccbaf37b.diff"
    pip install --no-deps -e pykt

    git clone https://github.com/HubuKG/KeenKT keenkt_src
    git -C keenkt_src checkout 911e4e460b0e2ddb25142fb3c7e46123c1043690
    mkdir -p keen/keenkt pykt/data/assist2009 out
    cp keenkt_src/KeenKT_Code/models/KeenKT.py keenkt_src/KeenKT_Code/models/utils.py keen/keenkt/

pyKT then prepares the data. Download `skill_builder_data_corrected_collapsed.csv` (ASSISTments 2009-2010, linked from [pyKT's dataset page](https://pykt-toolkit.readthedocs.io/en/latest/datasets.html)) into the working folder. The file is in Latin-1 (our copy: 64,412,812 bytes, SHA-256 `162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da`) and pyKT reads UTF-8, so convert it first.

    iconv -f ISO-8859-1 -t UTF-8 skill_builder_data_corrected_collapsed.csv > pykt/data/assist2009/skill_builder_data_corrected_collapsed.csv
    (cd pykt/examples && python data_preprocess.py --dataset_name assist2009)
    (cd pykt && sha256sum -c "$ART/frozen/assist2009_prepared.sha256")

The last command compares the 14 prepared files with those of the study. Now fit the original model, then the repaired one. The driver checks the MD5 of `KeenKT.py` before it starts.

    python -I "$ART/study/kt16d_keenkt.py" "$PWD/pykt" "$PWD/keen" --preset released --dataset assist2009 \
        --fold 0 --seed 42 --lr 0.001 --variants original --save_pred --out "$PWD/out"
    python -I "$ART/study/kt16d_keenkt.py" "$PWD/pykt" "$PWD/keen" --preset released --dataset assist2009 \
        --fold 0 --seed 42 --lr 0.001 --variants causal --zeropad_fix --save_pred --out "$PWD/out"

For ASSISTments 2015, use `--dataset assist2015`, and `--lr 0.0001` for the repaired model; the pyKT repository contains this dataset already prepared. Each run writes one JSON file. The model of the comparison is AKT, trained by pyKT's own script with its defaults:

    python -I "$ART/study/kt20b_pykt_baselines.py" "$PWD/pykt" --datasets assist2009,assist2015 --models akt --folds 0 \
        --parallel 1 --out "$PWD/out/akt_f0"

The AKT scores are in `out/akt_f0/results.jsonl`. Our fits of fold 0, KeenKT with seed 42 (`supplement/keenproof/probes.csv`) and AKT with pyKT's default seed 3407:

| Version | Field | ASSISTments 2009 | ASSISTments 2015 |
|---|---|---:|---:|
| original | `original.A_test_auc_as_reported` | 0.8611 | 0.9355 |
| both paths closed | `causal_se.A_test_auc` | 0.8383 | 0.7197 |
| AKT | `testauc` | 0.8513 | 0.7253 |
| original | `original.own_label_flip_max_dp` | 0.9995 | 1.0000 |
| both paths closed | `causal_se.own_label_flip_max_dp` | 0 | 0 |

The last two rows give KeenKT's largest change of a test prediction when only the current answer is flipped. Over five folds and three seeds the AUCs are 86.11 and 83.84 points on ASSISTments 2009 and 92.49 and 71.93 on ASSISTments 2015, against 84.42 and 72.58 for AKT. Training is not deterministic, so your values will differ somewhat. Over 30 executions the original scored 85.53 to 86.62 and 84.48 to 95.28, and the repaired model 81.68 to 84.23 and 71.75 to 72.05 (`results/keenkt/per_run_g1r.csv`).

Training of the original version can stop with `CUDA error: device-side assert triggered`, because the loss receives a prediction that is not a number between 0 and 1. This happened three times in the study and once in our repeat of 23 December. Each time a second run of the same command ended normally.

On 23 December 2026 we ran all commands of steps 2 to 5 again in an empty folder. On ASSISTments 2009 KeenKT scored 0.8602 before the repair and 0.8342 after it, in 19 and 21 minutes on an RTX A5000, and AKT 0.8510, in 22 minutes. On ASSISTments 2015 the scores were 0.9462, 0.7200 and 0.7269, in 178, 41 and 27 minutes. Flipping the current answer moved a prediction by up to 0.9974 on ASSISTments 2009 and 1.0000 on ASSISTments 2015 before the repair and by 0 after it. The released preset used 8.5 GB of GPU memory.

### 3. FINER, one fold with and without reuse

This step uses the environment of step 2 and one CUDA GPU. FINER brings its own data, so pyKT is not needed. The two hash lists cover FINER's code and its ASSISTments 2009 files.

    git clone https://github.com/hyLiu1994/FINER finer
    git -C finer checkout cdc5dc6684cec30cd1f531a5f8416be0b196c994
    (cd finer && sha256sum -c "$ART/frozen/finer_tree.sha256" "$ART/frozen/finer_data.sha256")

    python -I "$ART/study/finer_own.py" "$PWD/finer" "$PWD/finer/Data/assist2009" --data_fold 1 --train_seed 1 \
        --variant official --config readme --probe_split none --save_pred --out "$PWD/out"
    python -I "$ART/study/finer_own.py" "$PWD/finer" "$PWD/finer/Data/assist2009" --data_fold 1 --train_seed 1 \
        --variant fixed --config readme --probe_split none --save_pred --out "$PWD/out"
    python -I "$ART/study/finer_own_dkt.py" "$PWD/finer" "$PWD/finer/Data/assist2009" --data_fold 1 --train_seed 1 \
        --config readme --out "$PWD/out"

Our fits of fold 1 with seed 1 (`supplement/finer/archive.csv`), and the means over five folds and three seeds:

| Version | Field | Fold 1, seed 1 | Mean, AUC points |
|---|---|---:|---:|
| reuse (`official`) | `test_auc_finer` | 0.8943 | 89.40 |
| no reuse (`fixed`) | `test_auc_finer` | 0.8090 | 80.77 |
| DKT | `test_auc_finer` | 0.8095 | 80.96 |

A second fit of the two FINER versions of this fold on a CPU gave 0.8930 and 0.8079 (`supplement/finer/RESULTS.md`). `--probe_split none` skips a probe that flips every tested answer after the fit. In the 30 archived fits of these two versions the probe took 11 to 20 minutes.

In our repeat on 23 December the two FINER versions scored 0.8953 and 0.8085, in four minutes each, and DKT 0.8096, in one minute.

### 4. DenoiseKT, one fold with the released settings

This step uses the environment and the pyKT folder of step 2 and one CUDA GPU. pyKT contains DenoiseKT but not the question-concept graph that the model loads. The first command writes this file into the dataset folder. The second command trains fold 0 with the parameters released for it; `study/p2m7_released_cfg.json` holds those of the other folds and datasets.

    python -I "$ART/scripts/denoisekt_graph.py" "$PWD/pykt" assist2009
    python -I "$ART/study/kt20b_pykt_baselines.py" "$PWD/pykt" --datasets assist2009 --models denoisekt --folds 0 \
        --parallel 1 --out "$PWD/out/denoisekt_f0" --set_param batch_size=64 \
        --train_args "--seed 42 --dropout 0.1 --dropout1 0.4 --bf 0.9 --final_fc_dim 64 --final_fc_dim2 64 --d_model 256 --d_ff 64 --num_attn_heads 4 --n_blocks 4 --learning_rate 0.0001"

The scores are in `out/denoisekt_f0/results.jsonl`. Our fit of this fold (`supplement/denoise/fit_scores.csv`, arm `transfer`), and the means over five folds and three seeds:

| Scoring | Field | Fold 0, seed 42 | Mean, AUC points | Published |
|---|---|---:|---:|---:|
| plain | `testauc` | 0.7880 | 78.69 | 78.98 |
| window | `window_testauc` | 0.7907 | 78.91 | 78.98 |

On 23 December the fit scored 0.7881 and 0.7907, in three minutes on an RTX A5000. The baselines of Table 3 are runs of the same driver with `--models qikt`, `akt` or `simplekt`, without `--set_param` and `--train_args`. On ASSISTments 2009, fold 0 of QIKT scored 0.7827 in 3 minutes (archived fit 0.7806) and fold 0 of simpleKT 0.8388 in 11 minutes (0.8387).

### 5. The prefix audit on two models

The audit works without a trained model and without a GPU. It uses the environment and the pyKT folder of step 2.

pyKT keeps a `.pkl` cache of each file it has loaded in the dataset folder. The caches of its concept-level loader, which serves AKT, DKT and simpleKT, belong to the kind of device that wrote them. Such a cache from a GPU cannot be read on a computer without one. With one from a CPU, training simpleKT on a GPU stops at the first batch. Delete the caches whenever you change between the two. The first command does this, and pyKT writes them again.

    rm -f pykt/data/assist2009/*.pkl
    bash "$ART/run_audit.sh" "$PWD/pykt" --models akt,dkt --datasets assist2009 --out "$PWD/out/audit"

Both models must pass in all six conditions: three seeds, each as built and with zero-initialised parameters randomised. Near the end of the output stands `CONTROLS {"akt": true, "dkt": true}`, and the last line is `models with errors: none`. In four repeats both models passed. They took between 23 and 43 minutes on four CPU threads of different processors, nearly all of it for AKT.

The paper's audit covers 32 implementations on two datasets and adds planted faults. For ASSISTments 2009 we ran 30 of them with the faults on a GPU and the two slowest, SKVMN and GKT, on a CPU:

    bash "$ART/run_audit.sh" "$PWD/pykt" --models g1,g2,g3,g4 --datasets assist2009 --out "$PWD/out/audit_30" --inject --allow-placeholders
    rm -f pykt/data/assist2009/*.pkl
    CUDA_VISIBLE_DEVICES= bash "$ART/run_audit.sh" "$PWD/pykt" --models g1s,g1g --datasets assist2009 --out "$PWD/out/audit_2"

`--allow-placeholders` lets the script write stand-ins for the graphs of hcgKT and cgmKT into the dataset folder, as in the paper. It would also replace a missing graph of DenoiseKT, so write that one first with the command of step 4. On 23 December the GPU part took 56 minutes on an RTX A5000, with the loader caches already written. SKVMN took 9 minutes and GKT 31 on four CPU threads. Each of the 32 implementations had the outcome listed in `results/audit/models.csv`, and each of the 192 settings of the planted faults the same detection as in our archived run.

For NIPS34, prepare the data as described in `supplement/authorized_workflow.md`. Then replace `assist2009` by `nips_task34` in the `denoisekt_graph.py` command of step 4 and in the commands above. Writing the loader caches took 15 minutes on a CPU, and the GPU part then took 35 minutes, SKVMN 11 and GKT 33. All 32 outcomes and all 192 detections again agreed. The same file describes the further checks.

The expected values in steps 2 to 4 are archived fits. They were made with the study's own copies of the drivers. `study/MANIFEST.tsv` and `supplement/source_changes.tsv` list what was edited in the public copies. The public FINER driver switches the reuse branch off in memory after checking the source file; at the same weights it gave the same predictions as the study's repair (`supplement/finer/RESULTS.md`).

## Where the tables and figures come from

`scripts/paper_rows.py` formats existing values from the files below and lists the SHA-256 of each. The scripts in the last column are in `study/`. They made the registered readings from the predictions, which are not included, and their outputs are in `frozen_outputs/`.

| Paper | Files | Registered reading |
|---|---|---|
| Table 1, audit edits | definitions in `study/kt19c_audit.py` | - |
| Table 2, scores | `results/published_values.csv`, `results/keenkt/reproduction.csv`, `results/finer/versions.csv`, `results/denoisekt/absolute.csv` | `p2_stats3.py` (g1r, g1p, g2, D, B), `p2_stats2_err1.py` (DenoiseKT, our tuning) |
| Table 3, gains | `results/keenkt/keenkt_minus_akt.csv`, `results/ir_anchors/gains.csv`, `results/denoisekt/gains.csv`; released settings: `supplement/denoise/contrasts.csv` (post hoc) | `p2_stats3.py` (keen_akt), `p2_stats3ir2.py` and `p2_stats3ir_err1.py` (anchors), `p2_stats3g5d.py` (DenoiseKT) |
| Table 4, leads | `results/keenkt/keenkt_minus_akt.csv`, `results/unit/keenkt_sibling_split.csv` and `keenkt_sibling_split_gaps.csv`, `results/finer/versions.csv`, `refs_evidence/24_finer_table3.csv` (published DKT); seed pairs: `results/keenkt/keenkt_minus_akt_seed_combinations.csv`; margins by seed and retuning: `seeds.csv` and `retune.csv` in `supplement/crosscheck/derived/` | `p2_stats3.py` (keen_akt, g2), `p2_stats3d.py` (g2d), `p2_stats_ac.py` (seed pairs) |
| Table 5, FINER's Table III | `refs_evidence/24_finer_table3.csv`, `supplement/finer/conditions.csv` | none (post hoc) |
| Table 6, FINER versions | `results/finer/versions.csv`, `supplement/crosscheck/derived/bundle.csv` | `p2_stats3.py` (g2), `p2_stats3d.py` (g2d), `p2_stats2_err1.py` (port) |
| Table 7, audit | `positive_controls.csv`, `in_network.csv`, `counts.csv`, `models.csv` and `ir_venue_models.csv` in `results/audit/` | `p2_stats2.py` (planted faults), `p2_stats3e_j2v4.py` with `p2_stats3e_v4.py` (g4e) |
| Table 8, scoring unit | `results/unit/kcmask.csv`; text: `results/unit/kcdedup.csv` | `p2_stats2.py`, `p2_stats3.py` (kcdedup) |
| Table 9, EdNet by model | `supplement/units/estimates.csv` | none (post hoc) |
| Table 10, rules | [ARCHIVE.md](ARCHIVE.md#registered-rules), `registration/` | - |
| Table 11, KeenKT recipes | `reproduction.csv`, `paths.csv` and `initial_budget.csv` in `results/keenkt/`, `frozen_outputs/p2_stats2/p2_stats2.json`; text: `results/keenkt/contrastive_off.csv` | `p2_stats2.py` (two earlier budgets), `p2_stats3.py` (g1r, g1p), `p2_stats3x.py` (extended preset), `p2_stats3e_v3.py` (no contrastive learning) |
| Table 12, anchor scores | `results/ir_anchors/absolute.csv` | as for Table 3 |
| Table 13, protocols | `supplement/comparability.md`, section 5 | none (post hoc) |
| Text, Sections 3, 5.1 and 5.2: repeated records in FINER's file, pyKT's question-level values, KeenKT on Algebra, Bridge and NIPS34 | `supplement/siblings/` | none (post hoc) |
| Figure 1 | values of Tables 4 and 8 | as there |
| Figure 2 | values of Tables 2, 4 and 11 | as there |

## Data

No learner data, predictions or upstream model code are included. ASSISTments 2009 and 2015, Algebra 2005, Bridge to Algebra 2006, NIPS34 and EdNet come from the sources listed in [pyKT's dataset guide](https://pykt-toolkit.readthedocs.io/en/latest/datasets.html), and FINER's repository contains the ASSISTments 2009 files that it uses. `frozen/` holds the digests of the prepared files. [supplement/authorized_workflow.md](supplement/authorized_workflow.md) describes the workflow with all datasets.

## Layout

| Path | Content |
|---|---|
| `scripts/` | Tables, labels and values of the paper from the archived summaries |
| `study/` | Training drivers, audit, scoring and the scripts of the registered readings |
| `results/` | Summary files behind the tables (54, hashed in `FROZEN.json`) |
| `frozen_outputs/` | Outputs of the registered readings |
| `supplement/` | Post hoc analyses, one folder per question, and notes on comparability and chronology |
| `registration/` | Dates and digests of the registered rules |
| `refs_evidence/` | Published values and venues with their sources |
| `tests/`, `tables/` | Core check with its expected rows, and the rebuilt archived tables |
| `frozen/`, `patches/` | Digests of upstream code and prepared data; the four one-line changes to pyKT |
| `figures/` | Figure 1 of the paper, shown above |

## Citation

```bibtex
@misc{yu2026reproducing,
  title         = {Reproducing Three Knowledge Tracing Models},
  author        = {Haiwei Yu},
  year          = {2026},
  eprint        = {2612.48888},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.48888}
}
```

## License

The code written for this study is under the MIT licence ([LICENSE](LICENSE)). One training driver is modified from KeenKT (Apache License 2.0), and the pyKT patch contains lines of pyKT (MIT); both licences are in `licenses/`. FINER and DenoiseKT state no licence, so none of their code is included. [THIRD_PARTY.md](THIRD_PARTY.md) has the details.
