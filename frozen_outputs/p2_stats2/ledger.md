# this study result ledger (unique key: dataset, model, version, budget, fold, seed)

rows 1310; by role {'main': 831, 'smoke': 6, 'tuning': 30, 'companion_gated': 150, 'audit_file': 18, 'error_snapshot': 2, 'unused': 2, 'failed_attempt': 93, 'audit_record': 178}
P2-05 selected lr (p2_05_selection.json (fold-0 validation)): {'assist2009|causal_zp': '0.001', 'assist2009|original': '0.001', 'assist2015|causal_zp': '0.001', 'assist2015|original': '0.001'}

## Duplicate keys

- none

## Missing cells of the expected grids

- P2-08 EdNet input dedup (p2_kcmask2 names files after the checkpoint folder: ednet_<model>_f<k>): 20 missing, e.g. ['ednet | akt | kcdedup | pykt_default | 0 | default', 'ednet | akt | kcdedup | pykt_default | 1 | default', 'ednet | akt | kcdedup | pykt_default | 2 | default', 'ednet | akt | kcdedup | pykt_default | 3 | default', 'ednet | akt | kcdedup | pykt_default | 4 | default']

## Unrecognised names (not used in any table)

- p2_results/kcmask_dedup/.ednet_akt_f0.2160615.txt
- p2_results/finer_own/
- p2_results/keenkt_cl/
- p2_results/smoke_r1/

## Void (never opened)

- p2_results/p2_stats.json  (v1 output, void: never opened)
- p2_results/p2_stats.md  (v1 output, void: never opened)

## Containers (keys inside the file)

- p2_results/keenkt/p2_05_selection.json: P2-05 lr selection on fold-0 validation
- p2_results/keenkt/p2_05_selection.txt: P2-05 lr selection on fold-0 validation
- results_seed/s1_lr0.0001_do0.05/results.jsonl: pyKT runs, seed 1; keys inside (parsed in full mode)
- results_seed/s1_lr0.0001_do0.1/results.jsonl: pyKT runs, seed 1; keys inside (parsed in full mode)
- results_seed/s1_lr0.001_do0.05/results.jsonl: pyKT runs, seed 1; keys inside (parsed in full mode)
- results_seed/s1_pykt_default/results.jsonl: pyKT runs, seed 1; keys inside (parsed in full mode)
- results_seed/s2_lr0.0001_do0.05/results.jsonl: pyKT runs, seed 2; keys inside (parsed in full mode)
- results_seed/s2_lr0.0001_do0.1/results.jsonl: pyKT runs, seed 2; keys inside (parsed in full mode)
- results_seed/s2_lr0.001_do0.05/results.jsonl: pyKT runs, seed 2; keys inside (parsed in full mode)
- results_seed/s2_pykt_default/results.jsonl: pyKT runs, seed 2; keys inside (parsed in full mode)
- baselines_cluster.jsonl: pyKT baselines (KC and question level); keys inside (parsed in full mode)

## Notes

- none

## Rows per source and role

- baselines_cluster | failed_attempt | pykt | pykt_default: 93
- baselines_cluster | main | pykt | pykt_default: 320
- kt16 | main | causal_gate | kt16: 30
- kt16 | main | original | kt16: 30
- kt16b | main | causal_gate | kt16_rerun_pred: 10
- kt16b | main | causal_zp | kt16: 30
- kt16b | main | causal_zp | paper_lr0.0001: 2
- kt16b | main | causal_zp | paper_lr0.001: 30
- kt16b | main | causal_zp | paper_lr0.01: 2
- kt16b | main | original | kt16_rerun_pred: 10
- kt16b | main | original | paper_lr0.0001: 2
- kt16b | main | original | paper_lr0.001: 30
- kt16b | main | original | paper_lr0.01: 2
- kt16b smoke | smoke | smoke | smoke: 4
- kt17 | main | leap_recon | kt17_e200: 10
- kt17 (P2-11) | main | question_level | kt17_e200: 60
- kt17 (file of another study) | companion_gated | question_level | kt17_e200: 150
- kt17 --audit | main | audit_kt17 | kt17_e200: 8
- kt18 | main | fixed | kt18: 10
- kt18 | main | fixed_oof | kt18: 10
- kt18 | main | official | kt18: 10
- kt18b | main | fixed | kt18: 20
- kt18b | main | fixed_oof | kt18: 20
- kt18b | main | official | kt18: 20
- kt19 | unused | posctl:kt19 (6 backbones) | len200: 2
- kt19b | audit_file | audit:audit_kt19b | len200: 2
- kt19b | audit_file | audit:audit_kt19b_cgmkt | len200: 2
- kt19b | audit_file | audit:audit_kt19b_len100 | len100: 2
- kt19b | audit_file | audit:audit_kt19b_p209 | len200: 2
- kt19b | audit_file | audit:audit_kt19b_que | len200: 2
- kt19b | audit_file | audit:audit_skvmn | len200: 2
- kt19b | audit_file | audit:audit_skvmn_len100 | len100: 2
- kt19b | audit_file | posctl:posctl_kt19b | len200: 2
- kt19b | audit_file | posctl:posctl_kt19b_que | len200: 2
- kt19b | audit_record | audit:audit_kt19b | len200: 76
- kt19b | audit_record | audit:audit_kt19b_cgmkt | len200: 2
- kt19b | audit_record | audit:audit_kt19b_len100 | len100: 76
- kt19b | audit_record | audit:audit_kt19b_p209 | len200: 4
- kt19b | audit_record | audit:audit_kt19b_que | len200: 10
- kt19b | audit_record | audit:audit_skvmn | len200: 6
- kt19b | audit_record | audit:audit_skvmn_len100 | len100: 4
- kt19b | error_snapshot | posctl_errors:posctl_kt19b | len200: 2
- p2_kcmask | main | kcmask | pykt_default: 100
- p2_kcmask smoke | smoke | smoke | smoke: 2
- pykt_preds | main | official | lr0.0001_do0.05: 5
- pykt_preds | main | official | lr0.0001_do0.1: 5
- pykt_preds | main | official | lr0.001_do0.05: 5
- pykt_preds | tuning | official | lr0.0001_do0.05: 2
- pykt_preds | tuning | official | lr0.0001_do0.1: 2
- pykt_preds | tuning | official | lr0.0001_do0.2: 3
- pykt_preds | tuning | official | lr0.0001_do0.3: 3
- pykt_preds | tuning | official | lr0.001_do0.05: 2
- pykt_preds | tuning | official | lr0.001_do0.2: 3
- pykt_preds | tuning | official | lr0.001_do0.3: 3
- pykt_preds | tuning | official | lr1e-05_do0.05: 3
- pykt_preds | tuning | official | lr1e-05_do0.1: 3
- pykt_preds | tuning | official | lr1e-05_do0.2: 3
- pykt_preds | tuning | official | lr1e-05_do0.3: 3
- results_seed/s1_lr0.0001_do0.05 | main | official | lr0.0001_do0.05: 5
- results_seed/s1_lr0.0001_do0.1 | main | official | lr0.0001_do0.1: 5
- results_seed/s1_lr0.001_do0.05 | main | official | lr0.001_do0.05: 5
- results_seed/s1_pykt_default | main | pykt | pykt_default: 10
- results_seed/s2_lr0.0001_do0.05 | main | official | lr0.0001_do0.05: 5
- results_seed/s2_lr0.0001_do0.1 | main | official | lr0.0001_do0.1: 5
- results_seed/s2_lr0.001_do0.05 | main | official | lr0.001_do0.05: 5
- results_seed/s2_pykt_default | main | pykt | pykt_default: 10
