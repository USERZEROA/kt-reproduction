# this study statistics v3, group g1p (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## G1P: reproduction (R1-G1-5; paper 86.06 / 82.14; original A, 3 seeds x 5 folds)

- assist2009: ours 85.38 over 15 converged runs, seed SD 0.178; paper 86.06 = 3.8 seed SD from the mean -> 按论文报告的配置未复现
- assist2015: ours 87.84 over 15 converged runs, seed SD 0.623; paper 82.14 = -9.2 seed SD from the mean -> 按论文报告的配置未复现

## A - B (full input minus no-future input; section 2 criterion; Holm family = the two datasets)

- assist2009: gap 2.76 = 15.5 seed SD of A; bootstrap 2.76 [2.57, 2.99], p 0, Holm p 0 -> 预测读到了未来作答（G1P：同样的统计量，不构成第 2 节判定）
- assist2015: gap 30.88 = 49.6 seed SD of A; bootstrap 30.88 [30.16, 31.58], p 0, Holm p 0 -> 预测读到了未来作答（G1P：同样的统计量，不构成第 2 节判定）

## O - C (original minus fully causal, paired by fold and seed; Holm family = the two datasets)

- assist2009: original 85.38 vs fully causal 83.74; gap 1.64 = 9.2 seed SD of the original; bootstrap 1.64 [1.48, 1.83], Holm p 0; > 0（区间不含 0）
- assist2015: original 87.84 vs fully causal 71.96; gap 15.89 = 25.5 seed SD of the original; bootstrap 15.89 [15.37, 16.44], Holm p 0; > 0（区间不含 0）

## Described only: negative control, own-label flip (C), separation checks on validation rows, auxiliary terms

- assist2009: fully causal max |A - B| per position < 1e-6 in 0 of 15 runs (largest 2.3365020751953125e-05)
- assist2015: fully causal max |A - B| per position < 1e-6 in 5 of 15 runs (largest 9.08970832824707e-06)
- assist2009: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.6812574863433838, 0.9878790378570557], share > 1e-4 mean 0.8959916429740673
- assist2015: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.9999999403953552, 1.0], share > 1e-4 mean 0.994413239023617
- assist2009 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.999382495880127 b 0.8639818429946899 d 0.919990062713623 e 0.9840714931488037; repeat 0.0
- assist2009 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- assist2015 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 1.0 b 1.0 d 0.9996638894081116 e 0.9996641278266907; repeat 0.0
- assist2015 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- assist2009 original aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- assist2009 causal_zp aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- assist2015 original aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- assist2015 causal_zp aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}

## G1P vs G1R direction (addendum 1c 7.2)

- [{"dataset": "assist2009", "items": {"reproduction": {"g1r": "repro", "g1p": "not", "result": "不一致"}, "A_minus_B criterion": {"g1r": "预测读到了未来作答", "g1p": "预测读到了未来作答", "result": "一致"}, "O_minus_C interval": {"g1r": "> 0（区间不含 0）", "g1p": "> 0（区间不含 0）", "result": "一致"}}}, {"dataset": "assist2015", "items": {"reproduction": {"g1r": "not", "g1p": "not", "result": "一致"}, "A_minus_B criterion": {"g1r": "预测读到了未来作答", "g1p": "预测读到了未来作答", "result": "一致"}, "O_minus_C interval": {"g1r": "> 0（区间不含 0）", "g1p": "> 0（区间不含 0）", "result": "一致"}}}]

## Divergence after one rerun of the identical command (addendum 1c R2-G1-9; a finding, no label)

- assist2009 original (lr 0.001): converged 15, diverged 0; grid usable: True
- assist2009 causal_zp (lr 0.001): converged 15, diverged 0; grid usable: True
- assist2015 original (lr 0.001): converged 15, diverged 0; grid usable: True
- assist2015 causal_zp (lr 0.001): converged 15, diverged 0; grid usable: True
