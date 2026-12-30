# this study statistics v3, group g1p (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## G1P: reproduction (R1-G1-5; paper 86.06 / 82.14; original A, 3 seeds x 5 folds)

- assist2009: ours 85.45 over 15 converged runs, seed SD 0.176; paper 86.06 = 3.5 seed SD from the mean -> 按论文报告的配置未复现
- assist2015: ours 88.12 over 15 converged runs, seed SD 1.281; paper 82.14 = -4.7 seed SD from the mean -> 按论文报告的配置未复现

## A - B (full input minus no-future input; section 2 criterion; Holm family = the two datasets)

- assist2009: gap 2.84 = 16.1 seed SD of A; bootstrap 2.84 [2.65, 3.07], p 0, Holm p 0 -> 预测读到了未来作答（G1P：同样的统计量，不构成第 2 节判定）
- assist2015: gap 31.21 = 24.4 seed SD of A; bootstrap 31.21 [30.50, 31.90], p 0, Holm p 0 -> 预测读到了未来作答（G1P：同样的统计量，不构成第 2 节判定）

## O - C (original minus fully causal, paired by fold and seed; Holm family = the two datasets)

- assist2009: original 85.45 vs fully causal 83.71; gap 1.74 = 9.9 seed SD of the original; bootstrap 1.74 [1.58, 1.91], Holm p 0; > 0（区间不含 0）
- assist2015: original 88.12 vs fully causal 71.95; gap 16.17 = 12.6 seed SD of the original; bootstrap 16.17 [15.66, 16.73], Holm p 0; > 0（区间不含 0）

## Described only: negative control, own-label flip (C), separation checks on validation rows, auxiliary terms

- assist2009: fully causal max |A - B| per position < 1e-6 in 0 of 15 runs (largest 5.2422285079956055e-05)
- assist2015: fully causal max |A - B| per position < 1e-6 in 1 of 15 runs (largest 6.198883056640625e-06)
- assist2009: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.7933952212333679, 0.987720787525177], share > 1e-4 mean 0.8823490135263202
- assist2015: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [1.0, 1.0], share > 1e-4 mean 0.9949437311776829
- assist2009 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.9998206496238708 b 0.9346616864204407 d 0.9504958391189575 e 0.9795058965682983; repeat 0.0
- assist2009 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- assist2015 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.9999998807907104 b 1.0 d 0.9969249963760376 e 0.9992113709449768; repeat 0.0
- assist2015 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- assist2009 original aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- assist2009 causal_zp aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- assist2015 original aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- assist2015 causal_zp aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}

## G1P vs G1R direction (addendum 1c 7.2)

- {"status": "G1R 还没有读取（p2_results/p2_stats3/g1r/result.json 不存在）：方向比较待 G1R"}

## Divergence after one rerun of the identical command (addendum 1c R2-G1-9; a finding, no label)

- assist2009 original (lr 0.001): converged 15, diverged 0; grid usable: True
- assist2009 causal_zp (lr 0.001): converged 15, diverged 0; grid usable: True
- assist2015 original (lr 0.001): converged 15, diverged 0; grid usable: True
- assist2015 causal_zp (lr 0.001): converged 15, diverged 0; grid usable: True
