# this study statistics v3, group g1r (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## G1R: reproduction (R1-G1-5; paper 86.06 / 82.14; original A, 3 seeds x 5 folds)

- assist2009: ours 86.11 over 15 converged runs, seed SD 0.203; paper 86.06 = -0.3 seed SD from the mean -> 按发布配置复现
- assist2015: ours 92.49 over 15 converged runs, seed SD 1.462; paper 82.14 = -7.1 seed SD from the mean -> 按发布配置未复现

## A - B (full input minus no-future input; section 2 criterion; Holm family = the two datasets)

- assist2009: gap 3.85 = 19.0 seed SD of A; bootstrap 3.85 [3.58, 4.14], p 0, Holm p 0 -> 预测读到了未来作答
- assist2015: gap 40.86 = 27.9 seed SD of A; bootstrap 40.86 [40.17, 41.55], p 0, Holm p 0 -> 预测读到了未来作答

## O - C (original minus fully causal, paired by fold and seed; Holm family = the two datasets)

- assist2009: original 86.11 vs fully causal 83.84; gap 2.27 = 11.2 seed SD of the original; bootstrap 2.27 [2.10, 2.48], Holm p 0; > 0（区间不含 0）
- assist2015: original 92.49 vs fully causal 71.93; gap 20.56 = 14.1 seed SD of the original; bootstrap 20.56 [20.07, 21.08], Holm p 0; > 0（区间不含 0）

## Described only: negative control, own-label flip (C), separation checks on validation rows, auxiliary terms

- assist2009: fully causal max |A - B| per position < 1e-6 in 0 of 15 runs (largest 1.710653305053711e-05)
- assist2015: fully causal max |A - B| per position < 1e-6 in 0 of 15 runs (largest 2.0384788513183594e-05)
- assist2009: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.9182100296020508, 0.9995346665382385], share > 1e-4 mean 0.8568126992332215
- assist2015: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.9999985098838806, 1.0], share > 1e-4 mean 0.9986576715802821
- assist2009 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.999992311000824 b 0.9940939545631409 d 0.9401956796646118 e 0.9910456538200378; repeat 0.0
- assist2009 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- assist2015 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.9999973773956299 b 1.0 d 0.979781448841095 e 0.999015748500824; repeat 0.0
- assist2015 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- assist2009 original aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- assist2009 causal_zp aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- assist2015 original aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- assist2015 causal_zp aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}

## Divergence after one rerun of the identical command (addendum 1c R2-G1-9; a finding, no label)

- assist2009 original (lr 0.001): converged 15, diverged 0; grid usable: True
- assist2009 causal_zp (lr 0.001): converged 15, diverged 0; grid usable: True
- assist2015 original (lr 0.001): converged 15, diverged 0; grid usable: True
- assist2015 causal_zp (lr 0.0001): converged 15, diverged 0; grid usable: True
