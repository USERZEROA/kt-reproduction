# this study statistics v3, group g1r (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## G1R: reproduction (R1-G1-5; paper 86.06 / 82.14; original A, 3 seeds x 5 folds)

- assist2009: ours 86.15 over 15 converged runs, seed SD 0.153; paper 86.06 = -0.6 seed SD from the mean -> 按发布配置复现
- assist2015: ours 93.33 over 15 converged runs, seed SD 1.585; paper 82.14 = -7.1 seed SD from the mean -> 按发布配置未复现

## A - B (full input minus no-future input; section 2 criterion; Holm family = the two datasets)

- assist2009: gap 3.77 = 24.6 seed SD of A; bootstrap 3.77 [3.52, 4.07], p 0, Holm p 0 -> 预测读到了未来作答
- assist2015: gap 42.34 = 26.7 seed SD of A; bootstrap 42.34 [41.65, 43.04], p 0, Holm p 0 -> 预测读到了未来作答

## O - C (original minus fully causal, paired by fold and seed; Holm family = the two datasets)

- assist2009: original 86.15 vs fully causal 83.68; gap 2.47 = 16.1 seed SD of the original; bootstrap 2.47 [2.31, 2.66], Holm p 0; > 0（区间不含 0）
- assist2015: original 93.33 vs fully causal 71.95; gap 21.38 = 13.5 seed SD of the original; bootstrap 21.38 [20.88, 21.91], Holm p 0; > 0（区间不含 0）

## Described only: negative control, own-label flip (C), separation checks on validation rows, auxiliary terms

- assist2009: fully causal max |A - B| per position < 1e-6 in 0 of 15 runs (largest 2.1517276763916016e-05)
- assist2015: fully causal max |A - B| per position < 1e-6 in 0 of 15 runs (largest 2.4616718292236328e-05)
- assist2009: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.9655942916870117, 0.9974430203437805], share > 1e-4 mean 0.857286551219092
- assist2015: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.9999893307685852, 1.0], share > 1e-4 mean 0.998534831193533
- assist2009 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.99970942735672 b 0.9594282507896423 d 0.9660843014717102 e 0.9888735413551331; repeat 0.0
- assist2009 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- assist2015 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.9999962449073792 b 1.0 d 0.9942116737365723 e 0.999538242816925; repeat 0.0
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
