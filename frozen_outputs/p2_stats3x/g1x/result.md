# this study statistics, group g1x (p2/p2_stats3x.py over the frozen p2_stats3; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## G1X: reproduction (R1-G1-5; paper 93.46 / 82.65 / 81.62; original A, 3 seeds x 5 folds)

- algebra2005: ours 93.44 over 15 converged runs, seed SD 0.034; paper 93.46 = 0.7 seed SD from the mean -> 按发布配置复现
- bridge2algebra2006: ours 83.27 over 15 converged runs, seed SD 0.205; paper 82.65 = -3.0 seed SD from the mean -> 按发布配置未复现
- nips_task34: ours 86.79 over 15 converged runs, seed SD 0.907; paper 81.62 = -5.7 seed SD from the mean -> 按发布配置未复现

## A - B (full input minus no-future input; section 2 criterion; Holm family = the three datasets)

- algebra2005: gap 0.67 = 19.7 seed SD of A; bootstrap 0.67 [0.62, 0.71], p 0, Holm p 0 -> 预测读到了未来作答
- bridge2algebra2006: gap 3.59 = 17.5 seed SD of A; bootstrap 3.59 [3.47, 3.71], p 0, Holm p 0 -> 预测读到了未来作答
- nips_task34: gap 14.63 = 16.1 seed SD of A; bootstrap 14.63 [14.31, 14.93], p 0, Holm p 0 -> 预测读到了未来作答

## O - C (original minus fully causal, paired by fold and seed; Holm family = the three datasets)

- algebra2005: original 93.44 vs fully causal 93.08; gap 0.35 = 10.4 seed SD of the original; bootstrap 0.35 [0.31, 0.41], Holm p 0; > 0（区间不含 0）
- bridge2algebra2006: original 83.27 vs fully causal 80.99; gap 2.28 = 11.1 seed SD of the original; bootstrap 2.28 [2.16, 2.41], Holm p 0; > 0（区间不含 0）
- nips_task34: original 86.79 vs fully causal 80.35; gap 6.44 = 7.1 seed SD of the original; bootstrap 6.44 [6.21, 6.67], Holm p 0; > 0（区间不含 0）

## Described only: negative control, own-label flip (C), separation checks on validation rows, auxiliary terms

- algebra2005: fully causal max |A - B| per position < 1e-6 in 0 of 15 runs (largest 1.0967254638671875e-05)
- bridge2algebra2006: fully causal max |A - B| per position < 1e-6 in 0 of 15 runs (largest 3.3974647521972656e-06)
- nips_task34: fully causal max |A - B| per position < 1e-6 in 0 of 15 runs (largest 5.692243576049805e-06)
- algebra2005: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.1009068489074707, 0.18742695450782776], share > 1e-4 mean 0.6839068169555123
- bridge2algebra2006: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.49929744005203247, 0.8041775226593018], share > 1e-4 mean 0.9843852301787267
- nips_task34: fully causal own-label flip < 1e-6 in 15 of 15 runs; original flip max range [0.8263488411903381, 1.0], share > 1e-4 mean 0.9777875004861355
- algebra2005 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.9998912811279297 b 0.16825231909751892 d 0.9919556379318237 e 0.9997119903564453; repeat 0.0
- algebra2005 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- bridge2algebra2006 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.9922038912773132 b 0.6729128956794739 d 0.8862363696098328 e 0.9491276144981384; repeat 0.0
- bridge2algebra2006 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- nips_task34 original: 读到 a（15/15）,b（15/15）,d（15/15）,e（15/15）; max a 0.9999842047691345 b 0.9999948740005493 d 0.9603565335273743 e 0.997455358505249; repeat 0.0
- nips_task34 causal_zp: 不读（a,b,d,e 在 15/15 次运行 < 1e-6，对照 c 有响应 15/15）; max a 0.0 b 0.0 d 0.0 e 0.0; repeat 0.0
- algebra2005 original aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- algebra2005 causal_zp aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- bridge2algebra2006 original aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- bridge2algebra2006 causal_zp aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- nips_task34 original aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}
- nips_task34 causal_zp aux_check over 15 runs: augmentation {'ACTIVE': 15}, contrastive {'ACTIVE': 15}, diffusion {'ACTIVE': 15}

## Divergence after one rerun of the identical command (addendum 1c R2-G1-9; a finding, no label)

- algebra2005 original (lr 0.0001): converged 15, diverged 0; grid usable: True
- algebra2005 causal_zp (lr 0.0001): converged 15, diverged 0; grid usable: True
- bridge2algebra2006 original (lr 0.0001): converged 15, diverged 0; grid usable: True
- bridge2algebra2006 causal_zp (lr 0.0001): converged 15, diverged 0; grid usable: True
- nips_task34 original (lr 0.001): converged 15, diverged 0; first attempt diverged, rerun converged: 1 [(0, 42)]; grid usable: True
- nips_task34 causal_zp (lr 0.001): converged 15, diverged 0; grid usable: True

## Opening gate (1F-G1X-8)

- algebra2005: opened once
- bridge2algebra2006: opened once
- nips_task34: opened once
