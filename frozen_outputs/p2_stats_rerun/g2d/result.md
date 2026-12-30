# this study statistics v3, group g2d (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## S8: DKT in FINER's own pipeline (readme configuration), paired with G2 by data fold and seed

- DKT 80.96 over 15 runs, seed SD 0.143
- official - DKT: 8.44 over 15 pairs = 59.2 seed SD of DKT
- fixed - DKT: -0.19 over 15 pairs = -1.3 seed SD of DKT
- fixed_oof - DKT: 0.23 over 15 pairs = 1.6 seed SD of DKT
- verdict (shortcut-free - DKT > 3 seed SD of DKT): 去掉捷径后的增益不超过 3 个种子 SD; FINER 论文表 I 中 FINER-DKT − DKT 的增益：写作时从原文转录、核对，只并列

## S12: official + OOF minus shortcut-free + OOF (FINER's own pipeline; described only)

- cost 9.18 over 15 pairs = 86.8 seed SD of shortcut-free + OOF; 完整（15 对）
