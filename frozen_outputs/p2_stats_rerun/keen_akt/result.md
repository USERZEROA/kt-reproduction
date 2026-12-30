# this study statistics v3, group keen_akt (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## KeenKT vs AKT (P2R2-M2; G1R original / fully causal minus pyKT-default AKT, KC level, common positions)

- assist2009 (61904 common positions): original - AKT 1.77 [1.56, 2.01] Holm p 0 (published +1.32) -> 增益方向复现; fully causal - AKT -0.70 [-0.88, -0.52] Holm p 0 -> 修复后低于 AKT; AKT env. shift -0.36 (described); S10 band 之内; S13 trigger False
- assist2015 (134592 common positions): original - AKT 20.75 [20.25, 21.28] Holm p 0 (published +9.32) -> 增益方向复现; fully causal - AKT -0.64 [-0.75, -0.52] Holm p 0 -> 修复后低于 AKT; AKT env. shift -0.24 (described); S10 band 之外; S13 trigger False
- S1 AS2009 (described): {"original|all": {"n": 15, "mean": 0.8614966889789352, "seed_sd": 0.001534468653439861}, "causal_zp|all": {"n": 15, "mean": 0.8368200662485459, "seed_sd": 0.006085963496423324}, "akt|all": {"n": 15, "mean": 0.8438320176112545, "seed_sd": 0.0074216357754498165}, "original|non_sibling": {"n": 15, "mean": 0.8071069251299904, "seed_sd": 0.0022626599135412368}, "causal_zp|non_sibling": {"n": 15, "mean": 0.7723674357083811, "seed_sd": 0.008154707122851493}, "akt|non_sibling": {"n": 15, "mean": 0.7810483247135925, "seed_sd": 0.01039177106614051}, "original|sibling_only": {"n": 15, "mean": 0.9999298495768106, "seed_sd": 2.5466827837337773e-05}, "causal_zp|sibling_only": {"n": 15, "mean": 0.999914925210998, "seed_sd": 8.90605618698004e-05}, "akt|sibling_only": {"n": 15, "mean": 0.999999294642715, "seed_sd": 3.8491669244033765e-07}, "non_sibling O-C": {"d": 0.034739489421609246, "ci": [0.03253278165043802, 0.037244309531101596]}, "non_sibling original-AKT": {"d": 0.026058600416397893, "ci": [0.02308490827247049, 0.029455576252113917]}, "non_sibling causal-AKT": {"d": -0.008680889005211356, "ci": [-0.011232495812918564, -0.006206502635423935]}}
