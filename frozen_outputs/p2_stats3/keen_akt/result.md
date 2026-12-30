# this study statistics v3, group keen_akt (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## KeenKT vs AKT (P2R2-M2; G1R original / fully causal minus pyKT-default AKT, KC level, common positions)

- assist2009 (61904 common positions): original - AKT 1.69 [1.48, 1.93] Holm p 0 (published +1.32) -> 增益方向复现; fully causal - AKT -0.57 [-0.76, -0.38] Holm p 0 -> 修复后低于 AKT; AKT env. shift -0.32 (described); S10 band 之内; S13 trigger False
- assist2015 (134592 common positions): original - AKT 19.92 [19.43, 20.44] Holm p 0 (published +9.32) -> 增益方向复现; fully causal - AKT -0.64 [-0.75, -0.53] Holm p 0 -> 修复后低于 AKT; AKT env. shift -0.24 (described); S10 band 之外; S13 trigger False
- S1 AS2009 (described): {"original|all": {"n": 15, "mean": 0.861109596096203, "seed_sd": 0.0020272604535769576}, "causal_zp|all": {"n": 15, "mean": 0.8384342512252526, "seed_sd": 0.0018937437652623561}, "akt|all": {"n": 15, "mean": 0.8441774757558201, "seed_sd": 0.006931142417311852}, "original|non_sibling": {"n": 15, "mean": 0.8066909071197582, "seed_sd": 0.0026198947760981916}, "causal_zp|non_sibling": {"n": 15, "mean": 0.7744906553406331, "seed_sd": 0.0026268279504053295}, "akt|non_sibling": {"n": 15, "mean": 0.7815336697856655, "seed_sd": 0.009708034074422632}, "original|sibling_only": {"n": 15, "mean": 0.9999222708701239, "seed_sd": 3.9923523637041514e-05}, "causal_zp|sibling_only": {"n": 15, "mean": 0.9999449028956067, "seed_sd": 4.010864890503697e-05}, "akt|sibling_only": {"n": 15, "mean": 0.9999993257157233, "seed_sd": 3.448263990914371e-07}, "non_sibling O-C": {"d": 0.03220025177912502, "ci": [0.029863474410131808, 0.034779788739015466]}, "non_sibling original-AKT": {"d": 0.02515723733409263, "ci": [0.022185432403748265, 0.02850332026447901]}, "non_sibling causal-AKT": {"d": -0.007043014445032391, "ci": [-0.009727334665913613, -0.004485748313010415]}}
