# this study, 1E-AC group g5r (p2/p2_stats_ac.py over the frozen p2_stats3; AUC unless noted, x 100 in this file)

B = 2000, bootstrap seed 2027; mode: full


## 1E-G5-8 (round 29) table D: nine seed combinations per item (DenoiseKT seed x baseline seed; per-fold difference, mean over 5 folds)

- assist2009 DenoiseKT - qikt: [0.28, 0.38] (9/9 complete); 不跨 0
- assist2009 DenoiseKT - akt: [-0.13, 1.59] (9/9 complete); 跨 0：表 gains 该行加标记，表注写“方向取决于种子配对”
- assist2009 DenoiseKT - simplekt: [1.10, 1.36] (9/9 complete); 不跨 0
- nips_task34 DenoiseKT - qikt: [-0.20, -0.14] (9/9 complete); 不跨 0
- nips_task34 DenoiseKT - akt: [-0.16, -0.11] (9/9 complete); 不跨 0
- nips_task34 DenoiseKT - simplekt: [-0.16, -0.10] (9/9 complete); 不跨 0
- ednet DenoiseKT - qikt: [1.27, 1.46] (9/9 complete); 不跨 0
- ednet DenoiseKT - akt: [5.03, 5.46] (9/9 complete); 不跨 0
- ednet DenoiseKT - simplekt: [6.96, 7.14] (9/9 complete); 不跨 0
