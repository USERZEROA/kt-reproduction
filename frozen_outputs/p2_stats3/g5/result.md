# this study statistics v3, group g5 (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## Table D gains (R1-G5-3; addendum 1c 7.7: plain question-level AUC for intervals, window as point estimates)

- assist2009 DenoiseKT - qikt: published 0.20; ours (plain) 0.34 [0.05, 0.64], Holm p 0.032 -> 增益方向复现; window point 0.46; DiD plain -0.14; 52272 common positions
- assist2009 DenoiseKT - akt: published 0.45; ours (plain) 0.56 [0.33, 0.81], Holm p 0 -> 增益方向复现; window point 0.59; DiD plain -0.11; 52150 common positions
- assist2009 DenoiseKT - simplekt: published 1.54; ours (plain) 1.26 [1.00, 1.52], Holm p 0 -> 增益方向复现; window point 1.43; DiD plain 0.28; 52150 common positions
- nips_task34 DenoiseKT - qikt: published 0.02; ours (plain) -0.16 [-0.25, -0.09], Holm p 0 -> 方向相反; window point -0.21; DiD plain 0.18; 270970 common positions
- nips_task34 DenoiseKT - akt: published 0.13; ours (plain) -0.13 [-0.24, -0.03], Holm p 0.032 -> 方向相反; window point -0.24; DiD plain 0.26; 270113 common positions
- nips_task34 DenoiseKT - simplekt: published 0.11; ours (plain) -0.13 [-0.21, -0.05], Holm p 0 -> 方向相反; window point -0.17; DiD plain 0.24; 270113 common positions
- ednet DenoiseKT - qikt: published 0.82; ours (plain) 1.35 [1.14, 1.59], Holm p 0 -> 增益方向复现; window point 1.65; DiD plain -0.53; 132515 common positions
- ednet DenoiseKT - akt: published 6.32; ours (plain) 5.19 [4.71, 5.71], Holm p 0 -> 增益方向复现; window point 5.36; DiD plain 1.13; 131688 common positions
- ednet DenoiseKT - simplekt: published 7.54; ours (plain) 7.06 [6.59, 7.48], Holm p 0 -> 增益方向复现; window point 7.77; DiD plain 0.48; 131688 common positions
- S10 assist2009 qikt [plain]: ours 78.09 (15 runs, seed SD 0.074); published 78.78 -> 之外; shift -0.69
- S10 assist2009 qikt [window]: ours 78.15 (15 runs, seed SD 0.078); published 78.78 -> 之外; shift -0.63
- S10 assist2009 akt [plain]: ours 77.89 (15 runs, seed SD 0.944); published 78.53 -> 之内; shift -0.64
- S10 assist2009 akt [window]: ours 78.02 (15 runs, seed SD 0.931); published 78.53 -> 之内; shift -0.51
- S10 assist2009 simplekt [plain]: ours 77.20 (15 runs, seed SD 0.153); published 77.44 -> 之内; shift -0.24
- S10 assist2009 simplekt [window]: ours 77.19 (15 runs, seed SD 0.133); published 77.44 -> 之内; shift -0.25
- S10 nips_task34 qikt [plain]: ours 79.99 (15 runs, seed SD 0.021); published 80.44 -> 之外; shift -0.45
- S10 nips_task34 qikt [window]: ours 80.18 (15 runs, seed SD 0.022); published 80.44 -> 之外; shift -0.26
- S10 nips_task34 akt [plain]: ours 79.95 (15 runs, seed SD 0.027); published 80.33 -> 之外; shift -0.38
- S10 nips_task34 akt [window]: ours 80.21 (15 runs, seed SD 0.032); published 80.33 -> 之外; shift -0.12
- S10 nips_task34 simplekt [plain]: ours 79.95 (15 runs, seed SD 0.024); published 80.35 -> 之外; shift -0.40
- S10 nips_task34 simplekt [window]: ours 80.14 (15 runs, seed SD 0.022); published 80.35 -> 之外; shift -0.21
- S10 ednet qikt [plain]: ours 71.44 (15 runs, seed SD 0.077); published 72.71 -> 之外; shift -1.27
- S10 ednet qikt [window]: ours 71.53 (15 runs, seed SD 0.079); published 72.71 -> 之外; shift -1.18
- S10 ednet akt [plain]: ours 67.60 (15 runs, seed SD 0.276); published 67.21 -> 之内; shift 0.39
- S10 ednet akt [window]: ours 67.82 (15 runs, seed SD 0.266); published 67.21 -> 之外; shift 0.61
- S10 ednet simplekt [plain]: ours 65.73 (15 runs, seed SD 0.152); published 65.99 -> 之内; shift -0.26
- S10 ednet simplekt [window]: ours 65.41 (15 runs, seed SD 0.199); published 65.99 -> 之外; shift -0.58

## Content evidence of the re-scored vectors (plan:493; G5 erratum ERR-G5-8)

- assist2009 DenoiseKT - qikt: 预测字节已核 (20/20 re-scored keys verified)
- assist2009 DenoiseKT - akt: 预测字节已核 (10/10 re-scored keys verified)
- assist2009 DenoiseKT - simplekt: 预测字节已核 (10/10 re-scored keys verified)
- nips_task34 DenoiseKT - qikt: 预测字节已核 (20/20 re-scored keys verified)
- nips_task34 DenoiseKT - akt: 预测字节已核 (10/10 re-scored keys verified)
- nips_task34 DenoiseKT - simplekt: 预测字节已核 (10/10 re-scored keys verified)
- ednet DenoiseKT - qikt: 预测字节已核 (20/20 re-scored keys verified)
- ednet DenoiseKT - akt: 预测字节已核 (10/10 re-scored keys verified)
- ednet DenoiseKT - simplekt: 预测字节已核 (10/10 re-scored keys verified)
