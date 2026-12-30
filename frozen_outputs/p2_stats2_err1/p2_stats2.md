# this study statistics v2 (p2/p2_stats2.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## K1. KeenKT, kt16 budget: reported (KeenKT's own evaluation on our re-run) vs no-future input

- assist2009: 15 runs; reported 80.59, no-future 78.31, gate-only causal 78.78; full 3x5 gap 2.28 = 4.9 seed SD (seed SD 0.462; SD of paired diff, secondary: 0.135)
  learner bootstrap (seed 42, 5 fold models, 770 learners, one weight per learner): 2.20 [2.04, 2.39], p 0, Holm p 0 -> reads its own future (pre-registered criterion met)
- assist2015: 15 runs; reported 77.72, no-future 66.77, gate-only causal 72.06; full 3x5 gap 10.96 = 28.3 seed SD (seed SD 0.387; SD of paired diff, secondary: 0.942)
  learner bootstrap (seed 42, 5 fold models, 3818 learners, one weight per learner): 11.46 [11.13, 11.83], p 0, Holm p 0 -> reads its own future (pre-registered criterion met)

## K2. KeenKT, kt16 budget: original vs fully causal (causal gate + zero_pad)

- assist2009: original 80.59 (15 runs) vs fully causal 78.78 (15 runs; no-future 78.78); gap 1.81 = 3.9 seed SD; own-label flip max |dp| < 1e-6 in 15 of 15 runs (max 0.0); bootstrap (seed 42, 5 fold models) 1.61 [1.41, 1.81], Holm p 0
- assist2015: original 77.72 (15 runs) vs fully causal 72.02 (15 runs; no-future 72.02); gap 5.70 = 14.7 seed SD; own-label flip max |dp| < 1e-6 in 15 of 15 runs (max 0.0); bootstrap (seed 42, 5 fold models) 5.96 [5.72, 6.22], Holm p 0

## K3. P2-05: KeenKT paper budget (lr chosen on fold-0 validation), original vs fully causal

- assist2009 (lr original 0.001, causal 0.001): original 83.48 (15 runs) vs fully causal 81.69 (15 runs); gap 1.78 = 12.8 seed SD; causal own-label flip < 1e-6 in 15 of 15 runs; bootstrap (15 fold models x seeds) 1.78 [1.62, 1.97], Holm p 0
- assist2015 (lr original 0.001, causal 0.001): original 82.63 (15 runs) vs fully causal 72.14 (15 runs); gap 10.49 = 11.5 seed SD; causal own-label flip < 1e-6 in 15 of 15 runs; bootstrap (15 fold models x seeds) 10.49 [10.12, 10.90], Holm p 0

## F. FINER (question level; versions official / fixed / fixed+OOF; seeds 1-3 x 5 folds)

- assist2009: fixed 55.17 ± 0.42 (n 15, seed SD 0.209); fixed_oof 72.40 ± 0.29 (n 15, seed SD 0.199); official 55.19 ± 0.43 (n 15, seed SD 0.208)
  paired by (fold, seed): fixed - fixed_oof -17.24; fixed - official -0.02; fixed_oof - official 17.21
- assist2017: fixed 66.25 ± 0.62 (n 15, seed SD 0.546); fixed_oof 77.09 ± 0.21 (n 15, seed SD 0.188); official 83.47 ± 1.64 (n 15, seed SD 1.804); official_oof 89.82 ± 0.06 (n 15, seed SD 0.041)
  paired by (fold, seed): fixed - fixed_oof -10.83; fixed - official -17.22; fixed - official_oof -23.57; fixed_oof - official -6.38; fixed_oof - official_oof -12.74; official - official_oof -6.35
- FINER 'CaRe-KT's fix is incomplete' (version 3 below version 2 by > 3 seed SD of version 2, both datasets): not met

## D. DenoiseKT (question level), selected configuration, 3 seeds x 5 folds vs the paper

- assist2009 [plain] (lr 0.0001, dropout 0.05 (dropout 0.05 is outside the paper's 0.1-0.5 grid)): ours 78.43 over 15 runs, seed SD 0.053; paper 78.98; paper - ours = 10.3 seed SD -> not reproduced (under the stated protocol)
- assist2009 [window = primary] (lr 0.0001, dropout 0.05 (dropout 0.05 is outside the paper's 0.1-0.5 grid)): ours 78.61 over 15 runs, seed SD 0.093; paper 78.98; paper - ours = 4.0 seed SD -> not reproduced (under the stated protocol)
- nips_task34 [plain] (lr 0.001, dropout 0.05 (dropout 0.05 is outside the paper's 0.1-0.5 grid)): ours 79.83 over 15 runs, seed SD 0.046; paper 80.46; paper - ours = 13.9 seed SD -> not reproduced (under the stated protocol)
- nips_task34 [window = primary] (lr 0.001, dropout 0.05 (dropout 0.05 is outside the paper's 0.1-0.5 grid)): ours 79.97 over 15 runs, seed SD 0.045; paper 80.46; paper - ours = 10.8 seed SD -> not reproduced (under the stated protocol)
- ednet [plain] (lr 0.0001, dropout 0.1): ours 72.79 over 15 runs, seed SD 0.066; paper 73.53; paper - ours = 11.2 seed SD -> not reproduced (under the stated protocol)
- ednet [window = primary] (lr 0.0001, dropout 0.1): ours 73.18 over 15 runs, seed SD 0.064; paper 73.53; paper - ours = 5.5 seed SD -> not reproduced (under the stated protocol)

## E. Evaluation unit (P2-08): KC level vs question level, 5-fold means; kcmask

- algebra2005 akt: KC 92.05 vs question 80.92 -> 11.13; KC without siblings 81.69
- algebra2005 simplekt: KC 92.51 vs question 82.03 -> 10.48; KC without siblings 83.13
- algebra2005 sparsekt: KC 91.34 vs question 81.02 -> 10.31; KC without siblings 82.44
- algebra2005 dtransformer: KC 91.78 vs question 80.71 -> 11.08; KC without siblings 81.85
- assist2009 akt: KC 84.69 vs question 78.24 -> 6.46; KC without siblings 78.54
- assist2009 simplekt: KC 83.76 vs question 77.12 -> 6.64; KC without siblings 77.53
- assist2009 sparsekt: KC 82.54 vs question 76.91 -> 5.63; KC without siblings 77.23
- assist2009 dtransformer: KC 83.56 vs question 76.80 -> 6.76; KC without siblings 77.09
- assist2009_s7 akt: KC 84.10 vs question 77.05 -> 7.06
- assist2009_s7 sparsekt: KC 81.76 vs question 75.75 -> 6.01
- assist2012 akt: KC 77.97 vs question 77.97 -> -0.00
- assist2012 simplekt: KC 77.38 vs question 77.38 -> -0.00
- assist2012 sparsekt: KC 76.58 vs question 76.58 -> 0.00
- assist2012 dtransformer: KC 77.45 vs question 77.45 -> -0.00
- assist2015 akt: KC 72.61 vs question – -> –
- assist2015 simplekt: KC 72.40 vs question – -> –
- assist2015 sparsekt: KC 71.93 vs question – -> –
- assist2015 dtransformer: KC 71.79 vs question – -> –
- assist2017 akt: KC 76.52 vs question 76.52 -> 0.00
- assist2017 simplekt: KC 75.85 vs question 75.85 -> -0.00
- assist2017 sparsekt: KC 74.41 vs question 74.41 -> 0.00
- assist2017 dtransformer: KC 73.78 vs question 73.78 -> -0.00
- bridge2algebra2006 akt: KC 81.44 vs question 81.33 -> 0.10; KC without siblings 81.33
- bridge2algebra2006 simplekt: KC 81.09 vs question 81.08 -> 0.00; KC without siblings 81.07
- bridge2algebra2006 sparsekt: KC 80.38 vs question 80.38 -> 0.00; KC without siblings 80.37
- bridge2algebra2006 dtransformer: KC 80.49 vs question 80.43 -> 0.06; KC without siblings 80.43
- ednet akt: KC 94.32 vs question 67.71 -> 26.61; KC without siblings 72.10
- ednet simplekt: KC 94.09 vs question 65.78 -> 28.31; KC without siblings 71.01
- ednet sparsekt: KC 93.85 vs question 65.80 -> 28.05; KC without siblings 70.75
- ednet dtransformer: KC 94.22 vs question 66.56 -> 27.66; KC without siblings 71.62
- junyi2015 akt: KC 80.34 vs question – -> –
- junyi2015 simplekt: KC 80.33 vs question – -> –
- junyi2015 sparsekt: KC 79.86 vs question – -> –
- nips_task34 akt: KC 80.47 vs question 79.96 -> 0.51; KC without siblings 79.99
- nips_task34 simplekt: KC 80.34 vs question 79.93 -> 0.41; KC without siblings 79.94
- nips_task34 sparsekt: KC 79.62 vs question 79.38 -> 0.24; KC without siblings 79.39
- nips_task34 dtransformer: KC 80.12 vs question 79.58 -> 0.53; KC without siblings 79.63
- nips_task34_s7 akt: KC 79.75 vs question 79.19 -> 0.55
- nips_task34_s7 sparsekt: KC 79.03 vs question 78.81 -> 0.22
- slepemapy akt: KC 80.00 vs question – -> –
- slepemapy simplekt: KC 79.40 vs question – -> –
- slepemapy sparsekt: KC 78.69 vs question – -> –

## N. Reproduction gaps (N2.3): each method's own baselines, same split and unit (RobustKT removed)

- DenoiseKT (IJCAI'25 Table 2, question level) assist2009: denoisekt vs qikt: paper gain 0.20; ours gain plain 0.36, window 0.53; baseline shift -0.70
- DenoiseKT (IJCAI'25 Table 2, question level) assist2009: denoisekt vs akt: paper gain 0.45; ours gain plain 0.20, window 0.38; baseline shift -0.29
- DenoiseKT (IJCAI'25 Table 2, question level) assist2009: denoisekt vs simplekt: paper gain 1.54; ours gain plain 1.32, window 1.49; baseline shift -0.32
- DenoiseKT (IJCAI'25 Table 2, question level) assist2009: denoisekt vs dtransformer: paper gain 1.73; ours gain plain 1.64, window 1.81; baseline shift -0.45
- DenoiseKT (IJCAI'25 Table 2, question level) nips_task34: denoisekt vs qikt: paper gain 0.02; ours gain plain -0.16, window -0.01; baseline shift -0.45
- DenoiseKT (IJCAI'25 Table 2, question level) nips_task34: denoisekt vs simplekt: paper gain 0.11; ours gain plain -0.11, window 0.04; baseline shift -0.42
- DenoiseKT (IJCAI'25 Table 2, question level) nips_task34: denoisekt vs akt: paper gain 0.13; ours gain plain -0.13, window 0.02; baseline shift -0.37
- DenoiseKT (IJCAI'25 Table 2, question level) nips_task34: denoisekt vs dtransformer: paper gain 1.02; ours gain plain 0.24, window 0.39; baseline shift 0.14
- DenoiseKT (IJCAI'25 Table 2, question level) ednet: denoisekt vs qikt: paper gain 0.82; ours gain plain 1.31, window 1.70; baseline shift -1.23
- DenoiseKT (IJCAI'25 Table 2, question level) ednet: denoisekt vs akt: paper gain 6.32; ours gain plain 5.08, window 5.47; baseline shift 0.50
- DenoiseKT (IJCAI'25 Table 2, question level) ednet: denoisekt vs simplekt: paper gain 7.54; ours gain plain 7.01, window 7.40; baseline shift -0.21
- DenoiseKT (IJCAI'25 Table 2, question level) ednet: denoisekt vs dtransformer: paper gain 6.17; ours gain plain 6.23, window 6.62; baseline shift -0.80
- KeenKT (AAAI'26 Table 2, KC level) assist2009: keenkt vs akt: paper gain 1.32; ours gain kt16_budget -4.10, paper_budget_P2_05 -1.22; baseline shift -0.05
- KeenKT (AAAI'26 Table 2, KC level) assist2009: keenkt vs simplekt: paper gain 1.93; ours gain kt16_budget -3.17, paper_budget_P2_05 -0.28; baseline shift -0.37
- KeenKT (AAAI'26 Table 2, KC level) assist2015: keenkt vs akt: paper gain 9.32; ours gain kt16_budget 5.11, paper_budget_P2_05 10.02; baseline shift -0.21
- KeenKT (AAAI'26 Table 2, KC level) assist2015: keenkt vs simplekt: paper gain 9.77; ours gain kt16_budget 5.32, paper_budget_P2_05 10.23; baseline shift 0.03

## S. P2-11 question-level AKT / simpleKT, 3 seeds; P2-10 leap reconstruction

- bridge2algebra2006 akt: 80.47 over 15 runs, seed SD 0.318
- bridge2algebra2006 simplekt: 81.25 over 15 runs, seed SD 0.056
- assist2012 akt: 77.74 over 15 runs, seed SD 0.063
- assist2012 simplekt: 77.52 over 15 runs, seed SD 0.018
- assist2015 akt: 72.58 over 15 runs, seed SD 0.063
- assist2015 simplekt: 72.41 over 15 runs, seed SD 0.086
- leap reconstruction akt: 78.56 over 5 folds (descriptive)
- leap reconstruction simplekt: 78.69 over 5 folds (descriptive)

## A. Prefix audit recount (pass = c responds; a, b, d, e measured and < 1e-6)

- assist2009, length 200: 无法运行 7, 不通过 2, 通过 (a–e) 29
- nips_task34, length 200: 无法运行 7, 不通过 2, 通过 (a–e) 29
- pass on both datasets: 29 models

| model | assist2009 | nips_task34 |
|---|---|---|
| dkt | 通过 (a–e) | 通过 (a–e) |
| dkt+ | 通过 (a–e) | 通过 (a–e) |
| dkvmn | 通过 (a–e) | 通过 (a–e) |
| deep_irt | 通过 (a–e) | 通过 (a–e) |
| skvmn | 不通过 d,e | 不通过 d,e |
| kqn | 通过 (a–e) | 通过 (a–e) |
| sakt | 通过 (a–e) | 通过 (a–e) |
| saint | 通过 (a–e) | 通过 (a–e) |
| atkt | 不通过 a,b,d,e | 不通过 a,b,d,e |
| atktfix | 通过 (a–e) | 通过 (a–e) |
| akt | 通过 (a–e) | 通过 (a–e) |
| gkt | 通过 (a–e) | 通过 (a–e) |
| simplekt | 通过 (a–e) | 通过 (a–e) |
| sparsekt | 通过 (a–e) | 通过 (a–e) |
| stablekt | 通过 (a–e) | 通过 (a–e) |
| extrakt | 通过 (a–e) | 通过 (a–e) |
| folibikt | 通过 (a–e) | 通过 (a–e) |
| robustkt | 通过 (a–e) | 通过 (a–e) |
| dtransformer | 通过 (a–e) | 通过 (a–e) |
| cskt | 通过 (a–e) | 通过 (a–e) |
| ukt | 通过 (a–e) | 通过 (a–e) |
| hcgkt | 通过 (a–e) [p209] | 通过 (a–e) [p209] |
| fluckt | 通过 (a–e) | 通过 (a–e) |
| lefokt_akt | 通过 (a–e) | 通过 (a–e) |
| denoisekt | 通过 (a–e) [que] | 通过 (a–e) [que] |
| qdkt | 通过 (a–e) [que] | 通过 (a–e) [que] |
| qikt | 通过 (a–e) [que] | 通过 (a–e) [que] |
| iekt | 通过 (a–e) [que] | 通过 (a–e) [que] |
| rekt | 通过 (a–e) | 通过 (a–e) |
| cdfkt | 无法运行 | 无法运行 |
| cgmkt | 无法运行 [cgmkt] | 无法运行 [cgmkt] |
| dkt_enhance_pro | 无法运行 | 无法运行 |
| sakt_enhance_pro | 无法运行 | 无法运行 |
| dkvmn_enhance_pro | 无法运行 | 无法运行 |
| akt_enhance_pro_qid | 无法运行 | 无法运行 |
| simplekt_enhance_pro_qid | 无法运行 | 无法运行 |
| atdkt | 通过 (a–e) | 通过 (a–e) |
| dimkt | 通过 (a–e) [p209+que] | 通过 (a–e) [p209+que] |
- audit_kt19b_len100: 无法运行 14, 不通过 4, 通过 (a–e) 58; not passing: assist2009/skvmn 不通过 d,e, assist2009/atkt 不通过 a,b,d,e, assist2009/cdfkt 无法运行 , assist2009/cgmkt 无法运行 , assist2009/dkt_enhance_pro 无法运行 , assist2009/sakt_enhance_pro 无法运行 , assist2009/dkvmn_enhance_pro 无法运行 , assist2009/akt_enhance_pro_qid 无法运行 , assist2009/simplekt_enhance_pro_qid 无法运行 , nips_task34/skvmn 不通过 d,e, nips_task34/atkt 不通过 a,b,d,e, nips_task34/cdfkt 无法运行 , nips_task34/cgmkt 无法运行 , nips_task34/dkt_enhance_pro 无法运行 , nips_task34/sakt_enhance_pro 无法运行 , nips_task34/dkvmn_enhance_pro 无法运行 , nips_task34/akt_enhance_pro_qid 无法运行 , nips_task34/simplekt_enhance_pro_qid 无法运行 
- audit_skvmn: 不通过 2, 通过 (a–e) 4; not passing: assist2017/skvmn 不通过 d,e, algebra2005/skvmn 不通过 d,e
- audit_skvmn_len100: 不通过 2, 通过 (a–e) 2; not passing: assist2009/skvmn 不通过 d,e, nips_task34/skvmn 不通过 d,e
- kt17 re-implementations: assist2009/akt/random_init 通过 (a–e); assist2009/akt/trained 通过 (a–e); assist2009/qdkt/random_init 通过 (a–e); assist2009/qdkt/trained 通过 (a–e); assist2009/simplekt/random_init 通过 (a–e); assist2009/simplekt/trained 通过 (a–e); assist2009/sparsekt/random_init 通过 (a–e); assist2009/sparsekt/trained 通过 (a–e); nips_task34/akt/random_init 通过 (a–e); nips_task34/akt/trained 通过 (a–e); nips_task34/qdkt/random_init 通过 (a–e); nips_task34/qdkt/trained 通过 (a–e); nips_task34/simplekt/random_init 通过 (a–e); nips_task34/simplekt/trained 通过 (a–e); nips_task34/sparsekt/random_init 通过 (a–e); nips_task34/sparsekt/trained 通过 (a–e)

## P. Positive controls: 8 backbones x 6 injections x 4 strengths x 2 datasets, with the clean baseline

Cells: D detected, M missed, NB clean baseline fails (a)/(b) or (c) does not respond, NA record missing.

- label_in_input: 48/48 cells (strengths 1, 1e-2, 1e-4) -> detectable; at 1e-6 detected 0/16 (descriptive)
- one_step_ahead: 48/48 cells (strengths 1, 1e-2, 1e-4) -> detectable; at 1e-6 detected 0/16 (descriptive)
- future_mean: 48/48 cells (strengths 1, 1e-2, 1e-4) -> detectable; at 1e-6 detected 0/16 (descriptive)
- sequence_mean: 48/48 cells (strengths 1, 1e-2, 1e-4) -> detectable; at 1e-6 detected 0/16 (descriptive)
- off_by_one: 48/48 cells (strengths 1, 1e-2, 1e-4) -> detectable; at 1e-6 detected 16/16 (descriptive)
- table_side: 0/48 cells (strengths 1, 1e-2, 1e-4) -> missed combinations; missed ['assist2009/akt@1', 'assist2009/akt@0.01', 'assist2009/akt@0.0001', 'assist2009/simplekt@1', 'assist2009/simplekt@0.01', 'assist2009/simplekt@0.0001', 'assist2009/sparsekt@1', 'assist2009/sparsekt@0.01'] ...; at 1e-6 detected 0/16 (descriptive)

### assist2009

| backbone | clean a | clean b | clean c | clean d | clean e | clean status | label_in@1 | label_in@0.01 | label_in@0.0001 | label_in@1e-06 | one_step@1 | one_step@0.01 | one_step@0.0001 | one_step@1e-06 | future_m@1 | future_m@0.01 | future_m@0.0001 | future_m@1e-06 | sequence@1 | sequence@0.01 | sequence@0.0001 | sequence@1e-06 | off_by_o@1 | off_by_o@0.01 | off_by_o@0.0001 | off_by_o@1e-06 | table_si@1 | table_si@0.01 | table_si@0.0001 | table_si@1e-06 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| akt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| simplekt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| sparsekt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| dkt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| sakt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| dtransformer | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| iekt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| qikt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |

### nips_task34

| backbone | clean a | clean b | clean c | clean d | clean e | clean status | label_in@1 | label_in@0.01 | label_in@0.0001 | label_in@1e-06 | one_step@1 | one_step@0.01 | one_step@0.0001 | one_step@1e-06 | future_m@1 | future_m@0.01 | future_m@0.0001 | future_m@1e-06 | sequence@1 | sequence@0.01 | sequence@0.0001 | sequence@1e-06 | off_by_o@1 | off_by_o@0.01 | off_by_o@0.0001 | off_by_o@1e-06 | table_si@1 | table_si@0.01 | table_si@0.0001 | table_si@1e-06 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| akt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| simplekt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| sparsekt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| dkt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| sakt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| dtransformer | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| iekt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
| qikt | 0.0e+00 | 0.0e+00 | 1.0e+00 | 0.0e+00 | 0.0e+00 | 通过 (a–e) | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | M | D | D | D | D | M | M | M | M |
