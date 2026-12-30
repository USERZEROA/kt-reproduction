# this study, 1E-AC group ac4 (p2/p2_stats_ac.py over the frozen p2_stats3; AUC unless noted, x 100 in this file)

B = 2000, bootstrap seed 2027; mode: full


## 1E-AC-4 G1R per-run diagnostic (descriptive; registered labels unchanged)

- executions: first runs and RS rerun twins
- assist2009: runs 30 (first 15, rerun 15, rerun without B 0); A min / median / max 85.53 / 86.12 / 86.62; published 86.06 in range True; Spearman rho(A, A - B) 0.7690767519466074 [0.5240899381323677, 0.9090372507137281] over 30 runs; clause (a) 与发布预设利用后续作答的程度在运行间的变化一致；原因未检验; per-cell original - AKT [0.59, 3.50] vs published 1.32: in range True
- assist2015: runs 30 (first 15, rerun 15, rerun without B 0); A min / median / max 84.48 / 94.04 / 95.28; published 82.14 in range False; Spearman rho(A, A - B) 0.9345939933259176 [0.8044350418057067, 0.9803006382448107] over 30 runs; clause (b) 不能由所观察的运行间变化解释; per-cell original - AKT [11.87, 22.72] vs published 9.32: in range False
