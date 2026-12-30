# this study statistics v3, group keen_akt_rt (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## KeenKT vs AKT after a symmetric validation-only retune (descriptive; addendum 1f part 5)

Registered verdict unchanged (R2-AKT-4); the RT row is a sensitivity analysis. Holm over the two RT tests only.

- assist2009: registered repaired - default AKT -0.57 ['-0.76', '-0.38'] -> 修复后低于 AKT | selection keen ('rel', '0.001'), akt ('-', '0.0001') | RT retuned - retuned -0.56 [-0.76, -0.36] Holm p 0 -> 重调后仍低于 AKT | seed combinations 9: -1.11 to +0.25 | RK - DA -0.56, GK - RA -0.57 (described) | recomputed registered equal: True
  - After a symmetric, validation-only retune of both arms (six configurations each, selected on validation fold 0), the repaired KeenKT still scores below AKT on ASSIST2009 (-0.56 AUC points, 95% CI [-0.76, -0.36]).
  - headline: With the gate and first-row fix and lr reselected per arm, KeenKT scores below pyKT-default AKT on ASSIST2009 (-0.57 [-0.76, -0.38]); the gap stays negative after a symmetric validation-only retune of both arms (-0.56 [-0.76, -0.36]).
- assist2015: registered repaired - default AKT -0.64 ['-0.75', '-0.53'] -> 修复后低于 AKT | selection keen ('rel', '0.0001'), akt ('-', '0.00003') | RT retuned - retuned -0.60 [-0.72, -0.49] Holm p 0 -> 重调后仍低于 AKT | seed combinations 9: -0.64 to -0.56 | RK - DA -0.64, GK - RA -0.60 (described) | recomputed registered equal: True
  - After a symmetric, validation-only retune of both arms (six configurations each, selected on validation fold 0), the repaired KeenKT still scores below AKT on ASSIST2015 (-0.60 AUC points, 95% CI [-0.72, -0.49]).
  - headline: With the gate and first-row fix and lr reselected per arm, KeenKT scores below pyKT-default AKT on ASSIST2015 (-0.64 [-0.75, -0.53]); the gap stays negative after a symmetric validation-only retune of both arms (-0.60 [-0.72, -0.49]).
