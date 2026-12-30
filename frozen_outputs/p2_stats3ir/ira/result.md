# this study, IR conference anchors (p2/p2_stats3ir2.py over p2_stats3ir.py; versions of record; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## IR anchors: published gain directions (decision cells; 1F-IRA-7 as amended by C3)

- sparsekt assist2015: published 3.26; 未完成 (发表口径未核实; counts 0)
- sparsekt nips_task34: published 5.21; ours 4.72 [4.37, 5.08], Holm p 0 -> 增益方向复现 (发表口径未核实; counts 0)
- atdkt algebra2005: published 0.97; ours 1.11 [0.96, 1.29], Holm p 0 -> 增益方向复现 (发表口径未核实; counts 0)
- atdkt bridge2algebra2006: published 0.90; ours 1.08 [0.89, 1.30], Holm p 0 -> 增益方向复现 (发表口径未核实; counts 0)
- atdkt nips_task34: published 1.27; ours 1.14 [1.04, 1.24], Holm p 0 -> 增益方向复现 (发表口径未核实; counts 0)

## Absolute values (described only, no label in any count)

- assist2015 sparsekt_topk: ours – (0 runs, seed SD –); published 75.01; None; shift –
- assist2015 sparsekt_soft: ours – (0 runs, seed SD –); published 73.79; None; shift –
- assist2015 sakt: ours – (0 runs, seed SD –); published 71.14; None; shift –
- nips_task34 sparsekt_topk: ours 79.37 (15 runs, seed SD 0.038); published 80.43; 之外; shift -1.06
- nips_task34 sparsekt_soft: ours 79.16 (15 runs, seed SD 0.042); published 80.33; 之外; shift -1.17
- nips_task34 sakt: ours 74.55 (15 runs, seed SD 0.077); published 75.17; 之外; shift -0.62
- nips_task34 atdkt: ours 77.72 (15 runs, seed SD 0.050); published 78.16; 之外; shift -0.44
- nips_task34 dkt: ours 76.58 (15 runs, seed SD 0.029); published 76.89; 之外; shift -0.31
- algebra2005 atdkt: ours 82.11 (15 runs, seed SD 0.106); published 82.46; 之外; shift -0.35
- algebra2005 dkt: ours 81.00 (15 runs, seed SD 0.100); published 81.49; 之外; shift -0.49
- bridge2algebra2006 atdkt: ours 80.68 (15 runs, seed SD 0.079); published 81.05; 之外; shift -0.37
- bridge2algebra2006 dkt: ours 79.60 (15 runs, seed SD 0.068); published 80.15; 之外; shift -0.55

## arXiv revision values, described next to the versions of record (addendum 1f part 4)

- sparsekt assist2015: published gain, version of record 3.26; arXiv revision 0.97
- sparsekt nips_task34: published gain, version of record 5.21; arXiv revision 4.78
- atdkt algebra2005: published gain, version of record 0.97; arXiv revision 0.97
- atdkt bridge2algebra2006: published gain, version of record 0.90; arXiv revision 0.90
- atdkt nips_task34: published gain, version of record 1.27; arXiv revision 1.27
- assist2015 sparsekt_topk: arXiv revision 72.03; None; shift –
- assist2015 sparsekt_soft: arXiv revision 72.19; None; shift –
- nips_task34 sparsekt_topk: arXiv revision 79.97; 之外; shift -0.60
- nips_task34 sparsekt_soft: arXiv revision 79.94; 之外; shift -0.78
