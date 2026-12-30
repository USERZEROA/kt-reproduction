# this study, group S7: FINER port under the kt19c prefix audit (p2/p2_stats3s7.py)

Status by criteria 4.8 / R2-G4-1 recomputed from the raw values (stored verdicts ignored); aggregate of the six conditions by R2-G4-2; expectations of 1F-S7-4 written before the runs.

## Cells

- assist2009 official precomputed: 通过; expected 通过 -> 符合预期; per condition {'通过': 6, '不通过': 0, '无法运行': 0, '读出不一致（不判）': 0, 'c 无响应': 0, '未完测': 0, '缺': 0}
- assist2009 official recompute: 通过; expected 通过 -> 符合预期; per condition {'通过': 6, '不通过': 0, '无法运行': 0, '读出不一致（不判）': 0, 'c 无响应': 0, '未完测': 0, '缺': 0}
- assist2009 shortcut_free precomputed: 通过; expected 通过 -> 符合预期; per condition {'通过': 6, '不通过': 0, '无法运行': 0, '读出不一致（不判）': 0, 'c 无响应': 0, '未完测': 0, '缺': 0}
- assist2009 shortcut_free recompute: 通过; expected 通过 -> 符合预期; per condition {'通过': 6, '不通过': 0, '无法运行': 0, '读出不一致（不判）': 0, 'c 无响应': 0, '未完测': 0, '缺': 0}
- assist2017 official precomputed: 通过; expected 通过 -> 符合预期; per condition {'通过': 6, '不通过': 0, '无法运行': 0, '读出不一致（不判）': 0, 'c 无响应': 0, '未完测': 0, '缺': 0}
- assist2017 official recompute: 不通过（读到 b）; expected 不通过（b） -> 符合预期; per condition {'通过': 0, '不通过': 6, '无法运行': 0, '读出不一致（不判）': 0, 'c 无响应': 0, '未完测': 0, '缺': 0}
- assist2017 shortcut_free precomputed: 通过; expected 通过 -> 符合预期; per condition {'通过': 6, '不通过': 0, '无法运行': 0, '读出不一致（不判）': 0, 'c 无响应': 0, '未完测': 0, '缺': 0}
- assist2017 shortcut_free recompute: 通过; expected 通过 -> 符合预期; per condition {'通过': 6, '不通过': 0, '无法运行': 0, '读出不一致（不判）': 0, 'c 无响应': 0, '未完测': 0, '缺': 0}

## Exposure and detection (1F-S7-5; apart from the status)

- assist2009 official precomputed: rows audited 290, with h > 0 0, sum n 17394, sum h 0, triggered in the original sequence 0; exposure probability per row, one seed 0.0, all seeds 0.0; as built: 0 次暴露（抽到的切点都不在 h 内；不是检出失败）; re-randomised: 0 次暴露（抽到的切点都不在 h 内；不是检出失败）
- assist2009 official recompute: rows audited 290, with h > 0 0, sum n 17394, sum h 0, triggered in the original sequence 0; exposure probability per row, one seed 0.0, all seeds 0.0; as built: 0 次暴露（抽到的切点都不在 h 内；不是检出失败）; re-randomised: 0 次暴露（抽到的切点都不在 h 内；不是检出失败）
- assist2009 shortcut_free precomputed: rows audited 290, with h > 0 0, sum n 17394, sum h 0, triggered in the original sequence 0; exposure probability per row, one seed 0.0, all seeds 0.0; as built: 0 次暴露（抽到的切点都不在 h 内；不是检出失败）; re-randomised: 0 次暴露（抽到的切点都不在 h 内；不是检出失败）
- assist2009 shortcut_free recompute: rows audited 290, with h > 0 0, sum n 17394, sum h 0, triggered in the original sequence 0; exposure probability per row, one seed 0.0, all seeds 0.0; as built: 0 次暴露（抽到的切点都不在 h 内；不是检出失败）; re-randomised: 0 次暴露（抽到的切点都不在 h 内；不是检出失败）
- assist2017 official precomputed: rows audited 319, with h > 0 316, sum n 53865, sum h 18691, triggered in the original sequence 12057; exposure probability per row, one seed 0.6880105912172523, all seeds 0.9345119595170328; as built: 暴露 939 次，响应都低于阈值; re-randomised: 暴露 939 次，响应都低于阈值
- assist2017 official recompute: rows audited 319, with h > 0 316, sum n 53865, sum h 18691, triggered in the original sequence 12057; exposure probability per row, one seed 0.6880105912172523, all seeds 0.9345119595170328; as built: 暴露 939 次，检出 890 次; re-randomised: 暴露 939 次，检出 890 次
- assist2017 shortcut_free precomputed: rows audited 319, with h > 0 316, sum n 53865, sum h 18691, triggered in the original sequence 12057; exposure probability per row, one seed 0.6880105912172523, all seeds 0.9345119595170328; as built: 暴露 939 次，响应都低于阈值; re-randomised: 暴露 939 次，响应都低于阈值
- assist2017 shortcut_free recompute: rows audited 319, with h > 0 316, sum n 53865, sum h 18691, triggered in the original sequence 12057; exposure probability per row, one seed 0.6880105912172523, all seeds 0.9345119595170328; as built: 暴露 939 次，响应都低于阈值; re-randomised: 暴露 939 次，响应都低于阈值

## Batch-mate checks (f; reported apart, judged at 1e-5) and readout

- assist2009 official precomputed init0: f batch-invariant; readout max |dp| 0.0
- assist2009 official precomputed init0_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 official precomputed init1: f batch-invariant; readout max |dp| 0.0
- assist2009 official precomputed init1_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 official precomputed init2: f batch-invariant; readout max |dp| 0.0
- assist2009 official precomputed init2_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 official recompute init0: f batch-invariant; readout max |dp| 0.0
- assist2009 official recompute init0_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 official recompute init1: f batch-invariant; readout max |dp| 0.0
- assist2009 official recompute init1_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 official recompute init2: f batch-invariant; readout max |dp| 0.0
- assist2009 official recompute init2_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free precomputed init0: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free precomputed init0_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free precomputed init1: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free precomputed init1_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free precomputed init2: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free precomputed init2_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free recompute init0: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free recompute init0_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free recompute init1: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free recompute init1_rerand: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free recompute init2: f batch-invariant; readout max |dp| 0.0
- assist2009 shortcut_free recompute init2_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 official precomputed init0: f batch-invariant; readout max |dp| 0.0
- assist2017 official precomputed init0_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 official precomputed init1: f batch-invariant; readout max |dp| 0.0
- assist2017 official precomputed init1_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 official precomputed init2: f batch-invariant; readout max |dp| 0.0
- assist2017 official precomputed init2_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 official recompute init0: f batch-invariant; readout max |dp| 0.0
- assist2017 official recompute init0_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 official recompute init1: f batch-invariant; readout max |dp| 0.0
- assist2017 official recompute init1_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 official recompute init2: f batch-invariant; readout max |dp| 0.0
- assist2017 official recompute init2_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free precomputed init0: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free precomputed init0_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free precomputed init1: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free precomputed init1_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free precomputed init2: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free precomputed init2_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free recompute init0: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free recompute init0_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free recompute init1: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free recompute init1_rerand: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free recompute init2: f batch-invariant; readout max |dp| 0.0
- assist2017 shortcut_free recompute init2_rerand: f batch-invariant; readout max |dp| 0.0

- extracted code segments identical across the files read: True (8 files)

## Placement

- 1F-S7-6: the blind-spot paragraph of the paper cites only the results of the two trend treatments (i) precomputed and (ii) recomputed and the trigger counts; everything else stays in the repository table
