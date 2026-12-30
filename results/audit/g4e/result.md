# This study, addendum 1e part 2, group g4e (study/p2_stats3e_v3.py over the frozen p2_stats3; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## Source marks (1E-0-1)

- G4（含 G6）：p2_results/audit_kt19c 的 kt19c 输出: (i) 读前登记; 补充 1e 第二部分的盖章早于 G4 的任何登记读取与人工查看（9.0.3：登记读取代码的程序读取 无；人工查看 未记录）; 12-12 比较脚本（ours/repro_compare.py 959893cd…，作业 14221439，14:11 EST；ours/repro_compare_auc.py b73a5790…，约 14:16 EST）：repro_compare_auc 打开并解析了有重跑孪生文件的 kt19c JSON，按代码取出 0 个名称含 auc 的值；repro_compare 比较了 0 个数组；kt19c 的 worker 日志含判定与 a–e 最大值，协调者声明只抽取 rc / Traceback / OOM 行（9.0.5 第 1 条，附录 A）
- kt19d J2、J3：p2_results/kt19d: (i) 读前登记; 1EA-9：第二部分盖章之前不打开

## G4: library audit at random initialisation (6 conditions = init seeds 0-2 x as built / re-randomised; addendum 1c 7.6)

- assist2009: 不通过 2, 通过 (a–e) 30 (denominator 32 models; N = 30)
- nips_task34: 不通过 2, 通过 (a–e) 30 (denominator 32 models; N = 30)
- pass on both datasets: 30 models; nondeterministic (listed apart): []
- not audited: {'cdfkt': 'env_mamba: mamba_ssm did not compile (record 08:15); direct jobs not submitted', 'dkt_enhance_pro': 'needs question text', 'sakt_enhance_pro': 'needs question text', 'dkvmn_enhance_pro': 'needs question text', 'akt_enhance_pro_qid': 'needs question text', 'simplekt_enhance_pro_qid': 'needs question text'}

| model | assist2009 | nips_task34 |
|---|---|---|
| dkt | 通过 (a–e) | 通过 (a–e) |
| dkt+ | 通过 (a–e) | 通过 (a–e) |
| dkvmn | 通过 (a–e) | 通过 (a–e) |
| deep_irt | 通过 (a–e) | 通过 (a–e) |
| kqn | 通过 (a–e) | 通过 (a–e) |
| atkt | 不通过 a,b,d,e | 不通过 a,b,d,e |
| atktfix | 通过 (a–e) | 通过 (a–e) |
| dimkt | 通过 (a–e) | 通过 (a–e) |
| skvmn | 不通过 d,e | 不通过 d,e |
| gkt | 通过 (a–e) | 通过 (a–e) |
| sakt | 通过 (a–e) | 通过 (a–e) |
| saint | 通过 (a–e) | 通过 (a–e) |
| akt | 通过 (a–e) | 通过 (a–e) |
| simplekt | 通过 (a–e) | 通过 (a–e) |
| sparsekt | 通过 (a–e) | 通过 (a–e) |
| stablekt | 通过 (a–e) | 通过 (a–e) |
| extrakt | 通过 (a–e) | 通过 (a–e) |
| folibikt | 通过 (a–e) | 通过 (a–e) |
| robustkt | 通过 (a–e) | 通过 (a–e) |
| dtransformer | 通过 (a–e) | 通过 (a–e) |
| cskt | 通过 (a–e) | 通过 (a–e) |
| ukt | 通过 (a–e) | 通过 (a–e) |
| hcgkt | 通过 (a–e) | 通过 (a–e) |
| fluckt | 通过 (a–e) | 通过 (a–e) |
| lefokt_akt | 通过 (a–e) | 通过 (a–e) |
| denoisekt | 通过 (a–e) | 通过 (a–e) |
| cgmkt | 通过 (a–e) | 通过 (a–e) |
| atdkt | 通过 (a–e) | 通过 (a–e) |
| qdkt | 通过 (a–e) | 通过 (a–e) |
| qikt | 通过 (a–e) | 通过 (a–e) |
| iekt | 通过 (a–e) | 通过 (a–e) |
| rekt | 通过 (a–e) | 通过 (a–e) |

## In-network controls (R1-G4-1, R1-G4-3): leak controls flagged as expected in all 6 conditions 12/12

- assist2009 akt (expected pass): as_expected
- assist2009 akt_shift1 (expected ['a', 'b', 'd']): as_expected; extra checks read ['e']
- assist2009 simplekt (expected pass): as_expected
- assist2009 simplekt_shift1 (expected ['b']): as_expected
- assist2009 dkt (expected pass): as_expected
- assist2009 dkt_bidir (expected ['a', 'b', 'd']): as_expected; extra checks read ['e']
- nips_task34 akt (expected pass): as_expected
- nips_task34 akt_shift1 (expected ['a', 'b', 'd']): as_expected; extra checks read ['e']
- nips_task34 simplekt (expected pass): as_expected
- nips_task34 simplekt_shift1 (expected ['b']): as_expected
- nips_task34 dkt (expected pass): as_expected
- nips_task34 dkt_bidir (expected ['a', 'b', 'd']): as_expected; extra checks read ['e']
- assist2009 keenkt_original (expected ['a', 'b']): as_expected; extra checks read ['d', 'e']
- assist2009 keenkt_gatefix (expected ['a', 'b']): as_expected; extra checks read ['d', 'e']
- assist2009 keenkt_zpfix (expected ['a', 'b']): as_expected; extra checks read ['d', 'e']
- assist2009 keenkt_causal (expected pass): as_expected
- assist2015 keenkt_original (expected ['a', 'b']): as_expected; extra checks read ['d', 'e']
- assist2015 keenkt_gatefix (expected ['a', 'b']): as_expected; extra checks read ['d', 'e']
- assist2015 keenkt_zpfix (expected ['a', 'b']): as_expected; extra checks read ['d', 'e']
- assist2015 keenkt_causal (expected pass): as_expected
- R1-G4-3 / P2R2-M10 trained-weight audit becomes mandatory: no
- reference consistency (ctl vs library run of the same model): [{'model': 'akt', 'dataset': 'assist2009', 'compared': 30, 'max_abs_diff': 3.5762786865234375e-07}, {'model': 'akt', 'dataset': 'nips_task34', 'compared': 30, 'max_abs_diff': 1.7881393432617188e-06}, {'model': 'simplekt', 'dataset': 'assist2009', 'compared': 30, 'max_abs_diff': 1.1920928955078125e-07}, {'model': 'simplekt', 'dataset': 'nips_task34', 'compared': 30, 'max_abs_diff': 5.960464477539063e-08}, {'model': 'dkt', 'dataset': 'assist2009', 'compared': 30, 'max_abs_diff': 2.9802322387695312e-08}, {'model': 'dkt', 'dataset': 'nips_task34', 'compared': 30, 'max_abs_diff': 5.960464477539062e-07}]

## G6 (described only, R1-G6-1)

- {"skvmn_clonefix|assist2009": {"init0": {"clonefix": {"d": 0.0, "e": 0.0}, "skvmn_g4": {"d": 0.04970857501029968, "e": 0.04970857501029968}, "dkvmn_g4": {"d": 0.0, "e": 0.0}}, "init1": {"clonefix": {"d": 0.0, "e": 0.0}, "skvmn_g4": {"d": 0.05294343829154968, "e": 0.05294343829154968}, "dkvmn_g4": {"d": 0.0, "e": 0.0}}, "init2": {"clonefix": {"d": 0.0, "e": 0.0}, "skvmn_g4": {"d": 0.05940088629722595, "e": 0.046476811170578}, "dkvmn_g4": {"d": 0.0, "e": 0.0}}}, "skvmn_clonefix|nips_task34": {"init0": {"clonefix": {"d": 0.0, "e": 0.0}, "skvmn_g4": {"d": 0.0630648136138916, "e": 0.06072545051574707}, "dkvmn_g4": {"d": 0.0, "e": 0.0}}, "init1": {"clonefix": {"d": 0.0, "e": 0.0}, "skvmn_g4": {"d": 0.054008543491363525, "e": 0.05964818596839905}, "dkvmn_g4": {"d": 0.0, "e": 0.0}}, "init2": {"clonefix": {"d": 0.0, "e": 0.0}, "skvmn_g4": {"d": 0.044449955224990845, "e": 0.044002681970596313}, "dkvmn_g4": {"d": 0.0, "e": 0.0}}}, "ukt_float64|nips_task34": {"init0": {"float64": {"f1_reverse_order_max_dp": 0.0, "f2_flip_other_rows_max_dp": 0.0, "f3_small_batch_max_dp": 5.770016131556588e-10}, "float32_g4": {"f1_reverse_order_max_dp": 0.0, "f2_flip_other_rows_max_dp": 0.0, "f3_small_batch_max_dp": 1.430511474609375e-05}}, "init1": {"float64": {"f1_reverse_order_max_dp": 0.0, "f2_flip_other_rows_max_dp": 0.0, "f3_small_batch_max_dp": 7.32235605482856e-10}, "float32_g4": {"f1_reverse_order_max_dp": 0.0, "f2_flip_other_rows_max_dp": 0.0, "f3_small_batch_max_dp": 1.3530254364013672e-05}}, "init2": {"float64": {"f1_reverse_order_max_dp": 0.0, "f2_flip_other_rows_max_dp": 0.0, "f3_small_batch_max_dp": 6.762590487596754e-10}, "float32_g4": {"f1_reverse_order_max_dp": 0.0, "f2_flip_other_rows_max_dp": 0.0, "f3_small_batch_max_dp": 1.627206802368164e-05}}}}

## Addendum 1e part 2 (p2_stats3e g4e): N counts, round-3 (i) column, verification (1E-G4-1..19)

- assist2009: N_G4 30, N_val 30, N_up 27, N_nat 27 (denominator 32; round-3 (i) descriptive N 30; placeholder-only {'models': ['cgmkt', 'hcgkt'], 'of_which_registered_pass': 2}; asset not yet verified ['denoisekt']; N_nat same implementation 26; start state verified {'models': 30, 'of_which_in_N_nat': 26, 'scope (plan:188)': '按模型、数据集、模式、批、抽样轮和编辑核对；J2V 直接检查抽样轮 1/3（第 0 轮）加末位 (b)', 'all_sampled_rounds_verified_models': 0}; sampled targets only (descriptive, not N_nat) 3)
- nips_task34: N_G4 30, N_val 30, N_up 27, N_nat 27 (denominator 32; round-3 (i) descriptive N 30; placeholder-only {'models': ['cgmkt', 'hcgkt'], 'of_which_registered_pass': 2}; asset not yet verified ['denoisekt']; N_nat same implementation 26; start state verified {'models': 30, 'of_which_in_N_nat': 26, 'scope (plan:188)': '按模型、数据集、模式、批、抽样轮和编辑核对；J2V 直接检查抽样轮 1/3（第 0 轮）加末位 (b)', 'all_sampled_rounds_verified_models': 0}; sampled targets only (descriptive, not N_nat) 3)
- N_nat rule: N_nat 另须补充原生验证（kt19d_natv2）证明编辑身份、满行与补齐行在行末事件上的单 KC (b) 覆盖（plan:169、185），并由同一张判定表（plan:187）判为'计入'：合格部分（(a)(d)(e) 严格后缀、(b) 单槽、多 KC 题可归属首槽、末位）都 < 1e-6，越阈且来源未分清的部分为空；仅后槽的同次整题响应单列披露。缺证的行对 N_nat 加 0。补充验证记录 64 条
- scope: 随机初始化；原生核对只在第 0 折两批验证行、初始化种子 0 的两种模式上做；其余四个条件原生未核

| model | dataset | R2-G4-2 | round-3 (i) | verified | asset | native | N_G4 / val / up / nat |
|---|---|---|---|---|---|---|---|
| dkt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| dkt+ | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| dkvmn | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| deep_irt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| kqn | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| atkt | assist2009 | 不通过 a,b,d,e | 不通过 | 已验证 | none | no witness | 0/0/0/0 |
| atktfix | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| dimkt | assist2009 | 通过 | 通过 | 已验证 | upstream | ok | 1/1/1/1 |
| skvmn | assist2009 | 不通过 d,e | 不通过 | 已验证 | none | no witness | 0/0/0/0 |
| gkt | assist2009 | 通过 | 通过 | 已验证 | upstream | ok | 1/1/1/1 |
| sakt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| saint | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| akt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| simplekt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| sparsekt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| stablekt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| extrakt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| folibikt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| robustkt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| dtransformer | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| cskt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| ukt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| hcgkt | assist2009 | 通过 | 通过 | 已验证 | placeholder | ok | 1/1/0/0 |
| fluckt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| lefokt_akt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| denoisekt | assist2009 | 通过 | 通过 | 已验证 | unverified | ok | 1/1/0/0 |
| cgmkt | assist2009 | 通过 | 通过 | 已验证 | placeholder | ok | 1/1/0/0 |
| atdkt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| qdkt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| qikt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| iekt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| rekt | assist2009 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| dkt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| dkt+ | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| dkvmn | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| deep_irt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| kqn | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| atkt | nips_task34 | 不通过 a,b,d,e | 不通过 | 已验证 | none | no witness | 0/0/0/0 |
| atktfix | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| dimkt | nips_task34 | 通过 | 通过 | 已验证 | upstream | ok | 1/1/1/1 |
| skvmn | nips_task34 | 不通过 d,e | 不通过 | 已验证 | none | no witness | 0/0/0/0 |
| gkt | nips_task34 | 通过 | 通过 | 已验证 | upstream | ok | 1/1/1/1 |
| sakt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| saint | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| akt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| simplekt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| sparsekt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| stablekt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| extrakt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| folibikt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| robustkt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| dtransformer | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| cskt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| ukt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| hcgkt | nips_task34 | 通过 | 通过 | 已验证 | placeholder | ok | 1/1/0/0 |
| fluckt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| lefokt_akt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| denoisekt | nips_task34 | 通过 | 通过 | 已验证 | unverified | ok | 1/1/0/0 |
| cgmkt | nips_task34 | 通过 | 通过 | 已验证 | placeholder | ok | 1/1/0/0 |
| atdkt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| qdkt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| qikt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| iekt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
| rekt | nips_task34 | 通过 | 通过 | 已验证 | none | ok | 1/1/1/1 |
- models whose two columns differ: none
- I1 registered 12/12 (kt19d rule 12/12); clean-reference subset 12/12; M10 trigger False (missed [])
- (e) akt_shift1 assist2009: 按预期被 (e) 标出
- (e) akt_shift1 nips_task34: 按预期被 (e) 标出
- (e) simplekt_shift1 assist2009: 按预期未被 (e) 标出
- (e) simplekt_shift1 nips_task34: 按预期未被 (e) 标出
- (e) dkt_bidir assist2009: 按预期被 (e) 标出
- (e) dkt_bidir nips_task34: 按预期被 (e) 标出
- (e) keenkt_original assist2009: 按预期被 (e) 标出
- (e) keenkt_original assist2015: 按预期被 (e) 标出
- (e) keenkt_zpfix assist2009: 按预期被 (e) 标出
- (e) keenkt_zpfix assist2015: 按预期被 (e) 标出
- (e) keenkt_gatefix assist2009: 按预期被 (e) 标出
- (e) keenkt_gatefix assist2015: 按预期被 (e) 标出
- (e) atkt (library, g1) assist2009: 按预期
- (e) atktfix (library, g1) assist2009: 通过
- (e) atkt (library, g1) nips_task34: 按预期
- (e) atktfix (library, g1) nips_task34: 通过
- margin akt_shift1 assist2009: 4363.23881149292 x 1e-6 ({'a': {'min_over_conditions_e6': 5881.637334823608, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 15911.519527435303, 'conditions_measured': '6/6'}, 'd': {'min_over_conditions_e6': 4363.23881149292, 'conditions_measured': '6/6'}})
- margin akt_shift1 nips_task34: 4126.936197280884 x 1e-6 ({'a': {'min_over_conditions_e6': 4126.936197280884, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 25393.87345314026, 'conditions_measured': '6/6'}, 'd': {'min_over_conditions_e6': 5874.812602996826, 'conditions_measured': '6/6'}})
- margin simplekt_shift1 assist2009: 18332.958221435547 x 1e-6 ({'b': {'min_over_conditions_e6': 18332.958221435547, 'conditions_measured': '6/6'}})
- margin simplekt_shift1 nips_task34: 18209.218978881836 x 1e-6 ({'b': {'min_over_conditions_e6': 18209.218978881836, 'conditions_measured': '6/6'}})
- margin dkt_bidir assist2009: 22968.85848045349 x 1e-6 ({'a': {'min_over_conditions_e6': 23583.47177505493, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 25431.21576309204, 'conditions_measured': '6/6'}, 'd': {'min_over_conditions_e6': 22968.85848045349, 'conditions_measured': '6/6'}})
- margin dkt_bidir nips_task34: 21763.02671432495 x 1e-6 ({'a': {'min_over_conditions_e6': 22765.815258026123, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 21763.02671432495, 'conditions_measured': '6/6'}, 'd': {'min_over_conditions_e6': 30195.86205482483, 'conditions_measured': '6/6'}})
- margin keenkt_original assist2009: 81.65836334228516 x 1e-6 ({'a': {'min_over_conditions_e6': 8493.423461914062, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 81.65836334228516, 'conditions_measured': '6/6'}})
- margin keenkt_original assist2015: 207.1857452392578 x 1e-6 ({'a': {'min_over_conditions_e6': 4148.423671722412, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 207.1857452392578, 'conditions_measured': '6/6'}})
- margin keenkt_zpfix assist2009: 59.604644775390625 x 1e-6 ({'a': {'min_over_conditions_e6': 1387.5961303710938, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 59.604644775390625, 'conditions_measured': '6/6'}})
- margin keenkt_zpfix assist2015: 51.20038986206055 x 1e-6 ({'a': {'min_over_conditions_e6': 913.3815765380859, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 51.20038986206055, 'conditions_measured': '6/6'}})
- margin keenkt_gatefix assist2009: 77.96287536621094 x 1e-6 ({'a': {'min_over_conditions_e6': 8265.316486358643, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 77.96287536621094, 'conditions_measured': '6/6'}})
- margin keenkt_gatefix assist2015: 161.23056411743164 x 1e-6 ({'a': {'min_over_conditions_e6': 4399.06120300293, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 161.23056411743164, 'conditions_measured': '6/6'}})
- margin keenkt_causal assist2009: 0.0 x 1e-6 ({'a': {'min_over_conditions_e6': 0.0, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 0.0, 'conditions_measured': '6/6'}})
- margin keenkt_causal assist2015: 0.0 x 1e-6 ({'a': {'min_over_conditions_e6': 0.0, 'conditions_measured': '6/6'}, 'b': {'min_over_conditions_e6': 0.0, 'conditions_measured': '6/6'}})
- keenkt_causal assist2009: 修复门控和严格过去注意力首行的 KeenKT（kt19c 两块 qid 混合构造、随机初始化）：未读到 a,b,d,e
- keenkt_causal assist2015: 修复门控和严格过去注意力首行的 KeenKT（kt19c 两块 qid 混合构造、随机初始化）：未读到 a,b,d,e
- same-key copies: 无影响（没有同键副本）; nondeterministic: []

## Addendum 1e part 2, reading code version 4 (rounds 24-27): parallel counts next to the registered N_nat

- assist2009: N_nat 27; effective coverage pass 27; own single-KC pass 27; own pass by layer {'抽样目标：单槽单 KC': 27, '抽样目标：单槽多 KC': 3, '抽样目标：展开题的物理首槽': 24, '满行实际末位（完整单 KC）': 27, '补齐行实际末位（完整单 KC）': 27}; cross-run pass 27; 严格后缀 (a)(d)(e) 的证据取自 J2（1E-G4-7a 的合格部分；1E-G4-7c，plan:200）
- nips_task34: N_nat 27; effective coverage pass 27; own single-KC pass 27; own pass by layer {'抽样目标：单槽单 KC': 27, '抽样目标：单槽多 KC': 3, '抽样目标：展开题的物理首槽': 24, '满行实际末位（完整单 KC）': 27, '补齐行实际末位（完整单 KC）': 27}; cross-run pass 27; 严格后缀 (a)(d)(e) 的证据取自 J2（1E-G4-7a 的合格部分；1E-G4-7c，plan:200）
