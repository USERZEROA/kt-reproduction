# this study, addendum 1e part 2, group cl0e (p2/p2_stats3e_v3.py over the frozen p2_stats3; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## Source marks (1E-0-1)

- released --cl 0：p2_results/keenkt_g1r_cl0: (i) 登记读取前写定；12-12 已有程序访问; 第二部分盖章早于该组任何登记读取；人工查看未记录（9.0.3）; 12-12 比较脚本（ours/repro_compare.py 959893cd…，作业 14221439，14:11 EST；ours/repro_compare_auc.py b73a5790…，约 14:16 EST）：repro_compare 逐数组比较了原跑的 4 个 _pred.npz（只输出目录级的最大差与分档计数）；repro_compare_auc 解析了原跑 4 个 JSON 中名称含 auc 的数值键（含测试 AUC），只输出差值分布；没有输出绝对值。依据：代码与 4 个重跑任务记录（plan:362）

## released --cl 0 (R1-G1-8: described only, beside the paper's w/o CL 84.45 +- 0.28 on AS2009; no verdict)

- assist2009 original: A 86.24 (lr 0.001, fold 0, seed 42); 读到 a（1/1）,b（1/1）,d（1/1）,e（1/1）; aux {'w_nce_in_loss': 0.0, 'w_mse_in_loss': 0.0, 'grad_norm_weighted_nce': 0.0, 'grad_norm_diffusion_module': 0.0, 'augmentation': 'OFF (as requested)', 'contrastive': 'OFF (as requested)', 'diffusion': 'INACTIVE (computed, not in the loss)'}
- assist2009 causal_zp: A 83.70 (lr 0.001, fold 0, seed 42); 不读（a,b,d,e 在 1/1 次运行 < 1e-6，对照 c 有响应 1/1）; aux {'w_nce_in_loss': 0.0, 'w_mse_in_loss': 0.0, 'grad_norm_weighted_nce': 0.0, 'grad_norm_diffusion_module': 0.0, 'augmentation': 'OFF (as requested)', 'contrastive': 'OFF (as requested)', 'diffusion': 'INACTIVE (computed, not in the loss)'}
- assist2015 original: A 93.23 (lr 0.001, fold 0, seed 42); 读到 a（1/1）,b（1/1）,d（1/1）,e（1/1）; aux {'w_nce_in_loss': 0.0, 'w_mse_in_loss': 0.0, 'grad_norm_weighted_nce': 0.0, 'grad_norm_diffusion_module': 0.0, 'augmentation': 'OFF (as requested)', 'contrastive': 'OFF (as requested)', 'diffusion': 'INACTIVE (computed, not in the loss)'}
- assist2015 causal_zp: A 71.89 (lr 0.0001, fold 0, seed 42); 不读（a,b,d,e 在 1/1 次运行 < 1e-6，对照 c 有响应 1/1）; aux {'w_nce_in_loss': 0.0, 'w_mse_in_loss': 0.0, 'grad_norm_weighted_nce': 0.0, 'grad_norm_diffusion_module': 0.0, 'augmentation': 'OFF (as requested)', 'contrastive': 'OFF (as requested)', 'diffusion': 'INACTIVE (computed, not in the loss)'}
- P2-05 (contrastive off, paper budget) is read from the frozen p2_stats2 output, not here; neither equals the paper's w/o CL (R1-G1-8).

## Addendum 1e part 2 (cl0e): 1E-CL0-2..4

- assist2009 original: lr 0.001 (registered 0.001); KeenKT 表 4 AS2009 w/o CL 84.45 ± 0.28：只并列；'± 0.28'的统计量定义未核，不计算相差几个发表 SD（1E-CL0-2）
- assist2009 causal_zp: lr 0.001 (registered 0.001); KeenKT 表 4 AS2009 w/o CL 84.45 ± 0.28：只并列；'± 0.28'的统计量定义未核，不计算相差几个发表 SD（1E-CL0-2）
- assist2015 original: lr 0.001 (registered 0.001); AS2015 没有发表的消融值
- assist2015 causal_zp: lr 0.0001 (registered 0.0001); AS2015 没有发表的消融值
