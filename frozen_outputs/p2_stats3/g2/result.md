# this study statistics v3, group g2 (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## FINER own pipeline (readme configuration; main metric FINER's own test AUC, R1-G2-5)

- official: 89.40 +- 0.11 over 15 runs, seed SD 0.071; all test rows 89.39, without position 0 89.64
- fixed: 80.77 +- 0.15 over 15 runs, seed SD 0.112; all test rows 80.76, without position 0 80.94
- fixed_oof: 81.19 +- 0.11 over 15 runs, seed SD 0.106; all test rows 81.17, without position 0 81.36
- official - fixed (paired by data fold and seed): 8.63 = 76.8 seed SD of shortcut-free
- official - fixed_oof (paired by data fold and seed): 8.21 = 73.1 seed SD of shortcut-free
- fixed - fixed_oof (paired by data fold and seed): -0.42 = -3.7 seed SD of shortcut-free
- 83.23 (addendum 1c 7.4): ours 89.40, seed SD of official 0.071 -> 在所述协议下未复现; CaRe-KT 0.7931 (another split): beside, no verdict; FINER's shipped logs (0.89-0.90) were seen before this rule was written (R1-G2-3)
- CaRe-KT's fix incomplete (R1-G2-6): {'fixed_minus_fixed_oof_in_sd': -3.710516459231704, 'own_data_more_than_3sd_lower': False, 'port_same_direction': False, 'claim': '不成立'}
- exposure census (110 skill ids): {"test": {"positions": 101419, "fired": 20698, "exposed": 28188}, "train_d1": {"positions": 176684, "fired": 36599, "exposed": 49021}, "train_d2": {"positions": 177911, "fired": 36970, "exposed": 49456}, "train_d3": {"positions": 189421, "fired": 38929, "exposed": 52397}, "train_d4": {"positions": 176566, "fired": 36950, "exposed": 49490}, "train_d5": {"positions": 176290, "fired": 36792, "exposed": 49296}, "valid_d1": {"positions": 47534, "fired": 9961, "exposed": 13394}, "valid_d2": {"positions": 46307, "fired": 9590, "exposed": 12959}, "valid_d3": {"positions": 34797, "fired": 7631, "exposed": 10018}, "valid_d4": {"positions": 47652, "fired": 9610, "exposed": 12925}, "valid_d5": {"positions": 47928, "fired": 9768, "exposed": 13119}}
- label-flip probe: {"official": {"all_positions": {"share_gt_1e-6_mean": 0.27784931817509534, "max": 0.9997721910476685}, "exposed_positions": {"share_gt_1e-6_mean": 0.9996878104157799, "max": 0.9997721910476685}, "other_positions": {"share_gt_1e-6_mean": 0.0, "max": 0.0}}, "fixed": {"all_positions": {"share_gt_1e-6_mean": 0.0, "max": 0.0}, "exposed_positions": {"share_gt_1e-6_mean": 0.0, "max": 0.0}, "other_positions": {"share_gt_1e-6_mean": 0.0, "max": 0.0}}, "fixed_oof": {"all_positions": {"share_gt_1e-6_mean": 0.0, "max": 0.0}, "exposed_positions": {"share_gt_1e-6_mean": 0.0, "max": 0.0}, "other_positions": {"share_gt_1e-6_mean": 0.0, "max": 0.0}}}
- zero-frequency follow-up trends (R1-G2-9): {'official': {'entries': 872544, 'of_cells': 19538220}, 'fixed': {'entries': 834249, 'of_cells': 19538220}, 'fixed_oof': {'entries': 1058235, 'of_cells': 19538220}}
