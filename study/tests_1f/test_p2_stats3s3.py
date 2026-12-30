"""Fixtures of study/p2_stats3s3.py (addendum 1f, 1F-S3-4 / 1F-S3-5), synthetic, CPU:
  * (c) fixture: two epochs with labels (0, 1), predictions (0.2, 0.8) then (0.4, 0.6): both AUC 1, the strict
    improvement rule keeps epoch 1; handing epoch 2's state to scoring is detected (hash differs, max |dp| 0.2);
  * wording: all met -> 发布配置...; (a) not met -> released model class...; (b) not met within max(1e-3, rerun
    reference) -> 逐步等价...; beyond -> released model class...; ours (c) not met -> defect;
  * end to end on a fake kit: the reader opens only the S3 folders and the two G1R valid_auc files.
python -I study/tests_1f/test_p2_stats3s3.py
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2))
import p2_stats3s3 as S  # noqa: E402

RES = []


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def auc(y, p):
    pos = [b for a, b in zip(y, p) if a == 1]; neg = [b for a, b in zip(y, p) if a == 0]
    return float(np.mean([1.0 if x > z else 0.5 if x == z else 0.0 for x in pos for z in neg]))


y = [0, 1]; e1, e2 = [0.2, 0.8], [0.4, 0.6]
aucs = [auc(y, e1), auc(y, e2)]
sel = S.select_strict(aucs)
check("both epochs AUC 1; strict improvement keeps epoch 1", aucs == [1.0, 1.0] and sel == 0)
h = lambda p: hashlib.sha256(json.dumps(p).encode()).hexdigest()
good = {"hash_equal": h(e1) == h(e1), "fixed_batch_max_abs_dp": float(np.max(np.abs(np.array(e1) - np.array(e1))))}
bad = {"hash_equal": h(e1) == h(e2), "fixed_batch_max_abs_dp": float(np.max(np.abs(np.array(e1) - np.array(e2))))}
check("hand-off of the selected epoch passes (c)", S.handoff_ok(good))
check("deliberately loading the last epoch is detected by (c) (hash differs, max |dp| 0.2)", not S.handoff_ok(bad)
      and abs(bad["fixed_batch_max_abs_dp"] - 0.2) < 1e-12)
binfo = {"best_valid_auc_abs_diff": 0.0015}
check("wording: all met", S.wording(True, True, True, True, binfo, 0.0).startswith("发布配置；训练循环已在验证集上与发布代码核对"))
check("wording: (a) not met", S.wording(False, True, True, True, binfo, 0.0).startswith("released model class"))
check("wording: (b) not met, within the rerun reference 0.002", S.wording(True, False, True, True, binfo, 0.002).startswith("训练循环与发布代码逐步等价"))
check("wording: (b) not met, beyond max(1e-3, 0.0005)", S.wording(True, False, True, True, binfo, 0.0005).startswith("released model class"))
check("wording: ours (c) not met -> defect", S.wording(True, True, True, False, binfo, 0.0).startswith("我们一侧的状态交接不符"))
cb = S.criterion_b([{"valid_auc": 0.7}, {"valid_auc": 0.75}], [{"valid_auc": 0.7}, {"valid_auc": 0.7502}], {"epoch": 2, "valid_auc": 0.75}, {"epoch": 2, "valid_auc": 0.7502})
check("criterion (b): same best epoch, best AUC within 1e-3; first per-epoch difference > 1e-4 reported", cb["met"] and cb["first_epoch_diff_gt_1e-4"] == 2)

root = Path(tempfile.mkdtemp(prefix="p2s3_fixture_"))
try:
    K = root / "p2_results" / "keenkt_s3"
    for ds in S.DSS:
        (K / f"official_{ds}").mkdir(parents=True); (K / f"ours_{ds}").mkdir(parents=True); (K / f"steps_{ds}").mkdir(parents=True)
        ep = [{"epoch": i + 1, "valid_auc": 0.70 + 0.01 * min(i, 3)} for i in range(6)]
        hand = {"hash_equal": True, "fixed_batch_max_abs_dp": 0.0}
        json.dump({"epochs": ep, "best_epoch": 4, "best_valid_auc": 0.73, "handoff": hand, "gpu": "NVIDIA RTX A5000", "deterministic_algorithms": True},
                  open(K / f"official_{ds}" / "s3_official.json", "w"))
        json.dump({"original": {"valid_auc": 0.73, "s3": {"epochs": ep, "selected": [{"epoch": 4, "valid_auc": 0.73}], "handoff": hand}}},
                  open(K / f"ours_{ds}" / f"keenkt16d_{ds}_f0_s3407_released_inclusive_lr0.0001_original_s3.json", "w"))
        json.dump({"gpu": "NVIDIA RTX A5000"}, open(K / f"ours_{ds}" / "s3_ours.json", "w"))
        json.dump({"compare": {"criterion_a": ds == "assist2009"}}, open(K / f"steps_{ds}" / "s3_steps_compare.json", "w"))
    S.main(["--kit", str(root), "--out", str(root / "o")])
    r = {x["dataset"]: x for x in json.load(open(root / "o" / "result.json", encoding="utf-8"))["rows"]}
    check("end to end: AS2009 all met; AS2015 (a) not met", r["assist2009"]["wording"].startswith("发布配置") and r["assist2015"]["wording"].startswith("released model class")
          and r["assist2009"]["same_card"] is True)
    check("the reader opens only the S3 folders (no G1R file exists here)", all("keenkt_s3" in o for x in r.values() for o in x["opened"]))
finally:
    shutil.rmtree(root, ignore_errors=True)
n_fail = sum(not x for x in RES)
print(f"P2_STATS3S3_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
sys.exit(1 if n_fail else 0)
