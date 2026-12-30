"""Fixtures of study/p2_rsd_read3.py (addendum 1f part 3, 1F-RSD-C7), synthetic only.  Version 2's fixtures (plan:610, :611)
are kept; the C7 fixtures are new:
  plan:666  three pairs: all registered evidence equal; selected state different but every kept per-epoch metric equal;
            AKT state unreadable with equal metrics -> 1 / 1 / 1, the second pair's divergence start '未观测'.
  plan:667  weights (+1, 0) and (-1, 0), loss w^2, positive / negative scores 0.75 - 0.5 w^2 and 0.5: both runs have
            losses (1, 0), AUCs (0, 1) and select the epoch-2 state 0 -> one identical pair on the registered fields,
            although the two weight trajectories differ; the sentence attributes agreement to these fields only.
python -I study/tests_1f/test_rsd_read3.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2))
import p2_rsd_read3 as RSD  # noqa: E402

RES = []
BANNED = ("内核", "GPU", "非确定性", "随机源", "固定种子")


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def run_order(xs):
    w = 0.0
    for x in xs:
        w = 0.5 * w + x
    return w


def auc(pos, neg):
    """AUC of one positive and one negative score (ties 1/2)."""
    return 1.0 if pos > neg else (0.5 if pos == neg else 0.0)


def read(root, name):
    RSD.main(["--kit", str(root), "--out", str(root / name)])
    r = json.load(open(root / name / "result.json", encoding="utf-8"))
    return r, {x["pair"]: x for x in r["pairs"]}, r["sentence (1F-RSD-C7)"]


check("plan:610 fixture: orders (0, 1) and (1, 0) give 1 and 0.5; two runs in a fixed order agree",
      run_order([0, 1]) == 1.0 and run_order([1, 0]) == 0.5 and run_order([0, 1]) == run_order([0, 1]))

root = Path(tempfile.mkdtemp(prefix="p2rsd3_fixture_"))
try:
    R = root / "p2_results" / "rsd"
    CK = root / "pykt-toolkit" / "examples" / "ckpt_rsd"

    def keen(d, aucs, h, loss_shift=0.0):
        d.mkdir(parents=True)
        json.dump({"original": {"train_monitor": [{"epoch": i + 1, "loss_mean": 0.5 - 0.01 * i + (loss_shift if i == 1 else 0.0), "sec": 9}
                                                  for i in range(len(aucs))],
                                "s3": {"epochs": [{"epoch": i + 1, "valid_auc": a} for i, a in enumerate(aucs)],
                                       "selected": [{"epoch": int(np.argmax(aucs)) + 1, "valid_auc": max(aucs)}],
                                       "handoff": {"handoff_state_hash": h}}}},
                  open(d / "keenkt16d_assist2015_f1_s1_released_inclusive_zp_lr0.001_original_rsd.json", "w"))
        json.dump({"deterministic": True, "deterministic_algorithms": True, "gpu": "NVIDIA RTX A5000", "torch": "2.x",
                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "warnings": {"UserWarning: x": 1}}, open(d / "det_record.json", "w"))

    def akt_state(order, bump=False):
        g = torch.Generator().manual_seed(0)
        t = {"emb.weight": torch.randn(4, 3, generator=g), "out.bias": torch.randn(3, generator=g), "pos.buf": torch.arange(5)}
        if bump:
            v = t["emb.weight"].numpy().copy()
            v[1, 2] = np.nextafter(v[1, 2], np.float32(np.inf), dtype=np.float32)
            t["emb.weight"] = torch.from_numpy(v)
        return OrderedDict((k, t[k]) for k in order)

    LOG2 = ("Epoch: 1, validauc: 0.7012, validacc: 0.7, best epoch: 1, best auc: 0.7012, train loss: 0.512, emb_type: qid,\n"
            "Epoch: 2, validauc: 0.7031, validacc: 0.7, best epoch: 2, best auc: 0.7031, train loss: 0.501, emb_type: qid,\n")

    def akt(cell_dir, ck_dir, state, raw=None, log=LOG2):
        cell_dir.mkdir(parents=True)
        (cell_dir / "run.log").write_text(log)
        json.dump({"deterministic": True, "deterministic_algorithms": True, "gpu": "NVIDIA RTX A5000", "warnings": {}}, open(cell_dir / "det_record.json", "w"))
        ck_dir.mkdir(parents=True)
        if raw is not None:
            (ck_dir / "qid_model.ckpt").write_bytes(raw)
        else:
            torch.save(state, ck_dir / "qid_model.ckpt")

    def reset():
        shutil.rmtree(R, ignore_errors=True); shutil.rmtree(CK, ignore_errors=True)

    o1, o2 = ["emb.weight", "out.bias", "pos.buf"], ["pos.buf", "out.bias", "emb.weight"]
    # ---- version 2's first kit: agreeing KeenKT pair; AKT states equal under another key order ----------------------
    tr = [run_order([0, 1][:i + 1]) / 4 + 0.5 for i in range(2)]
    keen(R / "keenkt_assist2015_original_f1_s1_det1", tr, "h1"); keen(R / "keenkt_assist2015_original_f1_s1_det2", tr, "h1")
    akt(R / "akt_assist2015_f0_s1_det1", CK / "akt_assist2015_f0_s1_det1" / "x", akt_state(o1))
    akt(R / "akt_assist2015_f0_s1_det2", CK / "akt_assist2015_f0_s1_det2" / "x", akt_state(o2))
    r, C, w = read(root, "o1")
    check("plan:610 / C7: agreeing pairs are 已证相同; the sentence gives the three counts, attributes agreement to the registered "
          "fields only, keeps the 12-12 cause not verified and names no cause",
          C["keenkt_assist2015_original_f1_s1"]["class"] == "已证相同" and r["counts"] == {"已证相同": 2, "已证不同": 0, "未核": 0}
          and w == f"在确定性开关下重跑的 2 对中，2 对已证相同（{RSD.DEF_SAME}），0 对已证不同，0 对未核；{RSD.NO_CAUSE}。"
          and not any(b in w for b in BANNED) and "设置效应未测" in r["not_tested"], w)
    a = C["akt_assist2015_f0_s1"]
    check("plan:611: same tensors under another key order -> state equal; file hashes differ -> packaging difference; pair 已证相同",
          a["selected_state"] == "相同" and a["file_sha256_equal"] is False and a["packaging_note"].startswith("封装差异") and a["class"] == "已证相同", json.dumps(a)[:300])
    check("set-up reported: card, switch, warn_only warnings, loading settings from det_record; table header names the definition",
          r["one_card_type"] and r["switch_on_in_every_run"] and r["warn_only_warnings"]["UserWarning: x"] == 2
          and any(x.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" for x in r["run_settings (det_record.json)"]) and RSD.DEF_SAME in r["class_header"])
    # ---- plan:666: three pairs -> 1 / 1 / 1 -------------------------------------------------------------------------
    reset()
    keen(R / "keenkt_assist2015_original_f1_s1_det1", [0.7, 0.72, 0.71], "h1"); keen(R / "keenkt_assist2015_original_f1_s1_det2", [0.7, 0.72, 0.71], "h1")
    keen(R / "keenkt_assist2015_original_f2_s2_det1", [0.7, 0.72, 0.71], "h1"); keen(R / "keenkt_assist2015_original_f2_s2_det2", [0.7, 0.72, 0.71], "h2")
    akt(R / "akt_assist2015_f0_s1_det1", CK / "akt_assist2015_f0_s1_det1" / "x", akt_state(o1))
    akt(R / "akt_assist2015_f0_s1_det2", CK / "akt_assist2015_f0_s1_det2" / "x", None, raw=b"not a checkpoint")
    r, C, w = read(root, "o666")
    p2 = C["keenkt_assist2015_original_f2_s2"]
    check("plan:666: all evidence equal / state different with equal metrics / AKT state unreadable with equal metrics -> 1 / 1 / 1; "
          "the second pair's start '未观测', no first metric difference; the third 未核 (not derived by subtraction)",
          r["counts"] == {"已证相同": 1, "已证不同": 1, "未核": 1} and p2["class"] == "已证不同" and p2["divergence_start"] == "未观测"
          and p2["first_observed_metric_difference"] is None and C["akt_assist2015_f0_s1"]["class"] == "未核"
          and C["akt_assist2015_f0_s1"]["selected_state"] == "不可读", json.dumps(r["counts"]))
    check("plan:666 sentence: 3 pairs, 1 identical (registered fields), 1 different with the start not observed, 1 not verified; no cause",
          w == (f"在确定性开关下重跑的 3 对中，1 对已证相同（{RSD.DEF_SAME}），1 对已证不同（keenkt_assist2015_original_f2_s2 分歧起始轮次未观测），"
                f"1 对未核；{RSD.NO_CAUSE}。") and not any(b in w for b in BANNED), w)
    # ---- plan:667: different weight trajectories, equal registered fields ------------------------------------------
    reset()
    runs = {}
    for k, ws in ((1, (+1.0, 0.0)), (2, (-1.0, 0.0))):
        loss = [w_ * w_ for w_ in ws]
        aucs = [auc(0.75 - 0.5 * w_ * w_, 0.5) for w_ in ws]
        best = int(np.argmax(aucs))
        runs[k] = (ws, loss, aucs, best)
        log = "".join(f"Epoch: {i + 1}, validauc: {aucs[i]:.4}, validacc: 0.5, best epoch: {int(np.argmax(aucs[:i + 1])) + 1}, best auc: {max(aucs[:i + 1]):.4}, "
                      f"train loss: {loss[i]}, emb_type: qid,\n" for i in range(2))
        akt(R / f"akt_assist2015_f0_s1_det{k}", CK / f"akt_assist2015_f0_s1_det{k}" / "x", OrderedDict(w=torch.tensor([ws[best]], dtype=torch.float32)), log=log)
    r, C, w = read(root, "o667")
    a = C["akt_assist2015_f0_s1"]
    check("plan:667 fixture: losses (1, 0) and AUCs (0, 1) in both runs, both select epoch 2 with state 0, weight trajectories differ",
          runs[1][1] == runs[2][1] == [1.0, 0.0] and runs[1][2] == runs[2][2] == [0.0, 1.0] and runs[1][3] == runs[2][3] == 1
          and runs[1][0][0] != runs[2][0][0])
    check("plan:667: counted as one identical pair on the registered fields; the sentence attributes agreement to those fields only "
          "and the output states that the whole trajectory is not shown",
          a["class"] == "已证相同" and r["counts"] == {"已证相同": 1, "已证不同": 0, "未核": 0} and RSD.DEF_SAME in w
          and "两次运行逐位相同" not in w and "整条训练轨迹" in r["trajectory"], w)
    # ---- version 2's second kit: a pair parting at epoch 2, a one-step float32 change ------------------------------
    reset()
    keen(R / "keenkt_assist2015_original_f2_s2_det1", [0.7, 0.72, 0.71], "h1"); keen(R / "keenkt_assist2015_original_f2_s2_det2", [0.7, 0.73, 0.71], "h2", 1e-7)
    akt(R / "akt_assist2015_f0_s1_det1", CK / "akt_assist2015_f0_s1_det1" / "x", akt_state(o1))
    akt(R / "akt_assist2015_f0_s1_det2", CK / "akt_assist2015_f0_s1_det2" / "x", akt_state(o1, bump=True))
    r, C, w = read(root, "o2")
    k2, a = C["keenkt_assist2015_original_f2_s2"], C["akt_assist2015_f0_s1"]
    check("differing pair: first observed metric difference at epoch 2, validation-AUC difference 0.01; 已证不同 with the epoch in the sentence",
          k2["class"] == "已证不同" and k2["first_observed_metric_difference"]["epoch"] == 2
          and abs(k2["first_observed_metric_difference"]["abs_valid_auc_diff"] - 0.01) < 1e-12 and "首次在第 2 轮出现指标差异" in w
          and not any(b in w for b in BANNED), w)
    check("plan:611: one float32 parameter moved by one representable step, metrics equal -> 已证不同, start 未观测, tensor named",
          a["selected_state"] == "不同" and a["state_detail"]["differing"][0]["name"] == "emb.weight" and a["class"] == "已证不同"
          and a["divergence_start"] == "未观测")
    # ---- a missing run -> 未核 ------------------------------------------------------------------------------------
    shutil.rmtree(R / "keenkt_assist2015_original_f2_s2_det2")
    (R / "keenkt_assist2015_original_f2_s2_det2").mkdir()
    r, C, w = read(root, "o3")
    check("a missing run -> that pair 未核 (缺运行), still in the sentence's n", C["keenkt_assist2015_original_f2_s2"]["class"] == "未核"
          and r["n_pairs"] == 2 and "2 对中" in w)
    # ---- version 2 must be the registered file ---------------------------------------------------------------------
    t = root / "tamper"
    t.mkdir()
    shutil.copy(P2 / "p2_rsd_read3.py", t / "p2_rsd_read3.py")
    b = (P2 / "p2_rsd_read2.py").read_bytes()
    (t / "p2_rsd_read2.py").write_bytes(b.replace(b"This study,", b"This study;", 1))
    p = subprocess.run([sys.executable, "-I", str(t / "p2_rsd_read3.py"), "--kit", str(root), "--out", str(t / "o")], capture_output=True, text=True)
    check("a changed p2_rsd_read2.py is refused (exit 4) before any output", p.returncode == 4 and not (t / "o").exists(), p.stdout[-200:])
finally:
    shutil.rmtree(root, ignore_errors=True)
n_ok = sum(RES)
print(f"P2_RSD_READ3_TESTS {n_ok}/{len(RES)} {'PASS' if n_ok == len(RES) else 'FAIL'}", flush=True)
sys.exit(0 if n_ok == len(RES) else 1)
