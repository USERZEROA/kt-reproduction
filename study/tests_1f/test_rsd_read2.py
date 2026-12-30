"""Fixtures of study/p2_rsd_read2.py (addendum 1f part 3, 1F-RSD-C), synthetic only:
  plan:610  w starts at 0 and each step takes 0.5 w + x; the orders (0, 1) and (1, 0) end at 1 and 0.5, so batch order
            alone moves the result; two runs in a fixed order agree.  The reader's wording for agreeing pairs must say
            only that the cells repeat under the tested setting, keep the 12-12 cause 'not verified' and never name a
            kernel or GPU cause; a differing pair gives the first differing epoch and its size.
  plan:611  AKT states: the same tensors saved under a different key order -> state equal (a packaging difference when
            the file hashes differ); one finite float32 parameter moved by one representable step -> state differs; an
            unreadable checkpoint -> state not verified.
python -I study/tests_1f/test_rsd_read2.py
"""
import json
import shutil
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2))
import p2_rsd_read2 as RSD  # noqa: E402

RES = []


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def run_order(xs):
    w = 0.0
    for x in xs:
        w = 0.5 * w + x
    return w


check("plan:610 fixture: orders (0, 1) and (1, 0) give 1 and 0.5; two runs in a fixed order agree",
      run_order([0, 1]) == 1.0 and run_order([1, 0]) == 0.5 and run_order([0, 1]) == run_order([0, 1]))

root = Path(tempfile.mkdtemp(prefix="p2rsd2_fixture_"))
try:
    R = root / "p2_results" / "rsd"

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
    # the 0.5 w + x traces of a fixed order, written as validation AUCs of two runs
    tr = [run_order([0, 1][:i + 1]) / 4 + 0.5 for i in range(2)]
    keen(R / "keenkt_assist2015_original_f1_s1_det1", tr, "h1"); keen(R / "keenkt_assist2015_original_f1_s1_det2", tr, "h1")

    def akt_state(order, bump=False):
        g = torch.Generator().manual_seed(0)
        t = {"emb.weight": torch.randn(4, 3, generator=g), "out.bias": torch.randn(3, generator=g), "pos.buf": torch.arange(5)}
        if bump:
            v = t["emb.weight"].numpy().copy()
            v[1, 2] = np.nextafter(v[1, 2], np.float32(np.inf), dtype=np.float32)
            t["emb.weight"] = torch.from_numpy(v)
        return OrderedDict((k, t[k]) for k in order)

    def akt(cell_dir, ck_dir, state, raw=None):
        cell_dir.mkdir(parents=True)
        (cell_dir / "run.log").write_text("Epoch: 1, validauc: 0.7012, validacc: 0.7, best epoch: 1, best auc: 0.7012, train loss: 0.512, emb_type: qid,\n"
                                          "Epoch: 2, validauc: 0.7031, validacc: 0.7, best epoch: 2, best auc: 0.7031, train loss: 0.501, emb_type: qid,\n")
        json.dump({"deterministic": True, "deterministic_algorithms": True, "gpu": "NVIDIA RTX A5000", "warnings": {}}, open(cell_dir / "det_record.json", "w"))
        ck_dir.mkdir(parents=True)
        if raw is not None:
            (ck_dir / "qid_model.ckpt").write_bytes(raw)
        else:
            torch.save(state, ck_dir / "qid_model.ckpt")
    CK = root / "pykt-toolkit" / "examples" / "ckpt_rsd"
    o1, o2 = ["emb.weight", "out.bias", "pos.buf"], ["pos.buf", "out.bias", "emb.weight"]
    akt(R / "akt_assist2015_f0_s1_det1", CK / "akt_assist2015_f0_s1_det1" / "x", akt_state(o1))
    akt(R / "akt_assist2015_f0_s1_det2", CK / "akt_assist2015_f0_s1_det2" / "x", akt_state(o2))
    RSD.main(["--kit", str(root), "--out", str(root / "o")])
    r = json.load(open(root / "o" / "result.json", encoding="utf-8")); C = {x["cell"]: x for x in r["cells"]}
    w = r["wording (plan:610)"] or ""
    check("plan:610: agreeing pairs -> 'repeat under the tested setting', cause of 12-12 not verified, no kernel / GPU attribution",
          C["keenkt_assist2015_original_f1_s1"]["label"] == "所测设置下两次运行逐位相同" and "原因未核" in w and "内核" not in w
          and "GPU" not in w and "非确定性" not in w and "设置效应未测" in r["not_tested"], w)
    a = C["akt_assist2015_f0_s1"]
    check("plan:611: same tensors under another key order -> state equal; file hashes differ -> packaging difference; pair identical",
          a["selected_state"]["state"] == "相等" and not a["file_sha256_equal"] and a["packaging_note"].startswith("封装差异") and a["identical"], json.dumps(a)[:300])
    check("set-up reported: card, switch, warn_only warnings, loading settings from det_record",
          r["one_card_type"] and r["switch_on_in_every_run"] and r["warn_only_warnings"]["UserWarning: x"] == 2
          and any(x.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" for x in r["run_settings (det_record.json)"]))
    # second kit: a one-step float32 change, a pair parting at epoch 2, an unreadable checkpoint
    shutil.rmtree(R); shutil.rmtree(CK)
    keen(R / "keenkt_assist2015_original_f2_s2_det1", [0.7, 0.72, 0.71], "h1"); keen(R / "keenkt_assist2015_original_f2_s2_det2", [0.7, 0.73, 0.71], "h2", 1e-7)
    akt(R / "akt_assist2015_f0_s1_det1", CK / "akt_assist2015_f0_s1_det1" / "x", akt_state(o1))
    akt(R / "akt_assist2015_f0_s1_det2", CK / "akt_assist2015_f0_s1_det2" / "x", akt_state(o1, bump=True))
    RSD.main(["--kit", str(root), "--out", str(root / "o2")])
    r = json.load(open(root / "o2" / "result.json", encoding="utf-8")); C = {x["cell"]: x for x in r["cells"]}
    k2, a = C["keenkt_assist2015_original_f2_s2"], C["akt_assist2015_f0_s1"]
    w = r["wording (plan:610)"] or ""
    check("differing pair: first differing epoch 2 with its size; wording names no cause",
          k2["first_differing_epoch"] == 2 and abs(k2["at_first_differing_epoch"]["abs_valid_auc_diff"] - 0.01) < 1e-12 and not k2["identical"]
          and "原因未核" in w and "内核" not in w and "随机源" not in w, w)
    check("plan:611: one float32 parameter moved by one representable step -> state differs (that tensor named)",
          a["selected_state"]["state"] == "不同" and a["selected_state"]["differing"][0]["name"] == "emb.weight" and a["identical"] is False)
    shutil.rmtree(CK / "akt_assist2015_f0_s1_det2")
    akt_dir = CK / "akt_assist2015_f0_s1_det2" / "x"; akt_dir.mkdir(parents=True); (akt_dir / "qid_model.ckpt").write_bytes(b"not a checkpoint")
    RSD.main(["--kit", str(root), "--out", str(root / "o3")])
    r = json.load(open(root / "o3" / "result.json", encoding="utf-8")); a = {x["cell"]: x for x in r["cells"]}["akt_assist2015_f0_s1"]
    check("plan:611: unreadable checkpoint -> 状态未核, the pair is not called identical", a["selected_state"]["state"] == "状态未核" and a["identical"] is None)
finally:
    shutil.rmtree(root, ignore_errors=True)
n_ok = sum(RES)
print(f"P2_RSD_READ2_TESTS {n_ok}/{len(RES)} {'PASS' if n_ok == len(RES) else 'FAIL'}", flush=True)
sys.exit(0 if n_ok == len(RES) else 1)
