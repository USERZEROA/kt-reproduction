"""This study, addendum 1f part 3 (RSD correction, 2026-12-12; 1F-RSD-C): the reading of group RSD, replacing the reading
rule and the pre-written conclusion of study/p2_rsd_read.py (b287dc43fbf98320537cfec19bef1ffa, stamped in 1f part 2, never
run on real RSD outputs).  Plan of record: plan_p2.md:610 (round 15, MUST-level) and :611 (round 16, SHOULD).
Validation and training traces only (no RSD run opens the test file).
  python -I study/p2_rsd_read2.py [--kit .] [--out p2_results/p2_rsd]
Inputs (unchanged): p2_results/rsd/<cell>_det1/ and _det2/ written by study/stage_rsd.sh tasks through study/rsd_det_run.py;
  KeenKT cells keenkt_assist2015_original_f<f>_s<s> (kt16d_s3 JSON, det_record.json); AKT control akt_assist2015_f0_s1
  (run.log, checkpoint folder pykt-toolkit/examples/ckpt_rsd/akt_assist2015_f0_s1_det<k>/, det_record.json).
Per pair: the selected-state hash (KeenKT: s3.handoff.handoff_state_hash; AKT: the loaded state, below), every per-epoch
training loss and validation AUC, the first differing epoch and its size.  AKT (plan:611): the file SHA-256 of
qid_model.ckpt, the selected state compared tensor by tensor (names sorted; each parameter and persistent buffer: name,
dtype, shape, bitwise content) and the recorded per-epoch metrics, each reported apart; different file hashes with equal
tensors are a packaging difference; a state that cannot be loaded is 'state not verified'.
Wording (plan:610): a pair that agrees shows only that this cell repeats under the tested setting; nothing is attributed
to GPU kernels or to any other cause of the 12-12 divergence, whose cause stays 'not verified'.  A setting effect would
need, per cell, two ordinary-mode and two deterministic-mode runs with the same card, software, initial values and batch
order; a kernel attribution would further need an operator replay or trace linked to the original divergence.  Neither
is part of RSD.  Also reported: how the cells were chosen, card, software, warn_only warnings and loading settings.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RX_EPOCH = re.compile(r"^Epoch: (\d+), validauc: ([^,]+), validacc: [^,]+, best epoch: (\d+), best auc: [^,]+, train loss: ([^,]+),")
NO_CAUSE = "12-12 历史分歧的原因未核（RSD 不检验原因）"
SETTING = ("设置效应未测：须对固定的格、设备、软件、初值与批序各做普通模式与确定性模式各两次配对；具体内核的历史归因还须有能联系原分歧的算子重放或追踪"
           "（plan:610）")


def wording(rows):
    """The registered sentence for the repository table and the one main-text sentence (plan:610)."""
    done = [r for r in rows if r.get("status") == "done"]
    if not rows or len(done) < len(rows):
        return None
    same = [r["cell"] for r in done if r.get("identical")]
    diff = [r["cell"] for r in done if not r.get("identical")]
    if not diff:
        return f"所测设置下（确定性开关、同一卡型、所列软件），这 {len(same)} 格各自的两次运行逐位相同；{NO_CAUSE}。"
    return (f"所测设置下（确定性开关、同一卡型、所列软件），{len(diff)} 格的两次运行仍不同（首个不同轮次与幅度见表），{len(same)} 格逐位相同；"
            f"warn_only 报出的算子只作定位线索，不作原因判定；{NO_CAUSE}。")


def keen_pair(d1, d2):
    def load(d):
        f = sorted(d.glob("keenkt16d_*_original_rsd.json"))
        return json.load(open(f[0], encoding="utf-8")) if f else None
    a, b = load(d1), load(d2)
    if not (a and b):
        return {"status": "未完成（缺运行）"}
    sa, sb = a["original"]["s3"], b["original"]["s3"]
    ea, eb = sa["epochs"], sb["epochs"]
    ma, mb = a["original"]["train_monitor"], b["original"]["train_monitor"]
    n = min(len(ea), len(eb))
    vd = [abs(x["valid_auc"] - y["valid_auc"]) for x, y in zip(ea[:n], eb[:n])]
    first = next((i + 1 for i in range(n) if ea[i] != eb[i] or {k: v for k, v in ma[i].items() if k != "sec"} != {k: v for k, v in mb[i].items() if k != "sec"}), None)
    if first is None and len(ea) != len(eb):
        first = n + 1
    same_hash = sa["handoff"]["handoff_state_hash"] == sb["handoff"]["handoff_state_hash"]
    ident = bool(same_hash and len(ea) == len(eb) and first is None)
    out = {"status": "done", "identical": ident, "selected_state_hash_equal": same_hash, "epochs": [len(ea), len(eb)],
           "first_differing_epoch": first, "max_abs_valid_auc_diff": max(vd) if vd else None,
           "best_epochs": [sa["selected"][-1]["epoch"], sb["selected"][-1]["epoch"]],
           "best_valid_auc_abs_diff": abs(sa["selected"][-1]["valid_auc"] - sb["selected"][-1]["valid_auc"])}
    if first is not None and first <= n:
        i = first - 1
        out["at_first_differing_epoch"] = {"abs_valid_auc_diff": abs(ea[i]["valid_auc"] - eb[i]["valid_auc"]),
                                           "train_monitor_keys_differing": sorted(k for k in set(ma[i]) | set(mb[i]) if k != "sec" and ma[i].get(k) != mb[i].get(k))}
    return out


def state_compare(pa, pb):
    """plan:611: the selected states, tensor by tensor (names sorted; dtype, shape and bitwise content)."""
    try:
        import torch
        sa = torch.load(pa, map_location="cpu", weights_only=True)
        sb = torch.load(pb, map_location="cpu", weights_only=True)
    except Exception as e:                                        # noqa: BLE001
        return {"state": "状态未核", "reason": f"{type(e).__name__}"}
    if isinstance(sa, dict) and "state_dict" in sa and isinstance(sa["state_dict"], dict):
        sa, sb = sa["state_dict"], sb.get("state_dict", sb)

    def flat(s):
        return {k: v for k, v in s.items() if hasattr(v, "dtype") and hasattr(v, "shape")}
    fa, fb = flat(sa), flat(sb)
    if not fa or not fb:
        return {"state": "状态未核", "reason": "no tensors in the checkpoint"}
    names = sorted(set(fa) | set(fb))
    diff = []
    for k in names:
        if k not in fa or k not in fb:
            diff.append({"name": k, "why": "only in one state"}); continue
        x, y = fa[k], fb[k]
        if x.dtype != y.dtype or tuple(x.shape) != tuple(y.shape):
            diff.append({"name": k, "why": f"dtype/shape {x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}"}); continue
        bx = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        by = y.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        if not torch.equal(bx, by):
            diff.append({"name": k, "why": "content"})
    return {"state": "相等" if not diff else "不同", "tensors": len(names), "differing": diff[:50], "n_differing": len(diff)}


def akt_pair(kit, d1, d2, cell):
    def epochs(d):
        p = d / "run.log"
        if not p.exists():
            return None
        return [(int(m.group(1)), m.group(2).strip(), int(m.group(3)), m.group(4).strip())
                for m in (RX_EPOCH.match(x) for x in open(p, encoding="utf-8", errors="replace")) if m]

    def ck(k):
        fs = sorted((kit / "pykt-toolkit" / "examples" / "ckpt_rsd" / f"{cell}_det{k}").rglob("qid_model.ckpt"))
        return fs[-1] if fs else None
    ea, eb = epochs(d1), epochs(d2)
    pa, pb = ck(1), ck(2)
    if not (ea and eb and pa and pb):
        return {"status": "未完成（缺运行或检查点）"}
    n = min(len(ea), len(eb))
    first = next((i + 1 for i in range(n) if ea[i] != eb[i]), None)
    if first is None and len(ea) != len(eb):
        first = n + 1
    vd = [abs(float(x[1]) - float(y[1])) for x, y in zip(ea[:n], eb[:n])]
    ha, hb = hashlib.sha256(pa.read_bytes()).hexdigest(), hashlib.sha256(pb.read_bytes()).hexdigest()
    st = state_compare(pa, pb)
    metrics_equal = len(ea) == len(eb) and first is None
    ident = bool(st["state"] == "相等" and metrics_equal)
    pkg = "封装差异（文件哈希不同而张量相同）" if (ha != hb and st["state"] == "相等") else ""
    out = {"status": "done", "identical": ident, "file_sha256_equal": ha == hb, "selected_state": st, "recorded_metrics_equal": metrics_equal,
           "packaging_note": pkg, "epochs": [len(ea), len(eb)], "first_differing_epoch": first,
           "max_abs_valid_auc_diff_4digits": max(vd) if vd else None, "best_epochs": [ea[-1][2], eb[-1][2]]}
    if st["state"] == "状态未核":
        out["identical"] = None
        out["status"] = "done（状态未核）"
    if first is not None and first <= n:
        i = first - 1
        out["at_first_differing_epoch"] = {"valid_auc_4digits": [ea[i][1], eb[i][1]], "train_loss": [ea[i][3], eb[i][3]]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    A = ap.parse_args(argv)
    kit = Path(A.kit).resolve(); root = kit / "p2_results" / "rsd"
    out = Path(A.out) if A.out else kit / "p2_results" / "p2_rsd"; out.mkdir(parents=True, exist_ok=True)
    cells = sorted({p.name.rsplit("_det", 1)[0] for p in root.iterdir() if p.is_dir() and re.search(r"_det[12]$", p.name)}) if root.is_dir() else []
    rs = kit / "p2_results" / "p2_stats_rerun" / "g1r" / "rerun_summary.json"
    rer = json.load(open(rs, encoding="utf-8")).get("per_run_differences", []) if rs.exists() else []
    sel = kit / "p2_results" / "p2_stats_rerun" / "g1r" / "rsd_cells.txt"
    rows, gpus, det, warns, setup = [], set(), [], {}, []
    for c in cells:
        d1, d2 = root / f"{c}_det1", root / f"{c}_det2"
        for d in (d1, d2):
            r = d / "det_record.json"
            if r.exists():
                x = json.load(open(r, encoding="utf-8")); gpus.add(x.get("gpu")); det.append(bool(x.get("deterministic")) and bool(x.get("deterministic_algorithms")))
                for k, v in (x.get("warnings") or {}).items():
                    warns[k] = warns.get(k, 0) + v
                setup.append({"run": d.name, **{k: v for k, v in x.items() if k != "warnings" and not isinstance(v, (dict, list))}})
        row = {"cell": c, **(akt_pair(kit, d1, d2, c) if c.startswith("akt_") else keen_pair(d1, d2))}
        m = re.match(r"keenkt_assist2015_original_f(\d)_s(\d+)$", c)
        if m:
            tw = [x for x in rer if x["dataset"] == "assist2015" and x["version"] == "original" and x["fold"] == int(m.group(1)) and x["seed"] == int(m.group(2))]
            row["gap_12_12 (described)"] = {"abs_d_A": abs(tw[0]["d_A_test_auc_as_reported"]) if tw and tw[0].get("d_A_test_auc_as_reported") is not None else None,
                                            "abs_d_valid_auc": abs(tw[0]["d_valid_auc"]) if tw and tw[0].get("d_valid_auc") is not None else None}
        row["label"] = ("所测设置下两次运行逐位相同" if row.get("identical") else
                        f"所测设置下两次运行不同（首个不同轮次 {row.get('first_differing_epoch')}）" if row.get("identical") is False else row.get("status"))
        rows.append(row)
    res = {"rule": "补充 1f 第三部分 1F-RSD-C（取代 1F-RSD-4 的结论写法；plan:610、611）",
           "cells": rows, "cell_choice": {"rsd_cells.txt": sel.read_text(encoding="utf-8").split() if sel.exists() else None,
                                          "rule": "1F-RSD-2：G1R AS2015 原版选定 lr 下 |A 原跑 − A 重跑| 最大的 2 格（或协调者以 RSD_CELLS 给出并在查看记录写明依据），"
                                                  "加按名固定的 AKT AS2015 第 0 折种子 1"},
           "one_card_type": len(gpus - {None}) == 1, "gpus": sorted(g for g in gpus if g), "switch_on_in_every_run": bool(det) and all(det),
           "run_settings (det_record.json)": setup, "warn_only_warnings": warns,
           "wording (plan:610)": wording(rows), "not_tested": SETTING, "placement": "repository + one sentence in the main text (1F-RSD-C3)"}
    json.dump(res, open(out / "result.json", "w", encoding="utf-8"), indent=1, default=str, ensure_ascii=False)
    open(out / "result.md", "w", encoding="utf-8").write("# RSD (1F-RSD-C)\n\n" + "\n".join(f"- {r['cell']}: {r['label']}" for r in rows)
                                                         + f"\n\n{res['wording (plan:610)']}\n\n{SETTING}\n")
    done = [r for r in rows if str(r.get("status", "")).startswith("done")]
    print(f"P2_RSD_READ2_DONE: {len(done)} of {len(rows)} cells complete; outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
