"""This study, addendum 1f, S3 (P2R3-S3; 1F-S3-4, 1F-S3-5): reading of the released-training-loop check. Validation set
only (the S3 runs never open the test file); the reading is logged in 测试集查看记录.md for the record, not as a test read.
  python -I study/p2_stats3s3.py [--kit .] [--out p2_results/p2_stats3s3]
Inputs per dataset ds in {assist2009, assist2015}, in p2_results/keenkt_s3/:
  official_<ds>/s3_official.json (+ s3_official_fixedbatch.npz)  written by study/keenkt_s3_official.py --side official
  ours_<ds>/keenkt16d_<ds>_f0_s3407_released_inclusive_lr0.0001_original_s3.json (block "original", key "s3"), s3_ours.json
  steps_<ds>/s3_steps_compare.json                                --side steps
Criteria (registered before the runs):
  (a) step level: the same initial state (ours loaded the release's), the same first 20 batches, 20 steps each: every
      per-step loss difference <= 1e-6 and the largest parameter difference after step 20 <= 1e-5;
  (b) full run: the same best epoch and best validation AUC within 1e-3; the per-epoch validation AUC differences are
      reported (expected <= 1e-4 with the same card type and deterministic algorithms);
  (c) state hand-off, in each run: the state selected by the loop (release: in memory when KEENKT_epoch<n>.pth is saved;
      ours: kt16d's state) and the state handed to scoring (release: the last saved file loaded from disk; ours: after
      load_state_dict) have the same content hash, and probabilities on a fixed validation batch (first 64 rows of the
      fold-0 validation set) differ by <= 1e-6.
Rerun reference: |valid_auc(original run) - valid_auc(12-12 rerun)| of G1R's stage-1 run lr 1e-4, fold 0, seed 42,
original, of the same dataset (only the key valid_auc is read, from p2_results/keenkt_g1r and p2_results/repro_keenkt_g1r).
Wording (1F-S3-5): all three met -> "发布配置；训练循环已在验证集上与发布代码核对"; (a) and (c) met, (b) not -> the first
epoch where the AUCs part and the size; best-AUC difference <= max(1e-3, rerun reference) -> "训练循环与发布代码逐步等价；
完整运行的差在一次同命令重跑的变化之内", otherwise "released model class and defaults under our training loop"; (a) not met
-> "released model class and defaults under our training loop" with the first differing step and item; the release's
(c) not met -> the release's hand-off is stated as it is; ours (c) not met -> a defect (fixed, then rerun by erratum).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DSS = ("assist2009", "assist2015")


def handoff_ok(h):
    """(c) for one run: hashes equal and fixed-batch max |dp| <= 1e-6."""
    return bool(h and h.get("hash_equal") is True and h.get("fixed_batch_max_abs_dp") is not None and h["fixed_batch_max_abs_dp"] <= 1e-6)


def select_strict(aucs, eps=1e-4):
    """Index of the epoch the release's (and kt16d's) loop keeps: strict improvement by more than eps."""
    best, sel = -1.0, None
    for i, a in enumerate(aucs):
        if a > best + eps:
            best, sel = a, i
    return sel


def criterion_b(off_epochs, our_epochs, off_best, our_best):
    oa = [e["valid_auc"] for e in off_epochs]; ua = [e["valid_auc"] for e in our_epochs]
    n = min(len(oa), len(ua))
    d = [abs(a - b) for a, b in zip(oa[:n], ua[:n])]
    first = next((i + 1 for i, x in enumerate(d) if x > 1e-4), None)
    bo = (off_best or {}); bu = (our_best or {})
    same_epoch = bo.get("epoch") is not None and bo.get("epoch") == bu.get("epoch")
    diff_best = abs(bo["valid_auc"] - bu["valid_auc"]) if (bo.get("valid_auc") is not None and bu.get("valid_auc") is not None) else None
    return {"epochs_official": len(oa), "epochs_ours": len(ua), "per_epoch_abs_diff": d, "max_per_epoch_abs_diff": max(d) if d else None,
            "first_epoch_diff_gt_1e-4": first, "best_epoch_official": bo.get("epoch"), "best_epoch_ours": bu.get("epoch"),
            "best_valid_auc_abs_diff": diff_best, "met": bool(same_epoch and diff_best is not None and diff_best <= 1e-3)}


def wording(a, b, c_off, c_ours, b_info, ref):
    if not a:
        return "released model class and defaults under our training loop（(a) 未满足：报告首个不同的步与项）"
    if not c_ours:
        return "我们一侧的状态交接不符：视为缺陷，修复后以勘误重跑"
    lead = "" if c_off else "（发布流程的交接方式照实陈述：训练循环每次改进保存一个文件、不在循环内恢复最好权重）"
    if b:
        return "发布配置；训练循环已在验证集上与发布代码核对" + lead
    thr = max(1e-3, ref) if ref is not None else 1e-3
    d = b_info.get("best_valid_auc_abs_diff")
    if d is not None and d <= thr:
        return "训练循环与发布代码逐步等价；完整运行的差在一次同命令重跑的变化之内" + lead
    return "released model class and defaults under our training loop（报告差值）" + lead


def read_ds(kit, ds):
    root = kit / "p2_results" / "keenkt_s3"
    out = {"dataset": ds, "opened": []}

    def jl(p):
        out["opened"].append(str(p))
        return json.load(open(p, encoding="utf-8")) if p.exists() else None
    off = jl(root / f"official_{ds}" / "s3_official.json")
    our_files = sorted((root / f"ours_{ds}").glob(f"keenkt16d_{ds}_f0_s3407_released_inclusive_lr0.0001_original_s3*.json"))
    ours = jl(our_files[0]) if our_files else None
    steps = jl(root / f"steps_{ds}" / "s3_steps_compare.json")
    ref = None
    g1 = f"keenkt16d_{ds}_f0_s42_released_inclusive_zp_lr0.0001_original_r1.json"
    a1, a2 = kit / "p2_results" / "keenkt_g1r" / g1, kit / "p2_results" / "repro_keenkt_g1r" / g1
    if a1.exists() and a2.exists():
        v1, v2 = (json.load(open(p, encoding="utf-8")).get("original", {}).get("valid_auc") for p in (a1, a2))
        out["opened"] += [str(a1) + " (valid_auc only)", str(a2) + " (valid_auc only)"]
        ref = abs(v1 - v2) if (v1 is not None and v2 is not None) else None
    out["rerun_reference_valid_auc_abs_diff"] = ref
    if not (off and ours and steps):
        out["status"] = "未完成（缺 " + ", ".join(n for n, x in (("official", off), ("ours", ours), ("steps", steps)) if not x) + "）"
        return out
    s3 = (ours.get("original") or {}).get("s3") or {}
    a = bool((steps.get("compare") or {}).get("criterion_a"))
    off_best = {"epoch": off.get("best_epoch"), "valid_auc": off.get("best_valid_auc")}
    sel = s3.get("selected") or []
    our_best = {"epoch": sel[-1]["epoch"], "valid_auc": sel[-1]["valid_auc"]} if sel else {}
    b_info = criterion_b(off.get("epochs") or [], s3.get("epochs") or [], off_best, our_best)
    c_off, c_ours = handoff_ok(off.get("handoff")), handoff_ok(s3.get("handoff"))
    out.update(criterion_a=a, steps=steps.get("compare"), criterion_b=b_info, criterion_c_official=c_off, criterion_c_ours=c_ours,
               handoff_official=off.get("handoff"), handoff_ours=s3.get("handoff"),
               same_card=(off.get("gpu") is not None and off.get("gpu") == json.load(open(root / f"ours_{ds}" / "s3_ours.json", encoding="utf-8")).get("gpu"))
               if (root / f"ours_{ds}" / "s3_ours.json").exists() else None,
               warnings_official=off.get("warnings"), cublas_official=off.get("cublas_at_train_start"),
               deterministic=(off.get("deterministic_algorithms"), s3.get("deterministic_algorithms")),
               wording=wording(a, b_info["met"], c_off, c_ours, b_info, ref))
    out["status"] = "done"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    A = ap.parse_args(argv)
    kit = Path(A.kit).resolve(); out = Path(A.out) if A.out else kit / "p2_results" / "p2_stats3s3"
    out.mkdir(parents=True, exist_ok=True)
    rows = [read_ds(kit, ds) for ds in DSS]
    json.dump({"rows": rows}, open(out / "result.json", "w", encoding="utf-8"), indent=1, default=str)
    md = ["# S3: released training loop vs kt16d (validation only)", ""]
    for r in rows:
        md.append(f"- {r['dataset']}: {r.get('wording', r['status'])}; (a) {r.get('criterion_a')}, (b) {(r.get('criterion_b') or {}).get('met')}, "
                  f"(c) official {r.get('criterion_c_official')} / ours {r.get('criterion_c_ours')}; rerun reference {r.get('rerun_reference_valid_auc_abs_diff')}")
    open(out / "result.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"P2_STATS3S3_DONE: {sum(r['status'] == 'done' for r in rows)} of {len(rows)} datasets complete; outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
