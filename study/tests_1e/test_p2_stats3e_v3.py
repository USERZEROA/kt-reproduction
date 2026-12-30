"""Fixtures of study/p2_stats3e_v3.py (addendum 1e part 2, 1E-G4-19, version 3 after the round-23 corrections; the fixtures
of version 2, tests_1e/test_p2_stats3e.py 0fe8063e..., carried over with the expectations the corrections change, plus
test_round23 for plan:88, 103, 104, 185-190) on synthetic G4-shaped folders only: no real result,
data file or log is read.  A fake kit (p2_results/audit_kt19c, p2_results/kt19d, keenkt_cl, keenkt_g1r_cl0, finer_own,
wq/done task files, a registration copy) is built in a temporary folder and every group is read from it.
Checks: the registered tables equal those of the frozen p2_stats3 --group g4 on the same input; the pass / fail logic of
each of the 6 conditions; the round-3 (i) column; N_G4 / N_val / N_up / N_nat; I1 (two columns), M10, (e), margins;
refusal on a missing, duplicate (alias) or unrecognised file, a wrong arm or configuration (task or leading fields), an
unfinished or missing producing task, a changed frozen file, no registration, a second reading; unchanged tables when
unrelated files are added; stdout without numbers; the access ledger; g4cle, cl0e, g2be (with the 1E-G2B-2 fixture).
python -I study/tests_1e/test_p2_stats3e_v3.py [--keep]
"""
import contextlib
import copy
import gc
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(P2))
import p2_stats3e_v3 as E  # noqa: E402
import p2_stats3e as E2  # noqa: E402   version 2 (0642f62b...), only to show the pass counts the round-23 corrections change
import p2_stats3 as S3  # noqa: E402
import p2_stats2 as S2  # noqa: E402

RES = []
COND6 = E.COND6
REG_PATH = "<ROOT>/ours/prereg/prereg_addendum1e_part1_"


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info and not cond else ""), flush=True)


def wjson(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)


def task(root, name, cmd, sub="pair", job="100"):
    d = root / "wq" / "done" / sub
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}__{job}").write_text(f"NAME={name[5:]}\nENV=\nCMD={cmd}\nEST=10\nMEM=8\nRAM=8\nGPUS=a5000\nSRC_JOB=-\n", encoding="utf-8")


# ================================================================================================ kt19c (G4, G6)
def cond(a=0.0, b=0.0, c=0.5, d=0.0, e=0.0, rep=0.0, fv=1e-7, err=None, d_unmeasured=False, rrp=()):
    if err:
        return {"error": err, "trace": "x"}
    mk = lambda mx, n=100: {"n": n, "max": mx, "mean": mx / 2, "share_gt_tol": 0.3 if mx >= 1e-6 else 0.0}
    return {"a": mk(a), "b": mk(b, 30), "c": {"n": 30, "max": c, "mean": c / 2, "share_gt_tol": 0.9 if c > 1e-6 else 0.0},
            "d": {"n": 0, "max": None, "mean": None, "share_gt_tol": None} if d_unmeasured else mk(d), "e": mk(e),
            "rows_with_cut": 300, "batches": 20, "cuts_per_row": 3, "repeat_same_input_max_dp": rep, "loader_vs_rebuilt_input_max_dp": 0.0,
            "f1_reverse_order_max_dp": fv, "f2_flip_other_rows_max_dp": fv, "f3_small_batch_max_dp": fv, "f_verdict": "batch-invariant",
            "verdict": "IGNORED", "fails": [], "control_c_responds": True, "rerandomized_params": list(rrp), "detected_as_intended": None}


FAIL1 = {"dkt+": ("init0", "a"), "dkvmn": ("init0_rerand", "b"), "deep_irt": ("init1", "d"), "kqn": ("init1_rerand", "e"),
         "sakt": ("init2", "a"), "saint": ("init2_rerand", "b")}
ZERO_PARAMS = {"sparsekt", "stablekt", "extrakt"}


def lib_S(ds, m, s, rr):
    c = f"init{s}{'_rerand' if rr else ''}"
    rrp = ("w0",) if (rr and m in ZERO_PARAMS) else ()
    if ds == "assist2009":
        if m in FAIL1 and FAIL1[m][0] == c:
            return cond(**{FAIL1[m][1]: 0.01})
        if m == "sparsekt" and c == "init1":
            return cond(c=0.0)
        if m == "stablekt" and not rr:
            return cond(c=0.0)
        if m == "extrakt" and s == 0:
            return cond(c=0.0, rrp=rrp)
        if m == "folibikt" and c == "init2_rerand":
            return cond(d_unmeasured=True)
        if m == "robustkt" and c == "init1":
            return cond(err="RuntimeError: boom")
    if m == "atkt":
        return cond(a=0.2, e=0.1)
    if m == "ukt":
        return cond(rep=1e-5)
    return cond(rrp=rrp)


def ctl_S(ds, m, s, rr):
    c = f"init{s}{'_rerand' if rr else ''}"
    if m in ("akt_shift1", "dkt_bidir"):
        return cond(a=0.3, b=0.2, d=(0.003 if (m == "akt_shift1" and ds == "assist2009" and s == 2) else 0.1), e=0.05)
    if m == "simplekt_shift1":
        return cond(b=5e-7) if (ds == "nips_task34" and c == "init2_rerand") else cond(b=0.2)
    if m == "dkt" and ds == "nips_task34":
        return cond(b=0.01)
    if m in ("keenkt_original", "keenkt_gatefix", "keenkt_zpfix"):
        e = {"keenkt_original": 0.1, "keenkt_zpfix": 0.02, "keenkt_gatefix": 0.0 if ds == "assist2015" else 0.02}[m]
        return cond(a=0.3, b=0.2, e=e)
    if m == "keenkt_causal" and ds == "assist2015" and c == "init1_rerand":
        return cond(e=0.002)
    return cond()


def k19c_meta(ds, seeds, rr="both", f64=False, models=()):
    return {"script": "kt19c_audit.py", "dataset": ds, "batch": 16, "n_batches": 20, "n_cuts": 3, "init_seeds": list(seeds),
            "rerandomize_zero_init": rr, "float64": f64, "tol": 1e-6, "cut_len": 0, "models": list(models)}


def make_audit(root):
    base = root / "p2_results" / "audit_kt19c"
    for g, dss in S3.G4_DS.items():
        models = S3.G4_LIB.get(g) or S3.G4_CTL[g]
        for ds in dss:
            for s in (0, 1, 2):
                d = {"_meta": k19c_meta(ds, [s], models=models)}
                for m in models:
                    if g in S3.G4_LIB and m == "rekt" and ds == "assist2009" and s == 2:
                        continue
                    fn = lib_S if g in S3.G4_LIB else ctl_S
                    d[m] = {"runs": {f"init{s}": fn(ds, m, s, False), f"init{s}_rerand": fn(ds, m, s, True)}, "n_runs": 2, "seconds": 1.0}
                wjson(base / ds / f"audit_{g}_init{s}.json", d)
                task(root, f"0042_p2r1_g4_{ds}_{g}_init{s}", f"../study/kt19c_audit.py ../pykt-toolkit --dataset {ds} --models {g} --init_seeds {s} "
                     f"--n_batches 20 --n_cuts 3 --rerandomize_zero_init both --label {g} --out ../p2_results/audit_kt19c/{ds}")
    for s in (0, 1, 2):
        wjson(base / "assist2009" / f"audit_g6_skvmnclone_init{s}.json",
              {"_meta": k19c_meta("assist2009", [s], "off", models=["skvmn_clonefix"]), "skvmn_clonefix": {"runs": {f"init{s}": cond()}}})
        task(root, f"0044_p2r1_g6_skvmnclone_assist2009_init{s}", f"../study/kt19c_audit.py ../pykt-toolkit --dataset assist2009 --models skvmn_clonefix "
             f"--init_seeds {s} --n_batches 20 --n_cuts 3 --rerandomize_zero_init off --label g6_skvmnclone --out ../p2_results/audit_kt19c/assist2009")
    wjson(base / "nips_task34" / "audit_g6_skvmnclone_init0-1-2.json",
          {"_meta": k19c_meta("nips_task34", [0, 1, 2], "off", models=["skvmn_clonefix"]), "skvmn_clonefix": {"runs": {f"init{s}": cond() for s in (0, 1, 2)}}})
    task(root, "0044_p2r1_g6_skvmnclone_nips_task34", "../study/kt19c_audit.py ../pykt-toolkit --dataset nips_task34 --models skvmn_clonefix --init_seeds 0,1,2 "
         "--n_batches 20 --n_cuts 3 --rerandomize_zero_init off --label g6_skvmnclone --out ../p2_results/audit_kt19c/nips_task34")
    wjson(base / "nips_task34" / "audit_g6_ukt_init0-1-2_f64.json",
          {"_meta": k19c_meta("nips_task34", [0, 1, 2], "off", True, models=["ukt"]), "ukt": {"runs": {f"init{s}": cond(fv=1e-9) for s in (0, 1, 2)}}})
    task(root, "0044_p2r1_g6_ukt_f64_nips_task34", "../study/kt19c_audit.py ../pykt-toolkit --dataset nips_task34 --models ukt --float64 --init_seeds 0,1,2 "
         "--n_batches 20 --n_cuts 3 --rerandomize_zero_init off --label g6_ukt --out ../p2_results/audit_kt19c/nips_task34")
    wjson(base / "fixtures.json", {"const": {"ok": True}})


# ================================================================================================ kt19d (J2, J3)
def dst(n=240, mx=0.01, share=0.5):
    return {"n": n, "n_valid_pairs": n, "max": mx, "median_e6": 5.0, "min_e6": 0.0, "share_over_tol": share}


def kd_rec(part, ds, m, c):
    a9 = ds == "assist2009"
    if part == "readout":
        st = "fail" if (a9 and m in ("dkt", "dkt+") and c == "init0") else "pass"
        return {"rows": 32, "positions": 500, "label_mismatch": 0, "mask_mismatch": 0, "max_abs_dp": 0.0 if st == "pass" else 0.01, "median_abs_dp": 0.0,
                "min_abs_dp": 0.0, "n_over_tol": 0 if st == "pass" else 3, "row_identity": "ok", "status": st, "mismatch_positions": [],
                "n_mismatch_positions": 0, "rerandomized_params": [], "row_keys": [], "file_md5": "x", "loader_vs_rebuilt_input_max_dp": 0.0}
    if part == "sw":
        if a9 and m == "gkt" and c == "init2":
            return {"error": "RuntimeError: x", "trace": ""}
        s_share = 0.0 if (a9 and m == "atktfix" and c == "init2") else 0.5
        wb = 5e-7 if (a9 and m == "skvmn" and c == "init1_rerand") else 0.01
        return {"cuts": 200, "cuts_identical_to_audit_batch": True, "S_full": dst(), "S_padded": dst(), "S_all": dst(share=s_share),
                "Wb_full": dst(mx=wb), "Wb_padded": dst(mx=wb), "Wb_all": dst(mx=wb), "Wc_full": dst(), "Wc_padded": dst(), "Wc_all": dst(),
                "Wa_all_descriptive": dst(), "rerandomized_params": [], "batches": 5}
    if part == "native":
        ed = {k: {"rounds": [{"witness": []}], "targets": 90, "inconsistent": 0, "lost_targets": 0, "prefix_key_mismatch": 0, "max_abs_native": 0.0,
                  "max_abs_audit": 0.0, "max_abs_diff": 0.0, "n_witness": 0, "n_same_attempt": 0, "targets_padded_row": 50, "targets_full_row": 40,
                  "targets_last_valid": 0} for k in "abde"}
        ident = "ok"
        if a9 and m == "akt" and c == "init0":
            ed["a"]["inconsistent"] = 2
        if a9 and m == "simplekt" and c == "init0_rerand":
            ed["b"].update(n_witness=1, max_abs_native=0.02, rounds=[{"witness": [{"row": 3, "t": 9, "u": 9, "edit": "b", "dp_native": 0.02}]}])
        if a9 and m == "dtransformer" and c == "init0":
            ed["a"]["max_abs_native"] = 2e-6
        if a9 and m == "cskt" and c == "init0":
            ed["b"].update(max_abs_native=0.3, n_same_attempt=3)
        if a9 and m == "iekt" and c == "init0":
            ident = "differs: ['qseqs']"
        if (ds, m, c) in NATIVE_PATCH:
            for k_, upd in NATIVE_PATCH[(ds, m, c)].items():
                ed[k_].update(copy.deepcopy(upd))
        return {"native_class_identity": ident, "rerandomized_params": [], "file_md5": "x", "edits": ed, "cuts": []}
    st = "穷举未完成（超时）" if (a9 and m == "qikt" and c == "init2") else "穷举完整"
    fl = 2 if (a9 and m == "lefokt_akt" and c == "init1") else 0
    return {"eligible_keys": 3000, "measured_keys": 3000 if st == "穷举完整" else 1000, "valid_pairs": 3000, "flagged_keys": fl, "max": 0.01 if fl else 0.0,
            "flagged": [{"batch": 0, "row": 1, "t": 5, "abs_dp": 0.01, "last_valid": False}] if fl else [], "stacked": False, "stack_check": None,
            "status": st, "seconds": 1.0, "row_identity": "ok", "rerandomized_params": []}


REUSE = {"dkt", "qdkt", "akt_shift1"}
NATIVE_PATCH = {}            # (dataset, model, condition) -> {edit: fields}; used by test_round23 only


def kd_meta(ds, lab, part):
    tok, ex = E.KD_LABELS[lab]
    conds = list(E.KD_PARTS[part][2])
    fz = {k: v for k, v in E.KT19D_DEPS.items() if k != "keenkt" or lab == "keen"}
    fz["_lf_normalised"] = dict(fz)
    return {"script": "kt19d_validate.py", "kt19d_md5": E.FROZEN["kt19d_validate.py"], "frozen_md5": fz, "dataset": ds,
            "models": E.models_of(lab, S3), "args": {"label": lab, "dataset": ds, "models": tok, "exclude": ex or "", "n_cuts": 3, "batch": 16,
                                                     "val_fold": 0, "val_batches": 2, "g4_batches": 5, "exh_batches": 2, "rerandomize_zero_init": "both",
                                                     "init_seeds": "0,1,2", "adapter": "auto", "quiet_verdicts": True},
            "part": part, "conditions": conds}


def make_kt19d(root):
    for ds, lab in E.KD_SPLITS:
        for part, (j, seeds, conds) in E.KD_PARTS.items():
            d = {"_meta": kd_meta(ds, lab, part)}
            for m in E.models_of(lab, S3):
                runs = {}
                for c in conds:
                    if c.endswith("_rerand") and m in REUSE:
                        runs[c] = {"reused_from": c[:-7], "rerandomized_params": [], "note": "no all-zero parameters: identical to the as-built network (R2-G4-1)"}
                    else:
                        runs[c] = kd_rec(part, ds, m, c)
                d[m] = {"runs": runs, "seconds": 1.0, "distinct_initialisations": 3}
            wjson(root / "p2_results" / "kt19d" / ds / f"{lab}_{part}_init{seeds}.json", d)
        tok, ex = E.KD_LABELS[lab]
        for j, part in (("j2", "readout,native,sw"), ("j3", "exh_b")):
            task(root, f"0050_p2_1e_{j}_{ds}_{lab}", f"../study/kt19d_validate.py ../pykt-toolkit --dataset {ds} --models {tok}"
                 f"{' --exclude ' + ex if ex else ''} --part {part} --label {lab} --out ../p2_results/kt19d/{ds} --quiet_verdicts "
                 f"--require_registration {REG_PATH}", sub="big" if lab == "dt" else "pair")


# ================================================================================================ G4_keen_cloff, cl0, finer_own
def iso(reads):
    mk = lambda mx: {"n": 100, "mean": mx / 3, "share_gt_1e-6": 0.5 if mx > 1e-6 else 0.0, "share_gt_1e-4": 0.1, "max": mx}
    return {"a_le_u": mk(0.3 if "a" in reads else 0.0), "a_at_u": mk(0.0), "b_at_u": mk(0.2 if "b" in reads else 0.0),
            "c_at_u": {"n": 30, "mean": 0.01, "share_gt_1e-6": 0.9, "share_gt_1e-4": 0.5, "max": 0.05}, "d_le_u": mk(0.04 if "d" in reads else 0.0),
            "d_at_u": mk(0.0), "e_le_u": mk(0.1 if "e" in reads else 0.0), "rows": 64, "cuts_per_row": 3, "split": "valid",
            "repeat_same_input_max_dp": 0.0, "verdict": "IGNORED"}


def make_g4cl(root):
    K = root / "p2_results" / "keenkt_cl"
    K.mkdir(parents=True, exist_ok=True)
    for ds in E.KEEN_DS:
        for v in ("original", "causal"):
            (K / f"keenkt16c_{ds}_f0_s42_inclusive_zp_lr0.001_d128_b128_cl1_{v}_r1.json").write_text("WITHDRAWN G1 - MUST NOT BE OPENED")
            (K / f"keenkt16c_{ds}_f0_s42_inclusive_zp_lr0.001_d128_b128_cl1_{v}_r1_pred.npz").write_text("WITHDRAWN")
            reads = (("a", "b", "d") if ds == "assist2015" else ("a", "b")) if v == "original" else ()
            obj = {"script": "kt16c_keenkt.py", "dataset": ds, "fold": 0, "protocol": "pyKT KC-level files, fold 0 valid, test file", "seed": 42,
                   "se_mode": "inclusive", "lr": 0.001, "d_model": 128, "d_ff": 256, "batch": 128, "epochs": 200, "patience": 10, "use_CL": False,
                   "use_uncertainty_aug": False, "cl_weight": 0.0, "diffusion_weight": 0.1, "noise_level": 0.2, "no_test": True, "max_steps": 0,
                   "eval_rows": 0, "zeropad_fix_causal": True,
                   ("original" if v == "original" else "causal_se"): {"valid_auc": 0.8, "iso_checks_valid": iso(reads)}}
            wjson(K / f"keenkt16c_{ds}_f0_s42_inclusive_zp_lr0.001_d128_b128_cl0_{v}_r1iso.json", obj)
            task(root, f"0042_p2r1_g4_keencl0_{ds}_{v}", f"../study/kt16c_keenkt.py ../pykt-toolkit ../downloads_untrusted/ext --dataset {ds} --fold 0 --seed 42 "
                 f"--variants {v} --zeropad_fix --lr 0.001 --cl 0 --diffusion_weight 0.1 --noise_level 0.2 --d_model 128 --d_ff 256 --batch 128 "
                 f"--epochs 200 --patience 10 --iso_checks --no_test --tag _r1iso --out ../p2_results/keenkt_cl")


def k16d_json(ds, lr, ver, reads):
    blk = {"valid_auc": 0.8, "train_monitor": [], "aux_check": {"augmentation": "OFF", "contrastive": "OFF", "diffusion": "INACTIVE"},
           "auc_no_future": 0.8, "n": 100, "own_label_flip_mean_abs_dp": 0.0, "own_label_flip_share_dp_gt_1e-4": 0.0, "own_label_flip_max_dp": 0.0,
           "iso_checks_valid": iso(reads)}
    blk["A_test_auc_as_reported" if ver == "original" else "A_test_auc"] = 0.83
    return {"script": "kt16d_keenkt.py", "release": "911e4e46", "keenkt_py_md5": S3.KEENKT_PY_MD5, "preset": "released", "config": {},
            "overrides": {"cl": 0}, "dataset": ds, "fold": 0, "protocol": "x", "seed": 42, "se_mode": "inclusive", "lr": float(lr), "epochs": 200,
            "patience": 10, "n_pid": 0, "aux_weights_in_loss": {}, "no_test": False, "max_steps": 0, "eval_rows": 0, "zeropad_fix_causal": True,
            ("original" if ver == "original" else "causal_se"): blk}


def make_cl0(root):
    D = root / "p2_results" / "keenkt_g1r_cl0"
    wjson(D / "diverged.json", {"cells": []})
    for ds in E.KEEN_DS:
        for v in ("original", "causal"):
            lr = E.CL0_LR[(ds, v)]
            stem = f"keenkt16d_{ds}_f0_s42_released_ovr1a2b3c_inclusive_zp_lr{lr}_{v}_r1cl0"
            wjson(D / f"{stem}.json", k16d_json(ds, lr, v, ("a",) if v == "original" else ()))
            np.savez_compressed(D / f"{stem}_pred.npz", A_original__p=np.zeros(3))
            task(root, f"0040_p2r1_g1rcl0_{ds}_{v}", f"../study/kt16d_keenkt.py ../pykt-toolkit ../downloads_untrusted/ext --dataset {ds} --fold 0 --seed 42 "
                 f"--variants {v} --lr {lr} --preset released --cl 0 --zeropad_fix --epochs 200 --patience 10 --iso_checks --save_pred --tag _r1cl0 "
                 f"--out ../p2_results/keenkt_g1r_cl0")


def finer_preds(v, d, cfg):
    """G2B-2 fixture on (official, fold 1): 160 segments, one position each; rows 0-127 and 128-159 each balanced; scores =
    label on the first block, 1 - label on the second; identical predictions in G2 and G2b."""
    if v == "official" and d == 1:
        y = np.tile([0, 1], 80).astype(np.int8)
        p = np.where(np.arange(160) < 128, y, 1 - y).astype(np.float32)
        return np.arange(160), np.zeros(160, int), y, p, 160
    r = np.random.default_rng(100 * d + len(v))
    n = 300
    y = r.integers(0, 2, n).astype(np.int8)
    p = (1 / (1 + np.exp(-((2 * y - 1) * (1.0 if cfg == "readme" else 0.6) + r.normal(0, 1, n))))).astype(np.float32)
    if v == "fixed" and d == 3 and cfg == "code":
        y = y.copy(); y[0] = 1 - y[0]                       # labels differ: population not verifiable
    return np.arange(n) // 2, np.arange(n) % 2, y, p, n // 2


def make_finer(root):
    D = root / "p2_results" / "finer_own"
    for cfg, seeds, bs in (("readme", (1, 2, 3), 32), ("code", (1,), 128)):
        for v in ("official", "fixed", "fixed_oof"):
            vv, oo = (v[:-4], "_oof") if v.endswith("_oof") else (v, "")
            for d in range(1, 6):
                for s in seeds:
                    row, pos, y, p, nrows = finer_preds(v, d, cfg)
                    obj = {"script": "finer_own.py", "dataset": "assist2009", "data_fold": d, "train_seed": s, "variant": vv + ("+oof" if oo else ""),
                           "oof_k": 5 if oo else None, "model_type": "dkt", "config": cfg, "optim": "Adam" if cfg == "readme" else "Adagrad",
                           "init_lr": 0.01, "wd": 5e-5, "batch_size": bs, "max_iter": 25 if cfg == "readme" else 100, "best_epoch": 3, "valid_auc": 0.8,
                           "rows": {"train": 1000, "valid": 100, "test": nrows}, "smoke": False, "test_auc_finer": 0.8 + 0.001 * d,
                           "test_rows_scored_finer": (nrows // bs) * bs, "test_auc_all_rows": 0.79, "test_auc_all_rows_excl_pos0": 0.78,
                           "shortcut_counts": {"test": {"positions": 5000, "fired": 30, "exposed": 60}},
                           "zero_frequency_entries": {"entries": 0, "total": 1000},
                           "label_flip_probe": {"all_positions": {"n": 10, "share_gt_1e-6": 0.0, "max": 0.0}}}
                    stem = f"finer_own_assist2009_{vv}{oo}_d{d}_s{s}_{cfg}"
                    wjson(D / f"{stem}.json", obj)
                    np.savez_compressed(D / f"{stem}_pred.npz", row=row, pos=pos, y=y, p=p)
                    if s == 1:
                        task(root, f"0041_p2r1_{'g2b_code' if cfg == 'code' else 'g2'}_{v}_d{d}_s1",
                             f"../study/finer_own.py ../downloads_untrusted/ext/finer ../downloads_untrusted/ext/finer/Data/assist2009 --data_fold {d} "
                             f"--train_seed 1 --variant {vv} {'--oof ' if oo else ' '}--config {cfg} --save_pred --probe_split test --out ../p2_results/finer_own",
                             sub="solo" if d == 2 else "pair")


# ================================================================================================ supplementary native verification records
def bs_rec(mx=0.0, wit=0, unrep=0, raw=0.0, pos=None):
    """J2V (kt19d_natv2) b_single part."""
    return {"targets": 60, "lost": 0, "max_abs_native": mx, "position": pos, "n_over_tol": wit + unrep, "n_witness": wit, "n_unreplayed": unrep,
            "raw_max_all_targets": raw}


def fa_rec(first=0.0, fwit=0, funrep=0, later=0.0, lwit=0, unc=0.0, n_unc=0, attributable=4):
    """J2V (kt19d_natv2) firstslot_b aggregate."""
    return {"items": attributable + n_unc, "by_class": {}, "attributable_first_slots": attributable, "unverified": n_unc,
            "first_slot": {"max_abs_own": first, "position": [0, 2, 5] if first else None, "n_witness": fwit, "n_unreplayed": funrep},
            "later_only": {"max_abs_own": later, "position": [1, 2, 6] if later else None, "n_witness": lwit},
            "unclassified": {"max_abs": unc, "position": None, "n": n_unc}}


def natv_rec(full_cov="complete_single", pad_cov="complete_single", ident_b="ok", lp_max=0.0, lp_wit=0, lp_incons=0, binding=True, start=True,
             rerand_reuse=False, drop_padded=False, old_selector=False, bs=None, fa=None, rounds=(0,), lastpos_start=True, no_b_parts=False):
    def M():
        L = lambda cov: dict({"coverage": cov, "targets": 2 if cov == "complete_single" else 0, "inconsistent": lp_incons, "max_abs_native": lp_max,
                              "n_witness": lp_wit}, **({} if old_selector else {"selection": "row_end"}))
        lp = {"full": L(full_cov), "padded": L(pad_cov)}
        if drop_padded:
            del lp["padded"]
        out = {"edit_identity": {"a": "ok", "b": ident_b, "d": "ok", "e": "ok"}, "lastpos_b": lp,
               "state_binding": {"status": "ok" if binding else "untested", "max_abs_state_diff": 0.0 if binding else None},
               "start_state": {"status": "ok" if start else "untested", "rounds_checked": list(rounds), "rounds_total": 3, "lastpos": lastpos_start}}
        if not no_b_parts:
            out["b_single"] = copy.deepcopy(bs) if bs is not None else bs_rec()
            out["firstslot_b"] = copy.deepcopy(fa) if fa is not None else fa_rec()
        return out
    return {"init0": M(), "init0_rerand": {"reused_from": "init0"} if rerand_reuse else M()}


def test_units():
    """Pure rule functions of version 2 (kept in version 3) on the fixtures the plan names."""
    import kt19d_validate as KD
    # natv_eval (plan:169, 173): the 173 fixture's slot 200 (first slot of a two-KC occurrence cut by the segment) is a fragment
    ok = E.natv_eval(natv_rec())
    check("natv_eval: complete single-KC last targets on full and padded rows, identity ok, consistent, below 1e-6 -> enters N_nat; same impl; start",
          ok["ok"] and ok["same_impl"] and ok["start_verified"] and ok["problems"] == [])
    cases = {"fragment (plan:173: slot 200 of a two-KC occurrence -> coverage 0)": natv_rec(full_cov="fragment"),
             "boundary unknown": natv_rec(pad_cov="boundary_unknown"), "no qualifying target (plan:169: 未测)": natv_rec(full_cov="no_target"),
             "padded row not measured": natv_rec(drop_padded=True), "edit identity of (b) not shown (plan:169)": natv_rec(ident_b="untested"),
             "edit identity of (b) failed (both paths miss a copy)": natv_rec(ident_b="fail"),
             "last-position native |dp| = 0.5 (plan:169: p = 0.25 + 0.5 r)": natv_rec(lp_max=0.5, lp_wit=1),
             "last-position native |dp| exactly 1e-6": natv_rec(lp_max=1e-6), "last-position inconsistency": natv_rec(lp_incons=1),
             "no record at all": None}
    for nm, rec in cases.items():
        x = E.natv_eval(rec)
        check(f"natv_eval: {nm} -> adds 0 to N_nat", not x["ok"] and x["problems"] and not x["same_impl"])
    x = E.natv_eval(natv_rec(binding=False, start=False))
    check("natv_eval: binding or start state missing does not change N_nat membership but leaves same-implementation and start counts at 0 "
          "(plan:172, 181)", x["ok"] and not x["same_impl"] and not x["start_verified"])
    x = E.natv_eval({"init0": natv_rec()["init0"]})
    check("natv_eval: a missing re-randomised mode -> 0", not x["ok"])
    # 1E-G4-1 reading of the second column (plan:100)
    mk = lambda mx, n=10: {"n": n, "max": mx}
    base_c = {"a": mk(0.0), "b": mk(0.0), "c": mk(0.0), "d": mk(0.0)}
    e_miss = dict(base_c, e={"n": 0, "max": None})
    e_zero = dict(base_c, e=mk(0.0))
    e_tol = dict(base_c, e=mk(1e-6))
    st = lambda S: KD.cond_status(S)[0]
    check("plan:100 fixture: e unmeasured -> strict condition not passed, note 'e 缺测'; e = 0 -> c silent, '仅 c 无响应'; e = 1e-6 -> condition fails",
          st(e_miss) != "pass" and "e 缺测" in E.c_only_note(e_miss) and st(e_zero) == "c_unresponsive" and E.c_only_note(e_zero) == "仅 c 无响应"
          and st(e_tol) == "fail" and "e ≥ 1e-6" in E.c_only_note(e_tol), f"{st(e_miss)} {st(e_zero)} {st(e_tol)}")
    # I1 secondary rates (plan:101)
    cells = {(m, ds): {c: {k: 0.01 for k in "abde"} for c in E.COND6} for m, ds in KD.CTL_CELLS}
    cells[("simplekt_shift1", "nips_task34")]["init2"]["b"] = 5e-7
    ref_pass = {(KD.CTL_REF[m], ds, c): True for m, ds in KD.CTL_CELLS for c in E.COND6}
    ref_pass[("simplekt", "nips_task34", "init1")] = False
    reg, _ = KD.i1_registered(cells)
    trig, _ = KD.m10_trigger(cells)
    u = E.i1_units(cells, ref_pass, KD)
    fc = next(v for k_, v in u.items() if k_.startswith("full_combination"))
    pc = next(v for k_, v in u.items() if k_.startswith("per_condition"))
    check("plan:101 fixture: registered I1 11/12 and M10 triggers; full combination 11/11; per condition 70/71", reg == "11/12" and trig and fc == "11/11"
          and pc == "70/71", f"{reg} {trig} {fc} {pc}")
    # margins per variant (plan:321): response 2e-6 (g + z) + 0.02 g z, g / z = path not fixed
    resp = lambda g, z: 2e-6 * (g + z) + 0.02 * g * z
    mvals = {}
    for nm, (g, z) in {"keenkt_original": (1, 1), "keenkt_gatefix": (0, 1), "keenkt_zpfix": (1, 0), "keenkt_causal": (0, 0)}.items():
        conds = {c: {"a": resp(g, z), "b": resp(g, z)} for c in E.COND6}
        mvals[nm] = E.margin_of(conds, {"a", "b"})[1]
    check("plan:321 fixture: margins 20004, 2, 2, 0 tolerance units (original, gate-only fix, zero_pad-only fix, both fixed)",
          all(abs(mvals[n] - w) < 1e-6 for n, w in (("keenkt_original", 20004), ("keenkt_gatefix", 2), ("keenkt_zpfix", 2), ("keenkt_causal", 0))), str(mvals))
    conds = {c: {"a": resp(1, 1), "b": resp(1, 1)} for c in E.COND6}
    conds["init2"]["b"] = None
    per, mv, why = E.margin_of(conds, {"a", "b"})
    check("plan:321 fixture: one condition of one check removed -> that check shows 5/6 and the six-condition margin is not verified",
          per["b"]["conditions_measured"] == "5/6" and mv is None and why == "六条件余量未核")


def j2_native(b_max=0.0, same_cells=(), b_wit=(), a_max=0.0, a_wit=0):
    """A J2 native condition record (kt19d_validate 1EA-3 shape): (b) with same-attempt cells and witnesses, (a) max."""
    ed = {k: {"rounds": [{"witness": [], "same_attempt": []}], "targets": 90, "inconsistent": 0, "lost_targets": 0, "prefix_key_mismatch": 0,
              "max_abs_native": 0.0, "max_abs_audit": 0.0, "max_abs_diff": 0.0, "n_witness": 0, "n_same_attempt": 0} for k in "abde"}
    ed["b"].update(max_abs_native=b_max, n_same_attempt=len(same_cells), n_witness=len(b_wit),
                   rounds=[{"witness": [dict(w) for w in b_wit], "same_attempt": [dict(c) for c in same_cells]}])
    ed["a"].update(max_abs_native=a_max, n_witness=a_wit,
                   rounds=[{"witness": [{"row": 0, "t": 4, "u": 4, "dp_native": a_max}] * a_wit, "same_attempt": []}])
    return {"native_class_identity": "ok", "rerandomized_params": [], "file_md5": "x", "edits": ed, "cuts": []}


SAME = [{"row": 2, "t": 6, "u": 6, "s0": 5, "s1": 6, "edit": "b", "dp_native": 0.25}, {"row": 7, "t": 6, "u": 5, "s0": 5, "s1": 6, "edit": "b", "dp_native": 0.25}]
SAME_FIRST = [dict(c, t=5) for c in SAME]
DIRECT_WIT = [{"row": 1, "t": 3, "u": 3, "edit": "b", "dp_native": 0.25, "dp_native_replay": 0.25}]


def test_round23(tmp):
    """Round-23 corrections (plan:185-190, 88, 103, 104): the rule functions and one pipeline on synthetic records."""
    import kt19d_validate as KD
    M = lambda **kw: natv_rec(**kw)["init0"]
    # ---------------------------------------------------------------- plan:185 (correction 1): the last position is the row's end
    x = E.natv_eval(natv_rec(old_selector=True))
    check("plan:185: a J2V record of the version-1 selector (no 'row_end' selection) adds 0 to N_nat (no fallback to an earlier slot)",
          not x["ok"] and any("第 1 版选择器" in p_ for p_ in x["problems"]), str(x["problems"][:2]))
    x2 = E2.natv_eval(natv_rec(old_selector=True, no_b_parts=True))
    check("plan:185: version 2's natv_eval accepted the same record (the pass count the correction changes: 1 -> 0)", x2["ok"])
    for nm, rec in (("full row ends in a complete two-KC occurrence (multi_kc)", natv_rec(full_cov="multi_kc")),
                    ("padded row ends in a complete two-KC occurrence (multi_kc)", natv_rec(pad_cov="multi_kc")),
                    ("last event not scored", natv_rec(full_cov="end_not_scored"))):
        x = E.natv_eval(rec)
        check(f"plan:185: {nm} -> stratum untested, adds 0", not x["ok"] and any("记未测" in p_ for p_ in x["problems"]))
    x = E.natv_eval(natv_rec())
    check("plan:185: row-end single-KC targets in both strata, two modes -> the last-position condition holds", x["ok"], str(x["problems"]))
    x = E.natv_eval(natv_rec(no_b_parts=True))
    check("plan:186-187: a record without the (b) single-slot and first-slot parts adds 0", not x["ok"] and any("首槽分类缺" in p_ for p_ in x["problems"]))
    # ---------------------------------------------------------------- plan:186-187 (corrections 2, 3): the decision table
    cases = [
        ("pure sibling copy: J2 (b) raw 0.25 in same-attempt cells; J2V own-only first 0, later 0.25 (replayed)",
         j2_native(0.25, SAME), M(bs=bs_rec(raw=0.25), fa=fa_rec(later=0.25, lwit=2)), "计入", 1),
        ("first slot (plan:186 model F): own-only first 0.25 replayed",
         j2_native(0.25, SAME_FIRST), M(bs=bs_rec(raw=0.25), fa=fa_rec(first=0.25, fwit=2)), "排除：合格编辑有可重放见证", 1),
        ("single-KC direct read of the current answer: raw 0.25",
         j2_native(0.25, (), DIRECT_WIT), M(bs=bs_rec(mx=0.25, wit=2, raw=0.25)), "排除：合格编辑有可重放见证", 0),
        ("mixed: later-slot copy 0.25 and single-KC direct 0.125", j2_native(0.25, SAME, DIRECT_WIT),
         M(bs=bs_rec(mx=0.125, wit=2, raw=0.25), fa=fa_rec(later=0.25, lwit=2)), "排除：合格编辑有可重放见证", 0),
        ("qualified change exactly 1e-6 (not replayed)", j2_native(1e-6), M(bs=bs_rec(mx=1e-6, unrep=1, raw=1e-6)), "未决：合格越阈未复现", 0),
        ("qualified first-slot crossing that does not replay", j2_native(0.25, SAME_FIRST), M(bs=bs_rec(raw=0.25), fa=fa_rec(first=0.25, funrep=2)),
         "未决：合格越阈未复现", 1),
        ("no J2V classification: J2's same-attempt crossing alone", j2_native(0.25, SAME), None, "未决：越阈来源未分清", 1),
        ("J2 raw (b) 0.25 but J2V recomputes 0.20", j2_native(0.25, SAME), M(bs=bs_rec(raw=0.20), fa=fa_rec(later=0.20, lwit=2)),
         "未决：越阈来源未分清", 1),
        ("unclassified crossing (batch-only / first slot unscored)", j2_native(0.25, SAME), M(bs=bs_rec(raw=0.25), fa=fa_rec(unc=0.25, n_unc=2)),
         "未决：越阈来源未分清", 1),
        ("(a) strict-suffix 2e-6 replayed", j2_native(a_max=2e-6, a_wit=1), M(), "排除：合格编辑有可重放见证", 0),
        ("(a) strict-suffix 2e-6 not replayed", j2_native(a_max=2e-6), M(), "未决：合格越阈未复现", 0),
        ("everything below 1e-6", j2_native(), M(), "计入", 1),
        ("last-position (b) 0.5 replayed", j2_native(), M(lp_max=0.5, lp_wit=1), "排除：合格编辑有可重放见证", 1)]
    for nm, r_, m_, want, v2c in cases:
        d = E.nnat_decision(r_, m_)
        v2 = int(E2.native_eval(r_)[0] and not E2.native_eval(r_)[1])
        check(f"plan:187 decision table: {nm} -> {want} (version 2 counted {v2c})", d["verdict"] == want and d["counts"] == (want == "计入") and v2 == v2c,
              f"{d['verdict']} / v2 {v2}")
    trio = [E.nnat_decision(j2_native(0.25, SAME), M(bs=bs_rec(raw=0.25), fa=fa_rec(later=0.25, lwit=2)))["counts"],
            E.nnat_decision(j2_native(0.25, (), DIRECT_WIT), M(bs=bs_rec(mx=0.25, wit=2, raw=0.25)))["counts"],
            E.nnat_decision(j2_native(0.25, SAME, DIRECT_WIT), M(bs=bs_rec(mx=0.125, wit=2, raw=0.25), fa=fa_rec(later=0.25, lwit=2)))["counts"]]
    check("plan:187 round-23 example: raw maximum 0.25 each, sibling copy / single-KC direct / mixed -> 1, 0, 0", [int(t) for t in trio] == [1, 0, 0], str(trio))
    pair = [E.nnat_decision(j2_native(0.25, SAME), M(bs=bs_rec(raw=0.25), fa=fa_rec(later=0.25, lwit=2)))["counts"],
            E.nnat_decision(j2_native(0.25, SAME_FIRST), M(bs=bs_rec(raw=0.25), fa=fa_rec(first=0.25, fwit=2)))["counts"]]
    check("plan:186 round-23 example: first / later changes (0, 0.25) and (0.25, 0) -> 1 and 0 (version 2: 1 and 1)", [int(t) for t in pair] == [1, 0])
    d = E.nnat_decision(j2_native(0.25, SAME), M(bs=bs_rec(raw=0.25), fa=fa_rec(later=0.25, lwit=2)))
    check("plan:186-187: the table keeps the raw maximum, discloses the later-slot-only response apart, keeps the 1EA-3 whole-item observation and its version",
          d["raw_max_by_edit"]["b"] == 0.25 and d["later_only_disclosed"]["max_abs"] == 0.25 and d["whole_item_observation_1EA-3"]["n_same_attempt_cells"] == 2
          and d["table_version"].startswith("N_nat 判定表 v1") and {x_["kind"] for x_ in d["rows"]} == {"qualified", "later_only", "unclassified"})
    # ---------------------------------------------------------------- plan:188: start-state scope
    x = E.natv_eval(natv_rec())
    y = E.natv_eval(natv_rec(rounds=(0, 1, 2)))
    z = E.natv_eval(natv_rec(lastpos_start=False))
    check("plan:188: J2V checks round 0 and the last position -> start verified with scope 'rounds 1/3 plus last position', all-round count 0; "
          "all three rounds -> all-round count; last position missing -> not verified",
          x["start_verified"] and not x["start_all_rounds"] and "1/3加末位" in x["start_scope"] and y["start_all_rounds"] and not z["start_verified"],
          f"{x['start_scope']} / {y['start_all_rounds']} / {z['start_verified']}")
    # ---------------------------------------------------------------- plan:104: I1 scoring witnesses
    cells = {(m, ds): {c: {k: 0.01 for k in "abde"} for c in E.COND6} for m, ds in KD.CTL_CELLS}
    reg, _ = KD.i1_registered(cells)
    trig, _ = KD.m10_trigger(cells)
    ev = {(m, ds, c, k): {"scored": True} for m, ds in KD.CTL_CELLS for c in E.COND6 for k in KD.LEAK_EXPECT[m]}
    ev[("akt_shift1", "assist2009", "init0", "d")] = {"scored": False, "basis": "crossing only at position 3, unscored; cut position 4 scored and unchanged"}
    a = E.i1_scoring_witness(cells, KD, ev)
    ev[("akt_shift1", "assist2009", "init0", "d")] = {"scored": True}
    b_ = E.i1_scoring_witness(cells, KD, ev)
    c_ = E.i1_scoring_witness(cells, KD, {})
    check("plan:104 fixture: registered I1 12/12 and M10 not triggered; complete scoring witnesses 11/12 when one (d) crosses only at an unscored "
          "position; 12/12 once that position is scored; only maxima -> 0/12, '计分状态未核'",
          reg == "12/12" and not trig and a["complete_scoring_witness_combinations"] == "11/12" and b_["complete_scoring_witness_combinations"] == "12/12"
          and c_["complete_scoring_witness_combinations"] == "0/12"
          and "计分状态未核" in json.dumps(c_["rows"][0], ensure_ascii=False), f"{reg} {trig} {a['complete_scoring_witness_combinations']}")
    # ---------------------------------------------------------------- pipeline: J2 records with same-attempt cells, J2V records of every kind
    NATIVE_PATCH.clear()
    for m in ("akt", "dkt", "qikt", "simplekt", "saint"):
        NATIVE_PATCH[("nips_task34", m, "init0")] = {"b": {"max_abs_native": 0.25, "n_same_attempt": 2, "rounds": [{"witness": [], "same_attempt": SAME}]}}
        NATIVE_PATCH[("nips_task34", m, "init0_rerand")] = NATIVE_PATCH[("nips_task34", m, "init0")]
    for m in ("sakt",):
        NATIVE_PATCH[("nips_task34", m, "init0")] = {"b": {"max_abs_native": 0.25, "n_witness": 1, "rounds": [{"witness": DIRECT_WIT, "same_attempt": []}]}}
        NATIVE_PATCH[("nips_task34", m, "init0_rerand")] = NATIVE_PATCH[("nips_task34", m, "init0")]
    base = tmp / "base23"
    try:
        make_kit(base)
    finally:
        NATIVE_PATCH.clear()
    sib = natv_rec(bs=bs_rec(raw=0.25), fa=fa_rec(later=0.25, lwit=2))
    recs = {("akt", "nips_task34"): sib, ("dkt", "nips_task34"): natv_rec(rerand_reuse=True, bs=bs_rec(raw=0.25), fa=fa_rec(first=0.25, fwit=2)),
            ("sakt", "nips_task34"): natv_rec(bs=bs_rec(mx=0.25, wit=2, raw=0.25)),
            ("saint", "nips_task34"): natv_rec(bs=bs_rec(mx=0.125, wit=2, raw=0.25), fa=fa_rec(later=0.25, lwit=2)),
            ("simplekt", "nips_task34"): natv_rec(bs=bs_rec(raw=0.20), fa=fa_rec(later=0.20, lwit=2)),
            ("sparsekt", "nips_task34"): natv_rec(), ("gkt", "nips_task34"): natv_rec(), ("dimkt", "nips_task34"): natv_rec()}
    k = fresh(base, tmp, "k23")
    E.NATV_RECORDS.clear(); E.NATV_RECORDS.update(recs)
    try:
        rc, so, r, b, out = run(k, "g4e")
    finally:
        E.NATV_RECORDS.clear()
    T = r["tables"]["g4e (addendum 1e part 2)"] if r else {}
    Nn = T.get("N_1E-G4-2", {}).get("nips_task34", {})
    row = lambda m: lib_row(r, m, "nips_task34")
    check("pipeline (plan:186-187, 190): N_nat on NIPS34 = akt (sibling copy) + sparsekt (clean) = 2; dkt (first slot), sakt (direct), saint (mixed), "
          "simplekt (J2/J2V mismatch), qikt (no J2V) add 0; gkt, dimkt are outside N_up (upstream identity unverified)",
          rc == 0 and Nn.get("N_nat") == 2 and row("akt")["counts_in"]["N_nat"] and row("sparsekt")["counts_in"]["N_nat"]
          and not any(row(m)["counts_in"]["N_nat"] for m in ("dkt", "sakt", "saint", "simplekt", "qikt", "gkt", "dimkt"))
          and not row("gkt")["counts_in"]["N_up"], json.dumps({m: row(m)["native_1E-G4-5_7"]["decision_table_plan187"]["init0"]["verdict"]
                                                                for m in ("akt", "dkt", "sakt", "saint", "simplekt", "qikt")}, ensure_ascii=False) if r else so)
    check("pipeline: the akt row discloses the later-slot-only response; first-slot coverage and the start-state scope are reported",
          any("仅后槽" in w for w in row("akt")["wording"]) and Nn["first_slot_coverage (plan:186)"]["of_which_in_N_nat"] == 2
          and Nn["start_state_verified (plan:181)"]["all_sampled_rounds_verified_models"] == 0
          and "1/3" in Nn["start_state_verified (plan:181)"]["scope (plan:188)"] and row("akt")["counts_in"]["start_state_scope"].count("1/3加末位") == 2)
    dv = Nn.get("decision_table_verdicts_over_N_up_conditions (plan:187)", {})
    check("pipeline: decision-table verdicts are counted over the N_up conditions", dv.get("排除：合格编辑有可重放见证", 0) >= 6 and dv.get("未决：越阈来源未分清", 0) >= 4,
          json.dumps(dv, ensure_ascii=False))
    # plan:190 with a bound asset record: GKT enters N_up (and N_nat with a clean J2V record)
    k = fresh(base, tmp, "k23b")
    E.NATV_RECORDS.clear(); E.NATV_RECORDS.update(recs)
    E.ASSET_EVIDENCE[("gkt", "nips_task34")] = {"bound": True, "basis": "fixture: loaded graph digest equals the rebuild from the split and mapping"}
    try:
        rc, so, r2, b, out = run(k, "g4e")
    finally:
        E.NATV_RECORDS.clear(); E.ASSET_EVIDENCE.clear()
    N2 = r2["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if r2 else {}
    check("plan:190: with a bound upstream record GKT counts as upstream (N_up 27, N_nat 3); DIMKT stays '上游身份未核'",
          rc == 0 and N2["N_up"] == 27 and N2["N_nat"] == 3 and N2["upstream_identity_unverified (plan:190)"] == ["dimkt"], str({k_: N2.get(k_) for k_ in ("N_up", "N_nat")}))


def make_kit(root):
    make_audit(root); make_kt19d(root); make_g4cl(root); make_cl0(root); make_finer(root)
    reg = root / "ours" / "prereg"
    reg.mkdir(parents=True, exist_ok=True)
    (reg / "prereg_addendum1e_part2_20261299.md").write_text(f"| study/p2_stats3e_v3.py | reader | {E.md5_raw(P2 / 'p2_stats3e_v3.py')} |\n", encoding="utf-8")
    (reg / "prereg_addendum1e_part2_other.md").write_text("unrelated\n", encoding="utf-8")


# ================================================================================================ runner
def run(kit, group, *extra, names_only=False, reg=True, out=None):
    out = Path(out) if out else kit / "p2_results" / "p2_stats3e" / group
    args = ["--group", group, "--kit", str(kit), "--out", str(out)] + (["--names_only"] if names_only else [])
    if reg and not names_only:
        args += ["--require_registration", str(kit / "ours" / "prereg" / "prereg_addendum1e_part2_")]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = E.main(args + list(extra))
    r = json.load(open(out / "result.json", encoding="utf-8")) if (rc == 0 and not names_only and (out / "result.json").exists()) else None
    b = json.load(open(out / "binding.json", encoding="utf-8")) if (out / "binding.json").exists() else None
    return rc, buf.getvalue(), r, b, out


def fresh(base, tmp, name):
    dst = tmp / name
    shutil.copytree(base, dst, symlinks=True)
    return dst


def tables_of(r):
    return json.dumps(r["tables"], sort_keys=True, ensure_ascii=False)


def lib_row(r, m, ds):
    return next(x for x in r["tables"]["g4e (addendum 1e part 2)"]["library_models"] if x["model"] == m and x["dataset"] == ds)


def refused(rc, want, r, b, out, name):
    check(f"refusal: {name} -> exit {want}, no result written, no result file opened", rc == want and r is None and not (out / "result.json").exists()
          and (b is None or b.get("result_files_opened") == 0), f"rc {rc}")


def test_all(tmp):
    base = tmp / "base"
    make_kit(base)
    # ---------------------------------------------------------------- names only, then the full reading
    k = fresh(base, tmp, "k_main")
    rc, so, _, b, out = run(k, "g4e", names_only=True)
    check("names-only g4e: exit 0, all 125 slots bound, nothing missing / unrecognised / blocked, 0 result files opened",
          rc == 0 and b["states"] == {"绑定": 125} and "missing 0; unrecognised 0; blocked 0; result files opened 0" in so, f"{b['states']} {so}")
    rc, so, r, b, out = run(k, "g4e")
    check("full g4e: exit 0", rc == 0 and r is not None, so)
    T = r["tables"]["g4e (addendum 1e part 2)"]
    # registered tables = frozen p2_stats3 --group g4 on the same input
    fo = tmp / "frozen_g4_out"
    with contextlib.redirect_stdout(io.StringIO()):
        frc = S3.main(["--group", "g4", "--kit", str(k), "--out", str(fo)])
    fr = json.load(open(fo / "result.json", encoding="utf-8"))
    check("registered table (R2-G4-1..7) is item by item the frozen p2_stats3 --group g4 output on the same input",
          frc == 0 and json.dumps(fr["tables"]["g4"], sort_keys=True) == json.dumps(r["tables"]["g4"], sort_keys=True))
    G = r["tables"]["g4"]
    lib = G["library_per_model"]
    # the 6 conditions
    for m, (c, chk) in FAIL1.items():
        pc = lib[m]["assist2009"]["per_condition"]
        check(f"6-condition rule: {m} fails only in {c} ({chk}) -> registered 不通过 [{chk}], the other five conditions pass",
              lib[m]["assist2009"]["status"] == "fail" and lib[m]["assist2009"]["detail"] == [chk] and pc[c][0] == "fail"
              and all(pc[x][0] == "pass" for x in COND6 if x != c))
    check("6-condition rule: all six pass -> 通过 (dkt, akt, iekt on AS2009)", all(lib[m]["assist2009"]["status"] == "pass" for m in ("dkt", "akt", "iekt")))
    check("6-condition rule: c silent in one condition -> c 无响应; d unmeasured in one -> 未完测; error in one -> 无法运行; no record -> 缺",
          lib["sparsekt"]["assist2009"]["status"] == "c_unresponsive" and lib["folibikt"]["assist2009"]["status"] == "incomplete"
          and lib["robustkt"]["assist2009"]["status"] == "error" and lib["rekt"]["assist2009"]["status"] == "missing")
    check("registered counts AS2009: 19 pass, 7 fail, 3 c silent, 1 incomplete, 1 error, 1 missing",
          G["counts"]["assist2009"] == {"pass": 19, "fail": 7, "c_unresponsive": 3, "incomplete": 1, "error": 1, "missing": 1}, str(G["counts"]["assist2009"]))
    # round-3 (i) column
    sp_, st_, ex_, fo_ = (lib_row(r, m, "assist2009") for m in ("sparsekt", "stablekt", "extrakt", "folibikt"))
    check("round-3 (i): as-built c silent in init1 only, re-randomised all pass -> 通过（原样初始化下历史对照无响应）; registered stays c 无响应",
          sp_["round3_i_descriptive"]["status"] == "pass_asbuilt_c_silent" and sp_["round3_i_descriptive"]["detail"] == ["init1"]
          and sp_["registered_R2-G4-2"]["status"] == "c_unresponsive" and sp_["columns_differ"])
    check("round-3 (i): differing models list the silent as-built conditions and kt19c's rerandomized_params",
          st_["differ_info"]["as_built_conditions_c_unresponsive"] == ["init0", "init1", "init2"]
          and st_["differ_info"]["rerandomized_params"]["init0_rerand"] == ["w0"])
    check("round-3 (i): a silent re-randomised condition or an incomplete one -> same label as R2-G4-2",
          ex_["round3_i_descriptive"]["status"] == "c_unresponsive" and not ex_["columns_differ"]
          and fo_["round3_i_descriptive"]["status"] == "incomplete" and not fo_["columns_differ"])
    check("round-3 (i): any failing condition -> 不通过 in both columns", all(lib_row(r, m, "assist2009")["round3_i_descriptive"]["status"] == "fail" for m in FAIL1))
    check("columns differ exactly for sparsekt and stablekt", sorted((x["model"], x["dataset"]) for x in T["columns_differ"])
          == [("sparsekt", "assist2009"), ("stablekt", "assist2009")])
    # N counts
    N9, N34 = T["N_1E-G4-2"]["assist2009"], T["N_1E-G4-2"]["nips_task34"]
    SMP = "sampled_targets_only (descriptive, not N_nat; 1E-G4-5a)"
    check("N AS2009 (v3): N_G4 19, N_val 15, N_up 11 (DIMKT's table: upstream identity unverified, plan:190); N_nat 0 without J2V; "
          "sampled-target count 6 (DIMKT out of N_up; CSKT's unclassified (b) same-attempt crossing is undecided, plan:187); (i) N 21; denominator 32",
          (N9["N_G4"], N9["N_val"], N9["N_up"], N9["N_nat"], N9[SMP], N9["N_round3_i_descriptive"], N9["denominator"]) == (19, 15, 11, 0, 6, 21, 32), str(N9))
    check("N NIPS34 (v3): N_G4 31, N_val 31, N_up 26 (GKT, DIMKT upstream identity unverified), N_nat 0, sampled-target count 26; "
          "same-implementation and start-state counts 0",
          (N34["N_G4"], N34["N_val"], N34["N_up"], N34["N_nat"], N34[SMP], N34["N_nat_same_implementation (plan:172)"],
           N34["start_state_verified (plan:181)"]["models"]) == (31, 31, 26, 0, 26, 0, 0), str(N34))
    check("every N_up row without supplementary evidence carries the 1E-G4-5a reason; the excluded list is the sampled-target set",
          all(x["native_supplement_1E-G4-5a"]["problems"] == [E.NATV_ABSENT] for x in T["library_models"])
          and len(N34["N_nat_excluded_by_supplement"]) == 26 and "全部行对 N_nat 加 0" in T["N_nat_rule_1E-G4-5a"])
    check("plan:190: GKT and DIMKT are '上游身份未核' (generator only), listed apart, not in N_up; their rows say local observation only",
          N34["upstream_identity_unverified (plan:190)"] == ["dimkt", "gkt"] and N9["upstream_identity_unverified (plan:190)"] == ["dimkt", "gkt"]
          and not lib_row(r, "gkt", "nips_task34")["counts_in"]["N_up"] and any("上游身份未核" in w for w in lib_row(r, "dimkt", "nips_task34")["wording"]))
    check("N_G4 equals the frozen registered N; N_up equals kt19d.asset_counts", N9["N_G4"] == N9["registered_N_of_read_g4"] and N9["N_up_cross_check"]
          and N34["N_up_cross_check"])
    check("assets: hcgkt / cgmkt placeholder (listed apart, 2 registered pass), denoisekt not yet verified (not in N_up)",
          N9["placeholder_only"] == {"models": ["cgmkt", "hcgkt"], "of_which_registered_pass": 2} and N9["unverified_asset_not_counted"] == ["denoisekt"])
    v = {m: lib_row(r, m, "assist2009") for m in ("dkt", "atktfix", "skvmn", "gkt", "akt", "simplekt", "dtransformer", "cskt", "iekt", "dimkt", "lefokt_akt", "qikt", "dkt+")}
    check("verified: readout disagreement, S silent in one condition, W(b) unflagged in one condition, kt19d error -> not verified",
          [v[m]["counts_in"]["N_val"] for m in ("dkt", "atktfix", "skvmn", "gkt")] == [False] * 4
          and v["atktfix"]["verified_1E-G4-4"]["label"] == "未验证（S 未满足）" and v["skvmn"]["verified_1E-G4-4"]["label"] == "未验证（W 未满足）"
          and v["dkt"]["verified_1E-G4-4"]["label"] == "未验证（读出不一致）" and v["gkt"]["verified_1E-G4-4"]["label"].startswith("未验证（kt19d 记录缺或报错"))
    check("verified: a re-randomised condition reused from the as-built one is read through 'reused_from'",
          lib_row(r, "qdkt", "assist2009")["verified_1E-G4-4"]["readout_agreement"]["init0_rerand"]["source"] == "沿用 init0"
          and lib_row(r, "qdkt", "assist2009")["counts_in"]["sampled_targets_only (descriptive, not N_nat)"])
    SM = "sampled_targets_only (descriptive, not N_nat)"
    check("sampled targets (v3, plan:187): native inconsistency, a replayable witness, a native max >= 1e-6 or a class-identity failure exclude; "
          "a same-attempt (b) crossing without J2V classification is now undecided (version 2 exempted it)",
          [v[m]["counts_in"]["N_up"] for m in ("akt", "simplekt", "dtransformer", "iekt", "cskt")] == [True] * 5
          and [v[m]["counts_in"][SM] for m in ("akt", "simplekt", "dtransformer", "iekt", "cskt")] == [False] * 5
          and v["cskt"]["native_1E-G4-5_7"]["decision_without_J2V (sampled targets only, descriptive)"]["init0"] == "未决：越阈来源未分清"
          and v["dtransformer"]["native_1E-G4-5_7"]["decision_table_plan187"]["init0"]["verdict"] == "未决：合格越阈未复现"
          and not v["cskt"]["counts_in"]["N_nat"] and v["simplekt"]["native_1E-G4-5_7"]["replayable_witness"]
          and v["simplekt"]["native_1E-G4-5_7"]["decision_table_plan187"]["init0_rerand"]["verdict"] == "排除：合格编辑有可重放见证")
    check("wording (plan:179): every row says the (a)(d)(e) edits are whole-batch edits", all(E.PER_ROW_WORDING in x["wording"] for x in T["library_models"]))
    check("wording: fail with readout not verified -> '不通过，读出未验证'; DIMKT pass note; IEKT sampling; exhaustive (b) flags; timeout",
          any("不通过，读出未验证" in w for w in v["dkt+"]["wording"]) and any("sdseqs" in w for w in v["dimkt"]["wording"])
          and any("推断时采样" in w for w in v["iekt"]["wording"]) and any("穷举 (b) 发现" in w for w in v["lefokt_akt"]["wording"])
          and any("超时" in w for w in v["qikt"]["wording"]))
    # controls
    I1 = T["I1"]
    check("I1 registered: 11/12 by the frozen read_g4 and by kt19d.i1_registered", I1["registered_I1_frozen_read_g4"] == "11/12"
          and I1["registered_I1_kt19d_rule"] == "11/12" and I1["registered_agree"])
    check("I1 second column (1E-CTL-2): dkt_bidir on NIPS34 excluded (reference fails everywhere) -> 10/11",
          I1["clean_reference_subset_1E-CTL-2"] == "10/11"
          and next(c for c in I1["cells"] if c["control"] == "dkt_bidir" and c["dataset"] == "nips_task34")["excluded_because"] == "参照在所有条件都未通过")
    check("M10 (1E-CTL-3): the measured miss triggers, listed by check", T["M10_1E-CTL-3"]["trigger"]
          and T["M10_1E-CTL-3"]["missed_measured"] == [["simplekt_shift1", "nips_task34", "init2_rerand", "b"]] and T["M10_1E-CTL-3"]["frozen_trigger"])
    er = {(x["control"], x["dataset"]): x for x in T["e_expectation_1E-CTL-5 (not in I1)"]["rows"]}
    check("(e) expectations apart from I1: gatefix AS2015 not flagged -> 未按预期; simplekt_shift1 not expected; ATKT (a)(e) as expected; atktfix 通过",
          er[("keenkt_gatefix", "assist2015")]["status"].startswith("未按预期") and er[("simplekt_shift1", "assist2009")]["status"] == "按预期未被 (e) 标出"
          and er[("akt_shift1", "assist2009")]["status"] == "按预期被 (e) 标出" and er[("atkt (library, g1)", "assist2009")]["status"] == "按预期"
          and er[("atktfix (library, g1)", "assist2009")]["registered_status"] == "通过")
    mg = {(x["control"], x["dataset"]): x for x in T["detection_margin_1E-G4-16 (descriptive)"]["rows"]}
    check("detection margin: akt_shift1 AS2009 = min over 6 conditions and expected checks = 3000 x 1e-6",
          abs(mg[("akt_shift1", "assist2009")]["margin_e6"] - 3000) < 1e-6)
    kc = {x["dataset"]: x for x in T["keenkt_causal_1E-CTL-4"]["rows"]}
    check("keenkt_causal: the condition reading e is reported", kc["assist2015"]["checks_read"] == ["e"] and kc["assist2009"]["checks_read"] == [])
    check("keenkt_causal (plan:99): named '修复门控和严格过去注意力首行的 KeenKT', never '两条已知路径都修好'",
          all(E.KEEN_FIXED in x["label"] for x in kc.values()) and "两条已知路径都修好" not in json.dumps(T, ensure_ascii=False)
          and "fully causal" in T["keenkt_causal_1E-CTL-4"]["wording"])
    check("margin reference rows for keenkt_causal on both KeenKT datasets; variants labelled",
          ("keenkt_causal", "assist2015") in mg and mg[("keenkt_original", "assist2009")]["variant"].startswith("原版"))
    check("I1 secondary rates carry their units (plan:101)", any(k.startswith("full_combination") for k in I1["secondary_rates_with_units_plan101"])
          and any(k.startswith("per_condition") for k in I1["secondary_rates_with_units_plan101"]))
    check("plan:103: the nondeterministic list keeps the observed repeat difference and its threshold mark, cause '原因未核'; no same-key copies -> 无影响",
          any("ukt" in x["entry"] and x["cause"].startswith("原因未核") and x["observed_repeat_max_dp"] == 1e-5 and x["threshold_mark"] == "≥ 1e-6"
              and "浮点归约" not in x["cause"] for x in T["nondeterministic_1E-G4-11"])
          and T["same_key_copies_1E-G4-17"]["summary"].startswith("无影响"))
    check("source marks (1E-0-1): G4 and kt19d arms are (i) 读前登记", [a["category"] for a in r["source_marks_1E-0-1"]] == ["(i) 读前登记"] * 2)
    lines = [ln for ln in so.splitlines() if ln.strip()]
    check("stdout: only the names-only counts line and the completion marker (no N, AUC or |dp|)",
          len(lines) == 2 and lines[0].startswith("[g4e] names-only ledger:") and lines[1].startswith("[g4e] P2_STATS3E_DONE")
          and "N_G4" not in so and "e-" not in so.replace("p2_stats3e", ""), so)
    bound = {f for s in b["slots"].values() for f in s["files"]}
    opened = {Path(p).resolve().relative_to(k.resolve()).as_posix() for p in r["opened_files"]}
    check("only bound files were opened (fixtures.json and every other file untouched)", opened and opened <= bound and "p2_results/audit_kt19c/fixtures.json" not in opened)
    led = [ln.split("\t") for ln in (k / "logs" / "p2_access_ledger.tsv").read_text(encoding="utf-8").splitlines()]
    check("access ledger (1E-0-6): names_only, names_only, full_start, full_end for g4e with this file's MD5",
          [x[2] for x in led] == ["names_only", "names_only", "full_start", "full_end"] and all(x[1] == "g4e" and E.md5_raw(P2 / "p2_stats3e_v3.py") in x[3]
                                                                                               and x[3].startswith("p2_stats3e_v3.py") for x in led))
    rc2, so2, r2, b2, out2 = run(k, "g4e", out=k / "second")
    refused(rc2, 7, r2, None, out2, "a second full reading of g4e (read once)")
    rc3, _, r3, _, _ = run(k, "g4e", "--erratum_reread", out=k / "third")
    check("the one registered erratum re-reading is allowed and gives the same tables", rc3 == 0 and tables_of(r3) == tables_of(r))
    # ---------------------------------------------------------------- 1E-G4-5a with supplementary records (injected; plan:169/172/173/181)
    k = fresh(base, tmp, "k_natv")
    good = natv_rec()
    E.NATV_RECORDS.clear()
    E.NATV_RECORDS.update({("akt", "nips_task34"): good, ("dkt", "nips_task34"): good,
                           ("sakt", "nips_task34"): natv_rec(full_cov="fragment"),
                           ("saint", "nips_task34"): natv_rec(ident_b="untested"),
                           ("qikt", "nips_task34"): natv_rec(binding=False, start=False),
                           ("dkt+", "nips_task34"): natv_rec(rerand_reuse=True)})
    try:
        rc, so, rn, b, out = run(k, "g4e")
    finally:
        E.NATV_RECORDS.clear()
    Nn = rn["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if rn else {}
    check("1E-G4-5a in the pipeline: N_nat counts only rows whose supplementary record is complete (akt, dkt, qikt, dkt+ reused) -> 4; "
          "same implementation 3; start state verified 5 models, 3 of them in N_nat",
          rc == 0 and Nn["N_nat"] == 4 and Nn["N_nat_same_implementation (plan:172)"] == 3
          and {k_: Nn["start_state_verified (plan:181)"][k_] for k_ in ("models", "of_which_in_N_nat", "all_sampled_rounds_verified_models")}
          == {"models": 5, "of_which_in_N_nat": 3, "all_sampled_rounds_verified_models": 0}, json.dumps({k_: Nn.get(k_) for k_ in ("N_nat",
          "N_nat_same_implementation (plan:172)", "start_state_verified (plan:181)")}, ensure_ascii=False))
    # ---------------------------------------------------------------- unrelated files change nothing
    k = fresh(base, tmp, "k_unrelated")
    wjson(k / "p2_results" / "repro_audit_kt19c" / "assist2009" / "audit_g1_init0.json", {"garbage": 1})
    wjson(k / "p2_results" / "other_group" / "x.json", {"auc": 0.9})
    wjson(k / "p2_results" / "kt19d_old" / "assist2009" / "g1_sw_init0-1-2.json", {"x": 1})
    wjson(k / "ours_results" / "y.json", {"auc": 0.9})
    task(k, "0099_repro_0042_p2r1_g4_assist2009_g1_init0", "../study/kt19c_audit.py ../pykt-toolkit --models g2 --out ../p2_results/repro_audit_kt19c/assist2009")
    task(k, "0042_p2r1_g4_assist2009_zz_init0", "../study/kt19c_audit.py --models zz")
    (k / "wq" / "todo" / "pair").mkdir(parents=True, exist_ok=True)
    (k / "wq" / "todo" / "pair" / "0050_p2_1e_j3_assist2012_g9").write_text("CMD=x\n")
    (k / "wq" / "staging_r1" / "p2_1e").mkdir(parents=True, exist_ok=True)
    (k / "wq" / "staging_r1" / "p2_1e" / "0042_p2r1_g4_assist2009_g1_init0").write_text("CMD=../study/kt19c_audit.py --models g2\n")
    rc, so, ru, bu, _ = run(k, "g4e")
    check("unrelated files and tasks added outside the input folders: exit 0 and identical tables", rc == 0 and tables_of(ru) == tables_of(r))
    # ---------------------------------------------------------------- refusals
    k = fresh(base, tmp, "k_miss1")
    (k / "p2_results" / "audit_kt19c" / "assist2009" / "audit_g3_init1.json").unlink()
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 5, rr_, b, out, "missing kt19c file")
    check("missing file named in the binding", b["slots"]["kt19c|assist2009|g3|1"]["state"] == "缺")
    k = fresh(base, tmp, "k_miss2")
    (k / "p2_results" / "kt19d" / "nips_task34" / "g4_exh_b_init0-1-2.json").unlink()
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 5, rr_, b, out, "missing kt19d J3 file")
    k = fresh(base, tmp, "k_miss3")
    (k / "p2_results" / "kt19d" / "nips_task34" / "g4_exh_b_init0-1-2.json").unlink()
    rc, so, rm, b, out = run(k, "g4e", "--allow_missing")
    check("--allow_missing (coordinator's decision): reads, the missing kt19d records stay missing", rc == 0
          and "kt19d|nips_task34|g4|exh_b" in rm["missing_slots_read_as_missing"]
          and lib_row(rm, "qikt", "nips_task34")["exhaustive_b_1E-G4-15"]["init0"]["source"].startswith("缺"))
    k = fresh(base, tmp, "k_dup1")
    shutil.copy(k / "p2_results" / "audit_kt19c" / "assist2009" / "audit_g1_init0.json", k / "p2_results" / "audit_kt19c" / "assist2009" / "audit_g1_init0-1.json")
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "ambiguous alias audit_g1_init0-1.json (overlaps init0 and init1)")
    check("alias: both overlapped slots are 重复未决", b["slots"]["kt19c|assist2009|g1|0"]["state"] == "重复未决" and b["slots"]["kt19c|assist2009|g1|1"]["state"] == "重复未决")
    k = fresh(base, tmp, "k_dup2")
    shutil.copy(k / "p2_results" / "kt19d" / "assist2009" / "g1_sw_init0-1-2.json", k / "p2_results" / "kt19d" / "assist2009" / "g1_sw_init0.json")
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "duplicate kt19d file under an alias name (g1_sw_init0.json)")
    k = fresh(base, tmp, "k_dup3")
    shutil.copy(k / "p2_results" / "kt19d" / "assist2009" / "g2x_readout_init0.json", k / "p2_results" / "kt19d" / "assist2009" / "g2_readout_init0.json")
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "wrong arm in a file name (label g2 overlaps g2x and dt)")
    check("wrong-arm name blocks both overlapped arms", b["slots"]["kt19d|assist2009|g2x|readout"]["state"] == "重复未决"
          and b["slots"]["kt19d|assist2009|dt|readout"]["state"] == "重复未决")
    k = fresh(base, tmp, "k_unrec1")
    (k / "p2_results" / "audit_kt19c" / "assist2009" / "notes.txt").write_text("x")
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 3, rr_, b, out, "unrecognised name in audit_kt19c")
    k = fresh(base, tmp, "k_unrec2")
    (k / "p2_results" / "kt19d" / "assist2009" / "tmp_g1_123").mkdir()
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 3, rr_, b, out, "left-over kt19d tmp folder")
    k = fresh(base, tmp, "k_unrec3")
    wjson(k / "p2_results" / "audit_kt19c" / "assist2009" / "audit_cdfkt_init0.json", {"_meta": {}})
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 3, rr_, b, out, "cdfKT file (never submitted, R2-G4-3)")
    k = fresh(base, tmp, "k_arm1")
    t = next((k / "wq" / "done" / "pair").glob("0042_p2r1_g4_assist2009_g1_init0__*"))
    t.write_text(t.read_text(encoding="utf-8").replace("--models g1", "--models g2"), encoding="utf-8")
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "wrong arm in the producing task (--models g2 for label g1)")
    check("binding conflict recorded", b["slots"]["kt19c|assist2009|g1|0"]["state"] == "绑定冲突")
    k = fresh(base, tmp, "k_cfg1")
    t = next((k / "wq" / "done" / "big").glob("0050_p2_1e_j2_nips_task34_dt__*"))
    t.write_text(t.read_text(encoding="utf-8").replace("--quiet_verdicts ", ""), encoding="utf-8")
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "wrong configuration in the producing task (kt19d without --quiet_verdicts)")
    k = fresh(base, tmp, "k_cfg2")
    p = k / "p2_results" / "audit_kt19c" / "assist2009" / "audit_g2_init1.json"
    meta = k19c_meta("assist2009", [1], models=S3.G4_LIB["g2"]); meta["n_batches"] = 10
    p.write_text('{"_meta": ' + json.dumps(meta) + ', "sakt": {"runs": THIS IS NOT JSON AND MUST NEVER BE DECODED', encoding="utf-8")
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "wrong configuration in the file's _meta (n_batches 10); the rest of the file is never decoded")
    check("leading-field conflict recorded; ledger shows full_stop", "kt19c|assist2009|g2|1" in b.get("leading_field_conflicts", {})
          and (k / "logs" / "p2_access_ledger.tsv").read_text(encoding="utf-8").splitlines()[-1].split("\t")[2] == "full_stop")
    k = fresh(base, tmp, "k_cfg3")
    p = k / "p2_results" / "kt19d" / "assist2009" / "g1_readout_init0.json"
    d = json.load(open(p, encoding="utf-8")); d["_meta"]["models"] = S3.G4_LIB["g2"]
    wjson(p, d)
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "wrong arm in kt19d's _meta (models of g2 in the g1 file)")
    k = fresh(base, tmp, "k_cfg4")
    p = k / "p2_results" / "kt19d" / "assist2015" / "keen_sw_init0-1-2.json"
    d = json.load(open(p, encoding="utf-8")); d["_meta"]["kt19d_md5"] = "0" * 32
    wjson(p, d)
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "kt19d output written by another kt19d version")
    k = fresh(base, tmp, "k_pend")
    (k / "wq" / "running" / "pair").mkdir(parents=True, exist_ok=True)
    (k / "wq" / "running" / "pair" / "0050_p2_1e_j3_assist2009_g1__777").write_text("CMD=x\n")
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "producing task still running")
    check("unfinished task recorded", b["slots"]["kt19d|assist2009|g1|exh_b"]["state"] == "任务未结束")
    k = fresh(base, tmp, "k_src")
    next((k / "wq" / "done" / "pair").glob("0042_p2r1_g4_nips_task34_g4_init2__*")).unlink()
    rc, so, rr_, b, out = run(k, "g4e")
    refused(rc, 6, rr_, b, out, "no finished producing task")
    rc, so, rs, b, out = run(k, "g4e", "--allow_unsourced", out=k / "unsourced")
    check("--allow_unsourced (coordinator's decision) reads and marks the slot", rc == 0 and b["slots"]["kt19c|nips_task34|g4|2"]["state"].startswith("绑定（来源未核"))
    k = fresh(base, tmp, "k_names")
    (k / "p2_results" / "audit_kt19c" / "assist2009" / "notes.txt").write_text("x")
    rc, so, rr_, b, out = run(k, "g4e", names_only=True)
    check("names-only with an unrecognised name: exit 0, the count is reported, nothing opened", rc == 0 and "unrecognised 1" in so
          and "result files opened 0" in so)
    k = fresh(base, tmp, "k_reg")
    rc, so, rr_, b, out = run(k, "g4e", reg=False)
    refused(rc, 2, rr_, b, out, "no --require_registration (1E-0-5)")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = E.main(["--group", "g4e", "--kit", str(k), "--out", str(k / "o2"), "--require_registration", str(k / "ours" / "prereg" / "prereg_addendum1e_part2_other")])
    check("refusal: a registration copy without this file's MD5 -> exit 2", rc == 2 and not (k / "o2" / "result.json").exists())
    # frozen file changed
    fz = tmp / "fz"
    fz.mkdir()
    for f in ("p2_stats3e_v3.py", "p2_stats2.py", "kt19d_validate.py"):
        shutil.copy(P2 / f, fz / f)
    (fz / "p2_stats3.py").write_bytes((P2 / "p2_stats3.py").read_bytes() + b"\n# changed\n")
    pr = subprocess.run([sys.executable, "-I", str(fz / "p2_stats3e_v3.py"), "--group", "g4e", "--kit", str(base), "--names_only"],
                        capture_output=True, text=True, encoding="utf-8")
    check("refusal: a changed frozen p2_stats3.py -> exit 4 before anything is listed", pr.returncode == 4 and "REFUSED" in pr.stdout
          and not (base / "p2_results" / "p2_stats3e").exists(), pr.stdout + pr.stderr)
    # ---------------------------------------------------------------- g4cle (after g4e), cl0e, g2be
    k = fresh(base, tmp, "k_cl")
    rc, so, rr_, b, out = run(k, "g4cle")
    refused(rc, 7, rr_, b, out, "g4cle before g4e (1E-G4-20 step 5)")
    rc, so, rg, b, out = run(k, "g4e")
    rc, so, rc_, b, out = run(k, "g4cle")
    check("g4cle after g4e: exit 0; the withdrawn G1 files are void and never opened", rc == 0 and len(b["void"]) == 8
          and not any("_cl1_" in o for o in rc_["opened_files"]))
    gt = {(x["dataset"], x["version"]): x for x in rc_["tables"]["g4cle (addendum 1e part 2)"]["rows"]}
    check("g4cle: d read -> '对联合编辑有响应', K1-K3 labels unchanged; d not read -> 'd 未读到'",
          gt[("assist2015", "original")]["d_wording_1E-G4CL-2"].startswith("对联合编辑有响应") and gt[("assist2009", "original")]["d_wording_1E-G4CL-2"] == "d 未读到"
          and not any(x["K1-K3_labels_changed"] for x in gt.values()))
    check("g4cle: the frozen G4_keen_cloff table is unchanged", rc_["tables"]["g4_keen_cloff"][0]["iso"]["reads"] == ["a", "b"])
    rc, so, r0, b, out = run(k, "cl0e")
    c0 = {(x["dataset"], x["version"]): x for x in r0["tables"]["cl0e (addendum 1e part 2)"]["rows"]} if r0 else {}
    check("cl0e: exit 0; every arm's lr is the registered G1R lr (AS2015 fully causal 1e-4); 84.45 only beside on AS2009",
          rc == 0 and all(x["lr_matches"] for x in c0.values()) and c0[("assist2015", "causal_zp")]["lr_registered_1E-CL0-3"] == "0.0001"
          and "84.45" in c0[("assist2009", "original")]["beside_paper"] and "84.45" not in c0[("assist2015", "original")]["beside_paper"], so)
    k2 = fresh(base, tmp, "k_cl0lr")
    D = k2 / "p2_results" / "keenkt_g1r_cl0"
    for ext in (".json", "_pred.npz"):
        (D / f"keenkt16d_assist2015_f0_s42_released_ovr1a2b3c_inclusive_zp_lr0.0001_causal_r1cl0{ext}").rename(
            D / f"keenkt16d_assist2015_f0_s42_released_ovr1a2b3c_inclusive_zp_lr0.001_causal_r1cl0{ext}")
    rc, so, rr_, b, out = run(k2, "cl0e")
    refused(rc, 6, rr_, b, out, "cl0 file with another lr than the registered one (wrong configuration in the name)")
    rc, so, r2b, b, out = run(k, "g2be")
    g2 = {x["version"]: x for x in r2b["tables"]["g2be (addendum 1e part 2)"]["1E-G2B-2_same_population"]} if r2b else {}
    f1 = g2["official"]["folds"][0] if g2 else {}
    check("1E-G2B-2 fixture: native AUC 0.80 (batch 32, all 160 segments) and 1.00 (batch 128, last short batch dropped); difference on all rows 0",
          rc == 0 and f1["segments_native_batch32"] == 160 and f1["segments_native_batch128"] == 128
          and abs(f1["native_auc_recomputed_G2_batch32"] - 0.80) < 1e-12 and abs(f1["native_auc_recomputed_G2b_batch128"] - 1.00) < 1e-12
          and abs(f1["diff_G2b_minus_G2_common"]) < 1e-15, json.dumps(f1)[:400])
    check("plan:88 (G2b two columns): the same predictions give a native difference of +20 points and a common-position difference of 0; "
          "the native column is read as a joint change of training and scoring, because the scored sets differ",
          abs(f1["diff_G2b_minus_G2_native"] - 0.20) < 1e-12 and abs(f1["diff_G2b_minus_G2_common"]) < 1e-15 and not f1["scored_sets_equal"]
          and "联合变化" in f1["native_diff_reading_plan88"] and "同位置差" in r2b["tables"]["g2be (addendum 1e part 2)"]["1E-G2B-3"])
    check("1E-G2B-2: labels differing on one fold -> the version is a '联合变化', no same-population mean",
          g2["fixed"]["mean_diff_G2b_minus_G2_same_population"] is None and "联合变化" in g2["fixed"]["label"]
          and g2["fixed_oof"]["mean_diff_G2b_minus_G2_same_population"] is not None)
    check("g2be: the frozen G2b table is there; G2 seeds 2-3 files are containers and never opened; source marks (i) and (iv)",
          "finer_own" in r2b["tables"] and not any("_s2_readme" in o or "_s3_readme" in o for o in r2b["opened_files"])
          and [a["category"] for a in r2b["source_marks_1E-0-1"]] == ["(i) 登记读取前写定；12-12 已有程序访问", "(iv) 访问后、新统计量计算前写定"])
    check("source marks (plan:362): cl0e and g4cle say '12-12 已有程序访问' and name what the comparison scripts extracted",
          r0["source_marks_1E-0-1"][0]["category"].endswith("12-12 已有程序访问") and "4 个 _pred.npz" in r0["source_marks_1E-0-1"][0]["note"]
          and rc_["source_marks_1E-0-1"][0]["category"].endswith("12-12 已有程序访问") and "plan:504" in r0["tables"]["cl0e (addendum 1e part 2)"]["1E-CL0-4"])
    k3 = fresh(base, tmp, "k_g2bx")
    (k3 / "p2_results" / "finer_own" / "finer_own_assist2009_fixed_d1_s2_code.json").write_text("{}")
    rc, so, rr_, b, out = run(k3, "g2be")
    refused(rc, 3, rr_, b, out, "G2b file of an unregistered seed")


def main():
    keep = "--keep" in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="p2s3e3_fixture_", dir=str(HERE)))
    try:
        test_units()
        test_round23(tmp)
        test_all(tmp)
    except Exception:
        traceback.print_exc()
        RES.append(("exception", False))
    finally:
        if not keep:
            gc.collect()                                  # close lingering file handles (NFS keeps .nfs* files of open files)
            for _ in range(5):
                shutil.rmtree(tmp, ignore_errors=True)
                if not tmp.exists():
                    break
                time.sleep(1)
    n_ok = sum(1 for _, ok in RES if ok)
    print(f"P2_STATS3E_V3_TESTS {n_ok}/{len(RES)} {'PASS' if n_ok == len(RES) else 'FAIL'}", flush=True)
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
