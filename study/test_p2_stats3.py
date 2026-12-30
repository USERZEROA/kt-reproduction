"""Tests of study/p2_stats3.py on synthetic fixtures only (no real result is read). A fake kit with every input layout of
every group is built in a temporary folder; each group is read from it and its verdicts are checked against the values
the fixture was built to give (missing cells, duplicates, unrecognised names, alignment failures, the registered
labels, Holm families, the G4 aggregation rule).
python -I study/test_p2_stats3.py [--keep] [--B 200]
"""
import gzip
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_stats2 as S2  # noqa: E402
import p2_stats3 as S3  # noqa: E402

RES = []
B = int(sys.argv[sys.argv.index("--B") + 1]) if "--B" in sys.argv else 200


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def wjson(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def wjsonl(p, objs, mode="w"):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, mode, encoding="utf-8") as fh:
        for o in objs:
            fh.write(json.dumps(o) + "\n")


def sig(x):
    return 1 / (1 + np.exp(-x))


def auc(y, p):
    return S2.AUCPrep(np.asarray(y).astype(int), np.asarray(p, float)).auc()


def run(root, group, *extra):
    S2.OPENED.clear()
    out = root / "p2_results" / "p2_stats3" / group
    rc = S3.main(["--group", group, "--kit", str(root), "--B", str(B), "--out", str(out)] + list(extra))
    r = json.load(open(out / "result.json", encoding="utf-8")) if (out / "result.json").exists() and rc == 0 else None
    return rc, r, out


# ================================================================================================ unit tests
def test_units():
    rng = np.random.default_rng(3)
    uid = np.repeat(np.arange(50), 8); y = rng.integers(0, 2, len(uid)); s = (2 * y - 1) * 0.7 + rng.normal(0, 1, len(uid))
    units = [{"y": y, "p1": sig(s + 0.3 * k), "p2": sig(s + rng.normal(0, 0.8, len(uid))), "uid": uid} for k in range(3)]
    units = S2.share_learner_index(units)
    a = S2.cluster_boot(units, 150, np.random.default_rng(9))
    nL = int(max(u["lidx"].max() for u in units)) + 1
    u1 = [{"fold": k, "prep": S2.AUCPrep(u["y"], u["p1"], u["lidx"])} for k, u in enumerate(units)]
    u2 = [{"fold": k, "prep": S2.AUCPrep(u["y"], u["p2"], u["lidx"])} for k, u in enumerate(units)]
    b = S3.boot_fold(u1, u2, nL, 150, np.random.default_rng(9))
    check("boot_fold = p2_stats2.cluster_boot on paired fold models (same draws)",
          abs(a["d"] - b["d"]) < 1e-14 and np.allclose(a["ci"], b["ci"], atol=1e-14) and a["p"] == b["p"], f"{a['ci']} vs {b['ci']}")
    # unpaired arms: fold-level means of seeds
    u3 = u1 + [{"fold": 0, "prep": S2.AUCPrep(y, sig(s), units[0]["lidx"])}]
    c = S3.boot_fold(u3, u2, nL, 20, np.random.default_rng(1))
    want = np.mean([np.mean([u1[0]["prep"].auc(), auc(y, sig(s))]) - u2[0]["prep"].auc(), u1[1]["prep"].auc() - u2[1]["prep"].auc(),
                    u1[2]["prep"].auc() - u2[2]["prep"].auc()])
    check("boot_fold point estimate: per fold mean over that fold's models of each arm, then mean over folds", abs(c["d"] - want) < 1e-14)
    ok = {"n": 10, "max": 0.0}
    S = lambda **k: {"a": dict(ok), "b": dict(ok), "c": {"n": 10, "max": 0.3}, "d": dict(ok), "e": dict(ok), **k}
    cases = [(S(), "pass"), (S(c={"n": 10, "max": 1e-6}), "c_unresponsive"), (S(c={"n": 0, "max": None}), "c_unresponsive"),
             (S(d={"n": 0, "max": None}), "incomplete"), (S(a={"n": 5, "max": 1e-6}), "fail"), ({"error": "x"}, "error"), (None, "missing"),
             (S(b={"n": 4, "max": 2e-3}, c={"n": 3, "max": 0.0}), "fail")]
    got = [S3.cond_status(x)[0] for x, _ in cases]
    check("single-condition rule (4.8): c must exceed 1e-6; a/b/d/e measured and < 1e-6; fail before c", got == [w for _, w in cases], str(got))
    P, F, E, C, I, M = ("pass", []), ("fail", ["a"]), ("error", []), ("c_unresponsive", []), ("incomplete", ["d"]), ("missing", [])
    agg = [S3.aggregate6([P] * 6)[0], S3.aggregate6([P] * 5 + [F])[0], S3.aggregate6([E, F, P, P, P, P])[0], S3.aggregate6([E, C, P, P, P, P])[0],
           S3.aggregate6([C, I, P, P, P, P])[0], S3.aggregate6([I, M, P, P, P, P])[0], S3.aggregate6([M, P, P, P, P, P])[0]]
    check("six-condition rule (1c 7.6): all six pass; any fail wins; then error, c silent, incomplete, missing",
          agg == ["pass", "fail", "fail", "error", "c_unresponsive", "incomplete", "missing"], str(agg))
    lab = [S3.ci_label([0.01, 0.02]), S3.ci_label([-0.01, 0.02]), S3.ci_label([-0.03, -0.01]), S3.ci_label([-0.03, -0.01], -1),
           S3.ci_label([0.01, 0.02], +1, ("fix_above", "fix_ns", "fix_below")), S3.ci_label(None)]
    check("gain labels of 4.7 and the fixed-model labels", lab == ["增益方向复现", "未区分", "方向相反", "增益方向复现", "修复后仍高于 AKT", "未完成"], str(lab))
    t = Path(tempfile.mkdtemp()) / "x.py"; t.write_bytes(b"a\r\nb\r\n")
    check("MD5 reads CRLF as LF", S3.md5_lf(t) == __import__("hashlib").md5(b"a\nb\n").hexdigest())
    # divergence rule (addendum 1c R2-G1-9)
    lab = ("g1r_repro", "g1r_not")
    tab = {f: [0.850 + 0.001 * f, 0.854 + 0.001 * f, 0.846 + 0.001 * f] for f in range(4)}; tab[4] = [0.854, 0.858]
    r1 = S3.band_div(0.8550, tab, [4], lab)
    check("band with one diverged cell: converged / lowest-fill / highest-fill labels agree -> that label", r1["verdict"] == "按发布配置复现"
          and r1["converged"] == r1["low_fill"] == r1["high_fill"], str(r1))
    r2 = S3.band_div(0.8599, tab, [4], lab)
    check("band whose label depends on the diverged cell -> 未完成（取决于发散的运行）", r2["verdict"] == "未完成（取决于发散的运行）"
          and len({r2["converged"], r2["low_fill"], r2["high_fill"]}) > 1, str(r2))
    cells = {(f, s): None for f in range(5) for s in (42, 1, 2) if (f, s) != (4, 2)}
    check("grid usable with one registered divergence (fold 4 keeps 2 converged seeds)", S3.keen_valid(cells, [], [(4, 2)]))
    cells2 = {k: v for k, v in cells.items() if k != (4, 1)}
    check("grid not usable when a fold keeps fewer than 2 converged seeds", not S3.keen_valid(cells2, [], [(4, 2), (4, 1)]))
    check("grid not usable when a gap is not a registered divergence", not S3.keen_valid(cells, [], []))


# ================================================================================================ fixture kit
KC_DS = ("assist2009", "assist2015")
QUE_DS = ("assist2009", "nips_task34", "ednet")


def make_data(root):
    repo = root / "pykt-toolkit"
    cfg = {ds: {"dpath": f"../data/{ds}", "test_file": "test_sequences.csv", "test_file_quelevel": "test_sequences_quelevel.csv"}
           for ds in ("assist2009", "assist2015", "nips_task34", "ednet")}
    wjson(repo / "configs" / "data_config.json", cfg)
    (repo / "examples").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    kc = {}
    for ds in KC_DS:
        d = repo / "data" / ds; d.mkdir(parents=True, exist_ok=True)
        uids = np.repeat(np.arange(500, 540), 2)
        lens = rng.integers(8, 15, len(uids)); rows, Y, REP = [], [], []
        for u, L in zip(uids, lens):
            y = rng.integers(0, 2, L); rep = (rng.random(L) < 0.2).astype(int); rep[0] = 0
            Y.append(y); REP.append(rep)
            line = {"fold": -1, "uid": u, "responses": ",".join(map(str, y)), "selectmasks": ",".join(["1"] * L)}
            if ds == "assist2009":
                line["is_repeat"] = ",".join(map(str, rep))
            rows.append(line)
        pd.DataFrame(rows).to_csv(d / "test_sequences.csv", index=False)
        kc[ds] = (uids, lens, Y, REP)
    que = {}
    for ds in QUE_DS:
        d = repo / "data" / ds; d.mkdir(parents=True, exist_ok=True)
        nq = rng.integers(20, 60, 30); nq[3] = 230                       # one learner needs two chunks of 200
        uids = np.arange(7000, 7030)
        Qs = [rng.integers(1, 50, n) for n in nq]; Ys = [rng.integers(0, 2, n) for n in nq]
        seq, off = [], []
        for u, q in zip(uids, Qs):
            for c0 in range(0, len(q), 200):
                part = list(q[c0:c0 + 200]); seq.append({"fold": -1, "uid": u, "questions": ",".join(map(str, part + [-1] * (200 - len(part))))})
                off.append(c0)
        pd.DataFrame(seq).to_csv(d / "test_sequences_quelevel.csv", index=False)
        pd.DataFrame([{"fold": -1, "uid": u, "questions": "1"} for u in uids]).to_csv(d / "test.csv", index=False)
        pd.DataFrame([{"fold": -1, "uid": u, "questions": ",".join(map(str, q))} for u, q in zip(uids, Qs)]).to_csv(d / "test_quelevel.csv", index=False)
        rowmap = [(i, off[k]) for k, (i, _) in enumerate([(i, None) for i, q in enumerate(Qs) for _ in range(0, len(q), 200)])]
        que[ds] = {"uids": uids, "Q": Qs, "Y": Ys, "rowmap": rowmap, "start": np.r_[0, np.cumsum(nq)[:-1]]}
    return kc, que


# ---------------------------------------------------------------- KeenKT (kt16d) groups
def keen_arm(kcd, strength, seed, noise=1.0):
    uids, lens, Y, REP = kcd
    r = np.random.default_rng(seed)
    row = np.concatenate([np.full(L - 1, i) for i, L in enumerate(lens)]); pos = np.concatenate([np.arange(1, L) for L in lens])
    y = np.concatenate([Y[i][1:] for i in range(len(lens))])
    return {"row": row, "pos": pos, "y": y, "p": sig((2 * y - 1) * strength + r.normal(0, noise, len(y)))}


def iso(reads):
    mk = lambda mx: {"n": 100, "mean": mx / 3, "share_gt_1e-6": 0.5 if mx > 1e-6 else 0.0, "share_gt_1e-4": 0.1, "max": mx}
    return {"a_le_u": mk(0.3 if "a" in reads else 0.0), "a_at_u": mk(0.0), "b_at_u": mk(0.2 if "b" in reads else 0.0),
            "c_at_u": {"n": 30, "mean": 0.01, "share_gt_1e-6": 0.9, "share_gt_1e-4": 0.5, "max": 0.05}, "d_le_u": mk(0.0),
            "d_at_u": mk(0.0), "e_le_u": mk(0.1 if "e" in reads else 0.0), "rows": 64, "cuts_per_row": 3, "split": "valid",
            "repeat_same_input_max_dp": 0.0, "verdict": "IGNORED"}


def k16d_json(ds, f, s, lr, ver, preset, valid, A, nof, flip, reads, ovr=None, aux=None):
    blk = {"valid_auc": valid, "train_monitor": [], "aux_check": aux or {"augmentation": "ACTIVE", "contrastive": "ACTIVE", "diffusion": "ACTIVE"},
           "auc_no_future": nof, "n": 100, "own_label_flip_mean_abs_dp": flip / 2, "own_label_flip_share_dp_gt_1e-4": 0.95 if ver == "original" else 0.0,
           "own_label_flip_max_dp": flip, "iso_checks_valid": iso(reads)}
    blk["A_test_auc_as_reported" if ver == "original" else "A_test_auc"] = A
    return {"script": "kt16d_keenkt.py", "preset": preset, "config": {}, "overrides": ovr or {}, "dataset": ds, "fold": f, "seed": s,
            "se_mode": "inclusive", "lr": float(lr), "keenkt_py_md5": S3.KEENKT_PY_MD5, "zeropad_fix_causal": True, "no_test": False,
            "max_steps": 0, "eval_rows": 0, ("original" if ver == "original" else "causal_se"): blk}


def npz(path, arms):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{a}__{k}": v for a, d in arms.items() for k, v in d.items()})


E_S = {42: 0.0, 1: 0.004, 2: -0.004}


def make_keen(root, kc, sub="keenkt_g1r", preset="released", skip=()):
    D = root / "p2_results" / sub
    for ds in KC_DS:
        for v in ("original", "causal"):
            for f in range(5):
                for s in (42, 1, 2):
                    for lr in (("0.01", "0.001", "0.0001") if (f == 0 and s == 42) else ("0.001",)):
                        if (ds, v, f, s) in skip:
                            continue
                        A_o = {"assist2009": 0.85, "assist2015": 0.82}[ds] + 0.001 * f + E_S[s]
                        nof = A_o - (0.02 if ds == "assist2009" else 0.005)
                        A = A_o if v == "original" else A_o - (0.012 if ds == "assist2009" else 0.0)
                        flip = 0.6 if v == "original" else (2e-6 if (ds == "assist2009" and f == 1 and s == 1) else 0.0)
                        valid = 0.80 + (0.01 if lr == "0.001" else 0.0)
                        reads = ("a", "b", "e") if v == "original" else ()
                        stem = f"keenkt16d_{ds}_f{f}_s{s}_{preset}_inclusive_zp_lr{lr}_{v}_r1"
                        wjson(D / f"{stem}.json", k16d_json(ds, f, s, lr, v, preset, valid, A if lr == "0.001" else 0.6, nof if lr == "0.001" else 0.5,
                                                            flip, reads))
                        base = keen_arm(kc[ds], 1.2, 1000 * f + s)
                        if v == "original":
                            Bp = keen_arm(kc[ds], 0.6, 2000 * f + s) if ds == "assist2009" else \
                                dict(base, p=np.clip(base["p"] + np.random.default_rng(3000 * f + s).normal(0, 0.001, len(base["p"])), 1e-6, 1 - 1e-6))
                            npz(D / f"{stem}_pred.npz", {"A_original": base, "B_original": Bp})
                        else:
                            Ac = keen_arm(kc[ds], 1.0, 4000 * f + s) if ds == "assist2009" else dict(base)
                            Bc = dict(Ac)
                            if ds == "assist2009" and f == 4 and s == 2:
                                Bc = dict(Ac, p=Ac["p"] + 1e-3)
                            npz(D / f"{stem}_pred.npz", {"A_causal": Ac, "B_causal": Bc})
    sel = "g1r_selection" if sub == "keenkt_g1r" else "g1p_selection"
    (D / f"{sel}.txt").write_text("".join(f"{ds} {v} 0.001\n" for ds in KC_DS for v in ("original", "causal")))
    wjson(D / f"{sel}.json", {f"{ds}|{v}": {"lr": "0.001", "valid_auc": 0.81} for ds in KC_DS for v in ("original", "causal")})


def make_akt(root, kc):
    D = root / "p2_results" / "rescore_r2" / "akt_kc"
    for ds in KC_DS:
        for f in range(5):
            for s in ("3407", "1", "2"):
                a = keen_arm(kc[ds], 0.8 if ds == "assist2009" else 2.0, 9000 + 10 * f + int(s) % 97)
                rep = np.array([kc[ds][3][r][t] for r, t in zip(a["row"], a["pos"])], np.int8)
                D.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(D / f"{ds}_akt_f{f}_s{s}.npz", row=a["row"].astype(np.int32), pos=a["pos"].astype(np.int32),
                                    y=a["y"].astype(np.int8), p=a["p"], is_repeat=rep)
                wjson(D / f"{ds}_akt_f{f}_s{s}.status.json", {"dataset": ds, "model": "akt", "fold": f, "seed": int(s), "level": "kc", "matched": True})


def diverged(cells):
    return {"cells": [{"dataset": ds, "version": v, "lr": lr, "fold": f, "seed": s,
                       "attempts": [{"task": f"0040_p2r1_x_{ds}_{v}_f{f}_s{s}", "job": "1", "node": "n1", "signature": "BCE input assertion (NaN)"},
                                    {"task": f"0040_p2r1_x_{ds}_{v}_f{f}_s{s}", "job": "2", "node": "n2", "signature": "BCE input assertion (NaN)"}][:n]}
                      for ds, v, lr, f, s, n in cells]}


def make_cl0(root):
    D = root / "p2_results" / "keenkt_g1r_cl0"
    wjson(D / "diverged.json", diverged([("assist2015", "causal", "0.001", 0, 42, 2)]))
    for ds in KC_DS:
        for v in ("original", "causal"):
            if (ds, v) == ("assist2015", "causal"):
                continue
            stem = f"keenkt16d_{ds}_f0_s42_released_ovr1a2b3c_inclusive_zp_lr0.001_{v}_r1cl0"
            wjson(D / f"{stem}.json", k16d_json(ds, 0, 42, "0.001", v, "released", 0.8, 0.83, 0.8, 0.0, ("a",) if v == "original" else (),
                                                ovr={"cl": 0}, aux={"augmentation": "OFF (as requested)", "contrastive": "OFF (as requested)",
                                                                    "diffusion": "INACTIVE (computed, not in the loss)"}))


# ---------------------------------------------------------------- FINER own pipeline, G3
def make_finer(root):
    D = root / "p2_results" / "finer_own"
    es = {1: 0.0, 2: 0.003, 3: -0.003}
    for cfg, seeds in (("readme", (1, 2, 3)), ("code", (1,))):
        for v in ("official", "fixed", "fixed_oof"):
            for d in range(1, 6):
                for s in seeds:
                    base = {"official": 0.83, "fixed": 0.80, "fixed_oof": 0.78}[v] + 0.001 * d + es[s]
                    vv, oo = (v[:-4], "_oof") if v.endswith("_oof") else (v, "")
                    ex = v == "official"
                    obj = {"script": "finer_own.py", "dataset": "assist2009", "data_fold": d, "train_seed": s, "variant": vv + ("+oof" if oo else ""),
                           "config": cfg, "valid_auc": 0.8, "smoke": False, "test_auc_finer": base, "test_auc_all_rows": base - 0.001,
                           "test_auc_all_rows_excl_pos0": base - 0.002,
                           "shortcut_counts": {"train": {"positions": 1000 + d, "fired": 10, "exposed": 20}, "valid": {"positions": 200 + d, "fired": 2, "exposed": 4},
                                               "test": {"positions": 5000, "fired": 30, "exposed": 60}},
                           "zero_frequency_entries": {"entries": 1 if (v == "fixed_oof" and d == 2 and s == 1) else 0, "total": 1000},
                           "label_flip_probe": {"split": "test", "rows": 100,
                                                "all_positions": {"n": 1000, "share_gt_1e-6": 0.05 if ex else 0.0, "max": 0.9 if ex else 0.0, "mean": 0.01},
                                                "exposed_positions": {"n": 60, "share_gt_1e-6": 0.8 if ex else 0.0, "max": 0.9 if ex else 0.0, "mean": 0.1},
                                                "other_positions": {"n": 940, "share_gt_1e-6": 0.0, "max": 0.0, "mean": 0.0}}}
                    stem = f"finer_own_assist2009_{vv}{oo}_d{d}_s{s}_{cfg}"
                    wjson(D / f"{stem}.json", obj)
                    np.savez_compressed(D / f"{stem}_pred.npz", row=np.arange(3), pos=np.arange(3), y=np.array([0, 1, 1], np.int8), p=np.array([.1, .8, .7]))
    R = root / "p2_results" / "finer_seeds"
    for f in range(5):
        for s in (1, 2, 3):
            fo = 0.77 + 0.001 * f + {1: 0.0, 2: 0.004, 3: -0.004}[s]
            wjson(R / f"finer_assist2017_official_oof_f{f}_s{s}.json", {"dataset": "assist2017", "fold": f, "variant": "official+oof", "test_auc": fo + 0.05})
            obj = {"dataset": "assist2017", "fold": f, "variant": "fixed+oof", "test_auc": fo}
            if s == 1:
                wjson(root / "ours_results" / "finer" / f"finer_assist2017_fixed_oof_f{f}.json", obj)
            else:
                wjson(R / f"finer_assist2017_fixed_oof_f{f}_s{s}.json", obj)
            for v in ("official", "fixed"):
                if s != 1:
                    wjson(R / f"finer_assist2009_{v}_f{f}_s{s}.json", {"dataset": "assist2009", "fold": f, "variant": v, "test_auc": 0.55})


# ---------------------------------------------------------------- kt19c (G4, G6) and G4_keen_cloff
def cond(a=0.0, b=0.0, c=0.5, d=0.0, e=0.0, rep=0.0, fv=1e-7, err=None, d_unmeasured=False):
    if err:
        return {"error": err, "trace": "x"}
    mk = lambda mx, n=100: {"n": n, "max": mx, "mean": mx / 2, "share_gt_tol": 0.3 if mx >= 1e-6 else 0.0}
    return {"a": mk(a), "b": mk(b, 30), "c": {"n": 30, "max": c, "mean": c / 2, "share_gt_tol": 0.9 if c > 1e-6 else 0.0},
            "d": {"n": 0, "max": None, "mean": None, "share_gt_tol": None} if d_unmeasured else mk(d), "e": mk(e),
            "rows_with_cut": 300, "batches": 20, "cuts_per_row": 3, "repeat_same_input_max_dp": rep, "loader_vs_rebuilt_input_max_dp": 0.0,
            "f1_reverse_order_max_dp": fv, "f2_flip_other_rows_max_dp": fv, "f3_small_batch_max_dp": fv, "f_verdict": "batch-invariant",
            "verdict": "IGNORED", "fails": [], "control_c_responds": True, "rerandomized_params": [], "detected_as_intended": None}


def lib_cond(ds, m, s, rr):
    if m == "atkt":
        return cond(a=0.2, b=0.1)
    if m == "skvmn":
        return cond(d=0.05, e=0.04) if rr else cond()
    if m == "kqn" and s == 1 and not rr:
        return cond(c=0.0)
    if m == "gkt" and s == 1:
        return cond(d_unmeasured=True)
    if m == "denoisekt" and s == 2:
        return cond(err="IndexError: boom")
    if m == "qikt":
        return cond(b=1e-3) if (s == 0 and not rr) else (cond(err="RuntimeError") if (s == 1 and rr) else cond())
    if m == "ukt":
        return cond(rep=1e-5)
    return cond()


def ctl_cond(ds, m, s, rr):
    if m == "akt_shift1" or m == "dkt_bidir":
        return cond(a=0.3, b=0.2, d=0.1)
    if m == "simplekt_shift1":
        return cond(b=1e-8) if (ds == "nips_task34" and s == 2 and rr) else cond(b=0.2)
    if m in ("keenkt_original", "keenkt_gatefix", "keenkt_zpfix"):
        return cond(a=0.3, b=0.2, e=(0.1 if m == "keenkt_original" else 0.0))
    return cond()


def make_audit(root):
    base = root / "p2_results" / "audit_kt19c"
    meta = lambda ds, seeds, rr="both", f64=False, models=(): {"script": "kt19c_audit.py", "dataset": ds, "batch": 16, "n_batches": 20, "n_cuts": 3,
                                                               "init_seeds": list(seeds), "rerandomize_zero_init": rr, "float64": f64, "tol": 1e-6,
                                                               "cut_len": 0, "models": list(models)}
    for g, dss in S3.G4_DS.items():
        models = S3.G4_LIB.get(g) or S3.G4_CTL[g]
        for ds in dss:
            for s in (0, 1, 2):
                d = {"_meta": meta(ds, [s], models=models)}
                for m in models:
                    if g in S3.G4_LIB and m == "rekt" and ds == "nips_task34" and s == 2:
                        continue
                    if m == "cgmkt" and ds == "assist2009" and s == 0:
                        d[m] = {"error": "FileNotFoundError: placeholder", "trace": "x", "seconds": 0.1}; continue
                    fn = lib_cond if g in S3.G4_LIB else ctl_cond
                    d[m] = {"runs": {f"init{s}": fn(ds, m, s, False), f"init{s}_rerand": fn(ds, m, s, True)}, "n_runs": 2, "seconds": 1.0}
                wjson(base / ds / f"audit_{g}_init{s}.json", d)
    for s in (0, 1, 2):
        wjson(base / "assist2009" / f"audit_g6_skvmnclone_init{s}.json",
              {"_meta": meta("assist2009", [s], "off"), "skvmn_clonefix": {"runs": {f"init{s}": cond()}}})
    wjson(base / "nips_task34" / "audit_g6_skvmnclone_init0-1-2.json",
          {"_meta": meta("nips_task34", [0, 1, 2], "off"), "skvmn_clonefix": {"runs": {f"init{s}": cond() for s in (0, 1, 2)}}})
    wjson(base / "nips_task34" / "audit_g6_ukt_init0-1-2_f64.json",
          {"_meta": meta("nips_task34", [0, 1, 2], "off", True), "ukt": {"runs": {f"init{s}": cond(fv=1e-9) for s in (0, 1, 2)}}})
    wjson(base / "fixtures.json", {"const": {"ok": True}})
    K = root / "p2_results" / "keenkt_cl"; K.mkdir(parents=True, exist_ok=True)
    for ds in KC_DS:
        for v in ("original", "causal"):
            (K / f"keenkt16c_{ds}_f0_s42_inclusive_zp_lr0.001_d128_b128_cl1_{v}_r1.json").write_text("WITHDRAWN G1 - MUST NOT BE OPENED")
            (K / f"keenkt16c_{ds}_f0_s42_inclusive_zp_lr0.001_d128_b128_cl1_{v}_r1_pred.npz").write_text("WITHDRAWN")
            wjson(K / f"keenkt16c_{ds}_f0_s42_inclusive_zp_lr0.001_d128_b128_cl0_{v}_r1iso.json",
                  {"no_test": True, ("original" if v == "original" else "causal_se"): {"iso_checks_valid": iso(("a", "b") if v == "original" else ())}})


def make_kcdedup(root):
    for m in S2.KCMASK_MODELS:
        for f in range(5):
            wjson(root / "p2_results" / "kcmask_dedup" / f"ednet_{m}_f{f}.json",
                  {"run": f"ednet_{m}_f{f}", "test_dataset": "ednet_kcdedup", "dataset": "ednet", "model": m, "fold": f, "auc_all": 0.72,
                   "auc_first": 0.72, "auc_repeat": None, "share_repeat": 0.0, "question_level_late_mean": 0.67})
            np.save(root / "p2_results" / "kcmask_dedup" / f"ednet_{m}_f{f}.npy", np.zeros((5, 3)))
            wjson(root / "p2_results" / "kcmask" / f"ednet_{m}_f{f}.json", {"auc_first": 0.715})


# ---------------------------------------------------------------- table D (G5 / G5b)
def que_unit(qd, strength, seed, drop_share=0.0):
    """quelevel (row, pos, p, y) for all chunk rows, positions t >= 1; and the matching (uid, g) truth"""
    r = np.random.default_rng(seed)
    rows, poss, ys, ps = [], [], [], []
    for k, (i, off) in enumerate(qd["rowmap"]):
        n = min(200, len(qd["Q"][i]) - off)
        for t in range(1, n):
            y = qd["Y"][i][off + t]
            rows.append(k); poss.append(t); ys.append(y)
            ps.append(sig((2 * y - 1) * strength + r.normal(0, 1)))
    return np.array(rows), np.array(poss), np.array(ys), np.array(ps)


def gz_unit(qd, strength, seed, flip_label=False):
    r = np.random.default_rng(seed)
    out = []
    for i, q in enumerate(qd["Q"]):
        for g in range(1, len(q)):
            if r.random() < 0.02 and i > 0:                            # learner 0 complete: the flipped label stays common
                continue
            y = int(qd["Y"][i][g])
            out.append({"orirow": i, "qidx": int(qd["start"][i] + g), "questions": f"{q[g]},{q[g]}", "concepts": "1", "concept_preds": "0.5",
                        "late_trues": y, "late_mean": float(sig((2 * y - 1) * strength + r.normal(0, 1)))})
    if flip_label:
        out[5]["late_trues"] = 1 - out[5]["late_trues"]
    return pd.DataFrame(out)


STRENGTH = {("assist2009", "qikt"): 0.7, ("assist2009", "akt"): 0.7, ("assist2009", "simplekt"): 0.7,
            ("nips_task34", "qikt"): "same", ("nips_task34", "akt"): 1.6, ("nips_task34", "simplekt"): 0.7,
            ("ednet", "qikt"): 0.7, ("ednet", "akt"): 0.7, ("ednet", "simplekt"): 0.7}


def make_g5(root, que):
    bl = []
    for ds in QUE_DS:
        qd = que[ds]; lr, do = S2.DN_CFG[ds]
        dn = {}
        for f in range(5):
            for s in ("A", 1, 2):
                rows, pos, y, p = que_unit(qd, 1.0, 100 * f + (0 if s == "A" else s))
                dn[(f, s)] = (rows, pos, y, p)
                if s == "A":
                    pp = root / "ours_results" / "pykt_preds" / f"{ds}_denoisekt_f{f}__lr{lr}_do{do}.npy"; pp.parent.mkdir(parents=True, exist_ok=True)
                    np.save(pp, np.stack([rows, pos, p, y]).astype(float))
                    wjsonl(root / "results_tune" / f"lr{lr}_do{do}" / f"{ds}_denoisekt_f{f}" / "results.jsonl",
                           [{"dataset": ds, "model": "denoisekt", "fold": f, "rc": 0, "testauc": auc(y, p), "window_testauc": 0.80,
                             "train_args": f"--learning_rate {lr} --dropout {do}"}])
                else:
                    D = root / "p2_results" / "rescore_r2" / "g5_que"; D.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(D / f"{ds}_denoisekt_f{f}_s{s}.npz", row=rows.astype(np.int32), pos=pos.astype(np.int32), y=y.astype(np.int8), p=p)
                    wjson(D / f"{ds}_denoisekt_f{f}_s{s}.status.json", {"matched": True, "level": "question"})
                    wjsonl(root / "results_seed" / f"s{s}_lr{lr}_do{do}" / "results.jsonl",
                           [{"dataset": ds, "model": "denoisekt", "fold": f, "rc": 0, "testauc": auc(y, p), "window_testauc": 0.80,
                             "train_args": f"--seed {s} --learning_rate {lr} --dropout {do}"}], mode="a")
        for m in ("qikt", "akt", "simplekt"):
            for f in range(5):
                for s in ("default", 1, 2):
                    st = STRENGTH[(ds, m)]
                    seed = 50000 + 100 * f + (0 if s == "default" else s) + 7 * ("qikt", "akt", "simplekt").index(m)
                    rec = {"dataset": ds, "model": m, "fold": f, "rc": 0, "train_args": "" if s == "default" else f"--seed {s}"}
                    if m == "qikt":
                        if st == "same":
                            rows, pos, y, p = dn[(f, "A" if s == "default" else s)]
                        else:
                            rows, pos, y, p = que_unit(qd, st, seed)
                        rec.update(testauc=auc(y, p), window_testauc=0.79)
                        if s == "default":
                            np.save(root / "ours_results" / "pykt_preds" / f"{ds}_qikt_f{f}.npy", np.stack([rows, pos, p, y]).astype(float))
                        else:
                            D = root / "p2_results" / "rescore_r2" / "g5_que"
                            np.savez_compressed(D / f"{ds}_qikt_f{f}_s{s}.npz", row=rows.astype(np.int32), pos=pos.astype(np.int32), y=y.astype(np.int8), p=p)
                            wjson(D / f"{ds}_qikt_f{f}_s{s}.status.json", {"matched": True, "level": "question"})
                    else:
                        gz = gz_unit(qd, st, seed, flip_label=(ds == "assist2009" and m == "akt" and f == 0 and s == "default"))
                        ck = root / "ckpts" / f"{ds}_{m}_f{f}_s{s}"; ck.mkdir(parents=True, exist_ok=True)
                        with gzip.open(ck / "qid_test_question_predictions.txt.gz", "wt") as fh:
                            gz.to_csv(fh, sep="\t", index=False)
                        rec.update(testauc=0.85, oriauclate_mean=auc(gz["late_trues"], gz["late_mean"]), windowauclate_mean=0.78, ckpt=str(ck))
                    if s == "default":
                        bl.append(rec)
                    else:
                        recs = [rec]
                        if (ds, m, f, s) == ("assist2009", "qikt", 1, 1):
                            recs.append(dict(rec))                                           # equal duplicate: resolved
                        if (ds, m, f, s) == ("ednet", "simplekt", 2, 1):
                            recs.append(dict(rec, oriauclate_mean=rec["oriauclate_mean"] - 0.01))   # unequal duplicate: unresolved
                        wjsonl(root / "results_seed" / f"s{s}_pykt_default" / "results.jsonl", recs, mode="a")
    for f in range(5):                                                 # P2-11 lines in the same file: not table D
        wjsonl(root / "results_seed" / "s1_pykt_default" / "results.jsonl",
               [{"dataset": "assist2015", "model": "akt", "fold": f, "rc": 0, "testauc": 0.7, "train_args": "--seed 1"}], mode="a")
    bl.append({"dataset": "assist2009", "model": "denoisekt", "fold": 0, "rc": 0, "testauc": 0.1, "train_args": ""})
    wjsonl(root / "baselines_cluster.jsonl", bl)


# ---------------------------------------------------------------- P2M7 D and B
def make_p2m7(root):
    rel = json.load(open(HERE / "p2m7_released_cfg.json", encoding="utf-8"))
    val = {"assist2009": (0.7898, 0.7900), "nips_task34": (0.75, 0.751), "ednet": (0.7353, 0.7352)}
    for ds in QUE_DS:
        for f in range(5):
            for s in ("rel", "1", "2"):
                seed = rel["configs"][ds][str(f)]["seed"] if s == "rel" else int(s)
                ck = root / "ckpts" / f"D_s{s}_{ds}_f{f}"; ck.mkdir(parents=True, exist_ok=True)
                wjson(ck / "config.json", {"train_config": {"batch_size": 256 if (ds == "ednet" and f == 2 and s == "1") else 64}})
                e = {"rel": 0.0, "1": 0.0006, "2": -0.0006}[s]
                wjsonl(root / "results_p2m7" / f"D_s{s}" / f"{ds}_denoisekt_f{f}" / "results.jsonl",
                       [{"dataset": ds, "model": "denoisekt", "fold": f, "rc": 0, "testauc": val[ds][0] + e, "window_testauc": val[ds][1] + e,
                         "train_args": f"--seed {seed} --dropout 0.1 --learning_rate 0.0001", "ckpt": str(ck)}])
    (root / "results_p2m7" / "smoke_D_srel").mkdir(parents=True, exist_ok=True)
    # B: AS2009 and NIPS34 select new configurations (new run folders); EdNet selects (1e-4, 0.1) = its registered
    # configuration, so B reuses the registered runs (results_tune for seed 3407, results_seed containers for 1, 2)
    sel = {"datasets": {}}
    for ds, (lr, do) in (("assist2009", (0.0001, 0.1)), ("nips_task34", (0.002, 0.1)), ("ednet", (0.0001, 0.1))):
        cn = f"lr{lr:g}_do{do:g}"
        runs = {"s3407": {}, "s1": {}, "s2": {}}
        for sk, seed in (("s3407", 3407), ("s1", 1), ("s2", 2)):
            for f in range(5):
                e = {"s3407": 0.0, "s1": 0.0005, "s2": -0.0005}[sk]
                rec = {"dataset": ds, "model": "denoisekt", "fold": f, "rc": 0, "testauc": 0.79 + e, "window_testauc": 0.791 + e,
                       "train_args": f"--seed {seed} --learning_rate {lr:g} --dropout {do:g}"}
                if ds == "ednet":
                    loc = (f"results_tune/{cn}/ednet_denoisekt_f{f}" if sk == "s3407" else f"results_seed/{sk}_{cn}/results.jsonl")
                    if sk == "s3407" and f == 3:                                         # train_args mismatch -> problem
                        loc = f"results_p2m7/B_s3407_{cn}/ednet_denoisekt_f3"
                        wjsonl(root / loc / "results.jsonl", [dict(rec, train_args="--seed 3407 --learning_rate 0.001 --dropout 0.1")])
                else:
                    loc = f"results_p2m7/B_{sk}_{cn}/{ds}_denoisekt_f{f}"
                    recs = [rec] + ([dict(rec, testauc=rec["testauc"] + 0.01)] if (ds == "nips_task34" and f == 1 and sk == "s1") else [])
                    wjsonl(root / loc / "results.jsonl", recs)
                runs[sk][str(f)] = loc
        sel["datasets"][ds] = {"selected": cn, "lr": lr, "dropout": do, "runs": runs}
    wjson(root / "p2_results" / "p2m7" / "B_selection.json", sel)
    (root / "p2_results" / "p2m7" / "B_selection_validauc.json").write_text("SEALED - MUST NOT BE OPENED")


# ================================================================================================ end-to-end
def test_end_to_end(root):
    kc, que = make_data(root)
    make_keen(root, kc, skip={("assist2015", "original", 4, 2)})
    wjson(root / "p2_results" / "keenkt_g1r" / "diverged.json",
          dict(diverged([("assist2015", "original", "0.001", 4, 2, 2)]),
               rerun_converged=[{"dataset": "assist2009", "version": "causal", "lr": "0.001", "fold": 3, "seed": 1,
                                 "attempts": [{"task": "0040_p2r1_x", "job": "9", "node": "n9", "signature": "BCE input assertion (NaN)"}]}]))
    make_keen(root, kc, sub="keenkt_g1p", preset="paper_fig4", skip={("assist2009", "original", 3, 2)})
    wjson(root / "p2_results" / "keenkt_g1p" / "diverged.json", diverged([("assist2009", "original", "0.001", 3, 2, 1)]))  # one attempt only
    make_akt(root, kc); make_cl0(root); make_finer(root); make_audit(root); make_kcdedup(root); make_g5(root, que); make_p2m7(root)

    # ---- KeenKT vs AKT before G1R has been read: refused, G1R files not opened
    rc, r, out = run(root, "keen_akt")
    check("KeenKT-AKT refuses to run before G1R is read by its own group (no G1R result opened)",
          rc == 0 and any("STOP" in n for n in r["notes"]) and not any("keenkt16d" in o for o in r["opened_files"]), str(r["notes"][:1]))

    # ---- G1R
    rc, r, out = run(root, "g1r", "--names_only")
    led = json.load(open(out / "ledger_names.json", encoding="utf-8"))
    check("names-only mode opens no result file", rc == 0 and len(S2.OPENED) == 0 and r is None, f"{len(S2.OPENED)} opened")
    check("G1R ledger: 68 runs minus the registered divergence = 67, nothing unrecognised, the stage-2 grid expected by name, no missing cell",
          led["n_rows"] == 67 and not led["unrecognised"] and not led["missing"] and led["diverged_registered"] == ["assist2015 | original | f4 | s2"]
          and any("stage 2" in k for k in json.load(open(out / "ledger_names.json", encoding="utf-8"))["missing"]) is False,
          f"{led['n_rows']} {led['unrecognised'][:3]} {led['missing']} {led['diverged_registered']}")
    rc, r, out = run(root, "g1r")
    T = r["tables"]
    V = {x["dataset"]: x for x in T["V_reproduction"]}
    check("G1R AS2009: 86.06 outside mean +- 2 seed SD (mean 0.852, SD 0.004) -> 按发布配置未复现", V["assist2009"]["verdict"] == "按发布配置未复现"
          and abs(V["assist2009"]["seed_sd"] - 0.004) < 1e-9 and abs(V["assist2009"]["mean_A_original"] - 0.852) < 1e-12, str(V["assist2009"]["verdict"]))
    check("G1R AS2015 with one registered divergence: 14 converged runs, the fill check agrees -> 按发布配置复现",
          V["assist2015"]["verdict"] == "按发布配置复现" and V["assist2015"]["n"] == 14 and V["assist2015"]["diverged"] == 1
          and V["assist2015"]["divergence_check"]["low_fill"] == V["assist2015"]["divergence_check"]["high_fill"] == "按发布配置复现",
          str(V["assist2015"].get("divergence_check")))
    DV = {(x["dataset"], x["version"]): x for x in T["divergence (addendum 1c R2-G1-9; reported as a finding)"]}
    check("divergence reported as a finding: AS2015 original 14 converged, 1 diverged (fold 4, seed 2) with both attempts",
          DV[("assist2015", "original")]["diverged"] == 1 and DV[("assist2015", "original")]["cells"][0]["fold"] == 4
          and len(DV[("assist2015", "original")]["cells"][0]["attempts"]) == 2 and DV[("assist2009", "original")]["diverged"] == 0)
    check("a run that diverged once and converged on the rerun is reported, and its cell is used as usual",
          DV[("assist2009", "causal_zp")]["first_attempt_diverged_rerun_converged"] == 1 and DV[("assist2009", "causal_zp")]["converged"] == 15)
    AB = {x["dataset"]: x for x in T["AB_reads_future"]}
    check("G1R A-B AS2009: gap 0.02 > 3 SD and CI > 0 -> 预测读到了未来作答", AB["assist2009"]["verdict"] == "预测读到了未来作答"
          and abs(AB["assist2009"]["gap_3x5"] - 0.02) < 1e-12 and AB["assist2009"]["boot"]["n_models_arm1"] == 15)
    check("G1R A-B AS2015: gap 0.005 < 3 SD -> 标准未满足", AB["assist2015"]["verdict"] == "标准未满足" and not AB["assist2015"]["criterion_gap_gt_3sd"])
    check("G1R A-B Holm family = 2 tests", T["holm_family_AB"] == ["assist2009", "assist2015"] and all(x["p_holm"] is not None for x in AB.values()))
    OC = {x["dataset"]: x for x in T["OC_original_minus_causal"]}
    check("G1R O-C AS2009: gap 0.012 = 3 SD, CI > 0", abs(OC["assist2009"]["gap"] - 0.012) < 1e-12 and OC["assist2009"]["direction"].startswith("> 0"))
    check("G1R O-C AS2015: identical predictions -> CI [0, 0] contains 0; the diverged pair is dropped from both versions (14 pairs)",
          OC["assist2015"]["direction"] == "区间含 0" and OC["assist2015"]["boot"]["ci"] == [0.0, 0.0] and OC["assist2015"]["n_pairs"] == 14
          and OC["assist2015"]["pairs_dropped_by_divergence"] == 1 and OC["assist2015"]["boot"]["n_models_arm1"] == 14)
    check("G1R A-B AS2015 on the 14 converged original runs", AB["assist2015"]["n"] == 14 and AB["assist2015"]["boot"]["n_models_arm1"] == 14)
    NC = {x["dataset"]: x for x in T["negative_control_causal_A_vs_B"]}
    check("negative control: fully causal |A - B| < 1e-6 in 14 of 15 runs on AS2009, 15 of 15 on AS2015",
          NC["assist2009"]["runs_max_abs_dp_below_1e-6"] == 14 and NC["assist2015"]["runs_max_abs_dp_below_1e-6"] == 15)
    CC = {x["dataset"]: x for x in T["C_own_label_flip"]}
    check("C check: fully causal own-label flip < 1e-6 in 14 of 15 runs (one 2e-6)", CC["assist2009"]["causal_runs_flip_below_1e-6"] == 14)
    ISO = {(x["dataset"], x["version"]): x for x in T["iso_checks_valid"]}
    check("iso: original reads a, b, e in 15/15; fully causal reads nothing (c responds)",
          ISO[("assist2009", "original")]["reads"] == ["a", "b", "e"] and ISO[("assist2009", "causal_zp")]["reads"] == []
          and ISO[("assist2009", "causal_zp")]["label"].startswith("不读"))
    check("selection recomputed from stage-1 valid_auc agrees with the generator's file", all(x["consistent"] for x in T["selection"]["stage1_check"]))
    check("G1R reading never opened another group's file", not any("keenkt_g1p" in o or "rescore_r2" in o for o in r["opened_files"]))

    # ---- a register entry for a cell that has a result file is a conflict: that version's grid is not usable
    dj = root / "p2_results" / "keenkt_g1r" / "diverged.json"; keep = dj.read_text(encoding="utf-8")
    wjson(dj, diverged([("assist2015", "original", "0.001", 4, 2, 2), ("assist2009", "original", "0.001", 2, 1, 2)]))
    S2.OPENED.clear(); oc_ = root / "tmp_conflict"
    S3.main(["--group", "g1r", "--kit", str(root), "--B", "20", "--out", str(oc_)])
    rc_ = json.load(open(oc_ / "result.json", encoding="utf-8"))["tables"]
    v9 = next(x for x in rc_["V_reproduction"] if x["dataset"] == "assist2009")
    check("register entry for a cell with a result file -> problem, AS2009 未完成", v9["verdict"] == "未完成"
          and any("registered as diverged but a result file exists" in p for p in v9["problems"]), str(v9["problems"][:2]))
    dj.write_text(keep, encoding="utf-8")

    # ---- G1P: stray file stops the reading before anything is opened; then missing cell -> 未完成; direction vs G1R
    rc, r, out = run(root, "g1p", "--names_only")
    lp = json.load(open(out / "ledger_names.json", encoding="utf-8"))
    check("G1P names-only ledger lists the missing stage-2 cell (a one-attempt register entry is not accepted)",
          any("assist2009 | keenkt | original | g1p_lr0.001 | 3 | 2" in x for v in lp["missing"].values() for x in v)
          and any("not accepted" in n for n in lp["notes"]) and not lp["diverged_registered"])
    stray = root / "p2_results" / "keenkt_g1p" / "keenkt16d_assist2009_f0_s42_released_inclusive_zp_lr0.001_original_r1.json"
    wjson(stray, {"x": 1})
    rc, r, out = run(root, "g1p")
    check("unrecognised name -> full reading stops (exit 3) with no result file opened", rc == 3 and len(S2.OPENED) == 0, f"rc {rc}, opened {len(S2.OPENED)}")
    stray.unlink()
    rc, r, out = run(root, "g1p")
    Vp = {x["dataset"]: x for x in r["tables"]["V_reproduction"]}
    check("G1P: one missing stage-2 cell -> AS2009 未完成; AS2015 uses the G1P labels", Vp["assist2009"]["verdict"] == "未完成"
          and Vp["assist2015"]["verdict"] == "按论文报告的配置复现", f"{Vp['assist2009']['verdict']} / {Vp['assist2015']['verdict']}")
    led = json.load(open(out / "ledger.json", encoding="utf-8"))
    check("G1P ledger lists the missing cell", any("assist2009 | keenkt | original | g1p_lr0.001 | 3 | 2" in x for v in led["missing"].values() for x in v))
    ABp = {x["dataset"]: x for x in r["tables"]["AB_reads_future"]}
    check("G1P A-B carries the G1P wording (not a section-2 verdict)", "G1P" in ABp["assist2015"]["verdict"])
    dv = r["tables"]["direction_vs_g1r"]
    d15 = next(x for x in dv if x["dataset"] == "assist2015")["items"]; d09 = next(x for x in dv if x["dataset"] == "assist2009")["items"]
    check("G1P vs G1R: AS2015 consistent on every item; AS2009 reproduction 未完成", all(v["result"] == "一致" for v in d15.values())
          and d09["reproduction"]["result"] == "未完成", json.dumps(dv, ensure_ascii=False)[:300])

    # ---- released --cl 0
    rc, r, out = run(root, "cl0")
    cl = {(x["dataset"], x["version"]): x for x in r["tables"]["cl0"]}
    check("cl0: 3 runs read, overrides {'cl': 0} accepted, no verdict; the registered diverged run reported as 发散",
          len(cl) == 4 and all(not x.get("problems") for x in cl.values()) and abs(cl[("assist2009", "original")]["A"] - 0.83) < 1e-12
          and cl[("assist2015", "causal_zp")]["status"].startswith("发散"), str(cl[("assist2015", "causal_zp")]))

    # ---- KeenKT vs AKT
    rc, r, out = run(root, "keen_akt")
    K = {x["dataset"]: x for x in r["tables"]["keen_vs_akt"]}
    check("KeenKT-AKT AS2009: original - AKT > 0 -> 增益方向复现; fully causal - AKT > 0 -> 修复后仍高于 AKT",
          K["assist2009"]["verdict_original"] == "增益方向复现" and K["assist2009"]["verdict_causal"] == "修复后仍高于 AKT")
    check("KeenKT-AKT AS2015 (AKT stronger, one registered KeenKT divergence -> 14 original models): 方向相反 / 修复后低于 AKT",
          K["assist2015"]["verdict_original"] == "方向相反" and K["assist2015"]["verdict_causal"] == "修复后低于 AKT"
          and K["assist2015"]["n_original"] == 14 and K["assist2015"]["boot_original_minus_akt"]["n_models_arm1"] == 14)
    check("KeenKT-AKT: one Holm family of 4 tests", all(K[d].get(f"p_holm_{k}") is not None for d in KC_DS for k in ("original", "causal"))
          and "4 tests" in r["tables"]["holm_family"])
    n_all = sum(L - 1 for L in kc["assist2009"][1])
    check("KeenKT-AKT: every position common to the 45 models (same test file)", K["assist2009"]["positions_common"] == n_all)
    k9 = K["assist2009"]
    check("S13 trigger follows its rule (causal above AKT and point estimate < |AKT shift|)",
          k9["S13_trigger"] == bool(k9["verdict_causal"] == "修复后仍高于 AKT" and k9["boot_causal_minus_akt"]["d"] < abs(k9["env_shift_akt (ours - published, described)"])))
    s1 = r["tables"]["S1_sibling_split_AS2009 (described)"][0]
    nrep = sum(int((kc["assist2009"][3][i][1:] == 0).sum()) for i in range(len(kc["assist2009"][1])))
    check("S1: non-sibling scope uses the is_repeat = 0 positions of the test file", s1["n_non_sibling_positions"] == nrep
          and "original|non_sibling" in s1["summary"] and "non_sibling causal-AKT" in s1["summary"])
    bad = root / "p2_results" / "rescore_r2" / "akt_kc" / "assist2009_akt_f0_s1.npz"
    z = dict(np.load(bad)); z["y"] = z["y"].copy(); z["y"][3] = 1 - z["y"][3]; np.savez_compressed(bad, **z)
    try:
        run(root, "keen_akt"); stopped = False
    except ValueError as e:
        stopped = "labels differ" in str(e)
    check("KeenKT-AKT: labels that differ between models on aligned positions stop the reading", stopped)

    # ---- FINER own pipeline (G2 / G2b), G3
    rc, r, out = run(root, "g2")
    F = r["tables"]["finer_own"]
    check("G2: 83.23 within official mean +- 2 seed SD (0.833, SD 0.003) -> 复现",
          F["V4_83.23 (addendum 1c 7.4)"]["verdict"] == "复现" and abs(F["versions"]["official"]["test_auc_finer"]["seed_sd"] - 0.003) < 1e-9)
    check("G2: CaRe-KT 'fix incomplete' not claimed (own data 6.7 SD lower but the AS2017 port goes the other way)",
          F["carekt_fix_incomplete (R1-G2-6)"]["claim"] == "不成立" and F["carekt_fix_incomplete (R1-G2-6)"]["own_data_more_than_3sd_lower"])
    check("G2: pairwise differences in units of the shortcut-free seed SD", abs(F["pairs"]["fixed - fixed_oof"]["in_sd_of_fixed"] - 0.02 / 0.003) < 1e-6)
    check("G2: exposure census consistent across runs; G2b files not read by G2", not F["exposure_census_inconsistent_across_runs"]
          and not any("_code" in o for o in r["opened_files"]))
    zf = F["zero_frequency_entries_total"]
    check("G2: zero-frequency entries counted from 'entries' (1 in fixed+OOF), not from the cell total",
          zf["fixed_oof"]["entries"] == 1 and zf["official"]["entries"] == 0 and zf["official"]["of_cells"] == 15000, str(zf))
    (root / "p2_results" / "finer_own" / "finer_own_assist2009_official_d3_s2_readme.json").unlink()
    (root / "p2_results" / "finer_own" / "finer_own_assist2009_official_d3_s2_readme_pred.npz").unlink()
    rc, r, out = run(root, "g2")
    check("G2 with a missing official run -> 83.23 verdict 未完成", r["tables"]["finer_own"]["V4_83.23 (addendum 1c 7.4)"]["verdict"] == "未完成")
    rc, r, out = run(root, "g2b")
    check("G2b: 5 runs per version, descriptive (no 83.23 verdict)", r["tables"]["finer_own"]["versions"]["official"]["test_auc_finer"]["n"] == 5
          and "V4_83.23 (addendum 1c 7.4)" not in r["tables"]["finer_own"])
    rc, r, out = run(root, "g3")
    G3 = r["tables"]["g3"]
    check("G3: cost = official+OOF - fixed+OOF = 0.05 = 12.5 seed SD of fixed+OOF, 15 pairs, no interval",
          abs(G3["cost_official_oof_minus_fixed_oof"] - 0.05) < 1e-12 and abs(G3["cost_in_seed_sd_of_fixed_oof"] - 12.5) < 1e-6 and G3["n_pairs"] == 15)
    check("G3: AS2009 v2 files not opened", not any("assist2009" in o for o in r["opened_files"]))

    # ---- G4 (+ G6), G4_keen_cloff, kcdedup
    rc, r, out = run(root, "g4")
    G = r["tables"]["g4"]
    check("G4 AS2009 counts: 25 pass, 3 fail, 2 could not run, 1 c silent, 1 incomplete (32 models)",
          G["counts"]["assist2009"] == {"pass": 25, "fail": 3, "error": 2, "c_unresponsive": 1, "incomplete": 1}, str(G["counts"]["assist2009"]))
    check("G4 NIPS34 counts include the model with no record ('missing')", G["counts"]["nips_task34"].get("missing") == 1
          and G["counts"]["nips_task34"]["pass"] == 25, str(G["counts"]["nips_task34"]))
    lib = G["library_per_model"]
    check("aggregation: skvmn fails d, e only when re-randomised -> fail d,e; qikt fail + error -> fail",
          lib["skvmn"]["assist2009"]["status"] == "fail" and lib["skvmn"]["assist2009"]["detail"] == ["d", "e"] and lib["qikt"]["assist2009"]["status"] == "fail")
    check("aggregation: kqn c silent in 1 of 6 -> c 无响应; gkt d unmeasured -> 未完测; whole-model error -> 无法运行",
          lib["kqn"]["assist2009"]["status"] == "c_unresponsive" and lib["gkt"]["assist2009"]["status"] == "incomplete"
          and lib["cgmkt"]["assist2009"]["status"] == "error")
    check("pass on both datasets: 24 models; UKT listed as nondeterministic (still pass)", len(G["pass_both_datasets"]) == 24
          and any("ukt" in x for x in G["nondeterministic"]) and lib["ukt"]["assist2009"]["status"] == "pass")
    check("controls: 11 of 12 leak controls flagged in all 6 conditions; the miss is reported and triggers the trained-weight audit",
          G["I1_leak_controls_flagged_as_expected"] == "11/12" and G["missed_controls"] == ["nips_task34/simplekt_shift1"]
          and G["R1-G4-3_trigger_trained_weight_audit"])
    ko = next(x for x in G["controls"] if x["model"] == "keenkt_original" and x["dataset"] == "assist2015")
    check("controls: extra checks read are reported (KeenKT original also moves e)", ko["extra_checks_read"] == ["e"] and ko["overall"] == "as_expected")
    check("references pass in all conditions; ctl and library runs of the same model agree", all(x["overall"] == "as_expected" for x in G["controls"]
                                                                                                if x["model"] in S3.PASS_REF)
          and all(c["max_abs_diff"] == 0.0 for c in G["reference_consistency_ctl_vs_library"]))
    check("G6 described: SKVMN clone fix next to G4's SKVMN / DKVMN; UKT float64 f1-f3", "skvmn_clonefix|assist2009" in G["g6"]
          and "ukt_float64|nips_task34" in G["g6"])
    rc, r, out = run(root, "g4cl")
    gc = {(x["dataset"], x["version"]): x for x in r["tables"]["g4_keen_cloff"]}
    check("G4_keen_cloff: original reads a, b; fully causal reads nothing; withdrawn G1 files never opened",
          gc[("assist2009", "original")]["iso"]["reads"] == ["a", "b"] and gc[("assist2015", "causal_zp")]["iso"]["reads"] == []
          and not any("_cl1_" in o for o in r["opened_files"]))
    rc, r, out = run(root, "kcdedup")
    kd = {x["model"]: x for x in r["tables"]["kcdedup"]}
    check("kcdedup: 4 models x 5 folds, described with the P2-08 numbers beside", all(x["n"] == 5 for x in kd.values())
          and abs(kd["akt"]["kcdedup_input_auc"] - 0.72) < 1e-12)

    # ---- table D gains (G5 / G5b)
    rc, r, out = run(root, "g5")
    D = {(x["dataset"], x["baseline"]): x for x in r["tables"]["tabD_gains"]}
    check("table D AS2009: DenoiseKT stronger than all three baselines -> 增益方向复现 (x3)",
          all(D[("assist2009", b)]["verdict"] == "增益方向复现" for b in S3.DN_BASE), str([D[("assist2009", b)]["verdict"] for b in S3.DN_BASE]))
    check("table D NIPS34: same predictions as QIKT -> 未区分 (CI [0, 0]); AKT stronger -> 方向相反",
          D[("nips_task34", "qikt")]["verdict"] == "未区分" and D[("nips_task34", "akt")]["verdict"] == "方向相反")
    check("table D EdNet simpleKT: unequal duplicate record -> 未完成", D[("ednet", "simplekt")]["verdict"] == "未完成")
    check("table D: Holm over the complete tests (8 here)", sum(1 for x in D.values() if x.get("p_holm") is not None) == 8)
    a9 = D[("assist2009", "akt")]
    check("table D alignment: the one AKT label that differs is dropped and counted; common positions reported",
          a9["positions"]["dropped_question_or_label"] >= 1 and a9["positions"]["common"] > 0)
    check("table D: window gain as a point estimate only (0.80 - 0.79 for QIKT)", abs(D[("assist2009", "qikt")]["window_gain_point"] - 0.01) < 1e-12)
    pg = D[("assist2009", "qikt")]["published_gain"]
    check("table D: DiD = published gain - our gain (interval shifted)", abs(D[("assist2009", "qikt")]["DiD_plain (published gain - our gain)"]["d"]
                                                                          - (pg - D[("assist2009", "qikt")]["boot_plain"]["d"])) < 1e-12)
    bands = r["tables"]["S10_baseline_bands (described)"]
    check("S10 bands written for 3 baselines x 3 datasets x 2 metrics", len(bands) == 18)
    check("table D: equal duplicate resolved (noted), P2-11 AS2015 lines ignored", any("duplicate records equal" in p for p in D[("assist2009", "qikt")]["problems"]))

    # ---- P2M7 D, B
    rc, r, out = run(root, "p2m7d")
    Dd = {x["dataset"]: x for x in r["tables"]["D_released_configuration"]}
    check("D AS2009: paper within +- 2 seed SD in both metrics", Dd["assist2009"]["window"]["within_2sd"] == "之内" and Dd["assist2009"]["plain"]["within_2sd"] == "之内")
    check("D NIPS34: paper outside", Dd["nips_task34"]["window"]["within_2sd"] == "之外")
    check("D EdNet: a run with batch_size 256 is an error -> 14 runs -> 未完成", Dd["ednet"]["window"]["n"] == 14 and Dd["ednet"]["window"]["within_2sd"] == "未完成")
    rc, r, out = run(root, "p2m7b")
    Bb = {x["dataset"]: x for x in r["tables"]["B_paper_grid_reselection"]}
    check("B AS2009: 15 runs read from the selection's locations", Bb["assist2009"]["plain"]["n"] == 15)
    check("B NIPS34: unequal duplicate in a container -> 14 runs -> 未完成; EdNet train_args mismatch -> 未完成",
          Bb["nips_task34"]["plain"]["within_2sd"] == "未完成" and Bb["ednet"]["plain"]["within_2sd"] == "未完成")
    check("B: sealed validation-AUC file never opened", not any("validauc" in o for o in r["opened_files"]))


def main():
    keep = "--keep" in sys.argv
    try:
        test_units()
    except Exception:
        traceback.print_exc(); check("unit tests raised", False)
    root = Path(tempfile.mkdtemp(prefix="p2s3_fixture_"))
    try:
        test_end_to_end(root)
    except Exception:
        traceback.print_exc(); check("end-to-end raised", False)
    finally:
        if keep:
            print("fixture kept in", root)
        else:
            shutil.rmtree(root, ignore_errors=True)
    n_fail = sum(not ok for _, ok in RES)
    print(f"\nP2_STATS3_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
