"""Tests of study/p2_stats2.py on synthetic fixtures only (no real result is read). A fake kit is built in a temporary
folder with every input layout p2_stats2 reads; the script is run on it and its numbers are checked.

python -I study/test_p2_stats2.py [--keep]
"""
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_stats2 as S  # noqa: E402

RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def wjson(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def sig(x):
    return 1 / (1 + np.exp(-x))


# ------------------------------------------------------------------------------------------------ unit tests
def test_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(30):
        n = int(rng.integers(20, 400))
        y = rng.integers(0, 2, n); y[0], y[1] = 0, 1
        p = np.round(rng.random(n), int(rng.integers(1, 3)))          # many ties
        w = rng.integers(0, 4, n).astype(float); w[0] = w[1] = 1
        worst = max(worst, abs(S.AUCPrep(y, p).auc(w) - roc_auc_score(y, p, sample_weight=w)),
                    abs(S.AUCPrep(y, p).auc() - roc_auc_score(y, p)))
    check("weighted AUC with ties equals sklearn roc_auc_score(sample_weight)", worst < 1e-12, f"max |diff| {worst:.2e}")


def _fold_units(n_learners=80, n_folds=2, shift=1.5, seed=1):
    rng = np.random.default_rng(seed)
    uid = np.repeat(np.arange(n_learners), 12)
    y = rng.integers(0, 2, len(uid))
    s = (2 * y - 1) * 0.8 + rng.normal(0, 1, len(uid))
    units = []
    for k in range(n_folds):
        off = shift * k                                       # fold model k: arm 1 shifted (same ranking inside the model)
        units.append({"y": y, "p1": sig(s + off), "p2": sig(s), "uid": uid})
    return S.share_learner_index(units)


def test_within_fold_not_pooled():
    units = _fold_units()
    b = S.cluster_boot(units, 50, np.random.default_rng(0))
    y = np.concatenate([u["y"] for u in units])
    pooled = S.auc_plain(y, np.concatenate([u["p1"] for u in units])) - S.auc_plain(y, np.concatenate([u["p2"] for u in units]))
    check("estimator = AUC difference inside each fold model, then averaged (0 here)", abs(b["d"]) < 1e-12, f"d {b['d']:.2e}")
    check("pooling the fold models' predictions would give a different number", abs(pooled) > 0.01, f"pooled {pooled:.4f}")


def test_one_weight_per_learner():
    rng = np.random.default_rng(3)
    uid = np.repeat(np.arange(60), 10); y = rng.integers(0, 2, len(uid)); s = (2 * y - 1) * 0.6 + rng.normal(0, 1, len(uid))
    u = {"y": y, "p1": sig(s), "p2": sig(s + rng.normal(0, 1.0, len(uid))), "uid": uid}
    one = S.cluster_boot(S.share_learner_index([dict(u)]), 300, np.random.default_rng(7), return_draws=True)
    five = S.cluster_boot(S.share_learner_index([dict(u) for _ in range(5)]), 300, np.random.default_rng(7), return_draws=True)
    check("five identical fold models give exactly the single-model replicates (same learner weights everywhere)",
          np.allclose(one["_D"], five["_D"], atol=1e-14))
    # v1 clustering (fold x learner, predictions pooled): the same learner counted as 5 independent clusters
    g = np.concatenate([np.char.add(f"f{k}_", uid.astype(str)) for k in range(5)])
    yy, a1, a2 = np.tile(y, 5), np.tile(u["p1"], 5), np.tile(u["p2"], 5)
    ug, inv = np.unique(g, return_inverse=True); r = np.random.default_rng(7); D = []
    for _ in range(300):
        w = np.bincount(r.integers(0, len(ug), len(ug)), minlength=len(ug))[inv].astype(float)
        D.append(S.AUCPrep(yy, a1).auc(w) - S.AUCPrep(yy, a2).auc(w))
    w1 = np.subtract(*np.percentile(D, [97.5, 2.5])); w2 = five["ci"][1] - five["ci"][0]
    check("v1 fold x learner clusters give a narrower interval than learner clusters", w1 < 0.7 * w2, f"v1 {w1:.4f} vs v2 {w2:.4f}")


def test_seed_sd_and_holm():
    sd = S.seed_sd({0: [0.80, 0.808, 0.792], 1: [0.81, 0.818, 0.802], 2: [0.5]})
    check("seed SD = sqrt(mean of within-fold variances); single-seed folds ignored", abs(sd - 0.008) < 1e-12, f"{sd}")
    check("seed SD undefined without a fold of >= 2 seeds", S.seed_sd({0: [0.8], 1: [0.7]}) is None)
    h = S.holm([0.01, 0.04, None, 0.03])
    check("Holm step-down", np.allclose([h[0], h[1], h[3]], [0.03, 0.06, 0.06]) and h[2] is None, f"{h}")


def test_audit_rule():
    base = {"a_future_flip_max_dp": 0.0, "b_label_flip_max_dp": 1e-7, "c_control_share_changed": 0.9,
            "d_future_items_max_dp": 0.0, "e_truncate_max_dp": 0.0, "verdict_extended": "prefix-invariant (a-e)"}
    cases = [(base, "pass"), (dict(base, c_control_share_changed=0.0), "c_unresponsive"),
             (dict(base, c_control_share_changed=None), "c_unresponsive"), (dict(base, d_future_items_max_dp=None), "incomplete"),
             (dict(base, e_truncate_max_dp=float("nan")), "incomplete"), (dict(base, a_future_flip_max_dp=2e-6), "fail"),
             (dict(base, d_future_items_max_dp=0.3, c_control_share_changed=0.0), "fail"), ({"error": "x"}, "error"), (None, "missing")]
    ok = all(S.audit_status(c)[0] == want for c, want in cases)
    check("audit pass rule: c must respond, a/b/d/e measured and < 1e-6; stored verdict strings ignored", ok,
          str([S.audit_status(c)[0] for c, _ in cases]))
    check("fix re-runs: pass+pass=pass, fail wins, pass+error=conflict",
          S.combine_fix([("pass", []), ("pass", [])])[0] == "pass" and S.combine_fix([("pass", []), ("fail", ["d"])])[0] == "fail"
          and S.combine_fix([("pass", []), ("error", [])])[0] == "conflict")
    clean = dict(base)
    pc = [S.posctl_cell(clean, {"a_future_flip_max_dp": 1e-3, "b_label_flip_max_dp": 0.0}),
          S.posctl_cell(clean, {"a_future_flip_max_dp": 1e-8, "b_label_flip_max_dp": 0.0}),
          S.posctl_cell(dict(clean, b_label_flip_max_dp=1e-3), {"a_future_flip_max_dp": 1.0, "b_label_flip_max_dp": 1.0}),
          S.posctl_cell(dict(clean, c_control_share_changed=0.0), {"a_future_flip_max_dp": 1.0, "b_label_flip_max_dp": 1.0}),
          S.posctl_cell(clean, None)]
    check("positive-control cell: D / M / NB (clean fails b) / NB (c silent) / NA", pc == ["D", "M", "NB", "NB", "NA"], str(pc))


# ------------------------------------------------------------------------------------------------ synthetic kit
DSCFG = {"assist2009": "../data/assist2009", "assist2015": "../data/assist2015"}


def make_kit(root):
    rng = np.random.default_rng(2026)
    repo = root / "pykt-toolkit"
    wjson(repo / "configs" / "data_config.json", {ds: {"dpath": dp, "test_file": "test_sequences.csv"} for ds, dp in DSCFG.items()})
    (repo / "examples").mkdir(parents=True, exist_ok=True)
    rows_info = {}
    for ds in DSCFG:
        d = repo / "data" / ds; d.mkdir(parents=True, exist_ok=True)
        uids = np.repeat(np.arange(100, 160), 2)                      # 60 learners, 2 rows each
        lens = rng.integers(6, 14, len(uids))
        with open(d / "test_sequences.csv", "w") as fh:
            fh.write("fold,uid,questions\n")
            for u in uids:
                fh.write(f"-1,{u},1\n")
        rows_info[ds] = (uids, lens)
    kr = root / "ours" / "kt_results"; kr.mkdir(parents=True)
    R = root / "p2_results"
    truth = {}
    e_s = {"assist2009": {42: 0.0, 1: 0.008, 2: -0.008}, "assist2015": {42: 0.0, 1: 0.002, 2: -0.002}}
    for ds in DSCFG:
        for f in S.FOLDS:
            for s in S.KEEN_SEEDS:
                rep = 0.80 + 0.001 * f + e_s[ds][s]
                if ds == "assist2009":
                    nof = rep - (0.05 if s == 42 else 0.0)               # seed-42 gap big, full 3x5 gap small
                else:
                    nof = rep - 0.10
                obj = {"original": {"A_test_auc_as_reported": rep, "auc_no_future": nof, "own_label_flip_share_dp_gt_1e-4": 0.95,
                                    "own_label_flip_max_dp": 0.6},
                       "causal_se": {"A_test_auc": rep - 0.01, "auc_no_future": rep - 0.012, "own_label_flip_max_dp": 0.013}}
                name = f"keenkt_leak_{ds}" + ("" if (f == 0 and s == 42) else f"_f{f}" + ("" if s == 42 else f"_s{s}")) + ".json"
                wjson(kr / name, obj)
                truth[(ds, f, s)] = (rep, nof)
    # resolvable duplicate (same values): fold 0 seed 42 also written under its explicit name
    wjson(kr / "keenkt_leak_assist2009_f0_s42.json", json.load(open(kr / "keenkt_leak_assist2009.json")))

    def arm(ds, strength, noise_seed):
        uids, lens = rows_info[ds]; r = np.random.default_rng(noise_seed)
        row = np.concatenate([np.full(l, i) for i, l in enumerate(lens)]); pos = np.concatenate([np.arange(1, l + 1) for l in lens])
        yr = np.random.default_rng(99 if ds == "assist2009" else 98)
        y = yr.integers(0, 2, len(row))
        p = sig((2 * y - 1) * strength + r.normal(0, 1, len(row)))
        return {"row": row, "pos": pos, "y": y, "p": p}

    def npz(path, arms):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f"{a}__{k}": v for a, d in arms.items() for k, v in d.items()})

    K = R / "keenkt"
    for ds in DSCFG:
        for f in S.FOLDS:
            # 0021: seed-42 re-runs with predictions (original + gate-only causal)
            stem = f"keenkt_{ds}_f{f}_s42_inclusive_lr0.0001_d256_b64"
            rep, nof = truth[(ds, f, 42)]
            wjson(K / f"{stem}.json", {"original": {"A_test_auc_as_reported": rep, "auc_no_future": nof}, "causal_se": {"A_test_auc": rep - 0.01}})
            sA = 1.2; sB = 1.2 if ds == "assist2009" else 0.2
            A_ = arm(ds, sA, 1000 + f); B_ = dict(A_); B_["p"] = sig((2 * A_["y"] - 1) * sB + np.random.default_rng(2000 + f).normal(0, 1, len(A_["y"])))
            if ds == "assist2009":
                B_["p"] = np.clip(A_["p"] + np.random.default_rng(3000 + f).normal(0, 0.01, len(A_["p"])), 1e-6, 1 - 1e-6)
            Bt = {k: v[:-3] for k, v in B_.items()}                   # B skips the last 3 positions (alignment check)
            npz(K / f"{stem}_pred.npz", {"A_original": A_, "B_original": Bt, "A_causal": arm(ds, 1.0, 4000 + f), "B_causal": arm(ds, 1.0, 4500 + f)})
            # 0022 / 0026: fully causal (gate + zero_pad), kt16 budget, 3 seeds
            for s in S.KEEN_SEEDS:
                stem = f"keenkt_{ds}_f{f}_s{s}_inclusive_zp_lr0.0001_d256_b64"
                flip = 1e-3 if (ds == "assist2015" and f == 4 and s == 2) else 0.0
                wjson(K / f"{stem}.json", {"causal_se": {"A_test_auc": 0.78 + 0.002 * s / 42, "auc_no_future": 0.779, "own_label_flip_max_dp": flip}})
                npz(K / f"{stem}_pred.npz", {"A_causal": arm(ds, 1.0, 5000 + 10 * f + s), "B_causal": arm(ds, 1.0, 5500 + 10 * f + s)})
            # P2-05: stage 1 (fold 0, seed 42, 3 lr) and stage 2 (lr 0.001)
            for v in ("original", "causal"):
                for lr in (S.KEEN_STAGE1_LR if f == 0 else ("0.001",)):
                    for s in ((42,) if lr != "0.001" else S.KEEN_SEEDS):
                        if f == 0 and lr != "0.001" and s != 42:
                            continue
                        stem = f"keenkt_{ds}_f{f}_s{s}_inclusive_zp_lr{lr}_d128_b128_paperbudget_{v}"
                        blk = "original" if v == "original" else "causal_se"
                        key = "A_test_auc_as_reported" if v == "original" else "A_test_auc"
                        wjson(K / f"{stem}.json", {blk: {"valid_auc": 0.8 + (0.01 if lr == "0.001" else 0.0), key: 0.82 if v == "original" else 0.80,
                                                         "auc_no_future": 0.79, "own_label_flip_max_dp": 0.5 if v == "original" else 0.0}})
                        a = "A_original" if v == "original" else "A_causal"
                        npz(K / f"{stem}_pred.npz", {a: arm(ds, 1.4 if v == "original" else 1.0, 6000 + 100 * f + s + (7 if v == "causal" else 0))})
    wjson(K / "p2_05_selection.json", {f"{ds}|{v}": {"lr": "0.001", "valid_auc": 0.81} for ds in DSCFG for v in ("original", "causal")})
    (K / "keenkt_assist2009_weird_name.json").write_text("{}")          # unrecognised name
    (R / "p2_stats.json").write_text("VOID - must never be opened")      # v1 output (void)
    (R / "p2_stats.md").write_text("VOID")
    # FINER: seed 1 in ours_results/finer, seeds 2, 3 in p2_results/finer_seeds; one missing; one unresolved duplicate
    for ds in S.FINER_DS:
        for v in S.FINER_VERSIONS:
            for f in S.FOLDS:
                for s in S.FINER_SEEDS:
                    base = {"official": 0.70, "fixed": 0.66, "fixed_oof": 0.60}[v] + 0.002 * f + 0.003 * (s - 2)
                    vv, oof = (v[:-4], "_oof") if v.endswith("_oof") else (v, "")
                    obj = {"dataset": ds, "fold": f, "variant": vv + ("+oof" if oof else ""), "test_auc": base}
                    if s == 1:
                        wjson(root / "ours_results" / "finer" / f"finer_{ds}_{vv}{oof}_f{f}.json", obj)
                    else:
                        if (ds, v, f, s) == ("assist2009", "fixed", 4, 3):
                            continue                                                    # missing cell
                        wjson(R / "finer_seeds" / f"finer_{ds}_{vv}{oof}_f{f}_s{s}.json", obj)
    wjson(R / "finer_seeds" / "finer_assist2017_official_f0_s1.json", {"dataset": "assist2017", "fold": 0, "variant": "official", "test_auc": 0.9})
    # DenoiseKT: seed A predictions, seeds 1, 2 in results_seed (with a QIKT line in the same file: must not count)
    for ds, (lr, do) in S.DN_CFG.items():
        for f in S.FOLDS:
            r = np.random.default_rng(700 + f); y = r.integers(0, 2, 400); p = sig((2 * y - 1) * 0.9 + r.normal(0, 1, 400))
            pp = root / "ours_results" / "pykt_preds" / f"{ds}_denoisekt_f{f}__lr{lr}_do{do}.npy"; pp.parent.mkdir(parents=True, exist_ok=True)
            np.save(pp, np.vstack([np.zeros(400), np.arange(400), p, y]))
        for s in (1, 2):
            d = root / "results_seed" / f"s{s}_lr{lr}_do{do}"; d.mkdir(parents=True, exist_ok=True)
            with open(d / "results.jsonl", "a") as fh:
                for f in S.FOLDS:
                    fh.write(json.dumps({"dataset": ds, "model": "denoisekt", "fold": f, "rc": 0, "testauc": 0.78, "window_testauc": 0.785}) + "\n")
                fh.write(json.dumps({"dataset": ds, "model": "qikt", "fold": 0, "rc": 0, "testauc": 0.10}) + "\n")
                fh.write(json.dumps({"dataset": ds, "model": "denoisekt", "fold": 0, "error": "train rc 1"}) + "\n")
    np.save(root / "ours_results" / "pykt_preds" / "assist2009_denoisekt_f0__lr1e-05_do0.3.npy", np.zeros((4, 3)))   # tuning grid
    # baselines (P2-08 / N2.3) incl. one unresolved duplicate
    with open(root / "baselines_cluster.jsonl", "w") as fh:
        for ds in ("assist2009", "nips_task34", "ednet", "assist2015"):
            for mdl in ("akt", "simplekt", "qikt", "dtransformer", "sparsekt"):
                for f in S.FOLDS:
                    fh.write(json.dumps({"dataset": ds, "model": mdl, "fold": f, "rc": 0, "testauc": 0.85, "oriauclate_mean": 0.78}) + "\n")
        fh.write(json.dumps({"dataset": "assist2009", "model": "akt", "fold": 3, "rc": 0, "testauc": 0.60, "oriauclate_mean": 0.55}) + "\n")
    for s in (1, 2):
        d = root / "results_seed" / f"s{s}_pykt_default"; d.mkdir(parents=True, exist_ok=True)
        with open(d / "results.jsonl", "w") as fh:
            for mdl in ("akt", "simplekt"):
                for f in S.FOLDS:
                    fh.write(json.dumps({"dataset": "assist2015", "model": mdl, "fold": f, "rc": 0, "testauc": 0.72 + 0.001 * s}) + "\n")
    # kcmask, P2-11, leap, kt17 audit
    for f in S.FOLDS:
        wjson(R / "kcmask" / f"assist2009_akt_f{f}.json", {"dataset": "assist2009", "model": "akt", "fold": f, "auc_first": 0.77, "auc_repeat": 0.99, "share_repeat": 0.15})
        for ds in S.P211_DS:
            for mdl in S.P211_MODELS:
                for s in (0, 1, 2):
                    wjson(root / "ours_results" / "gt" / f"plugin_{ds}_{mdl}_none{'' if s == 0 else f'_s{s}'}_f{f}.json", {"test": {"auc": 0.80 + 0.001 * s}})
        wjson(root / "ours_results" / "gt" / f"plugin_assist2009_akt_none_s1_f{f}.json", {"test": {"auc": 0.5}})   # a companion study file: gated
        wjson(R / "leap_recon" / f"plugin_assist2009_leap_akt_none_f{f}.json", {"test": {"auc": 0.83}})
    wjson(root / "ours_results" / "audit_kt17" / "audit_assist2009_akt_f0.json",
          [{"tag": "random_init", "rows": 30, "a_future_flip": 0.0, "b_label_flip": 0.0, "c_control_share_changed": 1.0, "d_future_questions": 0.0, "e_truncate_future": 0.0},
           {"tag": "trained", "rows": 30, "a_future_flip": 0.0, "b_label_flip": 0.0, "c_control_share_changed": 0.0, "d_future_questions": 0.0, "e_truncate_future": 0.0}])
    # audits
    ok = {"rows": 16, "repeat_same_input_max_dp": 0.0, "a_future_flip_max_dp": 0.0, "b_label_flip_max_dp": 0.0, "c_control_share_changed": 0.8,
          "d_future_items_max_dp": 0.0, "e_truncate_max_dp": 0.0, "f_verdict": "batch-invariant", "verdict": "causal", "verdict_extended": "prefix-invariant (a-e)"}
    for ds in S.AUD_DS:
        main = {"akt": ok, "simplekt": ok, "atkt": dict(ok, a_future_flip_max_dp=0.2, b_label_flip_max_dp=0.1),
                "skvmn": dict(ok, d_future_items_max_dp=0.05, e_truncate_max_dp=0.04), "kqn": dict(ok, c_control_share_changed=0.0),
                "gkt": dict(ok, d_future_items_max_dp=None), "denoisekt": {"error": "IndexError: boom"}, "hcgkt": {"error": "FileNotFoundError"},
                "dimkt": {"error": "KeyError"}, "cgmkt": {"error": "FileNotFoundError"}}
        wjson(R / "audit_kt19b" / ds / f"audit_{ds}.json", main)
        wjson(R / "audit_kt19b_p209" / ds / f"audit_{ds}.json", {"hcgkt": ok, "dimkt": ok})
        wjson(R / "audit_kt19b_que" / ds / f"audit_{ds}.json", {"denoisekt": ok, "qdkt": ok, "qikt": ok, "iekt": ok, "dimkt": {"error": "x"}})
        wjson(R / "audit_kt19b_cgmkt" / ds / f"audit_{ds}.json", {"cgmkt": ok})
        wjson(R / "audit_kt19b_len100" / ds / f"audit_{ds}.json", {"akt": ok, "skvmn": dict(ok, d_future_items_max_dp=0.05)})
        wjson(R / "audit_skvmn_len100" / ds / f"audit_{ds}.json", {"skvmn": dict(ok, e_truncate_max_dp=0.03), "dkvmn": ok})
    for ds in ("assist2017", "algebra2005"):
        wjson(R / "audit_skvmn" / ds / f"audit_{ds}.json", {"skvmn": dict(ok, d_future_items_max_dp=0.05), "dkvmn": ok, "deep_irt": ok})
    # positive controls
    for ds in S.AUD_DS:
        pcm, pcq = {}, {}
        for bb in S.POSCTL_BACKBONES:
            inj = {}
            for k in S.POSCTL_KINDS:
                for e in S.POSCTL_EPS:
                    epsv = float(e)
                    det = k != "table_side" and (epsv >= 1e-4 or k == "off_by_one")
                    if k == "one_step_ahead" and bb == "akt" and e == "0.0001" and ds == "nips_task34":
                        det = False
                    inj[f"{k}@{e}"] = {"detected": det, "a_future_flip_max_dp": 1e-2 if det else 1e-8, "b_label_flip_max_dp": 0.0}
            rec = {"clean": ok, "injected": inj}
            if bb in ("iekt", "qikt"):
                pcm[bb] = {"error": "RuntimeError: 3-d cseqs"}; pcq[bb] = rec
            else:
                pcm[bb] = rec
        wjson(R / "posctl_kt19b" / ds / f"positive_controls_{ds}.json", pcm)
        wjson(R / "posctl_kt19b_que" / ds / f"positive_controls_{ds}.json", pcq)
    wjson(root / "ours" / "kt_results" / "audit_posctl" / "positive_controls_assist2009.json", {"old": "kt19"})
    return truth


def test_end_to_end(root):
    truth = make_kit(root)
    out = root / "out_ledger"
    S.main(["--kit", str(root), "--ledger_only", "--out", str(out)])
    led = json.load(open(out / "ledger.json", encoding="utf-8"))
    check("ledger-only mode opens no result file", len(S.OPENED) == 0, f"{len(S.OPENED)} opened")
    check("ledger: duplicate key found (kt16 fold 0 seed 42 under two names)",
          any("assist2009 | keenkt | original | kt16 | 0 | 42" in k for k in led["duplicates"]), str(list(led["duplicates"])[:3]))
    check("ledger: missing FINER cell found", any("assist2009 | finer | fixed | kt18 | 4 | 3" in x for v in led["missing"].values() for x in v))
    check("ledger: unrecognised name listed", any("weird_name" in u for u in led["unrecognised"]))
    check("ledger: v1 outputs listed as void", len(led["void"]) == 2)
    check("ledger: a companion study seed file gated, not used", led["by_role"].get("companion_gated", 0) == 5)
    check("ledger: P2-05 lr inferred from names", led["p2_05_selection"].get("assist2009|original") == "0.001", str(led["p2_05_selection"]))

    out2 = root / "out_full"
    S.main(["--kit", str(root), "--B", "300", "--out", str(out2)])
    R = json.load(open(out2 / "p2_stats2.json", encoding="utf-8"))
    led2 = json.load(open(out2 / "ledger.json", encoding="utf-8"))
    check("void v1 outputs never opened", not any(o.endswith("p2_stats.json") or o.endswith("p2_stats.md") for o in R["opened_files"]))
    k1 = {r["dataset"]: r for r in R["tables"]["K1_keenkt_reported_vs_nofuture"]}
    kb = {r["dataset"]: r for r in R["tables"]["K1_bootstrap"]}
    want_gap = np.mean([truth[("assist2009", f, s)][0] - truth[("assist2009", f, s)][1] for f in S.FOLDS for s in S.KEEN_SEEDS])
    check("K1 gap uses the full 3 x 5 grid (not seed 42)", abs(k1["assist2009"]["gap_full"] - want_gap) < 1e-12 and abs(want_gap - 0.05 / 3) < 1e-12,
          f"{k1['assist2009']['gap_full']:.5f}")
    check("K1 seed SD = pooled within-fold SD of the reported AUC", abs(k1["assist2009"]["seed_sd_reported"] - 0.008) < 1e-9)
    check("K1 AS2009: seed-42 gap > 3 SD but full gap is not -> criterion not met",
          k1["assist2009"]["verdict"] == "criterion not met" and not k1["assist2009"]["criterion_gap_gt_3sd"], k1["assist2009"]["verdict"])
    check("K1 AS2015: both halves met -> reads its own future", k1["assist2015"]["verdict"].startswith("reads its own future"),
          f"{k1['assist2015']['verdict']}; CI {kb['assist2015']['boot']['ci']}")
    check("K1 bootstrap over 5 fold models, B positions aligned (3 dropped per fold)",
          kb["assist2015"]["boot"]["n_units"] == 5 and all(c["positions_dropped_A_B"] == [3, 0] for c in kb["assist2015"]["consistency_0021_vs_kt16"]))
    check("K1 Holm over the two datasets", all(r["p_holm"] is not None for r in R["tables"]["K1_bootstrap"]))
    k2 = {r["dataset"]: r for r in R["tables"]["K2_kt16_original_vs_fully_causal"]}
    check("K2 counts runs with own-label flip < 1e-6 (14 of 15 on AS2015)",
          k2["assist2015"]["own_label_flip_max_dp_runs_below_1e-6"] == 14 and k2["assist2015"]["own_label_flip_runs"] == 15)
    check("K2 bootstrap pairs 0021 original with 0022 causal, seed 42 x 5 folds", k2["assist2009"]["boot"]["n_units"] == 5)
    k3 = {r["dataset"]: r for r in R["tables"]["K3_p2_05_paper_budget"]}
    check("K3 uses all 15 (fold, seed) model pairs at the selected lr", k3["assist2009"]["boot"] and k3["assist2009"]["boot"]["n_units"] == 15
          and k3["assist2009"]["n_original"] == 15 and k3["assist2009"]["lr_original"] == "0.001")
    fin = {r["dataset"]: r for r in R["tables"]["finer"]}
    check("FINER: seeds 1-3 combined per (fold, seed), 15 runs on AS2017", fin["assist2017"]["fixed"]["n"] == 15)
    check("FINER: missing seed shows (14 runs) and the unresolved duplicate is excluded",
          fin["assist2009"]["fixed"]["n"] == 14 and fin["assist2017"]["official"]["n"] == 14
          and any("duplicate unresolved" in x for x in fin["assist2017"]["flags"]))
    check("FINER rule: incomplete grid gives no verdict", any("pending (incomplete)" in n for n in R["notes"]), str(R["notes"]))
    dn = {r["dataset"]: r for r in R["tables"]["denoisekt"]}
    check("DenoiseKT: model key enforced (QIKT line and failed line in the same file ignored), 15 runs",
          dn["assist2009"]["plain"]["n"] == 15 and dn["assist2009"]["plain"]["mean"] > 0.5)
    check("DenoiseKT: primary metric not designated without the P2M7 choice", dn["assist2009"]["primary"].startswith("not designated"))
    rg = R["tables"]["repro_gap"]
    check("N2.3: no RobustKT row", not any(r["baseline"] == "robustkt" for r in rg))
    akt09 = next(r for r in rg if r["dataset"] == "assist2009" and r["baseline"] == "akt" and "KeenKT" in r["paper"])
    check("baselines: unresolved duplicate -> no value", akt09["ours_baseline"] is None and any("duplicate unresolved" in p for p in akt09["problems"]))
    am = R["tables"]["audit_main"]["per_model"]
    st = lambda m, ds="assist2009": am[m][ds]["status"]
    check("audit: akt pass, atkt fail, skvmn fail d,e", st("akt") == "pass" and st("atkt") == "fail" and am["skvmn"]["assist2009"]["detail"] == ["d", "e"])
    check("audit: c silent -> not pass even though the file says prefix-invariant", st("kqn") == "c_unresponsive")
    check("audit: missing (d) -> incomplete", st("gkt") == "incomplete")
    check("audit: fix re-runs supersede the main run's errors", st("denoisekt") == "pass" and st("hcgkt") == "pass" and st("cgmkt") == "pass")
    check("audit: DIMKT pass in p209 + error in que -> conflict, not pass", st("dimkt") == "conflict")
    check("audit: models never run are 'missing'", st("dkt") == "missing")
    cnt = R["tables"]["audit_main"]["counts"]["assist2009"]
    check("audit: pass count recomputed (akt, simplekt, denoisekt, hcgkt, cgmkt, qdkt, qikt, iekt = 8)", cnt.get("pass") == 8, str(cnt))
    k17 = R["tables"]["audit_kt17"]
    check("kt17 audit: same rule (trained model with silent c is not a pass)",
          [x["status"] for x in k17] == ["pass", "c_unresponsive"], str([x["status"] for x in k17]))
    pc = R["tables"]["positive_controls"]
    check("positive controls: IEKT / QIKT taken from the que re-run", pc["matrix"]["assist2009"]["qikt"]["source"] == "posctl_kt19b_que"
          and pc["matrix"]["assist2009"]["qikt"]["cells"]["label_in_input@1"] == "D")
    sm = pc["summary"]
    check("positive controls: label_in_input detectable (48/48)", sm["label_in_input"]["label"] == "detectable" and sm["label_in_input"]["of"] == 48)
    check("positive controls: one missed cell reported", sm["one_step_ahead"]["label"] == "missed combinations"
          and sm["one_step_ahead"]["missed"] == ["nips_task34/akt@0.0001"], str(sm["one_step_ahead"]["missed"]))
    check("positive controls: table_side is the blind spot (0/48)", sm["table_side"]["detected"] == 0)
    check("positive controls: 1e-6 column descriptive (off_by_one 16/16, others 0)",
          sm["off_by_one"]["detected_at_1e-6"] == 16 and sm["label_in_input"]["detected_at_1e-6"] == 0)
    p211 = {(r["dataset"], r["model"]): r for r in R["tables"]["p2_11_seeds"]}
    check("P2-11: 15 runs per model; a companion study seed files not read", p211[("bridge2algebra2006", "akt")]["n"] == 15
          and ("assist2009", "akt") not in p211 and p211[("assist2015", "akt")]["n"] == 15)
    check("ledger in full mode: per-model audit rows added", led2["by_role"].get("audit_record", 0) > 10)
    check("markdown written", (out2 / "p2_stats2.md").stat().st_size > 2000 and (out2 / "ledger.md").exists())


def main():
    keep = "--keep" in sys.argv
    for t in (test_auc_matches_sklearn, test_within_fold_not_pooled, test_one_weight_per_learner, test_seed_sd_and_holm, test_audit_rule):
        try:
            t()
        except Exception:
            traceback.print_exc(); check(t.__name__ + " raised", False)
    root = Path(tempfile.mkdtemp(prefix="p2s2_fixture_"))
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
    print(f"\nP2_STATS2_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
