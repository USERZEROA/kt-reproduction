"""Fixtures of study/p2_stats_ac.py (1E-AC-4, 1E-AC-5, 1E-AC-6), synthetic data only, CPU:
  * the acceptance cases written in addendum 1e part 2: AC-4 fixture 1 (30 synthetic runs, A = 70 + 0.5 (A - B) + noise,
    published value inside [min, max] -> clause (a)) and fixture 2 (every A >= 90, published 82.14 -> clause (b));
    AC-5 (identical folds; KC 70, 75, 80, 85 against question level 85, 80, 75, 70 -> [-15, +15]; question level 70, 75, 80,
    85 -> [0, 0]; the marginal ranges are [70, 85] in both); AC-6 (a constructed nine-combination case with a known
    min / max that spans 0, one that does not, and an incomplete grid);
  * the best / stop epoch rule of kt16d (stop < epochs -> best = stop - patience; stop = epochs -> a range);
  * end to end on a fake kit built with the frozen test_p2_stats3 helpers: names-only opens no result file for any group;
    unrecognised names (exit 3) and missing cells (exit 5) stop before anything is opened; ac6 gives four items of nine
    combinations whose mean equals the frozen p2_stats3 --group keen_akt point estimate (identity of the reused frozen
    alignment) and leaks none of the frozen tables; ac4 reads 15 first runs per dataset, lists the frozen labels, and
    with an RS view manifest adds the rerun twins (a twin without auc_no_future gets "未存"); a missing view stops;
    ac5 gives the ranges of the synthetic kcmask files; stdout carries counts only (1E-0-4); a non-frozen p2_stats2 / 3
    MD5 is refused (exit 4).
python -I study/tests_1f/test_p2_stats_ac.py
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2))
sys.argv = [sys.argv[0], "--B", "40"]
import p2_stats2 as S2  # noqa: E402
import p2_stats3 as S3  # noqa: E402
import test_p2_stats3 as T3  # noqa: E402
import p2_stats_ac as X  # noqa: E402

RES = []


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def run(argv):
    buf = io.StringIO()
    S2.OPENED.clear()
    with contextlib.redirect_stdout(buf):
        rc = X.main(argv)
    return rc, buf.getvalue(), sorted(set(S2.OPENED))


def counts_only(out):
    return all(l.startswith("[ac") or l.startswith("[g5r]") or l.startswith("P2_STATS_AC_DONE") for l in out.strip().splitlines())


# ------------------------------------------------------------------------------------------------ core
def core():
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 10, 30); A = 70 + 0.5 * x + rng.normal(0, 0.5, 30)
    rows = [{"A": float(a), "A_minus_B": float(d)} for a, d in zip(A, x)]
    st = X.ac4_stats(rows, float(np.median(A)), 2000, S2.rng_for(2027, "V2run|fixture1"))
    check("AC-4 fixture 1: 30 runs, A = 70 + 0.5 (A - B) + noise, published inside [min, max] -> rho > 0, interval > 0, clause (a)",
          st["clause"] == "a" and st["rho"] > 0 and st["rho_ci"][0] > 0 and st["published_in_range"] and st["runs_with_A_and_B"] == 30, json.dumps(st)[:300])
    A2 = rng.uniform(90, 95, 30)
    rows2 = [{"A": float(a), "A_minus_B": float(d)} for a, d in zip(A2, x)]
    st2 = X.ac4_stats(rows2, 82.14, 2000, S2.rng_for(2027, "V2run|fixture2"))
    check("AC-4 fixture 2: every A >= 90, published 82.14 -> outside [min, max], clause (b)", st2["clause"] == "b" and not st2["published_in_range"])
    rows3 = [{"A": float(a), "A_minus_B": float(-d)} for a, d in zip(A, x)]
    st3 = X.ac4_stats(rows3, float(np.median(A)), 2000, S2.rng_for(2027, "V2run|fixture3"))
    check("AC-4: published inside but rho < 0 -> clause (c)", st3["clause"] == "c")
    rows4 = [{"A": 80.0, "A_minus_B": "未存"}, {"A": 82.0, "A_minus_B": "未存"}]
    st4 = X.ac4_stats(rows4, 81.0, 200, S2.rng_for(2027, "V2run|fixture4"))
    check("AC-4: runs without A - B enter (1) only; rho undefined -> clause (c)", st4["runs_with_A"] == 2 and st4["runs_with_A_and_B"] == 0 and st4["clause"] == "c")
    check("kt16d best / stop epoch: stop 25 of 200, patience 10 -> best 15; stop 200 -> [190, 200]; no monitor -> None",
          X.best_stop({"train_monitor": [{}] * 25}, {"epochs": 200, "patience": 10}) == (15, 25)
          and X.best_stop({"train_monitor": [{}] * 200}, {"epochs": 200, "patience": 10}) == ([190, 200], 200)
          and X.best_stop({"train_monitor": []}, {"epochs": 200, "patience": 10}) == (None, None))
    kc = dict(zip(X.AC5_MODELS, (70, 75, 80, 85)))
    for qv, want in (((85, 80, 75, 70), [-15, 15]), ((70, 75, 80, 85), [0, 0])):
        q = dict(zip(X.AC5_MODELS, qv))
        tab = {m: {f: (kc[m], kc[m] - 1, q[m]) for f in X.FOLDS} for m in X.AC5_MODELS}
        r = X.ac5_ranges(tab)
        mg = r["marginal_ranges (not differenced)"]
        check(f"AC-5: identical folds, KC (70..85) vs question {qv} -> {want}; marginal ranges [70, 85] for both columns",
              np.allclose(r["range_all_kc_minus_question"]["range"], want) and mg["mean_all_kc"] == [70, 85] and mg["mean_question"] == [70, 85],
              json.dumps(r["range_all_kc_minus_question"]))
    r = X.ac5_ranges({m: {f: (kc[m], kc[m] - 1, 70) for f in X.FOLDS} for m in X.AC5_MODELS})
    check("AC-5: endpoint models named; scoring-dedup range from its own column", r["range_all_kc_minus_question"]["endpoint_models"] == ["akt", "dtransformer"]
          and np.allclose(r["range_scoring_dedup_minus_question"]["range"], [-1, 14]))
    r = X.ac5_ranges({m: {f: (70, 69, 70) for f in X.FOLDS if not (m == "akt" and f == 4)} for m in X.AC5_MODELS})
    check("AC-5: a missing fold -> 未完成, no range", r["status"].startswith("未完成") and "range_all_kc_minus_question" not in r)

    class P:
        def __init__(self, v):
            self.v = v

        def auc(self):
            return self.v
    ek = {42: 0.02, 1: 0.0, 2: -0.01}; ea = {"3407": 0.0, "1": 0.015, "2": -0.005}
    arm = [{"fold": f, "seed": s, "prep": P(0.80 + 0.001 * f + ek[s])} for f in X.FOLDS for s in (42, 1, 2)]
    akt = [{"fold": f, "seed": s, "prep": P(0.80 + 0.001 * f + ea[s])} for f in X.FOLDS for s in ("3407", "1", "2")]
    c = X.ac6_combos(arm, akt)
    check("AC-6: nine combinations, min = -0.025, max = +0.025, spans 0 -> mark", c["n_complete"] == 9 and abs(c["min"] + 0.025) < 1e-12
          and abs(c["max"] - 0.025) < 1e-12 and c["spans_0"] and c["mark"].startswith("跨 0"), json.dumps({k: c[k] for k in ("min", "max", "mark")}))
    arm2 = [dict(u, prep=P(u["prep"].v + 0.05)) for u in arm]
    c2 = X.ac6_combos(arm2, akt)
    check("AC-6: all nine > 0 -> no mark; mean of nine = mean(arm) - mean(akt)", not c2["spans_0"] and c2["mark"] == "不跨 0"
          and abs(c2["mean_of_nine"] - (np.mean([u["prep"].v for u in arm2]) - np.mean([u["prep"].v for u in akt]))) < 1e-12)
    ek0 = {42: 0.02, 1: 0.01, 2: 0.0}; ea0 = {"3407": 0.0, "1": 0.0, "2": 0.0}
    arm0 = [{"fold": f, "seed": s, "prep": P(0.80 + 0.001 * f + ek0[s])} for f in X.FOLDS for s in (42, 1, 2)]
    akt0 = [{"fold": f, "seed": s, "prep": P(0.80 + 0.001 * f + ea0[s])} for f in X.FOLDS for s in ("3407", "1", "2")]
    c0 = X.ac6_combos(arm0, akt0)
    check("AC-6 boundary (1E-G5-8: min < 0 < max, strict): min = 0 exactly, max = +0.02 -> not marked",
          c0["min"] == 0.0 and abs(c0["max"] - 0.02) < 1e-12 and not c0["spans_0"] and c0["mark"] == "不跨 0", json.dumps({k: c0[k] for k in ("min", "max", "mark")}))
    c0b = X.ac6_combos([dict(u, prep=P(u["prep"].v - 0.02)) for u in arm0], akt0)
    check("AC-6 boundary: max = 0 exactly, min = -0.02 -> not marked", c0b["max"] == 0.0 and not c0b["spans_0"])
    pm = {m: {"all_kc_minus_question": v, "scoring_dedup_minus_question": v} for m, v in zip(X.AC5_MODELS, (0.10, 0.10005, 0.12, 0.15))}
    rr = {"status": "完整", "per_model": pm, "range_all_kc_minus_question": {"range": [0.10, 0.15], "endpoint_models": ["akt", "dtransformer"]},
          "range_scoring_dedup_minus_question": {"range": [0.10, 0.15], "endpoint_models": ["akt", "dtransformer"]}}
    mk = X.ac5_rounding_marks(rr, {m: {f: ("record (4 dp)" if m == "simplekt" else "recomputed (unrounded)") for f in X.FOLDS} for m in X.AC5_MODELS})
    mk2 = X.ac5_rounding_marks(rr, {m: {f: "recomputed (unrounded)" for f in X.FOLDS} for m in X.AC5_MODELS})
    check("AC-5 rounding marks: a 4-decimal model within 1e-4 of the low endpoint -> 舍入内不可分 (low tie simplekt); all unrounded -> no mark",
          mk["models_with_4dp_question_level"] == ["simplekt"] and mk["range_all_kc_minus_question"]["endpoint_ties_within_rounding"]["low"] == ["simplekt"]
          and mk["range_all_kc_minus_question"]["mark"] == "舍入内不可分" and mk2["models_with_4dp_question_level"] == []
          and "range_all_kc_minus_question" not in mk2, json.dumps(mk, ensure_ascii=False)[:300])
    ga = {(f, s): v for f in X.FOLDS for s, v in zip(("A", "1", "2"), (1.0, 1.0, 0.5))}
    gb = {(f, s): v for f in X.FOLDS for s, v in zip(("default", "1", "2"), (1.0, 0.5, 0.5))}
    g = X.seed_combo_range(ga, gb, ("A", "1", "2"), ("default", "1", "2"))
    check("1E-G5-8 fixture (round 29): mean of the nine = +1/6, range -1/2 to +1/2, the mark shown (min < 0 < max)",
          g["n_complete"] == 9 and abs(g["mean_of_combinations"] - 1 / 6) < 1e-12 and g["min"] == -0.5 and g["max"] == 0.5 and g["spans_0"]
          and g["mark"].startswith("跨 0") and "方向取决于种子配对" in g["mark"], json.dumps({k: g[k] for k in ("min", "max", "mark")}, ensure_ascii=False))
    g0 = X.seed_combo_range(ga, {k: 1.0 for k in gb}, ("A", "1", "2"), ("default", "1", "2"))
    check("1E-G5-8 boundary: max = 0 exactly -> not marked", g0["max"] == 0.0 and not g0["spans_0"] and g0["mark"] == "不跨 0")
    c3 = X.ac6_combos([u for u in arm if not (u["fold"] == 3 and u["seed"] == 1)], akt)
    check("AC-6: a missing (fold, seed) cell -> its three combinations incomplete, no range", c3["n_complete"] == 6 and c3["min"] is None)


# ------------------------------------------------------------------------------------------------ end to end
def ac5_files(root, kc_vals, q_vals, skip=()):
    D = root / "p2_results" / "kcmask"
    for i, m in enumerate(X.AC5_MODELS):
        for f in X.FOLDS:
            if (m, f) in skip:
                continue
            a = kc_vals[i] + 0.001 * f
            T3.wjson(D / f"ednet_{m}_f{f}.json", {"run": f"ednet_{m}_f{f}", "dataset": "ednet", "model": m, "fold": f, "recorded_testauc": a,
                                                  "auc_all": a, "auc_first": a - 0.01, "auc_repeat": a + 0.05, "share_repeat": 0.3,
                                                  "question_level_late_mean": q_vals[i] + 0.001 * f})
    T3.wjson(D / "assist2009_akt_f0.json", {"dataset": "assist2009"}); np.save(D / "ednet_akt_f0.npy", np.zeros((5, 3)))


def end_to_end():
    root = Path(tempfile.mkdtemp(prefix="p2ac_"))
    try:
        kc, que = T3.make_data(root); T3.make_keen(root, kc); T3.make_akt(root, kc)
        ac5_files(root, (0.70, 0.75, 0.80, 0.85), (0.85, 0.80, 0.75, 0.70))
        o = lambda g: ["--kit", str(root), "--out", str(root / "o" / g), "--B", "200"]
        for g in ("ac4", "ac5", "ac6"):
            rc, out, op = run(["--group", g] + o(g) + ["--names_only"])
            check(f"{g} names-only: exit 0, no result file opened, counts-only stdout", rc == 0 and not op and counts_only(out), f"rc {rc} {op[:3]}")
        # frozen readings of g1r and keen_akt (the identity reference and the 'already read' precondition)
        with contextlib.redirect_stdout(io.StringIO()):
            S2.OPENED.clear(); S3.main(["--group", "g1r", "--kit", str(root), "--B", "40"])
            S2.OPENED.clear(); S3.main(["--group", "keen_akt", "--kit", str(root), "--B", "40"])
        fr = json.load(open(root / "p2_results" / "p2_stats3" / "keen_akt" / "result.json", encoding="utf-8"))["tables"]["keen_vs_akt"]
        bf0 = S3.boot_fold
        rc, out, op = run(["--group", "ac6"] + o("ac6"))
        r = json.load(open(root / "o" / "ac6" / "result.json", encoding="utf-8")); T = r["tables"]
        rows = T["seed_combination_ranges (1E-AC-6)"]
        fd = {(x["dataset"], k): x[f"boot_{k}_minus_akt"]["d"] for x in fr for k in ("original", "causal")}
        ident = all(abs(x["mean_of_nine"] - fd[(x["dataset"], "original" if x["version"] == "original" else "causal")]) < 1e-12 for x in rows)
        check("ac6: four items x nine complete combinations; mean of nine = frozen keen_akt point estimate (1e-12)",
              rc == 0 and len(rows) == 4 and all(x["n_complete"] == 9 for x in rows) and ident, json.dumps([x.get("mean_of_nine_minus_frozen") for x in rows]))
        check("ac6: frozen tables not leaked (no keen_vs_akt / labels recomputed), boot_fold restored, counts-only stdout",
              "keen_vs_akt" not in T and S3.boot_fold is bf0 and counts_only(out) and "P2_STATS_AC_DONE ac6" in out)
        names = []; orig_rng = S2.rng_for
        S2.rng_for = lambda seed, name: (names.append((seed, name)), orig_rng(seed, name))[1]
        try:
            rc, out, op = run(["--group", "ac4"] + o("ac4"))
        finally:
            S2.rng_for = orig_rng
        check("ac4: run-resampling substreams V2run|assist2009 and V2run|assist2015 with seed 2027",
              (2027, "V2run|assist2009") in names and (2027, "V2run|assist2015") in names, str(sorted(set(n for _, n in names)))[:200])
        r = json.load(open(root / "o" / "ac4" / "result.json", encoding="utf-8")); T = r["tables"]
        pd_ = {x["dataset"]: x for x in T["per_dataset"]}
        check("ac4 without the view: 15 first runs per dataset, 0 reruns, 45 gain differences (5 folds x 9 seed combinations), clause in "
              "(a, b, c); frozen labels listed",
              rc == 0 and all(pd_[d]["runs_first"] == 15 and pd_[d]["runs_rerun"] == 0 and pd_[d]["gain_cells (3)"]["n"] == 45
                              and len({(c["fold"], c["keenkt_seed"], c["akt_seed"]) for c in pd_[d]["gain_cells (3)"]["cells"]}) == 45
                              and pd_[d]["clause"] in "abc" for d in ("assist2009", "assist2015"))
              and isinstance(T["frozen_labels (listed, unchanged)"]["g1r:V_reproduction"], list), json.dumps({d: pd_[d].get("runs_first") for d in pd_}))
        check("ac4: the fake kit's A - B is constant per dataset -> rho undefined, no finite replicate, interval not given (not clause a)",
              all(pd_[d]["rho_finite_replicates"] == 0 and pd_[d]["rho_ci"] == [None, None] and pd_[d]["clause"] != "a" for d in pd_))
        # RS view manifest with three twins of AS2009 original selected-lr JSONs; one without auc_no_future
        D = root / "p2_results" / "keenkt_g1r"; RD = root / "p2_results" / "repro_keenkt_g1r"; links = []
        for k, (f, s) in enumerate(((1, 42), (2, 1), (3, 2))):
            nm = f"keenkt16d_assist2009_f{f}_s{s}_released_inclusive_zp_lr0.001_original_r1.json"
            d = json.load(open(D / nm, encoding="utf-8"))
            if k == 2:
                del d["original"]["auc_no_future"]
            T3.wjson(RD / nm, d)
            links.append({"path": f"p2_results/keenkt_g1r/{nm}", "kind": "replaced", "target": str(RD / nm)})
        view = root / "p2_results" / "p2_stats_rerun" / "g1r"
        T3.wjson(view / "view_manifest.json", {"group": "g1r", "links": links})
        rc, out, op = run(["--group", "ac4"] + o("ac4v") + ["--rerun_view", "p2_results/p2_stats_rerun/g1r", "--names_only"])
        check_view = (rc == 0 and len(op) == 1 and Path(op[0]).as_posix().endswith("p2_stats_rerun/g1r/view_manifest.json") and "rerun twins named 3" in out)
        check("ac4 names-only with the view: twins named from the manifest; only the manifest itself opened (counted), no result file", check_view, str(op))
        rc, out, op = run(["--group", "ac4"] + o("ac4v") + ["--rerun_view", "p2_results/p2_stats_rerun/g1r"])
        r = json.load(open(root / "o" / "ac4v" / "result.json", encoding="utf-8")); T = r["tables"]
        a9 = [x for x in T["per_dataset"] if x["dataset"] == "assist2009"][0]
        check("ac4 with the view: 3 rerun twins of AS2009 added, the one without B gets 未存; twins opened; AS2015 untouched",
              rc == 0 and a9["runs_rerun"] == 3 and a9["rerun_without_B"] == 1 and a9["runs_with_A"] == 18 and a9["runs_with_A_and_B"] == 17
              and any("repro_keenkt_g1r" in x for x in op), json.dumps({k: a9.get(k) for k in ("runs_rerun", "rerun_without_B", "runs_with_A")}))
        rc, out, op = run(["--group", "ac4"] + o("ac4x") + ["--rerun_view", "p2_results/p2_stats_rerun/nope", "--names_only"])
        check("ac4 names-only with a view that does not exist: the manifest is a missing expected cell (missing groups 1), nothing opened",
              rc == 0 and not op and "missing groups 1" in out, out[-200:])
        rc, out, op = run(["--group", "ac4"] + o("ac4x") + ["--rerun_view", "p2_results/p2_stats_rerun/nope"])
        check("ac4 with a view that does not exist: exit 5, nothing opened", rc == 5 and not op)
        rc, out, op = run(["--group", "ac5"] + o("ac5"))
        r = json.load(open(root / "o" / "ac5" / "result.json", encoding="utf-8")); E = r["tables"]["ednet_ranges (1E-AC-5)"]
        check("ac5 end to end: all-KC - question [-0.15, +0.15] (endpoints akt, dtransformer), scoring-dedup - question [-0.16, +0.14]; "
              "other-dataset and .npy files not opened", rc == 0 and np.allclose(E["range_all_kc_minus_question"]["range"], [-0.15, 0.15])
              and np.allclose(E["range_scoring_dedup_minus_question"]["range"], [-0.16, 0.14])
              and E["range_all_kc_minus_question"]["endpoint_models"] == ["akt", "dtransformer"]
              and not any(x.endswith(".npy") or "assist2009_akt" in x for x in op) and len(op) == 20, json.dumps(E.get("range_all_kc_minus_question")))
        check("ac5 without question-level prediction files: every cell uses the record's 4 decimals and says so",
              all(v == "record (4 dp)" for fs in E["question_level_source"].values() for v in fs.values())
              and E["rounding (1E-AC-5 unrounded AUC)"]["note"].startswith("只有 4 位小数"))
        # per-position question-level files for AKT and simpleKT: recomputed unrounded; one record off by 0.01 -> record kept
        qd = que["ednet"]; D5 = root / "p2_results" / "kcmask"; unr = {}
        for i, m in enumerate(("akt", "simplekt")):
            for f in X.FOLDS:
                ck = root / "ckpts_ac5" / f"ednet_{m}_f{f}"; ck.mkdir(parents=True, exist_ok=True)
                g = T3.gz_unit(qd, 0.8 + 0.1 * i + 0.01 * f, 500 + 10 * i + f)
                import gzip
                with gzip.open(ck / f"qid_test_question_predictions.txt.gz", "wt") as fh:
                    g.to_csv(fh, sep="\t", index=False)
                v = T3.auc(g["late_trues"], g["late_mean"]); unr[(m, f)] = v
                q4 = round(v, 4) + (0.01 if (m == "simplekt" and f == 2) else 0.0)
                T3.wjsonl(root / "results" / f"ednet_{m}_f{f}" / "results.jsonl", [{"rc": 0, "testauc": 0.9, "ckpt": str(ck), "oriauclate_mean": q4}])
                d = json.load(open(D5 / f"ednet_{m}_f{f}.json", encoding="utf-8")); d["question_level_late_mean"] = q4
                T3.wjson(D5 / f"ednet_{m}_f{f}.json", d)
        rc, out, op = run(["--group", "ac5"] + o("ac5q"))
        E = json.load(open(root / "o" / "ac5q" / "result.json", encoding="utf-8"))["tables"]["ednet_ranges (1E-AC-5)"]
        S_ = E["question_level_source"]; pmq = E["per_model"]
        ok_val = abs(pmq["akt"]["mean_question"] - float(np.mean([unr[("akt", f)] for f in X.FOLDS]))) < 1e-12
        check("ac5 with per-position question-level files: AKT and simpleKT recomputed unrounded (equal to the files' late-fusion AUC), "
              "the cell whose record differs beyond rounding keeps the record and is noted; sparseKT, DTransformer 4 decimals; files opened by name",
              rc == 0 and all(S_["akt"][str(f)] == "recomputed (unrounded)" for f in X.FOLDS) and S_["simplekt"]["2"] == "record (4 dp)"
              and S_["simplekt"]["1"] == "recomputed (unrounded)" and all(v == "record (4 dp)" for v in S_["sparsekt"].values()) and ok_val
              and any("differs from the record beyond its rounding" in n for n in E["question_level_notes"])
              and sum(x.endswith(".txt.gz") for x in op) == 10 and E["rounding (1E-AC-5 unrounded AUC)"]["models_with_4dp_question_level"] == ["dtransformer", "simplekt", "sparsekt"],
              json.dumps({k: E[k] for k in ("question_level_source", "question_level_notes")}, ensure_ascii=False)[:400])
        (root / "p2_results" / "kcmask" / "stray.txt").write_text("x")
        rc, out, op = run(["--group", "ac5"] + o("ac5b"))
        check("ac5: an unrecognised name stops before any result file is opened (exit 3)", rc == 3 and not op)
        (root / "p2_results" / "kcmask" / "stray.txt").unlink(); (root / "p2_results" / "kcmask" / "ednet_sparsekt_f2.json").unlink()
        rc, out, op = run(["--group", "ac5"] + o("ac5c"))
        check("ac5: a missing cell stops before any result file is opened (exit 5)", rc == 5 and not op)
        rc, out, op = run(["--group", "ac5"] + o("ac5m") + ["--allow_missing"])
        Em = json.load(open(root / "o" / "ac5m" / "result.json", encoding="utf-8"))["tables"]["ednet_ranges (1E-AC-5)"] if rc == 0 else {}
        check("ac5 with --allow_missing (passed only by the entry after its equal-set check): reads, the incomplete model leaves the range 未完成",
              rc == 0 and str(Em.get("status", "")).startswith("未完成"), f"rc {rc}")
        s2 = X.S2_MD5; X.S2_MD5 = "0" * 32
        try:
            rc, out, op = run(["--group", "ac5"] + o("ac5d") + ["--names_only"])
        finally:
            X.S2_MD5 = s2
        check("a p2_stats2.py that is not the frozen file is refused (exit 4)", rc == 4)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def g5r_end_to_end():
    root = Path(tempfile.mkdtemp(prefix="p2ac_g5r_"))
    try:
        kc, que = T3.make_data(root); T3.make_g5(root, que)
        bpath = root / "p2_results" / "p2_stats3" / "g5" / "binding.json"
        T3.wjson(bpath, {"keys": {"|".join(map(str, k)): {"key": list(k), "state": "绑定"} for k in X.G5_KEYS}})
        o = lambda g: ["--kit", str(root), "--out", str(root / "o" / g), "--B", "40", "--g5_view", str(root), "--g5_binding", str(bpath)]
        rc, out, op = run(["--group", "g5r"] + o("g5r") + ["--names_only"])
        check("g5r names-only: 60 bound keys listed from the registered binding; only binding.json opened (counted), counts-only stdout",
              rc == 0 and op == [str(bpath)] and counts_only(out) and "61 rows" in out and "missing groups 0" in out, out[-200:] + str(op))
        with contextlib.redirect_stdout(io.StringIO()):
            S2.OPENED.clear(); S3.main(["--group", "g5", "--kit", str(root), "--out", str(root / "ref"), "--B", "40"])
        ref = {(x["dataset"], x["baseline"]): x for x in json.load(open(root / "ref" / "result.json", encoding="utf-8"))["tables"]["tabD_gains"]}
        bf0, ga0 = S3.boot_fold, S3.g5_arm_units
        rc, out, op = run(["--group", "g5r"] + o("g5r"))
        rows = json.load(open(root / "o" / "g5r" / "result.json", encoding="utf-8"))["tables"]["tabD_seed_combination_ranges (1E-G5-8 round 29)"]
        comp = [r for r in rows if r.get("n_complete") == 9]
        inc = [(r["dataset"], r["baseline"]) for r in rows if r.get("n_complete") != 9]
        ident = all(abs(r["mean_of_combinations"] - ref[(r["dataset"], r["baseline"])]["boot_plain"]["d"]) < 1e-12 for r in comp)
        incref = sorted(k for k, x in ref.items() if not x.get("boot_plain"))
        check("g5r: nine items; complete items' mean of nine = the frozen read_g5 point estimate (1e-12); the items the frozen reading "
              "left incomplete are incomplete here too; strict mark; frozen functions restored; no label written",
              rc == 0 and len(rows) == 9 and comp and ident and sorted(inc) == incref and all(r["spans_0"] == (r["min"] < 0 < r["max"]) for r in comp)
              and S3.boot_fold is bf0 and S3.g5_arm_units is ga0 and not any("verdict" in r for r in rows) and counts_only(out),
              json.dumps({"inc": inc, "incref": incref, "ident": ident}))
        rc, out, op = run(["--group", "g5r", "--kit", str(root), "--out", str(root / "o" / "g5rx"), "--g5_view", str(root), "--g5_binding", str(root / "nope.json"), "--names_only"])
        check("g5r names-only without the registered binding: listed as a missing expected cell (missing groups 1), nothing opened",
              rc == 0 and not op and "missing groups 1" in out, out[-200:])
        rc, out, op = run(["--group", "g5r", "--kit", str(root), "--out", str(root / "o" / "g5rx"), "--g5_view", str(root), "--g5_binding", str(root / "nope.json")])
        check("g5r without the registered binding: exit 5, nothing opened", rc == 5 and not op)
    finally:
        shutil.rmtree(root, ignore_errors=True)


core()
end_to_end()
g5r_end_to_end()
n_fail = sum(not x for x in RES)
print(f"P2_STATS_AC_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
sys.exit(1 if n_fail else 0)
