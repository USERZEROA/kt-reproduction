"""Fixtures of the RS code (addendum 1f, 1F-RS-3, 1F-RS-6, 1F-RS-10), synthetic data only (no real result is read):
  * study/p2_rerun_summary.py, writing rule: (a) original = rerun -> L' = L, shift 0 -> case (3); (b) band margin 0.10,
    shift 0.06 -> case (2); (c) interval lower bound +0.02 -> -0.01 (label changes) -> case (1); (d) 7 of 15 runs
    replaced -> "部分重跑（7/15 格替换）"; k = 0 -> "不可复核"; the margin formulas of the 1F-RS-6 table;
  * study/make_rerun_view.py on a fake kit made with the frozen test_p2_stats3.py helpers: the frozen p2_stats3 names-only
    ledger of G1R is the same on the original kit and on the view (row for row, paths aside); control files and files
    without a rerun twin resolve to the originals, the others to the twins; diverged.json follows diverged_rerun.json;
    p2_rerun_summary end to end on the frozen reading of both (identical twins -> every judgement case (3)); the names of
    the RSD cells (largest |dA| among AS2015 original cells at the selected lr) are written.
python -I study/tests_1f/test_rerun.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2))
sys.argv = [sys.argv[0], "--B", "40"]
import p2_rerun_summary as RS  # noqa: E402
import make_rerun_view as MV  # noqa: E402
import p2_stats3 as S3  # noqa: E402
import test_p2_stats3 as T3  # noqa: E402

RES = []


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def units():
    check("band margin: 2 SD - |paper - mean|", abs(RS.m_band(0.80, 0.79, 0.01) - 0.01) < 1e-12)
    check("reads-future margin: min(gap - 3 SD, CI lower)", abs(RS.m_reads(0.05, 0.01, 0.03) - 0.02) < 1e-12)
    check("interval margins: reproduced -> lower; opposite -> -upper; undistinguished -> min(-lower, upper)",
          RS.m_interval("增益方向复现", [0.02, 0.05]) == 0.02 and RS.m_interval("方向相反", [-0.05, -0.02]) == 0.02
          and RS.m_interval("未区分", [-0.01, 0.03]) == 0.01 and RS.m_interval("区间含 0", [-0.04, 0.01]) == 0.01)
    c, t = RS.rule("复现", "复现", 0.10, 0.10)
    check("(a) original = rerun: L' = L, shift 0 -> case (3) 在一次同命令重跑中保持", c == "3" and t.startswith("在一次同命令重跑中保持"), t)
    c, t = RS.rule("复现", "复现", 0.10, 0.04)
    check("(b) band margin 0.10, shift 0.06 -> case (2) (sensitive to GPU nondeterminism)", c == "2" and "0.1" in t and "0.06" in t, t)
    lab0 = S3.ci_label([0.02, 0.05]); lab1 = S3.ci_label([-0.01, 0.04])
    c, t = RS.rule(lab0, lab1, RS.m_interval(lab0, [0.02, 0.05]), RS.m_interval(lab1, [-0.01, 0.04]))
    check("(c) CI lower bound +0.02 -> -0.01: label changes -> case (1), the registered label kept in the text",
          c == "1" and t.startswith(f"登记标签为 {lab0}") and lab1 in t, t)
    c, t = RS.rule("复现", "复现", 0.10, 0.10, 7, 15)
    check("(d) 7 of 15 runs replaced -> 部分重跑（7/15 格替换）", "部分重跑（7/15 格替换）" in t, t)
    c, t = RS.rule("复现", "复现", 0.10, 0.10, 0, 15)
    check("k = 0 -> 不可复核", c == "4" and t.startswith("不可复核"), t)


def view_end_to_end():
    root = Path(tempfile.mkdtemp(prefix="p2rs_fixture_"))
    try:
        kc, que = T3.make_data(root)
        T3.make_keen(root, kc)
        D = root / "p2_results" / "keenkt_g1r"; Rr = root / "p2_results" / "repro_keenkt_g1r"; Rr.mkdir(parents=True)
        files = sorted(p.name for p in D.iterdir())
        twins = [f for f in files if f.startswith("keenkt16d_assist2009") or (f.startswith("keenkt16d_assist2015") and "_original_" in f)]
        for f in twins:
            shutil.copy(D / f, Rr / f)
        (root / "p2_results" / "unrelated_group").mkdir(); (root / "p2_results" / "unrelated_group" / "x.json").write_text("{}")
        out = root / "p2_results" / "p2_stats_rerun" / "g1r"
        man = MV.build(root, "g1r", out)
        view = out / "kit"
        L = {l["path"]: l for l in man["links"]}
        ok_ctl = all(L[f"p2_results/keenkt_g1r/{n}"]["kind"] == "control" and Path(L[f"p2_results/keenkt_g1r/{n}"]["target"]) == D / n
                     for n in ("g1r_selection.txt", "g1r_selection.json"))
        ok_rep = all(L[f"p2_results/keenkt_g1r/{f}"]["kind"] == "replaced" and os.path.realpath(view / "p2_results" / "keenkt_g1r" / f) == str((Rr / f).resolve())
                     for f in twins)
        rest = [f for f in files if f not in twins and "selection" not in f]
        ok_rest = all(os.path.realpath(view / "p2_results" / "keenkt_g1r" / f) == str((D / f).resolve()) for f in rest)
        check("view: selection files link the originals (control)", ok_ctl)
        check(f"view: {len(twins)} files with a rerun twin link the twin", ok_rep)
        check(f"view: {len(rest)} files without a twin resolve to the originals", ok_rest)
        check("view: other entries of the kit (data, other groups) resolve to the originals",
              os.path.realpath(view / "pykt-toolkit") == str((root / "pykt-toolkit").resolve())
              and os.path.realpath(view / "p2_results" / "unrelated_group") == str((root / "p2_results" / "unrelated_group").resolve()))
        check("manifest counts", man["folders"]["p2_results/keenkt_g1r"]["replaced"] == len(twins)
              and man["folders"]["p2_results/keenkt_g1r"]["not_rerun"] == len(rest))
        o1, o2 = root / "led_orig", root / "led_view"
        S3.main(["--group", "g1r", "--kit", str(root), "--out", str(o1), "--names_only"])
        S3.main(["--group", "g1r", "--kit", str(view), "--out", str(o2), "--names_only"])
        a = json.load(open(o1 / "ledger_names.json", encoding="utf-8")); b = json.load(open(o2 / "ledger_names.json", encoding="utf-8"))
        strip = lambda rows: [{k: v for k, v in r.items() if k not in ("path", "pred")} for r in rows]
        check("frozen p2_stats3 names-only ledger of G1R: identical rows on the original kit and on the view (paths aside)",
              strip(a["rows"]) == strip(b["rows"]) and a["missing"] == b["missing"] and a["unrecognised"] == b["unrecognised"] == [],
              f"{len(a['rows'])} vs {len(b['rows'])} rows")
        # diverged_rerun.json
        (out / "diverged_rerun.json").write_text(json.dumps({"cells": []}), encoding="utf-8")
        (D / "diverged.json").write_text(json.dumps({"cells": []}), encoding="utf-8")
        man2 = MV.build(root, "g1r", out)
        check("diverged.json in the view links p2_stats_rerun/<group>/diverged_rerun.json",
              os.path.realpath(view / "p2_results" / "keenkt_g1r" / "diverged.json") == str((out / "diverged_rerun.json").resolve()))
        (D / "diverged.json").unlink(); (out / "diverged_rerun.json").unlink(); MV.build(root, "g1r", out)
        # full frozen reading on both, then the summary (identical twins -> case 3 everywhere)
        S3.main(["--group", "g1r", "--kit", str(root), "--out", str(root / "p2_results" / "p2_stats3" / "g1r"), "--B", "40"])
        S3.main(["--group", "g1r", "--kit", str(view), "--out", str(out), "--B", "40"])
        RS.main(["--group", "g1r", "--kit", str(root)])
        s = json.load(open(out / "rerun_summary.json", encoding="utf-8"))
        cases = {j["id"]: j["case"] for j in s["judgements"]}
        check("summary on identical twins: every judgement keeps its label; replaced-count notes where partial",
              all(j["L"] == j["L_rerun"] for j in s["judgements"]) and len(cases) == 6, json.dumps(cases))
        check("per-run differences: one row per replaced result JSON, all zero for identical twins",
              len(s["per_run_differences"]) == len([f for f in twins if f.endswith(".json")])
              and all(abs(r.get("d_valid_auc") or 0) == 0 for r in s["per_run_differences"]))
        cells = (out / "rsd_cells.txt").read_text(encoding="utf-8").split("\n")
        check("RSD cell names written (two AS2015 original cells at the selected lr, names only)",
              len([c for c in cells if c.strip()]) == 2 and all(c.startswith("assist2015 original 0.001 ") for c in cells if c.strip()))
    finally:
        shutil.rmtree(root, ignore_errors=True)


units()
view_end_to_end()
n_fail = sum(not x for x in RES)
print(f"RS_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
sys.exit(1 if n_fail else 0)
