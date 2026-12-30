"""Fixtures of study/p2_rerun_summary2.py (addendum 1f part 7, 1F-P7-RS-3), synthetic data only, CPU.
p2m7: the p2m7 kit of study/test_p2_stats3.py (make_p2m7: D in results_p2m7/D_s*; B for AS2009 and NIPS34 in new results_p2m7/B_*
folders, B for EdNet selecting its registered configuration, so its runs sit in results_tune / results_seed, as in the real case),
with the EdNet B records written there; registered readings p2m7d and p2m7b with the frozen p2_stats3.py; rerun twins of every
results.jsonl in results_p2m7_repro (D +0.0001; B AS2009 unchanged; B NIPS34 -0.03) except NIPS34 B_s2 fold 4; the view of
study/make_rerun_view.py (03cb2f5b...) and the RS readings on it, as P2RSREAD.sbatch ran them.
FINER: make_finer of study/test_p2_stats3.py (G2 own pipeline, G3 AS2017 port with the seed-1 fixed+OOF reference in
ours_results/finer) plus DKT (S8) and official+OOF (S12) runs as study/test_p2_stats3d.py writes them; registered readings g2, g3
(p2_stats3.py) and g2d (p2_stats3d.py, output p2_results/p2_stats3/g2d); rerun twins: repro_finer_own all but fixed d5 s3 (readme),
repro_finer_seeds official+OOF and fixed+OOF seeds 2, 3, repro_finer_own_dkt all 15; views and RS readings of g2, g3, g2d.
  S1 the frozen p2_rerun_summary.py on the p2m7b outputs: 0 judgements (the defect of 1F-P7-RS-3 reproduced);
  S2 p2m7b: 6 judgements (3 datasets x window / plain); coverage from the RS reading's ledger: AS2009 15/15, NIPS34 13/15
     (14 used rows, one without a twin), EdNet 0/15 with 14 rows resolving to the original kit, all reached through the
     linked results_tune / results_seed folders (no link by path); labels, margins and the writing rule equal RS.rule on the
     two readings' tables with that k / n (部分重跑（13/15 格替换）, 不可复核（重跑覆盖 0/15）);
  S3 p2m7d: 6 judgements, coverage 15/15 for each dataset;
  S4 an input file missing: exit 5, nothing written; a changed p2_rerun_summary.py: exit 4; stdout counts only;
  S7 the view folder missing: exit 5; S8 a dangling rerun link is 'not found', not rerun, and the summary refuses (exit 5, no
     verdict, reason recorded); S9 a used row whose original file is gone: exit 5 (N1);
  S5 the frozen summary gives 0 judgements on g2, g3 and g2d (dict tables);
  S6 g2: V4 (arm official 15/15) and R1-G2-6 (arms fixed + fixed_oof 29/30, 部分重跑（29/30 格替换）); g3: status (official_oof 15/15,
     fixed_oof 10/15 with the 5 seed-1 rows reached through the linked ours_results folder: 25/30); g2d: S8 (dkt 15/15, fixed 0/15
     reached through the linked p2_results/finer_own: 15/30); labels, margins (V4 m_band; R1-G2-6 none as port_same_direction is
     false; S8 +/-(gain - 3 SD of DKT)) and rule equal an independent computation from the two tables.
make_p2m7_rs(root, group), make_finer_kit(root) and make_finer_rs(root, group) are also used by study/tests_1f/test_p2_part7_entries.py.
python -I study/tests_1f/test_p2_rerun_summary2.py
"""
import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Public copy: file-hash guards go through _reg_md5. For a file whose SHA-256 is that of a
# public copy listed in study/MANIFEST.tsv it returns the MD5 of the registered original (column original_md5), so the
# registered guards below accept the listed copies unchanged and still refuse any other change; for every other file
# it returns the plain MD5. The manifest is found next to the script (or through STUDY_MANIFEST for temporary copies).
def _reg_md5(b):
    import hashlib as _h, os as _o
    from pathlib import Path as _P
    if not hasattr(_reg_md5, "m"):
        _reg_md5.m = {}
        for c in [_o.environ.get("STUDY_MANIFEST", "")] + [str(q / "MANIFEST.tsv") for q in _P(__file__).resolve().parents]:
            if c and _P(c).is_file() and _P(c).read_text(encoding="utf-8").startswith("file\trole\toriginal_md5"):
                _o.environ["STUDY_MANIFEST"] = c
                for ln in _P(c).read_text(encoding="utf-8").splitlines()[1:]:
                    f = ln.split("\t")
                    _reg_md5.m[f[3]] = f[2]
                break
    return _reg_md5.m.get(_h.sha256(b).hexdigest(), _h.md5(b).hexdigest())


_reg_md5(b"")

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(P2)); sys.path.insert(0, str(HERE))
sys.argv = [sys.argv[0], "--B", "40"]
import test_p2_stats3 as T3  # noqa: E402
import p2_stats2 as S2  # noqa: E402
import p2_stats3 as S3  # noqa: E402
import make_rerun_view as MV  # noqa: E402
import p2_rerun_summary as RS  # noqa: E402
import p2_rerun_summary2 as RS2  # noqa: E402
import p2_stats3d as D3  # noqa: E402

RES = []
TB = {"p2m7d": "D_released_configuration", "p2m7b": "B_paper_grid_reselection"}


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def md5(p):
    return _reg_md5(Path(p).read_bytes())


def make_p2m7_kit(root):
    """make_p2m7 plus EdNet's B records in results_tune / results_seed (all folds but f3, whose location is a mismatched run)."""
    T3.make_p2m7(root)
    for f in range(5):
        rec = lambda seed, e: {"dataset": "ednet", "model": "denoisekt", "fold": f, "rc": 0, "testauc": 0.736 + e, "window_testauc": 0.7365 + e,
                               "train_args": f"--seed {seed} --learning_rate 0.0001 --dropout 0.1"}
        if f != 3:
            T3.wjsonl(root / "results_tune" / "lr0.0001_do0.1" / f"ednet_denoisekt_f{f}" / "results.jsonl", [rec(3407, 0.0)])
        for sk, seed, e in (("s1", 1, 0.0004), ("s2", 2, -0.0004)):
            T3.wjsonl(root / "results_seed" / f"{sk}_lr0.0001_do0.1" / "results.jsonl", [rec(seed, e)], mode="a")


ES = {1: 0.0, 2: 0.002, 3: -0.002}


def make_finer_kit(root, dkt_base=0.76):
    """make_finer (G2, G3) plus DKT (S8) and official+OOF (S12) runs as study/test_p2_stats3d.py writes them."""
    T3.make_finer(root)
    for d in range(1, 6):
        for s in (1, 2, 3):
            T3.wjson(root / "p2_results" / "finer_own_dkt" / f"finer_own_dkt_assist2009_d{d}_s{s}_readme.json",
                     {"script": "finer_own_dkt.py", "model_type": "DKT", "dataset": "assist2009", "data_fold": d, "train_seed": s, "config": "readme",
                      "smoke": False, "test_auc_finer": dkt_base + 0.001 * d + ES[s]})
            T3.wjson(root / "p2_results" / "finer_own_s12" / f"finer_own_assist2009_official_oof_d{d}_s{s}_readme.json",
                     {"dataset": "assist2009", "data_fold": d, "train_seed": s, "variant": "official+oof", "config": "readme", "smoke": False,
                      "test_auc_finer": 0.78 + 0.001 * d + ES[s] + 0.03})


def finer_repro(root):
    shift = lambda o, d: dict(o, **{k: o[k] + d for k in ("test_auc_finer", "test_auc") if k in o})
    src = root / "p2_results" / "finer_own"
    for p in sorted(src.glob("*.json")):
        if p.name == "finer_own_assist2009_fixed_d5_s3_readme.json":
            continue
        d = {"official": 0.0005, "fixed": 0.001}.get(p.name.split("_")[3], 0.0) if "_oof_" not in p.name else -0.001
        T3.wjson(root / "p2_results" / "repro_finer_own" / p.name, shift(json.load(open(p, encoding="utf-8")), d))
    for p in sorted((root / "p2_results" / "finer_seeds").glob("finer_assist2017_*_oof_*.json")):
        T3.wjson(root / "p2_results" / "repro_finer_seeds" / p.name, shift(json.load(open(p, encoding="utf-8")), 0.001))
    for p in sorted((root / "p2_results" / "finer_own_dkt").glob("*.json")):
        T3.wjson(root / "p2_results" / "repro_finer_own_dkt" / p.name, shift(json.load(open(p, encoding="utf-8")), -0.002))


def finer_registered(root):
    with contextlib.redirect_stdout(io.StringIO()):
        if not (root / "p2_results" / "finer_own").exists():
            make_finer_kit(root)
        rc = [S3.main(["--group", g, "--kit", str(root), "--out", str(root / "p2_results" / "p2_stats3" / g), "--B", "40"]) for g in ("g2", "g3")]
        S2.OPENED.clear()
        rc.append(D3.main(["--kit", str(root), "--out", str(root / "p2_results" / "p2_stats3" / "g2d")]))
    return rc


def make_finer_rs(root, group):
    """View and RS reading of a FINER group (g2, g3, g2d) after finer_registered(root) and finer_repro(root)."""
    out = root / "p2_results" / "p2_stats_rerun" / group
    with contextlib.redirect_stdout(io.StringIO()):
        MV.build(root, group, out)
        S2.OPENED.clear()
        if group == "g2d":
            rc = D3.main(["--kit", str(out / "kit"), "--out", str(out)])
        else:
            rc = S3.main(["--group", group, "--kit", str(out / "kit"), "--out", str(out), "--B", "40"])
    return rc, out


def want_finer(root, group, kn):
    T = [json.load(open(root / "p2_results" / d / group / "result.json", encoding="utf-8"))["tables"] for d in ("p2_stats3", "p2_stats_rerun")]
    out = {}
    if group == "g2":
        V = [t["finer_own"]["V4_83.23 (addendum 1c 7.4)"] for t in T]
        m = [RS.m_band(v["paper"], v["mean"], v["seed_sd_official"]) for v in V]
        out["finer_own|V4_83.23"] = RS.rule(V[0]["verdict"], V[1]["verdict"], m[0], m[1], *kn["V4"])
        C = [t["finer_own"]["carekt_fix_incomplete (R1-G2-6)"] for t in T]
        out["finer_own|R1-G2-6"] = RS.rule(C[0]["claim"], C[1]["claim"], None, None, *kn["G26"])
    elif group == "g3":
        out["g3|status"] = RS.rule(T[0]["g3"]["status"], T[1]["g3"]["status"], None, None, *kn["g3"])
    else:
        S = [t["S8_dkt_baseline"] for t in T]
        m = []
        for x in S:
            g = x["pairs"]["fixed - DKT"]["mean"] - 3 * x["dkt"]["seed_sd"]
            m.append(g if x["verdict"] == RS2.LAB_S8[0] else -g)
        out["S8_dkt_baseline|verdict"] = RS.rule(S[0]["verdict"], S[1]["verdict"], m[0], m[1], *kn["S8"])
    return out


def make_repro(root):
    src = root / "results_p2m7"; dst = root / "results_p2m7_repro"
    for p in sorted(src.rglob("results.jsonl")):
        r = p.relative_to(src)
        if r.parts[0] == "B_s2_lr0.002_do0.1" and r.parts[1] == "nips_task34_denoisekt_f4":
            continue                                                         # no rerun twin
        d = 0.0001 if r.parts[0].startswith("D_") else (-0.03 if "nips_task34" in r.parts[1] else 0.0)
        recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for x in recs:
            x["testauc"] += d; x["window_testauc"] += d
        T3.wjsonl(dst / r, recs)


def make_p2m7_rs(root, group):
    """Registered reading, reruns, view and the RS reading of `group` (p2m7d or p2m7b) on a fresh kit (built once per root)."""
    with contextlib.redirect_stdout(io.StringIO()):
        if not (root / "results_p2m7").exists():
            make_p2m7_kit(root); make_repro(root)
        S2.OPENED.clear()
        rc0 = S3.main(["--group", group, "--kit", str(root), "--out", str(root / "p2_results" / "p2_stats3" / group), "--B", "40"])
        out = root / "p2_results" / "p2_stats_rerun" / group
        MV.build(root, group, out)
        S2.OPENED.clear()
        rc1 = S3.main(["--group", group, "--kit", str(out / "kit"), "--out", str(out), "--B", "40"])
    return rc0, rc1, out


def want_rows(root, group, kn):
    T0 = json.load(open(root / "p2_results" / "p2_stats3" / group / "result.json", encoding="utf-8"))["tables"]
    T1 = json.load(open(root / "p2_results" / "p2_stats_rerun" / group / "result.json", encoding="utf-8"))["tables"]
    rows = {}
    for r0, r1 in zip(T0[TB[group]], T1[TB[group]]):
        for nm in ("window", "plain"):
            m0 = RS.m_band(r0["paper"], r0[nm]["mean"], r0[nm]["seed_sd"]); m1 = RS.m_band(r1["paper"], r1[nm]["mean"], r1[nm]["seed_sd"])
            k, n = kn[r0["dataset"]]
            rows[f"{TB[group]}|{r0['dataset']}|{nm}"] = RS.rule(r0[nm]["within_2sd"], r1[nm]["within_2sd"], m0, m1, k, n)
    return rows


def main():
    print(f"md5 p2_rerun_summary2.py {md5(P2 / 'p2_rerun_summary2.py')}  this fixture {md5(Path(__file__))}", flush=True)
    root = Path(tempfile.mkdtemp(prefix="rs2_"))
    try:
        rc0, rc1, out = make_p2m7_rs(root, "p2m7b")
        with contextlib.redirect_stdout(io.StringIO()):
            rcf = RS.main(["--group", "p2m7b", "--kit", str(root), "--out", str(out)])
        fz = json.load(open(out / "rerun_summary.json", encoding="utf-8"))
        check("S1 the frozen p2_rerun_summary.py on the p2m7b outputs: 0 judgements (no p2m7 extractor)",
              rc0 == 0 and rc1 == 0 and rcf == 0 and fz["judgements"] == [], f"{rc0} {rc1} {len(fz['judgements'])}")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = RS2.main(["--group", "p2m7b", "--kit", str(root)])
        r = json.load(open(out / "rerun_summary2.json", encoding="utf-8"))
        cov = r["coverage per arm (rows of the RS reading's ledger, resolved)"]
        kn = {"assist2009": (15, 15), "nips_task34": (13, 15), "ednet": (0, 15)}
        okc = all((cov[d]["k_rerun"], cov[d]["n_registered_cells"]) == kn[d] for d in kn) and cov["nips_task34"]["rows_in_ledger"] == 14 \
            and cov["ednet"]["rows_in_ledger"] == 14 and cov["ednet"]["original"] == 14 and cov["ednet"]["original_reached_through_a_linked_folder"] == 14
        check("S2a p2m7b coverage from the RS reading's ledger: AS2009 15/15, NIPS34 13/15 (14 rows), EdNet 0/15 (14 rows, all original, "
              "all reached through a linked folder, none a link by path)", rc == 0 and okc, json.dumps({d: [cov[d][k] for k in ("k_rerun", "rows_in_ledger", "original", "original_reached_through_a_linked_folder")] for d in cov}))
        W = want_rows(root, "p2m7b", kn)
        got = {j["id"]: (j["case"], j["text"]) for j in r["judgements"]}
        check("S2b p2m7b: 6 judgements; labels, margins and the writing rule equal RS.rule on the two tables with that k / n; "
              "NIPS34 carries 部分重跑（13/15 格替换）, EdNet 不可复核（重跑覆盖 0/15）",
              len(got) == 6 and got == W and all("部分重跑（13/15 格替换）" in t for i, (c, t) in got.items() if "nips_task34" in i)
              and all(t == "不可复核（重跑覆盖 0/15）" for i, (c, t) in got.items() if "|ednet|" in i), json.dumps(got, ensure_ascii=False)[:400])
        # S7-S9 (N1): missing view, dangling rerun link, a used row that resolves to nothing
        with contextlib.redirect_stdout(io.StringIO()) as b7:
            rc7 = RS2.main(["--group", "p2m7b", "--kit", str(root), "--view", str(root / "no_view"), "--out", str(root / "o7")])
        check("S7 the view folder missing: exit 5, nothing written", rc7 == 5 and not (root / "o7").exists() and "view folder" in b7.getvalue(), b7.getvalue())
        tw = root / "results_p2m7_repro" / "B_s1_lr0.0001_do0.1" / "assist2009_denoisekt_f0" / "results.jsonl"
        hold = root / "hold_tw.jsonl"; shutil.move(str(tw), str(hold))
        led8 = json.load(open(out / "ledger.json", encoding="utf-8"))
        cv8 = RS2.coverage(led8, out / "kit", RS2.ARMS["p2m7b"])
        with contextlib.redirect_stdout(io.StringIO()) as b8:
            rc8 = RS2.main(["--group", "p2m7b", "--kit", str(root), "--out", str(root / "o8")])
        ref8 = json.load(open(root / "o8" / "rerun_summary2_refused.json", encoding="utf-8")) if (root / "o8" / "rerun_summary2_refused.json").exists() else {}
        shutil.move(str(hold), str(tw))
        check("S8 a dangling rerun link (the twin removed after the reading): that row is 'not found', not counted as rerun (AS2009 k 14); "
              "the summary refuses (exit 5), writes no verdict and records the reason and the row",
              cv8["assist2009"]["k_rerun"] == 14 and cv8["assist2009"]["not_found"] == 1 and rc8 == 5
              and not (root / "o8" / "rerun_summary2.json").exists() and len(ref8.get("rows_not_found", [])) == 1 and "refused" in b8.getvalue(), b8.getvalue())
        og = root / "results_tune" / "lr0.0001_do0.1" / "ednet_denoisekt_f0" / "results.jsonl"
        hold = root / "hold_og.jsonl"; shutil.move(str(og), str(hold))
        with contextlib.redirect_stdout(io.StringIO()):
            rc9 = RS2.main(["--group", "p2m7b", "--kit", str(root), "--out", str(root / "o9")])
        ref9 = json.load(open(root / "o9" / "rerun_summary2_refused.json", encoding="utf-8")) if (root / "o9" / "rerun_summary2_refused.json").exists() else {}
        shutil.move(str(hold), str(og))
        check("S9 a used row reached through a linked folder whose original file is gone: 'not found', exit 5, no verdict",
              rc9 == 5 and not (root / "o9" / "rerun_summary2.json").exists() and [r["arm"] for r in ref9.get("rows_not_found", [])] == ["ednet"])
        rc0d, rc1d, outd = make_p2m7_rs(root, "p2m7d")
        with contextlib.redirect_stdout(io.StringIO()):
            rcd = RS2.main(["--group", "p2m7d", "--kit", str(root)])
        rd = json.load(open(outd / "rerun_summary2.json", encoding="utf-8"))
        covd = rd["coverage per arm (rows of the RS reading's ledger, resolved)"]
        knd = {d: (15, 15) for d in kn}
        check("S3 p2m7d: 6 judgements, coverage 15/15 for each dataset, rule as RS.rule",
              rc0d == 0 and rc1d == 0 and rcd == 0 and all((covd[d]["k_rerun"], covd[d]["n_registered_cells"]) == (15, 15) for d in kn)
              and {j["id"]: (j["case"], j["text"]) for j in rd["judgements"]} == want_rows(root, "p2m7d", knd))
        with contextlib.redirect_stdout(io.StringIO()) as b2:
            rc5 = RS2.main(["--group", "p2m7b", "--kit", str(root), "--ledger", str(root / "none.json"), "--out", str(root / "o5")])
        check("S4 an input file missing: exit 5, nothing written", rc5 == 5 and not (root / "o5").exists())
        check("S4b stdout: counts only", [l for l in buf.getvalue().strip().splitlines()] and
              all(l.startswith("P2_RERUN_SUMMARY2_DONE p2m7b: 6 judgements; outputs in ") for l in buf.getvalue().strip().splitlines()), buf.getvalue())
        # FINER groups
        rcs = finer_registered(root); finer_repro(root)
        res5, res6 = [], []
        KN = {"g2": {"V4": (15, 15), "G26": (29, 30)}, "g3": {"g3": (25, 30)}, "g2d": {"S8": (15, 30)}}
        ARM = {"g2": {"official": 15, "fixed": 14, "fixed_oof": 15}, "g3": {"official_oof": 15, "fixed_oof": 10}, "g2d": {"dkt": 15, "fixed": 0}}
        LINKED = {"g2": 0, "g3": 5, "g2d": 15}
        for g in ("g2", "g3", "g2d"):
            rcg, outg = make_finer_rs(root, g)
            orig = root / "p2_results" / "p2_stats3" / g / "result.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rf = RS.main(["--group", g, "--kit", str(root), "--out", str(outg), "--orig", str(orig)])
                r2 = RS2.main(["--group", g, "--kit", str(root)])
            fz = json.load(open(outg / "rerun_summary.json", encoding="utf-8"))
            res5.append(rcg == 0 and rf == 0 and fz["judgements"] == [])
            rr = json.load(open(outg / "rerun_summary2.json", encoding="utf-8"))
            cv = rr["coverage per arm (rows of the RS reading's ledger, resolved)"]
            got = {j["id"]: (j["case"], j["text"]) for j in rr["judgements"]}
            ok = (r2 == 0 and {a: c["k_rerun"] for a, c in cv.items()} == ARM[g] and all(c["rows_in_ledger"] == 15 for c in cv.values())
                  and sum(c["original_reached_through_a_linked_folder"] for c in cv.values()) == LINKED[g] and got == want_finer(root, g, KN[g])
                  and all(j["replaced_k"] < j["cells_n"] for j in rr["judgements"] if j["id"] != "finer_own|V4_83.23"))
            res6.append((g, ok, json.dumps({"cov": {a: [c["k_rerun"], c["rows_in_ledger"], c["original_reached_through_a_linked_folder"]] for a, c in cv.items()}, "got": got}, ensure_ascii=False)[:500]))
        check("S5 the frozen p2_rerun_summary.py on g2, g3 and g2d: 0 judgements (dict tables)", rcs == [0, 0, 0] and all(res5), str(rcs))
        for g, ok, info in res6:
            check(f"S6 {g}: coverage per arm as designed (resolved paths; originals through linked folders counted), labels, margins and "
                  "the writing rule equal an independent computation with that k / n", ok, info)
        t = Path(tempfile.mkdtemp(prefix="rs2_md5_"))
        try:
            (t / "p2").mkdir()
            for f in ("p2_rerun_summary2.py", "p2_rerun_summary.py"):
                shutil.copy(P2 / f, t / "p2" / f)
            with open(t / "p2" / "p2_rerun_summary.py", "a", encoding="utf-8") as fh:
                fh.write("# changed\n")
            p = subprocess.run([sys.executable, "-I", str(t / "p2" / "p2_rerun_summary2.py"), "--group", "p2m7b", "--kit", str(t)], capture_output=True, text=True)
            check("S4c a changed p2_rerun_summary.py: refused (exit 4)", p.returncode == 4 and "refused" in p.stdout, p.stdout[-200:])
        finally:
            shutil.rmtree(t, ignore_errors=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    n_fail = sum(not x for x in RES)
    print(f"P2_RERUN_SUMMARY2_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
