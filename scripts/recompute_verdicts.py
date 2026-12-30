"""Recompute selected registered verdicts and counts from the shipped frozen outputs (standard library only, CPU, seconds).

    python -I scripts/recompute_verdicts.py            # reads frozen_outputs/; exit 0 only if everything agrees

What is recomputed, and from what (all inputs are the public copies in frozen_outputs/, checked against
frozen_outputs/MANIFEST.tsv first):
  1. the label of each of the 24 registered cells, from the numbers each reading recorded next to its label, under
     the registered rules (paper, Table 1):
       published AUC  inside "our mean +- 2 seed SD"  -> reproduced, else not reproduced  (V1, V2, P1, P2, V4, V5-V7)
       published gain the 95% learner-bootstrap interval excludes 0 on the published side -> direction reproduced;
                      on the other side -> opposite direction; otherwise not separated  (GN1, GN2, nine DenoiseKT, IR1-IR5)
     plus the four other registered KeenKT cells (reads future answers: gap > 3 seed SD and lower bound > 0; fixed
     version vs AKT: interval position);
  2. the Holm-adjusted p-values of the three Holm families (KeenKT vs AKT, 4; DenoiseKT, 9; IR anchors, 5) from the
     unadjusted bootstrap p-values each reading recorded;
  3. the registered abstract counts: the registered mapping (study/p2_abstract_rows.py) and generator
     (study/p2_abstract_counts.py) are run on the shipped outputs exactly as in the registered run (no comparability
     file: every cell dagger, tier 2 = 0), and the macros are compared with frozen_outputs/p2_abstract_counts/.
Other labels, path families, native audit decisions and replacement margins are outside this check.
Bootstrap intervals and seed SDs are inputs. They need the per-position test
predictions of every run, which contain learner-level records of the datasets and are not redistributed; the
reading scripts that computed them are in study/ with their synthetic fixtures.
The post hoc comparability classes of supplement/comparability_posthoc.csv are tallied at the end (they are not
registered and change no count above).
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FO = ROOT / "frozen_outputs"
FAIL = []


def say(ok, msg):
    print(("OK   " if ok else "DIFF ") + msg)
    if not ok:
        FAIL.append(msg)


def load(rel):
    return json.loads((FO / rel).read_text(encoding="utf-8"))


def by(rows, **kw):
    hits = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    assert len(hits) == 1, (kw, len(hits))
    return hits[0]


def band(paper, mean, sd):
    return abs(paper - mean) <= 2 * sd


def gain_label(ci):
    lo, hi = ci
    return "增益方向复现" if lo > 0 else ("方向相反" if hi < 0 else "未区分")


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m, adj, run = len(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def ir_family(tables):
    """Only the registered, model-specific erratum family, never the shared-stream diagnostic."""
    rr = tables["gains_erratum_version (Holm over five; four from the first reading)"]
    wanted = {("sparsekt", "assist2015"), ("sparsekt", "nips_task34"),
              ("atdkt", "algebra2005"), ("atdkt", "bridge2algebra2006"), ("atdkt", "nips_task34")}
    if len(rr) != len(wanted) or {(r["family"], r["dataset"]) for r in rr} != wanted:
        raise ValueError("IR family keys missing or duplicated")
    return [r["boot"]["p"] for r in rr], [r["p_holm_erratum"] for r in rr]


def main():
    # 0. the shipped outputs are the listed public copies
    man = list(csv.DictReader((FO / "MANIFEST.tsv").open(encoding="utf-8"), delimiter="\t"))
    import hashlib
    bad = [r["file"] for r in man if hashlib.sha256((FO / r["file"]).read_bytes()).hexdigest() != r["public_sha256"]]
    say(not bad, f"frozen_outputs/: {len(man)} files match MANIFEST.tsv (public SHA-256){'; differing ' + str(bad) if bad else ''}")

    n_ok = n = 0

    def cell(cid, frozen, recomputed, detail):
        nonlocal n_ok, n
        n += 1
        n_ok += frozen == recomputed
        say(frozen == recomputed, f"{cid:28s} frozen {frozen} | recomputed {recomputed} | {detail}")

    # 1a. absolute cells
    for grp, ids, yes, no in (("g1r", ("V1", "V2"), "按发布配置复现", "按发布配置未复现"),
                              ("g1p", ("P1", "P2"), "按论文报告的配置复现", "按论文报告的配置未复现")):
        t = load(f"p2_stats3/{grp}/result.json")["tables"]["V_reproduction"]
        for cid, ds in zip(ids, ("assist2009", "assist2015")):
            x = by(t, dataset=ds)
            ok = band(x["paper"], x["mean_A_original"], x["seed_sd"])
            cell(f"{cid} KeenKT {grp} {ds}", x["verdict"], yes if ok else no,
                 f"published {x['paper']:.4f}, mean {x['mean_A_original']:.5f}, seed SD {x['seed_sd']:.5f}")
    v4 = load("p2_stats3/g2/result.json")["tables"]["finer_own"]["V4_83.23 (addendum 1c 7.4)"]
    ok = band(v4["paper"], v4["mean"], v4["seed_sd_official"])
    cell("V4 FINER own pipeline", v4["verdict"], "在所述协议下复现" if ok else "在所述协议下未复现",
         f"published {v4['paper']:.4f}, mean {v4['mean']:.5f}, seed SD {v4['seed_sd_official']:.5f}")
    e1 = load("p2_stats2_err1/p2_stats2.json")["tables"]["denoisekt"]
    for cid, ds in zip(("V5", "V6", "V7"), ("assist2009", "nips_task34", "ednet")):
        x = by(e1, dataset=ds)
        w = x["window"]
        ok = band(x["paper"], w["mean"], w["seed_sd"])
        cell(f"{cid} DenoiseKT {ds} (window)", w["verdict"],
             "reproduced (paper within mean ± 2 seed SD)" if ok else "not reproduced (under the stated protocol)",
             f"published {x['paper']:.4f}, mean {w['mean']:.5f}, seed SD {w['seed_sd']:.5f}")

    # 1b. gain cells, Holm families
    ka = load("p2_stats3/keen_akt/result.json")["tables"]["keen_vs_akt"]
    fam_k, fro_k = [], []
    for cid, ds in (("GN1", "assist2009"), ("GN2", "assist2015")):
        x = by(ka, dataset=ds)
        b, c = x["boot_original_minus_akt"], x["boot_causal_minus_akt"]
        cell(f"{cid} KeenKT - AKT {ds}", x["verdict_original"], gain_label(b["ci"]), f"d {b['d']:+.5f}, CI [{b['ci'][0]:+.5f}, {b['ci'][1]:+.5f}]")
        fixed = "修复后低于 AKT" if c["ci"][1] < 0 else ("修复后仍高于 AKT" if c["ci"][0] > 0 else "修复后与 AKT 未区分")
        cell(f"(other) fixed - AKT {ds}", x["verdict_causal"], fixed, f"CI [{c['ci'][0]:+.5f}, {c['ci'][1]:+.5f}]")
        fam_k += [b["p"], c["p"]]
        fro_k += [x["p_holm_original"], x["p_holm_causal"]]
    g5 = load("p2_stats3/g5/result.json")["tables"]["tabD_gains"]
    fam_d, fro_d = [], []
    for ds in ("assist2009", "nips_task34", "ednet"):
        for bl in ("qikt", "akt", "simplekt"):
            x = by(g5, dataset=ds, baseline=bl)
            b = x["boot_plain"]
            cell(f"D DenoiseKT - {bl} {ds}", x["verdict"], gain_label(b["ci"]), f"d {b['d']:+.5f}, CI [{b['ci'][0]:+.5f}, {b['ci'][1]:+.5f}]")
            fam_d.append(b["p"])
            fro_d.append(x["p_holm"])
    ira = load("p2_abstract_counts/ira_interface.json")
    for x in ira:
        cell(f"{x['cell']} IR anchor {x['family']} {x['dataset']}", x["verdict"], gain_label(x["ci"]),
             f"d {x['d']:+.5f}, CI [{x['ci'][0]:+.5f}, {x['ci'][1]:+.5f}]")
    ab = load("p2_stats3/g1r/result.json")["tables"]["AB_reads_future"]
    for ds in ("assist2009", "assist2015"):
        x = by(ab, dataset=ds)
        rf = x["gap_in_sd"] > 3 and x["boot"]["ci"][0] > 0
        cell(f"(other) G1R A-B {ds}", x["verdict"], "预测读到了未来作答" if rf else "标准未满足",
             f"gap {x['gap_in_sd']:.1f} seed SD, CI lower {x['boot']['ci'][0]:+.5f}")
    print(f"-- labels: {n_ok}/{n} recomputed labels equal the frozen labels (24 registered cells + 4 other KeenKT cells)")

    ir_tables = load("p2_stats3ir/ira_err1/result.json")["tables"]
    fam_i, fro_i = ir_family(ir_tables)
    say(n == 28 and len(ira) == 5, "28 checks including five IR rows")
    for row in ir_tables["gains_erratum_version (Holm over five; four from the first reading)"]:
        ref = by(ira, family=row["family"], dataset=row["dataset"])
        say(ref["ci"] == row["boot"]["ci"] and ref["verdict"] == row["verdict"] and ref["d"] == row["boot"]["d"],
            "model-specific IR evidence agrees with the registered abstract interface")
    for name, ps, fro in (("KeenKT vs AKT (4)", fam_k, fro_k), ("DenoiseKT (9)", fam_d, fro_d), ("IR anchors (5)", fam_i, fro_i)):
        adj = holm(ps)
        same = len(adj) == len(fro) and all(abs(a - f) < 1e-12 for a, f in zip(adj, fro))
        say(same, f"Holm family {name}: raw {ps} -> adjusted {[round(a, 4) for a in adj]} | frozen {fro}")

    # 3. registered abstract counts, rerun on the shipped outputs
    with tempfile.TemporaryDirectory() as td:
        a = ["--g1r", "p2_stats3/g1r/result.json", "--g1p", "p2_stats3/g1p/result.json", "--g2", "p2_stats3/g2/result.json",
             "--err1", "p2_stats2_err1/p2_stats2.json", "--keen_akt", "p2_stats3/keen_akt/result.json",
             "--g5", "p2_stats3/g5/result.json", "--ira", "p2_abstract_counts/ira_interface.json",
             "--g2d", "p2_stats3/g2d/result.json", "--audit", "p2_abstract_counts/g4e_audit_record.json"]
        a = [x if x.startswith("--") else str(FO / x) for x in a]
        r1 = subprocess.run([sys.executable, "-I", str(ROOT / "study" / "p2_abstract_rows.py"), "--out", str(Path(td) / "rows.json")] + a,
                            capture_output=True, text=True, encoding="utf-8")
        r2 = subprocess.run([sys.executable, "-I", str(ROOT / "study" / "p2_abstract_counts.py"), "--input", str(Path(td) / "rows.json"),
                             "--out", td], capture_output=True, text=True, encoding="utf-8")
        ok = r1.returncode == 0 and r2.returncode == 0
        new = (Path(td) / "abstract_counts.tex").read_text(encoding="utf-8") if ok else ""
        old = (FO / "p2_abstract_counts" / "abstract_counts.tex").read_text(encoding="utf-8")
        rows_new = json.loads((Path(td) / "rows.json").read_text(encoding="utf-8"))["rows"] if ok else []
        rows_old = load("p2_abstract_counts/rows.json")["rows"]
        # line 1 is a comment naming the generator's folder (p2/ on the cluster, study/ here); every macro must agree
        say(ok and new.splitlines()[1:] == old.splitlines()[1:],
            "registered count generator on the shipped outputs reproduces every macro of abstract_counts.tex"
            + ("" if ok else f" (rc {r1.returncode}/{r2.returncode}: {r1.stdout[-200:]}{r1.stderr[-300:]}{r2.stdout[-200:]}{r2.stderr[-300:]})"))
        say(rows_new == rows_old, "registered mapping on the shipped outputs reproduces rows.json (all rows)")

    # post hoc comparability classes (not registered; no count above changes)
    pc = ROOT / "supplement" / "comparability_posthoc.csv"
    if pc.exists():
        rows = list(csv.DictReader(pc.open(encoding="utf-8")))
        tally = {}
        for r in rows:
            tally[r["class"]] = tally.get(r["class"], 0) + 1
        print(f"-- post hoc comparability classes of the {len(rows)} registered cells (supplement/comparability_posthoc.csv): {tally}")

    print("ALL AGREE" if not FAIL else f"{len(FAIL)} DIFFERENCES")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
