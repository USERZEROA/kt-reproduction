"""This study: statistics, addendum 1d: FINER's own pipeline with the DKT baseline (P2R2-S8) and with official + out-of-fold
tries (P2R2-S12), next to G2. New file; study/p2_stats3.py (imported for its helpers) and study/p2_stats2.py are not changed,
and both are checked against their registered MD5s before anything is read.

One group, g2d, read once, after G2 has been read by p2_stats3 --group g2 (it refuses to run before that):
  S8   p2_results/finer_own_dkt/finer_own_dkt_assist2009_d<1-5>_s<1-3>_readme.json (study/finer_own_dkt.py)
       paired by (data fold, training seed) with G2's official, shortcut-free (fixed) and shortcut-free + OOF runs:
       mean difference and its size in seed SD of DKT; "去掉捷径后仍有增益" when shortcut-free - DKT > 3 seed SD of DKT
       (15 + 15 runs; otherwise "未完成"); FINER Table I's gain only beside (transcribed when writing, not here).
  S12  p2_results/finer_own_s12/finer_own_assist2009_official_oof_d<1-5>_s<1-3>_readme.json (study/finer_own.py --variant
       official --oof): cost = official + OOF - shortcut-free + OOF over the 15 pairs, size in seed SD of shortcut-free
       + OOF (G2); described only.
Every reading: names-only ledger first (unrecognised -> stop before opening anything); content must match the name.

python -I study/p2_stats3d.py --group g2d [--kit .] [--out DIR] [--names_only]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_stats3 as S3  # noqa: E402

S2 = S3.S2
S3_MD5 = "48fadda58fb6adddc85c9c6b8557212b"
RX_DKT = re.compile(r"finer_own_dkt_assist2009_d([1-5])_s(\d+)_(readme|code)\.json")
RX_OWN = S3.RX_FOWN
CELLS = [(d, s) for d in (1, 2, 3, 4, 5) for s in (1, 2, 3)]
LAB_S8 = ("去掉捷径后仍有增益", "去掉捷径后的增益不超过 3 个种子 SD")


def ledger(R):
    L = R.L
    for p in S2._iter(R.kit / "p2_results" / "finer_own_dkt"):
        m = RX_DKT.fullmatch(p.name)
        if not m or m.group(3) != "readme":
            L.unrecognised.append(L.rel(p)); continue
        L.add("assist2009_finer110", "finer_own_dkt", "dkt", "readme", int(m.group(1)), int(m.group(2)), "finer_own_dkt", p)
    for p in S2._iter(R.kit / "p2_results" / "finer_own_s12"):
        m = RX_OWN.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        if m.group(6) == "_pred.npz":
            continue
        if (m.group(1), m.group(2), m.group(5)) != ("official", "_oof", "readme"):
            L.unrecognised.append(L.rel(p)); continue
        L.add("assist2009_finer110", "finer_own", "official_oof", "readme", int(m.group(3)), int(m.group(4)), "finer_own (S12)", p)
    for p in S2._iter(R.kit / "p2_results" / "finer_own"):                       # G2 (opened by --group g2), readme only
        m = RX_OWN.fullmatch(p.name)
        if m and m.group(6) == ".json" and m.group(5) == "readme" and (m.group(1) + (m.group(2) or "")) in S3.FOWN_VERS:
            L.add("assist2009_finer110", "finer_own", m.group(1) + (m.group(2) or ""), "readme", int(m.group(3)), int(m.group(4)),
                  "finer_own (G2)", p, role="reference")
    L.expect("S8: DKT in FINER's own pipeline, data folds 1-5 x seeds 1-3", [("assist2009_finer110", "finer_own_dkt", "dkt", "readme", d, s)
                                                                            for d, s in CELLS])
    L.expect("S12: official + OOF in FINER's own pipeline, data folds 1-5 x seeds 1-3",
             [("assist2009_finer110", "finer_own", "official_oof", "readme", d, s) for d, s in CELLS])


def load(R, role, version, model, check):
    L = R.L; vals, probs = {}, []
    for d, s in CELLS:
        x, st = S2.resolve(L.find(role=role, model=model, version=version, fold=d, seed=s), lambda r: S2.jload(L.kit / r["path"]), version)
        if x is None:
            probs.append(f"{version} d{d} s{s}: {st}"); continue
        if not check(x, d, s) or S2.num(x.get("test_auc_finer")) is None:
            probs.append(f"{version} d{d} s{s}: content does not match the name"); continue
        vals[(d, s)] = float(x["test_auc_finer"])
    return vals, probs


def by_fold(vals):
    t = {}
    for (d, s), v in sorted(vals.items()):
        t.setdefault(d, []).append(v)
    return t


def pair(a, b):
    com = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in com]
    return (float(np.mean(diffs)) if diffs else None), len(com)


def read(R):
    if not (R.kit / "p2_results" / "p2_stats3" / "g2" / "result.json").exists():
        R.note("STOP: G2 has not been read by p2_stats3 --group g2 yet; g2d would open G2 for the first time (addendum 1d)")
        return
    own = lambda var: (lambda x, d, s: x.get("dataset") == "assist2009" and int(x.get("data_fold", -1)) == d and int(x.get("train_seed", -1)) == s
                       and x.get("variant") == var and x.get("config") == "readme" and not x.get("smoke"))
    dkt_ok = lambda x, d, s: (x.get("script") == "finer_own_dkt.py" and x.get("model_type") == "DKT" and x.get("dataset") == "assist2009"
                              and int(x.get("data_fold", -1)) == d and int(x.get("train_seed", -1)) == s and x.get("config") == "readme"
                              and not x.get("smoke"))
    dkt, p1 = load(R, "main", "dkt", "finer_own_dkt", dkt_ok)
    s12, p2 = load(R, "main", "official_oof", "finer_own", own("official+oof"))
    g2 = {}
    p3 = []
    for v, var in (("official", "official"), ("fixed", "fixed"), ("fixed_oof", "fixed+oof")):
        g2[v], pp = load(R, "reference", v, "finer_own", own(var)); p3 += pp
    n_d, m_d, sd_d = S3.tab_stats(by_fold(dkt))
    full = lambda x: len(x) == len(CELLS)
    S8 = {"dkt": {"n": n_d, "mean": m_d, "seed_sd": sd_d}, "pairs": {}, "problems": p1 + p3}
    for v in ("official", "fixed", "fixed_oof"):
        mu, n = pair(g2[v], dkt)
        S8["pairs"][f"{v} - DKT"] = {"n_pairs": n, "mean": mu, "in_seed_sd_of_dkt": (mu / sd_d) if (mu is not None and sd_d) else None}
    if full(dkt) and full(g2["fixed"]) and sd_d:
        gain = S8["pairs"]["fixed - DKT"]["mean"]
        S8["verdict"] = LAB_S8[0] if gain > 3 * sd_d else LAB_S8[1]
    else:
        S8["verdict"] = S3.LAB["incomplete"]
    S8["beside"] = "FINER 论文表 I 中 FINER-DKT − DKT 的增益：写作时从原文转录、核对，只并列"
    n_f, m_f, sd_f = S3.tab_stats(by_fold(g2["fixed_oof"]))
    mu, n = pair(s12, g2["fixed_oof"])
    S12 = {"official_oof": dict(zip(("n", "mean", "seed_sd"), S3.tab_stats(by_fold(s12)))),
           "fixed_oof (G2)": {"n": n_f, "mean": m_f, "seed_sd": sd_f}, "n_pairs": n,
           "cost_official_oof_minus_fixed_oof": mu if (full(s12) and full(g2["fixed_oof"])) else None,
           "cost_in_seed_sd_of_fixed_oof": (mu / sd_f) if (mu is not None and sd_f and full(s12) and full(g2["fixed_oof"])) else None,
           "status": "完整（15 对）" if (full(s12) and full(g2["fixed_oof"])) else S3.LAB["incomplete"], "problems": p2}
    R.res["tables"]["S8_dkt_baseline"] = S8; R.res["tables"]["S12_official_oof"] = S12
    fmt = S3.fmt
    R.md += ["", "## S8: DKT in FINER's own pipeline (readme configuration), paired with G2 by data fold and seed", "",
             f"- DKT {fmt(m_d)} over {n_d} runs, seed SD {fmt(sd_d, nd=3)}"]
    for k, x in S8["pairs"].items():
        R.md.append(f"- {k}: {fmt(x['mean'])} over {x['n_pairs']} pairs = {x['in_seed_sd_of_dkt'] and round(x['in_seed_sd_of_dkt'], 1)} seed SD of DKT")
    R.md += [f"- verdict (shortcut-free - DKT > 3 seed SD of DKT): {S8['verdict']}; {S8['beside']}",
             "", "## S12: official + OOF minus shortcut-free + OOF (FINER's own pipeline; described only)", "",
             f"- cost {fmt(S12['cost_official_oof_minus_fixed_oof'])} over {n} pairs = "
             f"{S12['cost_in_seed_sd_of_fixed_oof'] and round(S12['cost_in_seed_sd_of_fixed_oof'], 1)} seed SD of shortcut-free + OOF; {S12['status']}"]
    for p in (p1 + p2 + p3)[:12]:
        R.md.append(f"- problem: {p}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="g2d", choices=["g2d"])
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--names_only", action="store_true")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    for mod, want in ((S3, S3_MD5), (S2, S3.S2_MD5)):
        got = S3.md5_lf(Path(mod.__file__))
        if got != want:
            print(f"{Path(mod.__file__).name} MD5 {got} is not the registered {want}: refusing to run", flush=True)
            return 4
    S2.OPENED.clear()
    R = S3.Run(A, "g2d")
    ledger(R)
    names = S3.write_ledger(R, "ledger_names")
    print(f"[g2d] names-only ledger: {len(R.L.rows)} rows; unrecognised {len(R.L.unrecognised)}; missing groups {len(names['missing'])}; "
          f"result files opened so far {len(S2.OPENED)}", flush=True)
    if A.names_only:
        return 0
    if R.L.unrecognised:
        print(f"[g2d] STOP: {len(R.L.unrecognised)} unrecognised name(s); no result file opened", flush=True)
        return 3
    read(R)
    R.res["p2_stats3_md5"] = S3_MD5; R.res["p2_stats3d_md5"] = S3.md5_lf(Path(__file__))
    S3.finish(R)
    return 0


if __name__ == "__main__":
    sys.exit(main())
