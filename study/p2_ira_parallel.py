"""This study, addendum 1f part 6 (1F-PR-IRA-7): the two IRA statistics registered in addendum 1e part 2 that the frozen IRA
reader does not compute, run by the IRA entry study/P2STATS3IR3.sbatch right after the reading, in the same job, on the
same prediction files (registered labels, intervals and Holm p of the reading are never changed):
  (i) the dated side-by-side analysis of 9.8.4 "两套重抽子流" (plan:332, plan:349): the two NIPS34 gains (sparseKT, AT-DKT)
      re-drawn with ONE shared learner substream "IRA|shared|nips_task34" (the same weights in every draw for both), the
      other three gains as in the registered reading (their model-specific substreams); B = 2000, seed 2027; Holm over these
      five raw p on its own; direction labels from this version's uncorrected interval and point;
  (ii) the seed-combination ranges of 9.8.4 / 1E-G5-8 (round 29): per gain, on the common events of the registered
      alignment, every arm fixes one seed through the five folds; per-fold contrast with full weights, equal-weight mean of
      the five folds; AT-DKT - DKT 3 x 3 = 9 combinations, sparseKT (soft + topK) / 2 - SAKT 3 x 3 x 3 = 27; min, max, and
      the mark "跨 0" only when min < 0 < max (strict, as 1E-G5-8); the mean of the combinations equals the registered point
      estimate (checked).
The frozen reading code is imported and not changed: p2_stats3ir2.py (8ca9e435...) over p2_stats3ir.py (4e12b710...),
p2_stats3 (48fadda5...), p2_stats2 (d65080d9...); boot_combo, read_cells, align are the frozen functions. A gain that the
registered reading did not judge (no interval in result.json) keeps its family place with p = 1 and gets no range.
Output: <out>/parallel_shared_ranges.{json,md}. Stdout: counts only (1E-0-4). Exit 0 done; 3 unrecognised; 4 code MD5.
  python -I study/p2_ira_parallel.py --kit <kit> --out p2_results/p2_stats3ir/ira --result p2_results/p2_stats3ir/ira/result.json
"""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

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
sys.path.insert(0, str(HERE))
MD5 = {"p2_stats3ir2.py": "8ca9e435cbaa1f5cc2e2fa7058964113", "p2_stats3ir.py": "4e12b7104cae0e64b88644b3d8cb970a",
       "p2_stats3.py": "48fadda58fb6adddc85c9c6b8557212b", "p2_stats2.py": "d65080d936eea43ba5b7811d4d2174fe"}
SHARED = "IRA|shared|nips_task34"


def md5_lf(p):
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


def holm(ps):
    """Holm step-down (as p2_stats2.holm) over a list without None."""
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); adj = [None] * m; run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def label(ci):
    lo, hi = ci
    return "增益方向复现" if lo > 0 else ("方向相反" if hi < 0 else "未区分")


def seed_ranges(arms, w, folds=(0, 1, 2, 3, 4)):
    """arms: name -> units (fold, seed, prep with .auc()); w: name -> weight. Every arm fixes one seed through the folds."""
    names = list(arms)
    auc = {a: {(u["fold"], int(u["seed"])): u["prep"].auc() for u in arms[a]} for a in names}
    seeds = {a: sorted({int(u["seed"]) for u in arms[a]}) for a in names}
    combos = []
    for combo in itertools.product(*[seeds[a] for a in names]):
        per = []
        for f in folds:
            ks = [(f, s) for s in combo]
            if not all(k in auc[a] for a, k in zip(names, ks)):
                per = None; break
            per.append(sum(w[a] * auc[a][k] for a, k in zip(names, ks)))
        combos.append({"seeds": dict(zip(names, combo)), "d": float(np.mean(per)) if per else None})
    vals = [c["d"] for c in combos if c["d"] is not None]
    reg = float(np.mean([sum(w[a] * np.mean([auc[a][(f, s)] for s in seeds[a]]) for a in names) for f in folds])) \
        if len(vals) == len(combos) else None
    out = {"n_combinations": len(combos), "n_complete": len(vals), "combinations": combos}
    if vals and len(vals) == len(combos):
        lo, hi = min(vals), max(vals)
        out.update(min=lo, max=hi, spans_0=bool(lo < 0 < hi), mark="跨 0：表 gains 该行加标记" if lo < 0 < hi else "不跨 0",
                   mean_of_combinations=float(np.mean(vals)), registered_point_recomputed=reg)
    else:
        out.update(min=None, max=None, spans_0=None, mark="未完成（组合不全）")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", required=True); ap.add_argument("--result", required=True)
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    A = ap.parse_args(argv)
    bad = [f for f, m in MD5.items() if md5_lf(HERE / f) != m]
    if bad:
        print(f"P2_IRA_PARALLEL refused: not the registered files {bad}", flush=True); return 4
    import p2_stats3ir2 as IR2  # noqa: F401  (swaps the published-value table, as the reading does; no value used here)
    import p2_stats3ir as IR
    import p2_stats2 as S2
    import p2_stats3 as S3
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    reg = json.load(open(A.result, encoding="utf-8"))
    gains_reg = {(g["family"], g["dataset"]): g for g in reg["tables"][IR2.GAIN_KEY]}
    ns = argparse.Namespace(kit=A.kit, out=A.out, B=A.B, seed=A.seed, names_only=False, group="ira", allow_md5="")
    S2.OPENED.clear()
    R = S3.Run(ns, "ira")
    IR.ledger(R)
    if R.L.unrecognised:
        print(f"[ira-parallel] STOP: {len(R.L.unrecognised)} unrecognised name(s); no result file opened", flush=True); return 3
    R.cells = {}
    for ds in IR.CELLS:
        R.cells[ds], _ = IR.read_cells(R, ds)
    rows = []
    for fam, ds in IR.GAINS:
        if fam == "sparsekt":
            arms, w = ("sparsekt_soft", "sparsekt_topk", "sakt"), {"sparsekt_soft": 0.5, "sparsekt_topk": 0.5, "sakt": -1.0}
        else:
            arms, w = ("atdkt", "dkt"), {"atdkt": 1.0, "dkt": -1.0}
        g = gains_reg.get((fam, ds)) or {}
        row = {"family": fam, "dataset": ds, "registered_verdict": g.get("verdict"), "registered_p_holm": g.get("p_holm")}
        if not g.get("boot"):
            row.update(version="冻结读器未判：保留家族位置，p = 1", p_raw=None, seed_ranges=None); rows.append(row); continue
        nL, ncom, ndrop = IR.align(R, ds, arms)
        units = {a: R.cells[ds][a] for a in arms}
        sr = seed_ranges(units, w)
        sr["mean_minus_registered_point"] = (sr["mean_of_combinations"] - g["boot"]["d"]) if sr.get("mean_of_combinations") is not None else None
        if ds == "nips_task34":
            bt = IR.boot_combo(units, w, nL, A.B, S2.rng_for(A.seed, SHARED))
            row.update(version=f"共用子流 {SHARED}", boot=bt, p_raw=bt["p"], label=label(bt["ci"]) if bt and bt.get("p") is not None else "未完成")
        else:
            b = g["boot"]
            row.update(version="模型专属子流（与登记读取相同，照列）", boot=b, p_raw=b.get("p"), label=g.get("verdict"))
        row["seed_ranges"] = sr; row["positions"] = {"common": ncom, "dropped_question_or_label": ndrop}
        rows.append(row)
    for r, a in zip(rows, holm([r["p_raw"] if r.get("p_raw") is not None else 1.0 for r in rows])):
        r["p_holm_parallel"] = a
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    res = {"rule": "addendum 1e part 2 9.8.4 (two substream versions; seed-combination ranges); addendum 1f part 6 1F-PR-IRA-7",
           "B": A.B, "seed": A.seed, "shared_substream": SHARED, "rows": rows, "opened_files": sorted(set(S2.OPENED))}
    with open(out / "parallel_shared_ranges.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    md = ["# IRA: shared NIPS34 substream (dated side-by-side) and seed-combination ranges (registered labels unchanged)", ""]
    for r in rows:
        sr = r.get("seed_ranges") or {}
        b = r.get("boot") or {}
        md.append(f"- {r['family']} {r['dataset']}: {r['version']}; d {b.get('d')}; CI {b.get('ci')}; raw p {r.get('p_raw')}; "
                  f"label {r.get('label')}; Holm p (this version) {r['p_holm_parallel']}; seed combinations {sr.get('n_complete')}/"
                  f"{sr.get('n_combinations')} [{sr.get('min')}, {sr.get('max')}] {sr.get('mark')}")
    with open(out / "parallel_shared_ranges.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"P2_IRA_PARALLEL_DONE: {len(rows)} gains; ranges {sum(1 for r in rows if r.get('seed_ranges'))}; "
          f"opened {len(set(S2.OPENED))} result files", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
