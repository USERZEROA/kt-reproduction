"""This study, addendum 1f part 6 (1F-PR-IRA): the side-by-side interpretation of plan:371 for the five-member IRA Holm family
(addendum 1e part 2, 9.8.4, third bullet of "IRA 读前的核验与写法"). The frozen reader's output is listed as it stands;
this file adds a separate, dated reading of it and never changes a registered label, interval, p or Holm p.

For each of the five gain cells of the frozen IRA result (p2_results/p2_stats3ir/ira/result.json, written by
p2_stats3ir2.py through the entry), with the fixed B = 2000 draws:
  * no interval in the frozen output (cell not judged)        -> kept in its family place, internal p = 1
  * the full-weight point estimate is defined and some of the B draws left a needed arm's fit without one class
    (frozen n_nan_replicates > 0)                              -> point estimate and effective draws / B are listed; the
                                                                  fixed-draw interval, raw p and interval direction are
                                                                  "不可判"; internal p = 1
  * n_nan_replicates missing from the frozen record            -> "有效抽数未核"; internal p = 1
  * otherwise                                                  -> frozen interval, raw p and direction (4.7, published
                                                                  direction positive) as they stand
Holm over the five internal p (cells keep their places). Stdout: counts only.
  python -I study/p2_ira_holm371.py --result p2_results/p2_stats3ir/ira/result.json --out p2_results/p2_stats3ir/ira
"""
import argparse
import json
import sys
from pathlib import Path

GAIN_KEY = "gains (decision cells; Holm family = the gains judged here)"
UNDECIDABLE = "不可判"


def holm(ps):
    """Holm step-down adjusted p (as p2_stats2.holm, for a list without None)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); adj = [None] * m; run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def direction(ci):
    lo, hi = ci
    return "增益方向复现" if lo > 0 else ("方向相反" if hi < 0 else "未区分")


def parallel(gains, B=2000):
    rows = []
    for g in gains:
        b = g.get("boot")
        r = {"family": g.get("family"), "dataset": g.get("dataset"), "frozen_verdict": g.get("verdict"), "frozen_p_holm": g.get("p_holm")}
        if not b:
            r.update(status="冻结读器没有区间（未判）", d=None, effective_draws=None, ci=None, p_raw=None, direction=None, p_internal=1.0)
        elif "n_nan_replicates" not in b:
            r.update(status="有效抽数未核", d=b.get("d"), effective_draws=None, ci=UNDECIDABLE, p_raw=UNDECIDABLE, direction=UNDECIDABLE,
                     p_internal=1.0)
        elif int(b["n_nan_replicates"]) > 0:
            n = int(b.get("B", B)); k = n - int(b["n_nan_replicates"])
            r.update(status="有无定义抽：区间、原始 p 与方向不可判", d=b.get("d"), effective_draws=f"{k}/{n}", ci=UNDECIDABLE,
                     p_raw=UNDECIDABLE, direction=UNDECIDABLE, p_internal=1.0)
        else:
            n = int(b.get("B", B))
            r.update(status="全部抽有定义", d=b.get("d"), effective_draws=f"{n}/{n}", ci=b.get("ci"), p_raw=b.get("p"),
                     direction=direction(b["ci"]), p_internal=float(b["p"]) if b.get("p") is not None else 1.0)
        rows.append(r)
    for r, a in zip(rows, holm([r["p_internal"] for r in rows])):
        r["p_holm_parallel"] = a
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True); ap.add_argument("--out", required=True)
    A = ap.parse_args(argv)
    res = json.load(open(A.result, encoding="utf-8"))
    gains = res["tables"][GAIN_KEY]
    rows = parallel(gains, int((res.get("args") or {}).get("B", 2000)))
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "parallel_371.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"rule": "plan:371 side-by-side interpretation (addendum 1e part 2 9.8.4; 1f part 6); registered labels unchanged",
                   "source": str(A.result), "rows": rows}, fh, indent=1, ensure_ascii=False)
    md = ["# IRA: plan:371 side-by-side interpretation of the five-member Holm family (registered labels unchanged)", ""]
    for r in rows:
        md.append(f"- {r['family']} {r['dataset']}: {r['status']}; d {r['d']}; effective draws {r['effective_draws']}; CI {r['ci']}; "
                  f"raw p {r['p_raw']}; direction {r['direction']}; internal p {r['p_internal']}; Holm p (parallel) {r['p_holm_parallel']}; "
                  f"frozen: {r['frozen_verdict']}, Holm p {r['frozen_p_holm']}")
    with open(out / "parallel_371.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"IRA_HOLM371_DONE: {len(rows)} cells; undecidable {sum(r['ci'] == UNDECIDABLE for r in rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
