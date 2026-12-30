"""This study, addendum 1f, S7 (P2R2-S7; 1F-S7-1..7 of part 2, section 10.6; reading rules 1F-PR-S7 of part 6): the reading
code of the kt19c prefix audit applied to the FINER port (adapter study/kt19f_finer_audit.py, MD5 f2d0fbf8...).
Inputs (job J14, 8 files): p2_results/kt19f_finer/<assist2009|assist2017>/kt19f_<official|shortcut_free>_<precomputed|recompute>.json
  python -I study/p2_stats3s7.py --names_only      ledger from file names only (opens no result file)
  python -I study/p2_stats3s7.py                   the one reading (only through study/P2STATS3S7.sbatch)
Names-only ledger first: any other name under p2_results/kt19f_finer (smoke outputs *_smoke.json included, sub-folders,
files at the top) is "unrecognised" and the full reading stops before any file is opened (exit 3).
File checks (a file that fails one is not used; its cells are "缺（内容与登记不符）"): script_md5 = the registered adapter,
kt18b_md5 / kt19c_md5 = the registered files, dataset / version / trend equal to the name, no smoke trie cap, exactly the six
conditions init{0,1,2} and init{0,1,2}_rerand. Settings other than 20 batches x 16 rows x 3 cuts, tol 1e-6 are noted.
Condition status (criteria section 4.8, R2-G4-1), recomputed from the raw values; every stored verdict field
(verdict, fails, control_c_responds, f_verdict as a verdict) is ignored:
  通过         c measured (n > 0) with max |dp| > 1e-6, and a, b, d, e each measured (n > 0, finite max) with max |dp| < 1e-6
  otherwise in this order: 无法运行 (an error record) / 读出不一致（不判） (readout check max |dp| > 1e-6 or missing;
  1F-PR-S7) / 不通过 (lists the checks with max >= 1e-6) / c 无响应 / 未完测 / 缺 (no record).
  (f) batch-mate checks are reported apart and do not change the status; repeat_same_input_max_dp >= 1e-6 is flagged
  "不确定性" without changing the status.
Aggregate of the six conditions per (dataset, version, trend) (R2-G4-2): 通过 iff all six pass; any 不通过 -> 不通过 with
the union of the checks read; otherwise 无法运行 / 读出不一致（不判） / c 无响应 / 未完测 / 缺, first that applies.
Expectations written before the runs (1F-S7-4): precomputed trends: both versions pass on both datasets; recomputed trends:
official on AS2017 不通过 with (b) among the checks read, shortcut-free passes, both pass on AS2009. Each cell is marked
符合预期 / 不符（照实写） / 未判（缺）.
Exposure and detection (1F-S7-5), apart from the status: rows audited, rows with h > 0, sums of n, h and of the cuts
already triggered in the original sequence; per row and seed 1 - (1 - h/n)^n_cuts; over the seeds, whose cut streams are
independent, 1 - (1 - h/n)^(n_cuts x seeds); the two modes of one seed share their cuts and are not counted twice.
Detection rate = exposed drawn cuts with check b >= tol / exposed drawn cuts, per mode summed over seeds; zero exposure and
exposure with every response below the threshold are written apart.
Output: p2_results/p2_stats3s7/s7/{ledger_names.json, ledger_names.md, result.json, result.md}; stdout: counts and the
completion line only (1E-0-4).
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

KT19F_MD5 = "f2d0fbf8bb8e96164fc95241e68d0ae3"
KT18B_MD5 = "e8f4582bcdd4901e7e7ad983f520e915"
KT19C_MD5 = "b062c7780ddf041d32fd7eb8daa4cf9a"
DS = ("assist2009", "assist2017")
VERSIONS = ("official", "shortcut_free")
TRENDS = ("precomputed", "recompute")
SEEDS = (0, 1, 2)
CONDS = tuple(f"init{s}{m}" for s in SEEDS for m in ("", "_rerand"))
TOL = 1e-6
SETTINGS = {"batches": 20, "batch": 16, "n_cuts": 3, "tol": 1e-6}
RX = re.compile(r"kt19f_(official|shortcut_free)_(precomputed|recompute)\.json")
ORDER = ("无法运行", "读出不一致（不判）", "c 无响应", "未完测", "缺")
OPENED = []
PLACEMENT = ("1F-S7-6: the blind-spot paragraph of the paper cites only the results of the two trend treatments (i) "
             "precomputed and (ii) recomputed and the trigger counts; everything else stays in the repository table")


def expected(ds, version, trend):
    """1F-S7-4, written before the runs."""
    if trend == "precomputed":
        return "通过"
    if ds == "assist2017" and version == "official":
        return "不通过（b）"
    return "通过"


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def measured(S, k):
    x = S.get(k)
    return isinstance(x, dict) and (x.get("n") or 0) > 0 and fnum(x.get("max")) is not None


def cond_status(S):
    """One condition (seed, mode): status by section 4.8 / R2-G4-1 from the raw values."""
    if S is None:
        return {"status": "缺", "reads": []}
    if not isinstance(S, dict) or "error" in S:
        return {"status": "无法运行", "reads": [], "error": (S or {}).get("error") if isinstance(S, dict) else str(S)[:200]}
    out = {"reads": [k for k in "abde" if measured(S, k) and fnum(S[k]["max"]) >= TOL],
           "unmeasured": [k for k in "abde" if not measured(S, k)],
           "c_responds": bool(measured(S, "c") and fnum(S["c"]["max"]) > TOL)}
    rc = S.get("readout_check") if isinstance(S.get("readout_check"), dict) else {}
    rmx = fnum(rc.get("max_abs_dp"))
    out["readout_max_abs_dp"] = rmx
    out["readout_ok"] = bool(rmx is not None and rmx <= TOL)
    rep = fnum(S.get("repeat_same_input_max_dp"))
    out["repeat_same_input_max_dp"] = rep
    out["nondeterministic"] = bool(rep is not None and rep >= TOL)
    out["f"] = {k: v for k, v in S.items() if k.startswith("f") and k not in ("fails",) and k != "f_verdict"}
    out["f_class"] = S.get("f_verdict")                       # batch-mate class, reported apart (judged at 1e-5)
    if not out["readout_ok"]:
        out["status"] = "读出不一致（不判）"
    elif out["reads"]:
        out["status"] = "不通过"
    elif not out["c_responds"]:
        out["status"] = "c 无响应"
    elif out["unmeasured"]:
        out["status"] = "未完测"
    else:
        out["status"] = "通过"
    return out


def aggregate(sts):
    """R2-G4-2 over the six conditions of one cell."""
    st = [s["status"] for s in sts]
    if st and all(s == "通过" for s in st) and len(st) == len(CONDS):
        return "通过", []
    if "不通过" in st:
        return "不通过", sorted({k for s in sts for k in s.get("reads", [])})
    for o in ORDER:
        if o in st:
            return o, []
    return "缺", []


def match(exp, agg, reads):
    if agg in ("缺", "缺（内容与登记不符）"):
        return "未判（缺）"
    if exp == "通过":
        return "符合预期" if agg == "通过" else "不符（照实写）"
    return "符合预期" if (agg == "不通过" and "b" in reads) else "不符（照实写）"


def exposure(doc):
    """1F-S7-5 for one file: row exposure (one seed, over the seeds) and per-mode detection."""
    rows = [r for r in (doc.get("rows_detail") or []) if (r.get("len") or 0) >= 6 and (r.get("n") or 0) > 0]
    nc = int(doc.get("n_cuts") or 3)
    seeds = sorted({int(k[4]) for k in (doc.get("conditions") or {}) if re.fullmatch(r"init\d(_rerand)?", k)})
    k_all = nc * len(seeds)
    one = [1 - (1 - r["h"] / r["n"]) ** nc for r in rows]
    allp = [1 - (1 - r["h"] / r["n"]) ** k_all for r in rows]
    out = {"rows": doc.get("rows"), "rows_audited_with_n": len(rows), "n_cuts": nc, "seeds": seeds,
           "exposure_probability_one_seed_mean_per_row": (sum(one) / len(one)) if one else None,
           "exposure_probability_all_seeds_mean_per_row": (sum(allp) / len(allp)) if allp else None,
           "note": "seeds independent: 1 - (1 - h/n)^(n_cuts x seeds); the two modes of one seed share their cuts (not counted twice)",
           "detection": {}}
    for mode, suf in (("as_built", ""), ("rerandomised", "_rerand")):
        ex = hit = 0; got = 0
        for s in seeds:
            c = (doc.get("conditions") or {}).get(f"init{s}{suf}")
            e = c.get("exposure") if isinstance(c, dict) else None
            if isinstance(e, dict):
                got += 1; ex += int(e.get("exposed_draws") or 0); hit += int(e.get("exposed_draws_b_ge_tol") or 0)
        if not got:
            txt = "未记录"
        elif ex == 0:
            txt = "0 次暴露（抽到的切点都不在 h 内；不是检出失败）"
        elif hit == 0:
            txt = f"暴露 {ex} 次，响应都低于阈值"
        else:
            txt = f"暴露 {ex} 次，检出 {hit} 次"
        out["detection"][mode] = {"conditions": got, "exposed_drawn_cuts": ex, "exposed_b_ge_tol": hit,
                                  "detection_rate_given_exposure": (hit / ex) if ex else None, "text": txt}
    return out


def names(kit):
    root = kit / "p2_results" / "kt19f_finer"
    found, unrec = {}, []
    if root.is_dir():
        for p in sorted(root.iterdir(), key=lambda x: x.name):
            if p.is_dir() and p.name in DS:
                for q in sorted(p.iterdir(), key=lambda x: x.name):
                    m = RX.fullmatch(q.name) if q.is_file() else None
                    if m:
                        found[(p.name, m.group(1), m.group(2))] = q
                    else:
                        unrec.append(str(q.relative_to(kit)))
            else:
                unrec.append(str(p.relative_to(kit)))
    want = [(d, v, t) for d in DS for v in VERSIONS for t in TRENDS]
    miss = [k for k in want if k not in found]
    return found, unrec, miss, want


def write_names(out, kit, found, unrec, miss, want):
    led = {"group": "s7", "expected": len(want), "files": [{"dataset": d, "version": v, "trend": t, "path": str(found[(d, v, t)].relative_to(kit))}
                                                            for (d, v, t) in want if (d, v, t) in found],
           "missing": [f"{d} | {v} | {t}" for d, v, t in miss], "unrecognised": unrec}
    json.dump(led, open(out / "ledger_names.json", "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
    md = ["# This study, group S7: names-only ledger (no file opened; no metric)", "",
          f"files {len(led['files'])} of {len(want)}", "", "## Files", ""] + [f"- {x['path']}" for x in led["files"]] + \
         ["", "## Missing", ""] + ([f"- {x}" for x in led["missing"]] or ["- none"]) + \
         ["", "## Unrecognised (the full reading stops while any is listed)", ""] + ([f"- {x}" for x in unrec] or ["- none"])
    open(out / "ledger_names.md", "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")


def check_file(doc, d, v, t):
    pr = []
    if not isinstance(doc, dict):
        return ["not a JSON object"], []
    for k, w in (("script_md5", KT19F_MD5), ("kt18b_md5", KT18B_MD5), ("kt19c_md5", KT19C_MD5)):
        if doc.get(k) != w:
            pr.append(f"{k} {doc.get(k)} is not the registered {w}")
    if (doc.get("dataset"), doc.get("version"), doc.get("trend")) != (d, v, t):
        pr.append(f"dataset / version / trend {doc.get('dataset')} / {doc.get('version')} / {doc.get('trend')} differ from the name")
    if doc.get("trie_rows_cap (smoke)") is not None:
        pr.append("smoke trie cap set")
    ck = set((doc.get("conditions") or {}).keys()) if isinstance(doc.get("conditions"), dict) else set()
    if ck != set(CONDS):
        pr.append(f"conditions {sorted(ck)} are not the six registered ones")
    notes = [f"{k} {doc.get(k)} (registered {w})" for k, w in SETTINGS.items() if fnum(doc.get(k)) != w]
    return pr, notes


def read(kit, found, want):
    cells, seg = [], {}
    for (d, v, t) in want:
        row = {"dataset": d, "version": v, "trend": t, "expected (1F-S7-4)": expected(d, v, t)}
        if (d, v, t) not in found:
            row.update(status="缺", reads=[], match="未判（缺）", problems=["no file"]); cells.append(row); continue
        p = found[(d, v, t)]
        OPENED.append(str(p.relative_to(kit)))
        try:
            doc = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError) as e:
            doc = None; pr, notes = [f"unreadable: {type(e).__name__}"], []
        else:
            pr, notes = check_file(doc, d, v, t)
        if pr:
            row.update(status="缺（内容与登记不符）", reads=[], match="未判（缺）", problems=pr, setting_notes=notes); cells.append(row); continue
        seg[f"{d}|{v}|{t}"] = doc.get("segments_sha256")
        sts = {c: cond_status(doc["conditions"].get(c)) for c in CONDS}
        agg, reads = aggregate(list(sts.values()))
        row.update(status=agg, reads=reads, match=match(row["expected (1F-S7-4)"], agg, reads), conditions=sts,
                   nondeterministic_conditions=[c for c, s in sts.items() if s.get("nondeterministic")],
                   readout_failed_conditions=[c for c, s in sts.items() if s["status"] == "读出不一致（不判）"],
                   per_condition_counts={s: sum(1 for x in sts.values() if x["status"] == s) for s in ("通过", "不通过") + ORDER},
                   exposure=exposure(doc), setting_notes=notes, problems=[],
                   trie_training_rows=doc.get("trie_training_rows"), n_question=doc.get("n_question"))
        cells.append(row)
    segs = [json.dumps(x, sort_keys=True) for x in seg.values()]
    return cells, {"files_compared": len(segs), "identical_across_files": len(set(segs)) <= 1}


def md_lines(cells, segcmp):
    md = ["# This study, group S7: FINER port under the kt19c prefix audit (study/p2_stats3s7.py)", "",
          "Status by criteria 4.8 / R2-G4-1 recomputed from the raw values (stored verdicts ignored); aggregate of the six "
          "conditions by R2-G4-2; expectations of 1F-S7-4 written before the runs.", "", "## Cells", ""]
    for c in cells:
        md.append(f"- {c['dataset']} {c['version']} {c['trend']}: {c['status']}" + (f"（读到 {','.join(c['reads'])}）" if c["reads"] else "")
                  + f"; expected {c['expected (1F-S7-4)']} -> {c['match']}"
                  + (f"; problems {c['problems']}" if c.get("problems") else "")
                  + (f"; per condition {c['per_condition_counts']}" if c.get("per_condition_counts") else "")
                  + (f"; 不确定性 {c['nondeterministic_conditions']}" if c.get("nondeterministic_conditions") else ""))
    md += ["", "## Exposure and detection (1F-S7-5; apart from the status)", ""]
    for c in cells:
        e = c.get("exposure")
        if not e:
            continue
        r = e.get("rows") or {}
        md.append(f"- {c['dataset']} {c['version']} {c['trend']}: rows audited {r.get('audited')}, with h > 0 {r.get('with_h')}, "
                  f"sum n {r.get('n_total')}, sum h {r.get('h_total')}, triggered in the original sequence {r.get('triggered_total')}; "
                  f"exposure probability per row, one seed {e['exposure_probability_one_seed_mean_per_row']}, all seeds "
                  f"{e['exposure_probability_all_seeds_mean_per_row']}; as built: {e['detection']['as_built']['text']}; "
                  f"re-randomised: {e['detection']['rerandomised']['text']}")
    md += ["", "## Batch-mate checks (f; reported apart, judged at 1e-5) and readout", ""]
    for c in cells:
        for k, s in (c.get("conditions") or {}).items():
            md.append(f"- {c['dataset']} {c['version']} {c['trend']} {k}: f {s.get('f_class')}; readout max |dp| {s.get('readout_max_abs_dp')}")
    md += ["", f"- extracted code segments identical across the files read: {segcmp['identical_across_files']} ({segcmp['files_compared']} files)",
           "", "## Placement", "", f"- {PLACEMENT}"]
    return md


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(Path(__file__).resolve().parent.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--names_only", action="store_true")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    kit = Path(A.kit).resolve()
    out = Path(A.out) if A.out else kit / "p2_results" / "p2_stats3s7" / "s7"
    out.mkdir(parents=True, exist_ok=True)
    OPENED.clear()
    found, unrec, miss, want = names(kit)
    write_names(out, kit, found, unrec, miss, want)
    print(f"[s7] names-only ledger: files {len(found)} of {len(want)}; missing {len(miss)}; unrecognised {len(unrec)}; "
          f"result files opened so far {len(OPENED)}", flush=True)
    if A.names_only:
        return 0
    if unrec:
        print(f"[s7] STOP: {len(unrec)} unrecognised name(s); no result file opened", flush=True)
        return 3
    cells, segcmp = read(kit, found, want)
    res = {"group": "s7", "reader": "study/p2_stats3s7.py", "cells": cells, "segments": segcmp, "placement": PLACEMENT,
           "opened_files": list(OPENED), "registered": {"kt19f": KT19F_MD5, "kt18b": KT18B_MD5, "kt19c": KT19C_MD5}}
    json.dump(res, open(out / "result.json", "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False, default=str)
    open(out / "result.md", "w", encoding="utf-8", newline="\n").write("\n".join(md_lines(cells, segcmp)) + "\n")
    print(f"[s7] cells {len(cells)}; files used {sum(1 for c in cells if 'conditions' in c)}", flush=True)
    print(f"P2_STATS3S7 opened {len(OPENED)} result files; outputs in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
