"""This study, addendum 1f part 7 (1F-P7-RS-3, statistic (iv): computed after the RS readings of the groups below and before this
statistic): the rerun summary of the groups whose registered tables the registered study/p2_rerun_summary.py (2dbbe7d8...) cannot
read, and their coverage from the RS reading's own ledger. Groups: p2m7d, p2m7b (DenoiseKT), g2, g3 (FINER, p2_stats3.py) and
g2d (FINER with DKT, p2_stats3d.py).
Why the frozen summary gives 0 judgements for them: EXTRACT has no entry for these groups and the fallback ex_generic reads
only LIST-valued tables (rows with a top-level verdict / label / status string); the p2m7 tables keep the label one level down
(row["window"]["within_2sd"]) and the FINER tables are dicts (tables["finer_own"], tables["g3"], tables["S8_dkt_baseline"]).
Its coverage() matches the dataset in the FILE name and counts the view manifest, not what the reading used.
The frozen p2_rerun_summary.py is imported unchanged (MD5 checked) for m_band and the writing rule rule() of 1F-RS-6.
Judgements (registered reading p2_results/p2_stats3/<group>/result.json, for g2d too, against the RS reading
p2_results/p2_stats_rerun/<group>/result.json; margins positive on the registered side, same unit on both sides):
  p2m7d / p2m7b  per dataset x window (primary, R1-G5-1) / plain: label within_2sd; m = 2 SD - |paper - mean| (m_band);
                 arms: the dataset's cells
  g2             V4 (addendum 1c 7.4): label verdict of "V4_83.23 (addendum 1c 7.4)"; m = m_band(paper, mean, seed SD of official);
                 arm official.  R1-G2-6: label claim of "carekt_fix_incomplete (R1-G2-6)"; m (seed SD units of shortcut-free)
                 = +/-(fixed_minus_fixed_oof_in_sd - 3) when port_same_direction is true, else none (label only); arms fixed, fixed_oof
  g3             status of tables["g3"] (label only; kt18b saves no per-position predictions); arms official_oof (main) and
                 fixed_oof (reference; seed 1 from ours_results/finer)
  g2d            S8 verdict of tables["S8_dkt_baseline"]; m (AUC) = +/-(mean of fixed - DKT - 3 seed SD of DKT), sign towards the
                 label; arms dkt (main) and fixed (reference: G2's p2_results/finer_own)
Coverage k/n (1F-RS-6 (4)): per arm n = 15 registered cells; k = rows of the RS reading's ledger.json (role and model / version /
dataset of the arm: the cells the reading used, main and reference rows alike) whose path, resolved with os.path.realpath
(following every link, also a linked parent folder), lies in a rerun folder (a path part starting with "repro_" or ending with
"_repro", or rescore_rerun). Rows resolving into the original kit are "not rerun"; the number reached through a linked folder
(not a link by path) is listed. A row counts as rerun only when its resolved path also exists (a dangling link is not a rerun);
a used row whose resolved path does not exist is "not found", and then the summary writes no verdict at all (exit 5; the reason
and the names of those rows go to rerun_summary2_refused.json). A judgement's k / n is the sum over its arms. rule(L, L', m, m', k, n) as registered: k = 0 ->
不可复核; 0 < k < n -> 部分重跑（k/n 格替换）appended.
Opens: the two result.json files and the RS reading's ledger.json (the ledger paths are resolved, not opened).
Output <out>/rerun_summary2.{json,md}; stdout: counts only (1E-0-4).
  python -I study/p2_rerun_summary2.py --group <g> [--kit .] [--orig F] [--rerun F] [--ledger F] [--view DIR] [--out DIR]
Exit 0 done; 4 the frozen summary is not the registered file; 5 an input file or the view folder is missing, or a used ledger row
does not resolve to an existing file.
"""
import argparse
import hashlib
import json
import os
import sys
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
sys.path.insert(0, str(HERE))
RS_MD5 = "2dbbe7d891b4d5d289f0ecc243adec20"
DATASETS = ("assist2009", "nips_task34", "ednet")
N_CELLS = 15
LAB_S8 = ("去掉捷径后仍有增益", "去掉捷径后的增益不超过 3 个种子 SD")       # p2_stats3d.LAB_S8
ARMS = {
    "p2m7d": {ds: {"role": "main", "dataset": ds} for ds in DATASETS},
    "p2m7b": {ds: {"role": "main", "dataset": ds} for ds in DATASETS},
    "g2": {"official": {"role": "main", "version": "official"}, "fixed": {"role": "main", "version": "fixed"},
           "fixed_oof": {"role": "main", "version": "fixed_oof"}},
    "g3": {"official_oof": {"role": "main", "version": "official_oof"}, "fixed_oof": {"role": "reference", "version": "fixed_oof"}},
    "g2d": {"dkt": {"role": "main", "model": "finer_own_dkt"}, "fixed": {"role": "reference", "model": "finer_own", "version": "fixed"}},
}


def md5_lf(p):
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


def signed(label, pos_label, neg_label, x):
    if x is None:
        return None
    return x if label == pos_label else (-x if label == neg_label else None)


def ex_p2m7(T, group, RS):
    table = {"p2m7d": "D_released_configuration", "p2m7b": "B_paper_grid_reselection"}[group]
    out = []
    for r in T.get(table) or []:
        if not isinstance(r, dict):
            continue
        for nm in ("window", "plain"):
            x = r.get(nm) or {}
            out.append({"id": f"{table}|{r.get('dataset')}|{nm}", "arms": [r.get("dataset")], "label": x.get("within_2sd"),
                        "margin": RS.m_band(r.get("paper"), x.get("mean"), x.get("seed_sd")), "kind": "band", "primary": nm == "window"})
    return out


def ex_g2(T, RS):
    F = T.get("finer_own") or {}
    v = F.get("V4_83.23 (addendum 1c 7.4)") or {}
    out = [{"id": "finer_own|V4_83.23", "arms": ["official"], "label": v.get("verdict"),
            "margin": RS.m_band(v.get("paper"), v.get("mean"), v.get("seed_sd_official")), "kind": "band", "primary": True}]
    c = F.get("carekt_fix_incomplete (R1-G2-6)") or {}
    x = c.get("fixed_minus_fixed_oof_in_sd")
    m = signed(c.get("claim"), "成立", "不成立", (x - 3) if (x is not None and c.get("port_same_direction")) else None)
    out.append({"id": "finer_own|R1-G2-6", "arms": ["fixed", "fixed_oof"], "label": c.get("claim"), "margin": m,
                "kind": "threshold (seed SD of shortcut-free)" if m is not None else "label", "primary": True})
    return out


def ex_g3(T, RS):
    g = T.get("g3") or {}
    return [{"id": "g3|status", "arms": ["official_oof", "fixed_oof"], "label": g.get("status"), "margin": None, "kind": "label", "primary": True}]


def ex_g2d(T, RS):
    S8 = T.get("S8_dkt_baseline") or {}
    gain = ((S8.get("pairs") or {}).get("fixed - DKT") or {}).get("mean"); sd = (S8.get("dkt") or {}).get("seed_sd")
    m = signed(S8.get("verdict"), LAB_S8[0], LAB_S8[1], (gain - 3 * sd) if (gain is not None and sd is not None) else None)
    return [{"id": "S8_dkt_baseline|verdict", "arms": ["dkt", "fixed"], "label": S8.get("verdict"), "margin": m,
             "kind": "threshold (AUC)" if m is not None else "label", "primary": True}]


EXTRACT = {"p2m7d": lambda T, RS: ex_p2m7(T, "p2m7d", RS), "p2m7b": lambda T, RS: ex_p2m7(T, "p2m7b", RS),
           "g2": ex_g2, "g3": ex_g3, "g2d": ex_g2d}


def is_rerun(real):
    return any(p.startswith("repro_") or p.endswith("_repro") or p == "rescore_rerun" for p in Path(real).parts)


def coverage(led, view, arms):
    """arm -> {k_rerun, n_registered_cells, rows_in_ledger, original, not_found, original_reached_through_a_linked_folder, rows}."""
    out = {}
    for arm, flt in arms.items():
        rows = []
        for r in led.get("rows", []):
            if not all(str(r.get(k)) == str(v) for k, v in flt.items()):
                continue
            p = Path(r["path"]); p = p if p.is_absolute() else Path(view) / p
            real = os.path.realpath(p)
            kind = "not found" if not Path(real).exists() else ("rerun" if is_rerun(real) else "original")
            rows.append({"fold": r.get("fold"), "seed": r.get("seed"), "role": r.get("role"), "path": str(p),
                         "link_by_path": p.is_symlink(), "resolves_to": kind})
        out[arm] = {"k_rerun": sum(x["resolves_to"] == "rerun" for x in rows), "n_registered_cells": N_CELLS, "rows_in_ledger": len(rows),
                    "original": sum(x["resolves_to"] == "original" for x in rows), "not_found": sum(x["resolves_to"] == "not found" for x in rows),
                    "original_reached_through_a_linked_folder": sum(x["resolves_to"] == "original" and not x["link_by_path"] for x in rows),
                    "rows": rows}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(EXTRACT)); ap.add_argument("--kit", default=str(HERE.parent))
    ap.add_argument("--orig", default=""); ap.add_argument("--rerun", default=""); ap.add_argument("--ledger", default="")
    ap.add_argument("--view", default=""); ap.add_argument("--out", default="")
    A = ap.parse_args(argv)
    if md5_lf(HERE / "p2_rerun_summary.py") != RS_MD5:
        print("P2_RERUN_SUMMARY2 refused: p2_rerun_summary.py is not the registered file (2dbbe7d8...)", flush=True); return 4
    import p2_rerun_summary as RS
    kit = Path(A.kit).resolve()
    rdir = kit / "p2_results" / "p2_stats_rerun" / A.group
    orig = Path(A.orig) if A.orig else kit / "p2_results" / "p2_stats3" / A.group / "result.json"
    rer = Path(A.rerun) if A.rerun else rdir / "result.json"
    ledf = Path(A.ledger) if A.ledger else rdir / "ledger.json"
    view = Path(A.view) if A.view else rdir / "kit"
    out = Path(A.out) if A.out else rdir
    miss = [str(p) for p in (orig, rer, ledf) if not p.exists()] + ([str(view)] if not view.is_dir() else [])
    if miss:
        print(f"P2_RERUN_SUMMARY2 refused: {len(miss)} input file(s) or the view folder missing; nothing opened", flush=True); return 5
    out.mkdir(parents=True, exist_ok=True)
    T0 = json.load(open(orig, encoding="utf-8"))["tables"]
    T1 = json.load(open(rer, encoding="utf-8"))["tables"]
    led = json.load(open(ledf, encoding="utf-8"))
    ex = EXTRACT[A.group]
    J0 = {j["id"]: j for j in ex(T0, RS)}; J1 = {j["id"]: j for j in ex(T1, RS)}
    cov = coverage(led, view, ARMS[A.group])
    nf = [dict(r, arm=a) for a, c in cov.items() for r in c["rows"] if r["resolves_to"] == "not found"]
    if nf:
        with open(out / "rerun_summary2_refused.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"group": A.group, "reason": "ledger rows used by the summary do not resolve to an existing file (dangling link or "
                       "missing file); no verdict written (1F-P7-RS-3)", "rows_not_found": nf,
                       "p2_rerun_summary2_md5": md5_lf(Path(__file__))}, fh, indent=1, ensure_ascii=False)
        print(f"P2_RERUN_SUMMARY2 refused: {len(nf)} used ledger row(s) do not resolve to an existing file; no verdict written", flush=True)
        return 5
    rows = []
    for jid, j in J0.items():
        j1 = J1.get(jid)
        k = sum(cov[a]["k_rerun"] for a in j["arms"] if a in cov); n = sum(cov[a]["n_registered_cells"] if a in cov else N_CELLS for a in j["arms"])
        case, text = RS.rule(j["label"], j1["label"] if j1 else None, j["margin"], j1["margin"] if j1 else None, k, n)
        rows.append({"id": jid, "primary": j["primary"], "arms": j["arms"], "L": j["label"], "L_rerun": j1["label"] if j1 else None,
                     "m": j["margin"], "m_rerun": j1["margin"] if j1 else None, "kind": j["kind"], "replaced_k": k, "cells_n": n,
                     "case": case, "text": text, "counted_in_summary": case != "1" and not text.startswith("不可复核")})
    res = {"group": A.group, "rule": "addendum 1f part 7, 1F-P7-RS-3 ((iv)); writing rule 1F-RS-6 of p2_rerun_summary.py (unchanged)",
           "orig": str(orig), "rerun": str(rer), "ledger": str(ledf), "view": str(view), "judgements": rows,
           "coverage per arm (rows of the RS reading's ledger, resolved)": cov,
           "void_entries_of_the_ledger (not paths; not resolved)": led.get("void", []),
           "p2_rerun_summary_md5": RS_MD5, "p2_rerun_summary2_md5": md5_lf(Path(__file__))}
    with open(out / "rerun_summary2.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False, default=str)
    md = [f"# Rerun summary (addendum 1f part 7, (iv)), group {A.group} (1F-RS-6; registered labels unchanged)", "",
          "## Coverage per arm (k of 15 registered cells read from rerun files)", ""]
    md += [f"- {a}: k = {c['k_rerun']} / {c['n_registered_cells']}; ledger rows {c['rows_in_ledger']}; original {c['original']} (through a "
           f"linked folder {c['original_reached_through_a_linked_folder']}); not found {c['not_found']}" for a, c in cov.items()]
    md += ["", "## Judgements", ""]
    md += [f"- {r['id']}{' (primary)' if r['primary'] else ''} [arms {', '.join(r['arms'])}; k/n {r['replaced_k']}/{r['cells_n']}]: L = {r['L']}; "
           f"L' = {r['L_rerun']}; m = {r['m']}; m' = {r['m_rerun']}; case ({r['case']}) {r['text']}" for r in rows]
    with open(out / "rerun_summary2.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"P2_RERUN_SUMMARY2_DONE {A.group}: {len(rows)} judgements; outputs in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
