"""This study: the fixed mapping from each group reader's output to the row table of study/p2_abstract_counts.py
(1E-PL-11 two tiers; coordinator 12-13: every mapping is fixed before its group is read).

Cells that enter the reproduction counts (kind "registered"): the registered verdict cells that judge a published
number or a published gain (1E-PL-2), 24 in all.  Each row takes only the cell's frozen label and, for gains, the
unrounded point gain and interval of the registered comparison; no other value of the reader output is copied.
  V1, V2      g1r   tables.V_reproduction[dataset = assist2009 / assist2015].verdict      (R1-G1-5; band from the label)
  P1, P2      g1p   tables.V_reproduction[...].verdict                                    (R1-G1X-6; band from the label)
  V4          g2    tables.finer_own["V4_83.23 (addendum 1c 7.4)"].verdict                 (R2-G2-1; band from the label)
  V5, V6, V7  err1  tables.denoisekt[dataset = assist2009 / nips_task34 / ednet].window.verdict of p2_stats2.json
                    written by p2_stats2_err1.py (9c38d0ff...; window is the registered primary metric, R1-G5-1; band from the label)
  GN1, GN2    keen_akt tables.keen_vs_akt[dataset].verdict_original; d, ci = boot_original_minus_akt   (R2-AKT-4)
  D-<ds>-<b>  g5    tables.tabD_gains[(dataset, baseline)].verdict; d, ci = boot_plain; the plan:493 content note of
                    tables["tabD_content_evidence (plan:493)"] is carried as content_check            (R1-G5-3/4)
  IR1..IR5    IRA   interface file: [{"cell": "IR1".."IR5", "verdict": <label>, "d": .., "ci": [L, U]}] written from
                    the IRA reader (1E-PL-7-1; the reader p2_stats3ir2.py was written separately, and its author binds
                    the field names before the IRA reading)
Registered cells that are not judgments of a published value are listed with kind "registered_other" (the generator
does not count them): G1R A-B reads-future (2), fixed KeenKT - AKT (2), K4 interval position (2), S8 (g2d,
tables.S8_dkt_baseline.verdict), the CaRe-KT
claim (g2).  The audit line is not a row: --audit passes the g4e reader's audit record to the generator after a field
check (binding kept with the g4e reader).
Publication protocol (dagger), comparability and replaced comparators come from --comparability (appendix B and the
repository comparability table, keyed by cell id).  A cell missing there is dagger = true, comparable = unknown, so it
adds 0 to tier 2.  A group whose output is not given (not read yet) gives 'incomplete' for each of its cells.
An unknown verdict string stops the mapping.
python -I study/p2_abstract_rows.py --out rows.json [--g1r F] [--g1p F] [--g2 F] [--err1 F] [--keen_akt F] [--g5 F]
       [--ira F] [--g2d F] [--comparability F] [--audit F]
"""
import argparse
import hashlib
import json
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

LAB = {"incomplete": "未完成", "repro": "复现", "not_repro": "在所述协议下未复现", "g1r_repro": "按发布配置复现", "g1r_not": "按发布配置未复现",
       "g1p_repro": "按论文报告的配置复现", "g1p_not": "按论文报告的配置未复现", "reads": "预测读到了未来作答", "not_met": "标准未满足",
       "gain_dir": "增益方向复现", "gain_ns": "未区分", "gain_opp": "方向相反", "fix_above": "修复后仍高于 AKT", "fix_ns": "修复后与 AKT 未区分",
       "fix_below": "修复后低于 AKT", "within": "之内", "outside": "之外"}
REV = {v: k for k, v in LAB.items()}
ERR1 = {"reproduced (paper within mean ± 2 seed SD)": "repro", "not reproduced (under the stated protocol)": "not_repro",
        "pending (incomplete)": "incomplete"}
BAND = {"repro": "in", "g1r_repro": "in", "g1p_repro": "in", "not_repro": "out", "g1r_not": "out", "g1p_not": "out"}
KEEN_DS = ("assist2009", "assist2015")
DN_DS = ("assist2009", "nips_task34", "ednet")
DN_BASE = ("qikt", "akt", "simplekt")
IR_CELLS = ("IR1", "IR2", "IR3", "IR4", "IR5")
AUDIT_FIELDS = ("N_nat", "N_G4", "N_val", "N_up", "M", "effective_coverage", "own_b", "early_intersection", "cross_run_pass", "scope", "reasons")


def lab_key(v, allowed, cell):
    """Frozen label string (or key) -> label key; anything else stops."""
    k = v if v in LAB else REV.get(v, ERR1.get(v))
    if k not in allowed:
        raise ValueError(f"{cell}: verdict {v!r} is not one of the registered labels {sorted(allowed)}")
    return k


def load(p):
    if not p:
        return None
    return json.load(open(p, encoding="utf-8"))


def num(x):
    try:
        f = float(x)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def row(cell, group, kind, label, band=None, d=None, ci=None, note=None, **extra):
    r = {"id": cell, "group": group, "kind": kind, "label": label, "band": band, "d": num(d),
         "ci": [num(ci[0]), num(ci[1])] if ci and len(ci) == 2 else None}
    if note:
        r["note"] = note
    r.update(extra)
    return r


def by(tab, **kw):
    hits = [x for x in tab or [] if all(x.get(k) == v for k, v in kw.items())]
    if len(hits) > 1:
        raise ValueError(f"two reader rows for {kw}")
    return hits[0] if hits else None


def map_groups(src):
    rows = []
    gone = "group output not given (not read): incomplete"
    # V1, V2 (g1r) and P1, P2 (g1p)
    for grp, ids, labs in (("g1r", ("V1", "V2"), {"g1r_repro", "g1r_not", "incomplete"}), ("g1p", ("P1", "P2"), {"g1p_repro", "g1p_not", "incomplete"})):
        t = (src.get(grp) or {}).get("tables", {})
        for cell, ds in zip(ids, KEEN_DS):
            x = by(t.get("V_reproduction"), dataset=ds)
            k = lab_key(x["verdict"], labs, cell) if x else "incomplete"
            rows.append(row(cell, grp, "registered", k, band=BAND.get(k), note=None if src.get(grp) else gone))
        if grp == "g1r":
            for ds in KEEN_DS:
                x = by(t.get("AB_reads_future"), dataset=ds)
                rows.append(row(f"G1R-AB-{ds}", grp, "registered_other", lab_key(x["verdict"], {"reads", "not_met", "incomplete"}, ds) if x else "incomplete"))
                x = by(t.get("OC_original_minus_causal"), dataset=ds)
                rows.append(row(f"K4-{ds}", grp, "registered_other", x["direction"] if x else "incomplete"))
    # V4 (g2) and the CaRe-KT claim
    g2 = (src.get("g2") or {}).get("tables", {}).get("finer_own", {})
    v4 = g2.get("V4_83.23 (addendum 1c 7.4)")
    k = lab_key(v4["verdict"], {"repro", "not_repro", "incomplete"}, "V4") if v4 else "incomplete"
    rows.append(row("V4", "g2", "registered", k, band=BAND.get(k), note=None if src.get("g2") else gone))
    ck = g2.get("carekt_fix_incomplete (R1-G2-6)")
    rows.append(row("CaRe-KT", "g2", "registered_other", (ck or {}).get("claim", "incomplete")))
    # V5-V7 (ERR-1 reading)
    et = (src.get("err1") or {}).get("tables", {}).get("denoisekt")
    for cell, ds in zip(("V5", "V6", "V7"), DN_DS):
        x = by(et, dataset=ds)
        w = (x or {}).get("window")
        k = lab_key(w["verdict"], {"repro", "not_repro", "incomplete"}, cell) if w else "incomplete"
        rows.append(row(cell, "err1", "registered", k, band=BAND.get(k), note=None if src.get("err1") else gone))
    # GN1, GN2 and the fixed version (keen_akt)
    kt = (src.get("keen_akt") or {}).get("tables", {}).get("keen_vs_akt")
    for cell, fcell, ds in (("GN1", "FA1", "assist2009"), ("GN2", "FA2", "assist2015")):
        x = by(kt, dataset=ds)
        b = (x or {}).get("boot_original_minus_akt") or {}
        k = lab_key(x["verdict_original"], {"gain_dir", "gain_ns", "gain_opp", "incomplete"}, cell) if x else "incomplete"
        rows.append(row(cell, "keen_akt", "registered", k, d=b.get("d"), ci=b.get("ci"), note=None if src.get("keen_akt") else gone))
        rows.append(row(fcell, "keen_akt", "registered_other",
                        lab_key(x["verdict_causal"], {"fix_above", "fix_ns", "fix_below", "incomplete"}, fcell) if x else "incomplete"))
    # table D (g5)
    g5t = (src.get("g5") or {}).get("tables", {})
    cc = {(c["dataset"], c["baseline"]): c["content_check"] for c in g5t.get("tabD_content_evidence (plan:493)", [])}
    for ds in DN_DS:
        for b in DN_BASE:
            cell = f"D-{ds}-{b}"
            x = by(g5t.get("tabD_gains"), dataset=ds, baseline=b)
            bt = (x or {}).get("boot_plain") or {}
            k = lab_key(x["verdict"], {"gain_dir", "gain_ns", "gain_opp", "incomplete"}, cell) if x else "incomplete"
            rows.append(row(cell, "g5", "registered", k, d=bt.get("d"), ci=bt.get("ci"), note=None if src.get("g5") else gone,
                            content_check=cc.get((ds, b), "未核（无内容凭据表）")))
    # IR anchors (interface)
    ir = {x.get("cell"): x for x in (src.get("ira") or [])}
    for cell in IR_CELLS:
        x = ir.get(cell)
        k = lab_key(x["verdict"], {"gain_dir", "gain_ns", "gain_opp", "incomplete"}, cell) if x else "incomplete"
        rows.append(row(cell, "ira", "registered", k, d=(x or {}).get("d"), ci=(x or {}).get("ci"), note=None if src.get("ira") else gone))
    # S8 (g2d)
    s8 = (src.get("g2d") or {}).get("tables", {}).get("S8_dkt_baseline")
    rows.append(row("S8", "g2d", "registered_other", (s8 or {}).get("verdict", "incomplete")))
    return rows


def apply_comparability(rows, comp):
    for r in rows:
        if r["kind"] != "registered":
            continue
        c = (comp or {}).get(r["id"])
        if c is None:
            r.update(dagger=True, comparable=None, replaced_comparator=False, comparability="not recorded: dagger, adds 0 to tier 2")
        else:
            r.update(dagger=bool(c.get("dagger", True)), comparable=c.get("comparable"), replaced_comparator=bool(c.get("replaced_comparator", False)))
    return rows


def check_audit(a):
    if a is None:
        return None
    miss = [k for k in AUDIT_FIELDS if k not in a]
    if miss:
        raise ValueError(f"audit record lacks {miss}")
    return {k: a[k] for k in AUDIT_FIELDS}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for g in ("g1r", "g1p", "g2", "err1", "keen_akt", "g5", "ira", "g2d", "comparability", "audit"):
        ap.add_argument(f"--{g}", default="")
    ap.add_argument("--out", required=True)
    A = ap.parse_args(argv)
    src = {g: load(getattr(A, g)) for g in ("g1r", "g1p", "g2", "err1", "keen_akt", "g5", "ira", "g2d")}
    rows = apply_comparability(map_groups(src), load(A.comparability))
    out = {"mapping": "p2_abstract_rows.py", "mapping_md5": _reg_md5(Path(__file__).read_bytes()),
           "inputs": {g: (getattr(A, g) or None) for g in ("g1r", "g1p", "g2", "err1", "keen_akt", "g5", "ira", "g2d", "comparability", "audit")},
           "input_md5": {g: hashlib.md5(Path(getattr(A, g)).read_bytes()).hexdigest() for g in
                         ("g1r", "g1p", "g2", "err1", "keen_akt", "g5", "ira", "g2d", "comparability", "audit") if getattr(A, g)},
           "rows": rows, "audit": check_audit(load(A.audit))}
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(A.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    n = sum(r["kind"] == "registered" for r in rows)
    print(f"P2_ABSTRACT_ROWS_DONE: {n} registered rows, {len(rows) - n} other registered cells listed; {A.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
