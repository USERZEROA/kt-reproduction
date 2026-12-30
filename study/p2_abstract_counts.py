"""This study: the abstract / introduction / contribution / conclusion counts, generated from the tables (never typed by hand).
Addendum 1e part 2, 1E-PL-11 (two tiers, round 29; direction-count boundary, plan:109, :110; replaced
comparators, plan:136; parallel audit counts, plan:193, :200, :201, :202) and 9.7 item 10.

Input: one JSON file written by the readers (or, before any reading, a synthetic file):
  {"rows": [{"id": "GN3", "group": "g5", "kind": "registered" | "descriptive", "label": <label key of p2_stats3.LAB>,
             "band": "in" | "out" | null, "comparable": true | false | null, "dagger": true | false,
             "replaced_comparator": false, "d": <unrounded gain> | null, "ci": [L, U] | null}, ...],
   "audit": {"N_nat": int | null, "N_G4": ..., "N_val": ..., "N_up": ..., "M": 32, "effective_coverage": int | null,
             "own_b": {"single_slot_single_kc": int | null, "single_slot_multi_kc": ..., "expanded_first_slot": ...},
             "early_intersection": int | null, "cross_run_pass": int | null, "scope": str,
             "reasons": {<field>: <why it is missing>}}}
Rules:
  tier 1  every registered row under the named pyKT / README configuration, dagger rows included (they stay local
          comparisons, plan:138): k/n per registered label, and the local training-variation band counts of
          plan:459 (in band, out of band, comparable rows).  Descriptive rows never enter any count.
  tier 2  m = the tier-1 rows whose publication protocol (scorer, corpus) is verified from public material (no dagger),
          that are comparable and whose comparator was not replaced (plan:136).  Definite direction counts (published
          direction / opposite) come from this tier only; a row with d > 0 and U < 0, d < 0 and L > 0 ('点差与区间异号'),
          or d = 0 with L > 0 or U < 0 ('点差为零，点估计方向未定义') stays in its table with its frozen label and adds 0.
          No 'robust if the label holds under every candidate scorer' rule (it would relax plan:140).
  audit   N_nat is the headline (decision 1e-1), with N_G4, N_val, N_up and the scope of 'pass'; next to it the effective
          coverage pass count (1E-G4-5c), 'strict-suffix evidence from J2' (1E-G4-7c) unless a cross-run pass count is
          given, the own-edit (b) pass counts by question type (1E-G4-21a) and the early-position intersection
          (1E-G4-24).  A missing item is written as 0 for N_nat (1E-G4-5a) and as 'not verified (<reason>)' otherwise.
Output: <out>/abstract_counts.json and abstract_counts.tex (\\newcommand macros and the two-tier and audit sentences,
both tiers always printed).
python -I study/p2_abstract_counts.py --input FILE --out DIR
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

LABELS = {"incomplete": ("未完成", "incomplete"), "repro": ("复现", "reproduced"),
          "not_repro": ("在所述协议下未复现", "not reproduced under the stated protocol"),
          "g1r_repro": ("按发布配置复现", "reproduced in the released configuration"),
          "g1r_not": ("按发布配置未复现", "not reproduced in the released configuration"),
          "g1p_repro": ("按论文报告的配置复现", "reproduced in the paper configuration"),
          "g1p_not": ("按论文报告的配置未复现", "not reproduced in the paper configuration"),
          "reads": ("预测读到了未来作答", "reads future answers"), "not_met": ("标准未满足", "criterion not met"),
          "gain_dir": ("增益方向复现", "direction reproduced"), "gain_ns": ("未区分", "not separated"),
          "gain_opp": ("方向相反", "opposite direction"), "fix_above": ("修复后仍高于 AKT", "fix above AKT"),
          "fix_ns": ("修复后与 AKT 未区分", "fix not separated from AKT"), "fix_below": ("修复后低于 AKT", "fix below AKT"),
          "within": ("之内", "inside"), "outside": ("之外", "outside")}
OWN_B = (("single_slot_single_kc", "single-slot single-KC"), ("single_slot_multi_kc", "single-slot multi-KC"),
         ("expanded_first_slot", "first slot of expanded questions"))


def direction(row):
    """(direction, anomaly) of a gain row from the unrounded d and [L, U]; plan:109, :110."""
    d, ci = row.get("d"), row.get("ci")
    if d is None or not ci or ci[0] is None or ci[1] is None:
        return None, None
    lo, hi = float(ci[0]), float(ci[1])
    if (d > 0 and hi < 0) or (d < 0 and lo > 0):
        return None, "点差与区间异号"
    if d == 0 and (lo > 0 or hi < 0):
        return None, "点差为零，点估计方向未定义"
    if lo > 0 and d > 0:
        return "positive", None
    if hi < 0 and d < 0:
        return "negative", None
    return "none", None


def tiers(rows):
    bad = [r.get("id") for r in rows if r.get("kind") == "registered" and r.get("label") not in LABELS]
    if bad:
        raise ValueError(f"registered rows with an unknown label: {bad}")
    reg = [r for r in rows if r.get("kind") == "registered"]
    n = len(reg)
    by_label = {}
    for r in reg:
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
    t1 = {"n": n, "labels": {k: {"k": v, "n": n, "zh": LABELS[k][0]} for k, v in sorted(by_label.items())},
          "band_in": sum(r.get("band") == "in" for r in reg), "band_out": sum(r.get("band") == "out" for r in reg),
          "band_rows": sum(r.get("band") in ("in", "out") for r in reg), "comparable": sum(r.get("comparable") is True for r in reg),
          "dagger_rows": sum(bool(r.get("dagger")) for r in reg), "descriptive_rows_excluded": sum(r.get("kind") == "descriptive" for r in rows)}
    t2rows = [r for r in reg if not r.get("dagger") and r.get("comparable") is True and not r.get("replaced_comparator")]
    pos = neg = 0
    anomalies = []
    for r in t2rows:
        dirn, an = direction(r)
        if an:
            anomalies.append({"id": r.get("id"), "flag": an})
        elif dirn == "positive":
            pos += 1
        elif dirn == "negative":
            neg += 1
    lab2 = {}
    for r in t2rows:
        lab2[r["label"]] = lab2.get(r["label"], 0) + 1
    t2 = {"m": len(t2rows), "ids": [r.get("id") for r in t2rows], "labels": dict(sorted(lab2.items())),
          "definite_positive": pos, "definite_negative": neg, "direction_anomalies_add_0": anomalies,
          "excluded": {"dagger": sum(bool(r.get("dagger")) for r in reg),
                       "not_comparable": sum(r.get("comparable") is not True for r in reg),
                       "replaced_comparator": sum(bool(r.get("replaced_comparator")) for r in reg)}}
    return t1, t2


def item(a, key, zero_if_missing=False):
    v = a.get(key)
    if v is not None:
        return v, str(v)
    why = (a.get("reasons") or {}).get(key, "no record")
    return (0, f"0 ({why})") if zero_if_missing else (None, f"not verified ({why})")


def audit_line(a):
    if not a:
        return {"text": "audit: not verified (no audit record)"}, "audit: not verified (no audit record)"
    out = {}
    out["N_nat"] = item(a, "N_nat", zero_if_missing=True)
    for k in ("N_G4", "N_val", "N_up", "effective_coverage", "early_intersection"):
        out[k] = item(a, k)
    ob = a.get("own_b") or {}
    rs = dict(a.get("reasons") or {})
    out["own_b"] = {k: item({**ob, "reasons": {k: rs.get(f"own_b.{k}", "no record")}}, k) for k, _ in OWN_B}
    cr = a.get("cross_run_pass")
    suffix = f"cross-run pass count {cr}" if cr is not None else "strict-suffix evidence from J2"
    M = a.get("M", 32)
    text = (f"passes {out['N_nat'][1]} of {M} audited pyKT models (N_G4 {out['N_G4'][1]}, N_val {out['N_val'][1]}, "
            f"N_up {out['N_up'][1]}; {a.get('scope', 'scope not stated')}; {suffix}); effective coverage {out['effective_coverage'][1]}; "
            f"own-edit checks by question type: " + ", ".join(f"{lab} {out['own_b'][k][1]}" for k, lab in OWN_B)
            + f"; early-position witnesses in both pass lists {out['early_intersection'][1]}")
    return {**out, "suffix_note": suffix, "M": M}, text


def sentences(t1, t2):
    labs = "; ".join(f"{v['k']}/{v['n']} {LABELS[k][1]}" for k, v in t1["labels"].items()) or "none"
    s1 = (f"Tier 1 (registered labels under the named pyKT and README configurations, {t1['n']} cells): {labs}; "
          f"{t1['band_in']} inside and {t1['band_out']} outside the local training band (of {t1['band_rows']}), {t1['comparable']} comparable.")
    s2 = (f"Tier 2 (publication protocol verified from public material): m = {t2['m']} of {t1['n']}; "
          f"definite published direction {t2['definite_positive']}, opposite {t2['definite_negative']}.")
    return s1, s2


def tex(t1, t2, audit_text, s1, s2):
    esc = lambda s: s.replace("_", "\\_").replace("%", "\\%")
    L = ["% generated by study/p2_abstract_counts.py; do not edit by hand",
         f"\\newcommand{{\\TierOneN}}{{{t1['n']}}}", f"\\newcommand{{\\TierOneIn}}{{{t1['band_in']}}}",
         f"\\newcommand{{\\TierOneOut}}{{{t1['band_out']}}}", f"\\newcommand{{\\TierOneComparable}}{{{t1['comparable']}}}",
         f"\\newcommand{{\\TierTwoM}}{{{t2['m']}}}", f"\\newcommand{{\\TierTwoPos}}{{{t2['definite_positive']}}}",
         f"\\newcommand{{\\TierTwoNeg}}{{{t2['definite_negative']}}}",
         f"\\newcommand{{\\TierOneSentence}}{{{esc(s1)}}}", f"\\newcommand{{\\TierTwoSentence}}{{{esc(s2)}}}",
         f"\\newcommand{{\\AuditSentence}}{{{esc(audit_text)}}}"]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--out", required=True)
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    src = json.load(open(A.input, encoding="utf-8"))
    t1, t2 = tiers(src.get("rows", []))
    aud, atext = audit_line(src.get("audit"))
    s1, s2 = sentences(t1, t2)
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    res = {"generator": "p2_abstract_counts.py", "generator_md5": _reg_md5(Path(__file__).read_bytes()),
           "input": str(A.input), "input_md5": _reg_md5(Path(A.input).read_bytes()),
           "tier1": t1, "tier2": t2, "audit": aud, "tier1_sentence": s1, "tier2_sentence": s2, "audit_sentence": atext}
    json.dump(res, open(out / "abstract_counts.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=list)
    open(out / "abstract_counts.tex", "w", encoding="utf-8").write(tex(t1, t2, atext, s1, s2))
    print(f"P2_ABSTRACT_COUNTS_DONE: tiers and audit line written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
