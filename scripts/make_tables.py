"""Rebuild the result tables of the paper from the summary files under results/.

    python scripts/make_tables.py            # verify input hashes (FROZEN.json), write tables/*.tex
    python scripts/make_tables.py --check    # also compare every rebuilt row with the manuscript tables
                                             # (tests/expected/manuscript_tables.tex); exit 1 on any difference

Only the bodies of the tabular environments (the rows between the header rule and \\bottomrule) are rebuilt;
captions and headers are outside the comparison. Table 1 (verdict
rules) is manually specified. Post hoc panels and the recovered S12 cell have additional SHA pins below. Core values come from results/*.csv (0-1 scale; multiplied by 100 here)
and published values from results/published_values.csv. Rounding is half-to-even on the binary value
(Python's format), the same as the registered reading scripts. The decimals of each column follow the
manuscript; where the manuscript prints a range with mixed decimals (table unit, sibling-only column; the
own-answer flip row of table keen) the per-row decimals are given explicitly below.

Standard library only; runs on CPU in about a second.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
DS = {"assist2009": "AS2009", "assist2015": "AS2015", "nips_task34": "NIPS34", "ednet": "EdNet",
      "algebra2005": "AL05", "bridge2algebra2006": "BD06", "assist2017": "AS2017"}
IO = {"inside": "in", "outside": "out"}
# Cells where the manuscript differs from the value rebuilt from the frozen outputs. Each entry is
# (table label, built row, manuscript row, explanation). --check passes only if the differences are exactly these.
KNOWN_DIFFERENCES = []
SHORT = {"assist2009": "AS09", "assist2015": "AS15", "nips_task34": "NIPS", "ednet": "EdNet",
         "algebra2005": "AL05", "bridge2algebra2006": "BD06"}


def rows(rel):
    with (R / rel).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def f(x, nd=2, scale=100.0, plus=False):
    """Number in manuscript style: x * scale with nd decimals, $-$ for minus, optional + sign."""
    v = float(x) * scale
    s = f"{v:.{nd}f}"
    if s.startswith("-"):
        if float(s) == 0:
            s = s[1:]
        else:
            return "$-$" + s[1:]
    return ("+" + s) if plus else s


def ci(lo, hi, nd=2):
    return f"[{f(lo, nd)}, {f(hi, nd)}]"


def p_holm(p):
    p = float(p)
    if p == 0.0:
        return "$0^{*}$"  # an observed simulation zero, never an adjusted upper bound
    if p == 1.0:
        return "1.0"
    return f"{p:.3f}"


def rerun_mark(lab):
    """Rerun reading of one judgement (rerun/labels.csv row) in the manuscript's notation."""
    if lab is None:
        return "n/c"
    k, n = lab["k_of_n"].split("/")
    if lab["case"] == "4" and k == "0":
        return "n/c"
    mark = {"3": "=", "2": "$=^{2}$"}[lab["case"]]
    return mark, (f"{k}/{n}" if k != n else "")


def published():
    out = {}
    for r in rows("published_values.csv"):
        out[(r["paper"], r["quantity"], r["dataset"])] = r["value"]
    return out


def rerun_index():
    return {(r["group"], r["judgement"]): r for r in rows("rerun/labels.csv")}


# ------------------------------------------------------------------------------------------------ tables
POSTHOC_SHA = {
    "targets.csv": "6382447f20ac6ee98f8b8df6e74ff58231ef64187bb19d913e7fc3040e2f3754",
    "bundle.csv": "687ebf96bb64a11d166afc5ba85c0bc605c8ab3bfd57928c92566b7e9d51f7bd",
    "ir_pairs.csv": "53802241b793ca126ff76a61242e0f2f45ec629e10d693c41d41a67c32107944",
    "contrasts.csv": "ffb17a5692775cf826c90f36a2914d2828fd0e88b97bdf44202b148fec5241fc",
    "V4": "760753d2dca41972cf5a169b48617aec0120e5ae77d94e2d59ebe1e767afc434"
}


def revision_rows(name):
    """Additional post hoc sources have their own pins. FROZEN.json is unchanged."""
    path = ROOT / "supplement/crosscheck/derived" / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != POSTHOC_SHA[name]:
        raise ValueError("supplement digest mismatch: " + name)
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def target_panel():
    scope = {
        "V1": ("KeenKT AS09", "G1R", "KC, plain", "Selected rate. Published unit unclear."),
        "V2": ("KeenKT AS15", "G1R", "KC, plain", "Selected rate. Published unit unclear."),
        "P1": ("KeenKT AS09", "G1P", "KC, plain", "Paper-informed. Same target as V1."),
        "P2": ("KeenKT AS15", "G1P", "KC, plain", "Noise borrowed from AS09. Same target as V2."),
        "V4": ("FINER AS09", "Bundle", "Skill, batches", "README rate. Original splits unknown."),
        "V5": ("DenoiseKT AS09", "Primary", "Question, window", "Off-grid dropout. Search differs."),
        "V6": ("DenoiseKT NIPS", "Primary", "Question, window", "Off-grid dropout. Search differs."),
        "V7": ("DenoiseKT EdNet", "Primary", "Question, window", "Width exceeds grid. Search differs.")
    }
    vals = {r["id"]: r for r in revision_rows("targets.csv")}
    result = []
    for key in ("V1", "P1", "V2", "P2", "V4", "V5", "V6", "V7"):
        x = vals[key]
        name, setting, metric, limit = scope[key]
        def val(k, sign=False):
            return f(x[k], 3, 1, sign)
        hit = "R" if x["band"] == "in" else "NR"
        result.append(" & ".join([key, name, setting, metric, f(x["reference"],2,1), val("local"),
                      val("half_width"), val("full_width"), val("local_minus_published",True), val("absolute_gap"), hit, limit]) + r" \\")
    return result


def ir_panel():
    pairs = revision_rows("ir_pairs.csv")
    result = []
    for ds,label in (("assist2015","AS15"),("nips_task34","NIPS")):
        for model,variant in (("sparsekt_soft","soft"), ("sparsekt_topk","top-$K$")):
            group = {x["edition"]:x for x in pairs if x["dataset"]==ds and x["model"]==model}
            r=group["record"]
            result.append(" & ".join([label,variant, f(r["published"],2,1), f(group["arxiv"]["published"],2,1),
                f(r["paired"],2,1,True)+" ["+f(r["lower"],2,1)+", "+f(r["upper"],2,1)+"]"]) + r" \\")
    return result


def denoise_panel():
    path = ROOT / "supplement/denoise/contrasts.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != POSTHOC_SHA[path.name]:
        raise ValueError("contrast digest mismatch")
    with path.open(encoding="utf-8",newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["dataset"]=="nips_task34"]
    result = []
    for arm,label in (("primary","Primary"), ("transfer","D"), ("restricted","B")):
        for metric in ("plain","window"):
            x = {r["control"]:r for r in rows if r["arm"]==arm and r["metric"]==metric}
            result.append(" & ".join([label,metric]+[f(x[m]["marginal"],3,1,True) for m in ("qikt","akt","simplekt")]) + r" \\")
    return result


def scaled_bundle():
    path = ROOT / "frozen_outputs/p2_stats3/g2/result.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != POSTHOC_SHA["V4"]:
        raise ValueError("archived V4")
    return json.loads(path.read_bytes())["tables"]["finer_own"]["V4_83.23 (addendum 1c 7.4)"]["paper_minus_mean_in_sd"]


def table_verdicts():
    P = published()
    RS = rerun_index()
    rep = {(r["config"], r["dataset"]): r for r in rows("keenkt/reproduction.csv")}
    akt = {r["dataset"]: r for r in rows("keenkt/keenkt_minus_akt.csv") if r["keenkt_version"] == "original"}
    cl0 = {(r["dataset"], r["version"]): r for r in rows("keenkt/contrastive_off.csv")}
    V = {"reproduced in the released configuration": "R", "not reproduced in the released configuration": "NR",
         "not reproduced in the configuration the paper reports": "NR", "reproduced in the configuration the paper reports": "R",
         "not reproduced under the stated protocol": "NR"}
    out = []
    for ds in ("assist2009", "assist2015"):
        g = rep[("G1R", ds)]
        gp = rep[("G1P", ds)]
        m, _ = rerun_mark(RS.get(("g1r", f"V|{ds}")))
        mp, _ = rerun_mark(RS.get(("g1p", f"V|{ds}")))
        out.append(f"KeenKT, G1R & {DS[ds]} & KC, plain & {P[('KeenKT', 'AUC', ds)]} & "
                   f"{f(g['mean_auc'])} $\\pm$ {f(g['seed_sd'], 3)} & {f(g['published_minus_mean_in_sd'], 1, 1)} & "
                   f"{V[g['label']]} & {m} & {IO[akt[ds]['akt_band']]}: AKT & "
                   f"G1P: {V[gp['label']]}, rerun {mp}; CL off: {f(cl0[(ds, 'original')]['full_input_auc'])} \\\\")
    c = cl0[("assist2009", "original")]
    out.append(f"KeenKT, no CL & AS2009 & KC, plain & {P[('KeenKT', 'AUC without contrastive loss', 'assist2009')]} & "
               f"{f(c['full_input_auc'])} (1 run) & --- & described & --- & --- & released with CL off is not the paper's variant \\\\")
    fv = {(r["pipeline"], r["version"]): r for r in rows("finer/versions.csv")}
    lab = {r["judgement"].split(":")[0]: r for r in rows("finer/labels.csv")}
    o = fv[("own", "official")]
    m, _ = rerun_mark(RS.get(("g2", "finer_own|V4_83.23")))
    out.append(f"FINER, bundled & AS2009 & skill & {P[('FINER', 'AUC', 'assist2009 (FINER data)')]} & "
               f"{f(o['mean_auc'])} $\\pm$ {f(o['seed_sd'], 3)} & {f(scaled_bundle(),1,1)} & {V[lab['V4']['label']]} & {m} & --- & --- \\\\")
    ab = {(r["config"], r["dataset"], r["metric"]): r for r in rows("denoisekt/absolute.csv")}
    bands = rows("denoisekt/baseline_bands.csv")
    names = {"akt": "AKT", "simplekt": "simpleKT", "qikt": "QIKT"}

    def base(ds, metric):
        ins = [names[b] for b in ("akt", "simplekt", "qikt")
               for r in bands if r["dataset"] == ds and r["baseline"] == b and r["metric"] == metric and r["band"] == "inside"]
        return ("in: " + ", ".join(ins)) if ins else "none"

    def other(ds, metric, first):
        parts = []
        for cfg, grp, name in (("D", "p2m7d", "D_released_configuration"), ("B", "p2m7b", "B_paper_grid_reselection")):
            a = ab[(cfg, ds, metric)]
            b = "in" if a["label"] == "inside" else "out"
            mk = rerun_mark(RS.get((grp, f"{name}|{ds}|{metric}")))
            if mk == "n/c":
                r = "n/c"
            else:
                r = mk[0] + (f" ({mk[1]})" if mk[1] else "")
            parts.append(f"{cfg} {b}, " + ("rerun " if (first and cfg == "D") else "") + r)
        return "; ".join(parts)

    for ds in ("assist2009", "nips_task34", "ednet"):
        w, p = ab[("registered", ds, "window")], ab[("registered", ds, "plain")]
        out.append(f"DenoiseKT & {DS[ds]} & \\twol{{question, window}}{{question, plain}} & {P[('DenoiseKT', 'AUC', ds)]} & "
                   f"\\twol{{{f(w['mean_auc'])} $\\pm$ {f(w['seed_sd'], 3)}}}{{{f(p['mean_auc'])} $\\pm$ {f(p['seed_sd'], 3)}}} & "
                   f"\\twol{{{f(w['published_minus_mean_in_sd'], 1, 1)}}}{{{f(p['published_minus_mean_in_sd'], 1, 1)}}} & "
                   f"\\twol{{{V[w['label']]}}}{{({'out' if V[p['label']] == 'NR' else 'in'})}} & n/c & "
                   f"\\twol{{{base(ds, 'window')}}}{{{base(ds, 'plain')}}} & "
                   f"\\twol{{{other(ds, 'window', True)}}}{{{other(ds, 'plain', False)}}} \\\\")
    return out


def supplement_rows(filename):
    folder = ROOT / "supplement/posthoc/derived"
    path = folder / filename
    hashes = {n: h for h, n in (s.split("  ", 1) for s in (folder.parent / "derived.sha256").read_text(encoding="utf-8").splitlines())}
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[filename]:
        raise ValueError(filename)
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table_gains():
    coverage = supplement_rows("rerun_coverage.csv")
    P = published()
    RS = rerun_index()
    L = {"direction reproduced": "DR", "opposite direction": "OD", "below AKT after the fix": "below",
         "not separated": "NS", "incomplete": "---"}
    left, right = [], []
    ka = {(r["dataset"], r["keenkt_version"]): r for r in rows("keenkt/keenkt_minus_akt.csv")}
    sc = {(r["dataset"], r["keenkt_version"]): r for r in rows("keenkt/keenkt_minus_akt_seed_combinations.csv")}
    for ver, name in (("original", "KeenKT"), ("causal", "fixed")):
        for ds in ("assist2009", "assist2015"):
            r = ka[(ds, ver)]
            s = sc[(ds, "causal_zp" if ver == "causal" else ver)]
            mark = "$^{\\S}$" if s["spans_0"] == "True" else ""
            pub = P[("KeenKT", "gain over AKT", ds)] if ver == "original" else "---"
            m, k = rerun_mark(RS.get(("keen_akt", f"KAKT_{ver}|{ds}")))
            runs = [z for z in coverage if z["dataset"] == ds and z["comparison"] == ("causal_zp" if ver == "causal" else ver)]
            if len({(z["model"], z["fold"], z["seed"]) for z in runs}) != len(runs) or len(runs) != 30:
                raise ValueError("Missing or duplicate contributing runs")
            k = f"{sum(z['kind'] == 'replaced' for z in runs)}/{len(runs)}"
            left.append(f"{name} $-$ AKT, {SHORT[ds]} & {pub} & {f(r['gain'], plus=True)} {ci(r['ci_low'], r['ci_high'])}{mark} & "
                        f"{p_holm(r['p_holm'])} & {L[r['label']]} & {m}, {k} \\\\")
    left.append("\\midrule")
    ir = rows("ir_anchors/gains.csv")
    first = {(r["anchor"], r["dataset"]): r for r in ir if r["reading"] == "first reading"}
    errv = {(r["anchor"], r["dataset"]): r for r in ir if r["reading"].startswith("erratum version (erratum")}
    for anchor, name, dss, marks in (("sparsekt", "sparseKT $-$ SAKT", ("assist2015", "nips_task34"), "$^\\dagger$"),
                                     ("atdkt", "AT-DKT $-$ DKT", ("algebra2005", "bridge2algebra2006", "nips_task34"),
                                      "$^{\\dagger\\ddagger}$")):
        for ds in dss:
            q = "mean gain of soft and top-K over SAKT" if anchor == "sparsekt" else "gain over DKT"
            pub = P[({"sparsekt": "sparseKT", "atdkt": "AT-DKT"}[anchor], q, ds)]
            r = first[(anchor, ds)]
            if (anchor, ds) in errv:
                e = errv[(anchor, ds)]
                left.append(f"{name}, {SHORT[ds]}{marks} & {pub} & \\twol{{first read: {r['label']}}}"
                            f"{{erratum: {f(e['gain'], plus=True)} {ci(e['ci_low'], e['ci_high'])}}} & "
                            f"\\twol{{{p_holm(r['p_holm'])}}}{{{p_holm(e['p_holm'])}}} & \\twol{{{L[r['label']]}}}{{{L[e['label']]}}} & n/c \\\\")
            else:
                left.append(f"{name}, {SHORT[ds]}{marks} & {pub} & {f(r['gain'], plus=True)} {ci(r['ci_low'], r['ci_high'])} & "
                            f"{p_holm(r['p_holm'])} & {L[r['label']]} & n/c \\\\")
    g = {(r["baseline"], r["dataset"]): r for r in rows("denoisekt/gains.csv")}
    for b, bn in (("qikt", "QIKT"), ("akt", "AKT"), ("simplekt", "simpleKT")):
        for ds in ("assist2009", "nips_task34", "ednet"):
            r = g[(b, ds)]
            mark = "$^{\\S}$" if r["spans_0"] == "True" else ""
            right.append(f"DenoiseKT $-$ {bn}, {SHORT[ds]} & {P[('DenoiseKT', 'gain over ' + bn, ds)]} & "
                         f"{f(r['gain_plain'], plus=True)} {ci(r['ci_low'], r['ci_high'])}{mark} & {p_holm(r['p_holm'])} & "
                         f"{L[r['label']]} & n/c \\\\")
    return left, right


def table_keen():
    RS = rerun_index()
    paths = {(r["config"], r["dataset"], r["statistic"]): r for r in rows("keenkt/paths.csv")}
    ib = "initial budget (seed-42 fold models)"

    def cell(cfg, ds, st):
        r = paths[(cfg, ds, st)]
        return f"{f(r['gap'], plus=True)} {ci(r['ci_low'], r['ci_high'])}"

    def cell2(cfg, grp, ds, st):
        r = paths[(cfg, ds, st)]
        lab = {"A-B": "RF", "O-C": "$>$0"}[st]
        m, _ = rerun_mark(RS.get((grp, f"{'AB' if st == 'A-B' else 'OC'}|{ds}")))
        return f"\\twol{{{f(r['gap'], plus=True)} {ci(r['ci_low'], r['ci_high'])}}}{{{lab}; rerun {m}}}"

    out = [f"initial budget$^{{*}}$ & {cell(ib, 'assist2009', 'A-B')} & {cell(ib, 'assist2009', 'O-C')} & "
           f"{cell(ib, 'assist2015', 'A-B')} & {cell(ib, 'assist2015', 'O-C')} \\\\",
           f"paper budget, CL off & --- & {cell('paper budget, CL off', 'assist2009', 'O-C')} & --- & "
           f"{cell('paper budget, CL off', 'assist2015', 'O-C')} \\\\"]
    for cfg, grp, name in (("G1R", "g1r", "release-based (G1R)"), ("G1P", "g1p", "paper-informed (G1P)")):
        out.append(f"{name} & {cell2(cfg, grp, 'assist2009', 'A-B')} & {cell2(cfg, grp, 'assist2009', 'O-C')} & "
                   f"{cell2(cfg, grp, 'assist2015', 'A-B')} & {cell2(cfg, grp, 'assist2015', 'O-C')} \\\\")
    out.append("\\midrule")
    fl = {(r["config"], r["dataset"]): r for r in rows("keenkt/own_answer_flip.csv")}
    a, b = fl[("G1R", "assist2009")], fl[("G1R", "assist2015")]
    rng09 = f"{float(a['original_max_dp_min_over_runs']):.3f}--{float(a['original_max_dp_max_over_runs']):.4f}"
    lo15, hi15 = float(b["original_max_dp_min_over_runs"]), float(b["original_max_dp_max_over_runs"])
    rng15 = f"{hi15:.3f}" if f"{lo15:.3f}" == f"{hi15:.3f}" else f"{lo15:.3f}--{hi15:.3f}"
    fx = lambda r: f"both fixed $<10^{{-6}}$ ({r['fixed_runs_below_1e-6']}/{r['fixed_runs']})"
    out.append(f"own-answer flip, \\dpmax{{}} (G1R) & \\multicolumn{{2}}{{l}}{{original {rng09}; {fx(a)}}} & "
               f"\\multicolumn{{2}}{{l}}{{original {rng15}; {fx(b)}}} \\\\")
    out.append("\\midrule")
    rep = {r["dataset"]: r for r in rows("keenkt/reproduction.csv") if r["config"] == "G1X"}
    parts = []
    for ds in ("algebra2005", "bridge2algebra2006", "nips_task34"):
        r = rep[ds]
        io = "inside" if r["label"].startswith("reproduced") else "outside"
        sd = f(r["published_minus_mean_in_sd"], 1, 1)
        parts.append(f"{SHORT[ds] if ds != 'nips_task34' else 'NIPS34'} {f(r['mean_auc'])} vs {f(r['published'])} "
                     f"({sd}{' SD' if ds == 'algebra2005' else ''}, {io})")
    ab = ", ".join(f"{f(paths[('G1X', d, 'A-B')]['gap'])} {ci(paths[('G1X', d, 'A-B')]['ci_low'], paths[('G1X', d, 'A-B')]['ci_high'])}"
                   for d in ("algebra2005", "bridge2algebra2006", "nips_task34"))
    oc = ", ".join(f"{f(paths[('G1X', d, 'O-C')]['gap'])} {ci(paths[('G1X', d, 'O-C')]['ci_low'], paths[('G1X', d, 'O-C')]['ci_high'])}"
                   for d in ("algebra2005", "bridge2algebra2006", "nips_task34"))
    allrf = all(paths[("G1X", d, "A-B")]["label"] == "reads future answers" for d in ("algebra2005", "bridge2algebra2006", "nips_task34"))
    allpos = all(paths[("G1X", d, "O-C")]["label"].startswith("> 0") for d in ("algebra2005", "bridge2algebra2006", "nips_task34"))
    out.append(f"G1X (descriptive) & \\multicolumn{{4}}{{l}}{{{', '.join(parts)}; A$-$B ({'all RF' if allrf else 'not all RF'}):}} \\\\")
    out.append(f"& \\multicolumn{{4}}{{l}}{{{ab}; O$-$C ({'all $>$0' if allpos else 'not all $>$0'}): {oc}}} \\\\")
    return out


def table_finer():
    fv = {(r["pipeline"], r["dataset"], r["version"]): r for r in rows("finer/versions.csv")}
    lab = {r["judgement"].split(":")[0]: r for r in rows("finer/labels.csv")}
    post, = [r for r in revision_rows("bundle.csv") if r["arm"] == "official_oof"]
    own = lambda v: fv[("own", "assist2009 (FINER data)", v)]
    port = lambda v: fv[("port", "assist2017", v)]
    ms = lambda r: f"{f(r['mean_auc'])} $\\pm$ {f(r['seed_sd'], 3)}"
    dk = lambda r: f"{f(r['minus_dkt'], plus=True)} ({f(r['minus_dkt_in_dkt_sd'], 1, 1)})"
    w3 = ", W3" if lab["S8"]["label"] == "gain within 3 seed SD without the shortcut" else ", above 3 SD"
    P = published()
    return [f"reuse & {ms(port('official'))} & {ms(own('official'))} & {dk(own('official'))} \\\\",
            f"shortcut-free & {ms(port('fixed'))} & {ms(own('fixed'))} & {dk(own('fixed'))}{w3} \\\\",
            f"shortcut-free + OOF & {ms(port('fixed_oof'))} & {ms(own('fixed_oof'))} & {dk(own('fixed_oof'))} \\\\",
            f"reuse + OOF & {ms(port('official_oof'))} & {ms(post)}$^{{*}}$ & --- \\\\",
            f"DKT, FINER pipeline & --- & {ms(own('dkt'))} & --- \\\\",
            "\\midrule",
            f"published & --- & {P[('FINER', 'AUC', 'assist2009 (FINER data)')]} & --- \\\\"]


def per_dataset(matrix, dataset, key):
    obs = [r["cells"][key + "@" + strength] for r in matrix[dataset].values()
           for strength in ("1", "0.01", "0.0001")]
    if set(obs) - {"D", "M", "NA", "NB"}:
        raise ValueError("unknown positive-control state")
    return obs.count("D"), obs.count("D") + obs.count("M")


def table_audit():
    raw = ROOT / "frozen_outputs/p2_stats2/p2_stats2.json"
    with (ROOT / "frozen_outputs/MANIFEST.tsv").open(encoding="utf-8") as f:
        h, = [r["public_sha256"] for r in csv.DictReader(f, delimiter="\t") if r["file"] == "p2_stats2/p2_stats2.json"]
    if hashlib.sha256(raw.read_bytes()).hexdigest() != h:
        raise ValueError("positive-control matrix hash mismatch")
    matrix = json.loads(raw.read_bytes())["tables"]["positive_controls"]["matrix"]
    pc = {r["injection"]: r for r in rows("audit/positive_controls.csv")}
    names = [("label_in_input", "label added to the output logit"), ("one_step_ahead", "one step ahead"),
             ("future_mean", "future mean"), ("sequence_mean", "sequence mean"), ("off_by_one", "off by one"),
             ("table_side", "table side (blind spot)")]
    out = []
    for key, name in names:
        r = pc[key]
        ad, an = per_dataset(matrix, "assist2009", key)
        nd, nn = per_dataset(matrix, "nips_task34", key)
        if ad + nd != int(r["detected_strengths_1_1e-2_1e-4"]) or an + nn != int(r["evaluable"]):
            raise ValueError("aggregate and cell counts differ")
        lab = "detectable" if r["label"] == "detectable" else "expected miss"
        out.append(f"{name} & {ad}/{an} & {nd}/{nn} & {lab} \\\\")
    ctl = rows("audit/in_network.csv")
    leaks = [r for r in ctl if r["expected_checks"] != "pass"]
    flagged = sum(r["outcome"] == "as_expected" for r in leaks)
    out.append(f"leaks inside networks & \\multicolumn{{2}}{{c}}{{{flagged}/{len(leaks)}}} & \\\\")
    out.append("\\midrule")
    cnt = {r["dataset"]: r for r in rows("audit/counts.csv")}
    a, n = cnt["assist2009"], cnt["nips_task34"]
    out.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{pyKT models: {a['audited']} audited, {a['not_audited']} not audited}}}} \\\\")
    for key, name in (("N_nat", "pass on natively checked edits ($N_{nat}$, headline)"),
                      ("N_G4", "\\quad pass, registered rule ($N_{G4}$)"), ("N_val", "\\quad validated readout ($N_{val}$)"),
                      ("N_up", "\\quad upstream assets ($N_{up}$)"), ("effective_coverage", "\\quad effective coverage")):
        out.append(f"{name} & {a[key]} & {n[key]} & \\\\")
    lay = lambda r: f"{r['own_b_single_slot_single_kc']}/{r['own_b_single_slot_multi_kc']}/{r['own_b_first_slot']}"
    out.append(f"\\quad own-edit (b): 1-KC / multi-KC slot / first slot & {lay(a)} & {lay(n)} & \\\\")
    out.append(f"fail & {a['fail']} & {n['fail']} & \\\\")
    models = rows("audit/models.csv")
    other = lambda ds: sum(1 for r in models if r["dataset"] == ds and not r["registered_outcome"].startswith(("pass", "fail")))
    out.append(f"(c) unresponsive / incomplete / could not run & {other('assist2009')} & {other('nips_task34')} & \\\\")
    both = lambda col: sum(1 for m in {r["model"] for r in models}
                           if all(r[col] == "1" for r in models if r["model"] == m) and
                           len([r for r in models if r["model"] == m]) == 2)
    out.append(f"pass on both datasets ($N_{{nat}}$; $N_{{G4}}$) & \\multicolumn{{2}}{{c}}{{{both('in_N_nat')}; {both('in_N_G4')}}} & \\\\")
    venue = [r["pykt_model"] for r in rows("audit/ir_venue_models.csv")]
    vp = lambda ds: sum(1 for r in models if r["dataset"] == ds and r["model"] in venue and r["registered_outcome"] == "pass")
    out.append(f"IR-venue models (pyKT impl.): pass / audited & {vp('assist2009')}/{len(venue)} & {vp('nips_task34')}/{len(venue)} & \\\\")
    return out


def table_unit():
    km = rows("unit/kcmask.csv")
    dd = rows("unit/kcdedup.csv")

    def rng(vals, nd=(2, 2)):
        lo, hi = min(vals), max(vals)
        return f"{f(lo, nd[0])}--{f(hi, nd[1])}"

    out = []
    # decimals of the sibling-only range as printed in the manuscript (min, max)
    sib_nd = {"ednet": (2, 1), "algebra2005": (2, 1), "assist2009": (1, 1), "nips_task34": (1, 1),
              "bridge2algebra2006": (1, 1)}
    label = {"ednet": "EdNet", "algebra2005": "Algebra 2005", "assist2009": "AS2009", "nips_task34": "NIPS34",
             "bridge2algebra2006": "Bridge 2006"}
    for ds in ("ednet", "algebra2005", "assist2009", "nips_task34", "bridge2algebra2006"):
        r = [x for x in km if x["dataset"] == ds]
        share = f"{float(r[0]['sibling_share']) * 100:.1f}\\%"
        col = lambda k: [float(x[k]) for x in r]
        out.append(f"{label[ds]} & {share} & {rng(col('kc_all'))} & {rng(col('kc_no_sibling'))} & "
                   f"{rng(col('sibling_only'), sib_nd[ds])} & {rng(col('question_level'))} \\\\")
        if ds == "ednet":
            out.append(f"EdNet, dedup.\\ input & --- & {rng([float(x['kc_dedup_input']) for x in dd])} & --- & --- & --- \\\\")
    out.append("\\midrule")
    ks = {r["arm"]: r for r in rows("unit/keenkt_sibling_split.csv")}
    for arm, name in (("original", "KeenKT original, AS2009"), ("causal_zp", "KeenKT fixed, AS2009"), ("akt", "AKT, AS2009")):
        r = ks[arm]
        out.append(f"{name} & {float(r['sibling_share']) * 100:.1f}\\% & {f(r['kc_all'])} & {f(r['kc_no_sibling'])} & "
                   f"{f(r['sibling_only'])} & --- \\\\")
    return out


# ------------------------------------------------------------------------------------------------ check
def manuscript_bodies(path):
    """label -> list of body rows (one list for each tabular)."""
    tex = path.read_text(encoding="utf-8")
    bodies = {}
    for env in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex, re.S):
        lab = re.search(r"\\label\{(tab:\w+)\}", env.group(0)).group(1)
        tabs = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", env.group(0), re.S)
        parts = []
        for t in tabs:
            lines = [ln.strip() for ln in t.splitlines()]
            # body = after the last \midrule that follows the header, up to \bottomrule; keep inner \midrule lines
            start = lines.index("\\midrule") + 1
            end = lines.index("\\bottomrule")
            parts.append([ln for ln in lines[start:end] if ln])
        bodies[lab] = parts
    return bodies


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--expected", default=str(ROOT / "tests" / "expected" / "manuscript_tables.tex"))
    ap.add_argument("--no-hash", action="store_true", help="skip the FROZEN.json input-hash check (tests only)")
    A = ap.parse_args()

    if not A.no_hash:
        frozen = json.loads((ROOT / "FROZEN.json").read_text(encoding="utf-8"))
        bad = []
        for rel, h in frozen["table_inputs"]["files"].items():
            got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            if got != h:
                bad.append(rel)
        if bad:
            print("input hash mismatch (FROZEN.json):", *bad, sep="\n  ")
            return 2
        print(f"inputs: {len(frozen['table_inputs']['files'])} files match FROZEN.json")

    built = {"tab:verdicts": [table_verdicts(), target_panel()], "tab:gains": [*table_gains(), ir_panel(), denoise_panel()], "tab:keen": [table_keen()],
             "tab:finer": [table_finer()], "tab:audit": [table_audit()], "tab:unit": [table_unit()]}
    outdir = ROOT / "tables"
    outdir.mkdir(exist_ok=True)
    for lab, parts in built.items():
        text = "\n\n".join("\n".join(p) for p in parts) + "\n"
        (outdir / f"{lab.split(':')[1]}.tex").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(built)} tables to tables/")

    if not A.check:
        return 0
    exp = manuscript_bodies(Path(A.expected))
    n_rows = n_bad = n_known = 0
    for lab, parts in built.items():
        want = exp[lab]
        if len(want) != len(parts):
            print(f"{lab}: {len(parts)} tabular(s) built, manuscript has {len(want)}")
            n_bad += 1
            continue
        for i, (got_rows, want_rows) in enumerate(zip(parts, want)):
            if len(got_rows) != len(want_rows):
                n_bad += 1
                print(f"{lab}[{i}]: {len(got_rows)} rows built, manuscript has {len(want_rows)}")
            for g, w in zip(got_rows, want_rows):
                n_rows += 1
                if norm(g) != norm(w):
                    known = [k for k in KNOWN_DIFFERENCES if k[0] == lab and norm(k[1]) == norm(g) and norm(k[2]) == norm(w)]
                    if known:
                        n_known += 1
                        print(f"{lab}[{i}] known difference: {known[0][3]}")
                        continue
                    n_bad += 1
                    print(f"{lab}[{i}] differs:\n  built:      {g}\n  manuscript: {w}")
        print(f"{lab}: checked")
    print(f"rows compared: {n_rows}; identical: {n_rows - n_bad - n_known}; known differences: {n_known}; "
          f"unexpected differences: {n_bad}")
    return 1 if (n_bad or n_known != len(KNOWN_DIFFERENCES)) else 0


if __name__ == "__main__":
    sys.exit(main())
