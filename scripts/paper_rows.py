"""Rows and in-text values of the current paper, built from the archived summaries (post hoc display, 22 December 2026).

    python -I scripts/paper_rows.py            # print the TeX rows
    python -I scripts/paper_rows.py --check    # compare them with tests/expected/paper_rows.tex; exit 1 on a difference
    python -I scripts/paper_rows.py --out F    # write them to F

The paper of 22 December 2026 prints names where the archived tables print codes (release-based recipe for G1R,
paper-informed recipe for G1P, released settings for D, and so on) and puts published, local original and local
repaired scores side by side. This script formats existing values only. It reads the files listed in SOURCES, all
of them shipped here, and never touches predictions. The registered rows, labels and Holm values remain in
tests/expected/manuscript_tables.tex and are rebuilt by scripts/make_tables.py.

Before printing anything, the script checks that values shared with the archived tables agree with them
(function archived_values). Rounding is Python's format on the binary value, as in make_tables.py.

Standard library only; about a second on a CPU.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "results/published_values.csv", "results/keenkt/reproduction.csv", "results/keenkt/keenkt_minus_akt.csv",
    "results/keenkt/keenkt_minus_akt_seed_combinations.csv", "results/keenkt/paths.csv",
    "results/keenkt/initial_budget.csv", "results/keenkt/contrastive_off.csv", "results/finer/versions.csv",
    "results/denoisekt/absolute.csv", "results/denoisekt/gains.csv", "results/ir_anchors/gains.csv",
    "results/ir_anchors/absolute.csv",
    "results/unit/kcmask.csv", "results/unit/kcdedup.csv", "results/unit/keenkt_sibling_split.csv",
    "results/unit/keenkt_sibling_split_gaps.csv", "results/audit/positive_controls.csv",
    "results/audit/in_network.csv", "results/audit/counts.csv", "results/audit/models.csv",
    "results/audit/ir_venue_models.csv", "supplement/crosscheck/derived/retune.csv",
    "supplement/crosscheck/derived/seeds.csv", "supplement/crosscheck/derived/bundle.csv",
    "supplement/finer/conditions.csv", "supplement/units/estimates.csv", "supplement/denoise/contrasts.csv",
    "refs_evidence/24_finer_table3.csv", "frozen_outputs/p2_stats2/p2_stats2.json",
]
MATCH = {"direction reproduced": "yes", "opposite direction": "no", "not separated": "unclear"}
DS = {"assist2009": "AS2009", "assist2015": "AS2015", "nips_task34": "NIPS34", "ednet": "EdNet",
      "algebra2005": "Algebra", "bridge2algebra2006": "Bridge", "assist2017": "AS2017"}


def table(rel):
    with (ROOT / rel).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def n(x, nd=2, scale=100.0, plus=False):
    v = float(x) * scale
    s = f"{v:.{nd}f}"
    if s.startswith("-"):
        return s[1:] if float(s) == 0 else "$-$" + s[1:]
    return ("+" + s) if plus else s


def ci(lo, hi, nd=2, scale=100.0):
    return f"[{n(lo, nd, scale)}, {n(hi, nd, scale)}]"


def span(values, nd=2, scale=100.0):
    lo, hi = n(min(values), nd, scale), n(max(values), nd, scale)
    return lo if lo == hi else f"{lo}--{hi}"


def one(rows, **want):
    hit = [r for r in rows if all(r[k] == v for k, v in want.items())]
    if len(hit) != 1:
        raise ValueError((want, len(hit)))
    return hit[0]


def build():
    out, values = {}, {}
    pub = {(r["paper"], r["quantity"], r["dataset"]): r["value"] for r in table("results/published_values.csv")}
    rep = table("results/keenkt/reproduction.csv")
    keen = table("results/keenkt/keenkt_minus_akt.csv")
    combos = table("results/keenkt/keenkt_minus_akt_seed_combinations.csv")
    paths = table("results/keenkt/paths.csv")
    versions = table("results/finer/versions.csv")
    absolute = table("results/denoisekt/absolute.csv")
    retune = table("supplement/crosscheck/derived/retune.csv")
    budget = {(r["dataset"], r["quantity"]): float(r["value"]) for r in table("results/keenkt/initial_budget.csv")}
    k3 = json.loads((ROOT / "frozen_outputs/p2_stats2/p2_stats2.json").read_bytes())["tables"]["K3_p2_05_paper_budget"]
    k3 = {r["dataset"]: r for r in k3}
    finer = lambda pipe, ds, v: one(versions, pipeline=pipe, dataset=ds, version=v)
    own = "assist2009 (FINER data)"

    # ---- Table: published scores against our runs
    def score(label, published, mean, sd):
        gap = float(mean) * 100 - float(published)
        band = "yes" if abs(gap) <= 2 * float(sd) * 100 else "no"
        return f"{label} & {published} & {n(mean)} ({n(sd)}) & {n(gap, 2, 1, True)} & {band} \\\\", gap, band

    rows, gaps, bands = [], [], []
    for cfg in ("G1R", "G1P"):                                    # release-based, then paper-informed recipe
        for ds in ("assist2009", "assist2015"):
            r = one(rep, config=cfg, dataset=ds)
            row, gap, band = score(DS[ds], pub[("KeenKT", "AUC", ds)], r["mean_auc"], r["seed_sd"])
            if (band == "yes") != r["label"].startswith("reproduced"):
                raise ValueError("band and registered label differ")
            rows.append(row); gaps.append(gap); bands.append(band)
    r = finer("own", own, "official")
    row, gap, band = score("AS2009", pub[("FINER", "AUC", own)], r["mean_auc"], r["seed_sd"])
    rows.append(row); gaps.append(gap); bands.append(band)
    for ds in ("assist2009", "nips_task34", "ednet"):
        r = one(absolute, config="registered", dataset=ds, metric="window")
        row, gap, band = score(DS[ds], pub[("DenoiseKT", "AUC", ds)], r["mean_auc"], r["seed_sd"])
        rows.append(row); gaps.append(gap); bands.append(band)
    if (len(rows), bands.count("yes"), sum(abs(g) <= 1 for g in gaps), sum(abs(g) <= .5 for g in gaps)) != (8, 1, 5, 4):
        raise ValueError("registered score counts changed")
    big = sorted(g for g in gaps if abs(g) > 1)
    values["FinalLargeMisses"] = "{}, {} and {}".format(*(n(g, 2, 1, True) for g in big))
    values["FinalDenMiss"] = f"{n(min(abs(g) for g in gaps[5:]), 2, 1)} to {n(max(abs(g) for g in gaps[5:]), 2, 1)}"
    values["FinalKeenHalf"] = f"{200 * float(one(rep, config='G1R', dataset='assist2015')['seed_sd']):.1f}"
    released = []
    for ds in ("assist2009", "nips_task34", "ednet"):
        r = one(absolute, config="D", dataset=ds, metric="window")
        row, gap, band = score(DS[ds], pub[("DenoiseKT", "AUC", ds)], r["mean_auc"], r["seed_sd"])
        if (band == "yes") != (r["label"] == "inside") or one(absolute, config="D", dataset=ds, metric="plain")["label"] != "outside":
            raise ValueError("released settings")
        released.append(row)
    if any(r["label"] != "outside" for r in absolute if r["config"] == "B"):
        raise ValueError("restricted grid")
    out["Score"] = rows + released
    three = lambda cfg, metric: "{}, {} and {}".format(
        *(n(one(absolute, config=cfg, dataset=d, metric=metric)["mean_auc"]) for d in ("assist2009", "nips_task34", "ednet")))
    values["FinalPlainReleased"] = three("D", "plain")
    values["FinalWindowRestricted"] = three("B", "window")

    # ---- Table: published gains against our paired gains
    rows = []
    for ds in ("assist2009", "assist2015"):
        r = one(keen, dataset=ds, keenkt_version="original")
        rows.append(f"{DS[ds]} & {pub[('KeenKT', 'gain over AKT', ds)]} & "
                    f"{n(r['gain'], plus=True)} {ci(r['ci_low'], r['ci_high'])} & {MATCH[r['label']]} \\\\")
    ir = [r for r in table("results/ir_anchors/gains.csv") if r["reading"].startswith("erratum version")]
    for anchor, dss in (("sparsekt", ("assist2015", "nips_task34")), ("atdkt", ("algebra2005", "bridge2algebra2006", "nips_task34"))):
        for ds in dss:
            r = one(ir, anchor=anchor, dataset=ds)
            quantity = "mean gain of soft and top-K over SAKT" if anchor == "sparsekt" else "gain over DKT"
            p = "+" + pub[("sparseKT" if anchor == "sparsekt" else "AT-DKT", quantity, ds)]
            mark = "$^{*}$" if "erratum reread" in r["reading"] else ""
            rows.append(f"{DS[ds]} & {p} & {n(r['gain'], plus=True)} {ci(r['ci_low'], r['ci_high'])}{mark} & {MATCH[r['label']]} \\\\")
    scores = table("results/ir_anchors/absolute.csv")
    anchor_rows, anchor_gap = [], {}
    label = {"sparsekt_soft": "sparseKT, soft", "sparsekt_topk": "sparseKT, top-$K$", "sakt": "SAKT", "atdkt": "AT-DKT", "dkt": "DKT"}
    for ds, arms in (("assist2015", ("sparsekt_soft", "sparsekt_topk", "sakt")), ("nips_task34", ("sparsekt_soft", "sparsekt_topk", "sakt", "atdkt", "dkt")),
                     ("algebra2005", ("atdkt", "dkt")), ("bridge2algebra2006", ("atdkt", "dkt"))):
        for i, arm in enumerate(arms):
            if ds == "assist2015":                                    # reread under the erratum, one line per edition
                r, x = (one(scores, dataset=ds, arm=f"{arm} ({e})") for e in ("record", "arxiv"))
                conference, preprint = r["published_record"], x["published_record"]
            else:
                r = one(scores, dataset=ds, arm=arm)
                conference, preprint = r["published_record"], r["published_arxiv"]
            if r["band"] != "outside":
                raise ValueError("anchor band")
            gap = anchor_gap[(ds, arm)] = float(r["env_shift_record"])
            if abs(float(r["mean_auc"]) - float(conference) - gap) > 1e-9:
                raise ValueError("anchor shift")
            anchor_rows.append(f"{DS[ds] if i == 0 else ''} & {label[arm]} & {n(conference)} & {n(preprint)} & "
                               f"{n(r['mean_auc'])} ({n(r['seed_sd'])}) & {n(gap)} \\\\")
    out["Anchor"] = anchor_rows
    if len(anchor_rows) != 12 or max(anchor_gap.values()) >= 0:
        raise ValueError("anchor scores")
    values["FinalAnchorVariants"] = "{} and {}".format(*(n(-anchor_gap[("assist2015", a)]) for a in ("sparsekt_soft", "sparsekt_topk")))
    values["FinalAnchorSakt"] = n(-anchor_gap[("assist2015", "sakt")])
    values["FinalAnchorRest"] = "{} to {}".format(*(n(f(-g for (ds, a), g in anchor_gap.items() if ds != "assist2015")) for f in (min, max)))
    gains = table("results/denoisekt/gains.csv")
    for b, name in (("qikt", "QIKT"), ("akt", "AKT"), ("simplekt", "simpleKT")):
        for ds in ("assist2009", "nips_task34", "ednet"):
            r = one(gains, dataset=ds, baseline=b)
            mark = "$^{\\S}$" if r["spans_0"] == "True" else ""
            rows.append(f"{DS[ds]} & {pub[('DenoiseKT', 'gain over ' + name, ds)]} & "
                        f"{n(r['gain_plain'], plus=True)} {ci(r['ci_low'], r['ci_high'])}{mark} & {MATCH[r['label']]} \\\\")
    verdicts = [r.rsplit("& ", 1)[1].split()[0] for r in rows]
    if (len(rows), verdicts.count("yes"), verdicts[:2].count("yes"), verdicts[2:7].count("yes"), verdicts[7:].count("yes")) != (16, 13, 2, 5, 6):
        raise ValueError("registered direction counts changed")
    out["Gain"] = rows
    marginal = [one(table("supplement/denoise/contrasts.csv"), dataset="nips_task34", control=c, arm="transfer", metric="plain")["marginal"]
                for c in ("qikt", "akt", "simplekt")]
    values["FinalReleasedNips"] = "+{:.2f}, +{:.2f} and +{:.2f}".format(*map(float, marginal))

    # ---- Table: published, original and repaired, with baseline and margin
    split = {r["arm"]: r for r in table("results/unit/keenkt_sibling_split.csv")}
    sg = {r["comparison"]: r for r in table("results/unit/keenkt_sibling_split_gaps.csv")}
    rows, akt_pub, akt_loc, repaired = [], {}, {}, {}
    for ds in ("assist2009", "assist2015"):
        o, c = one(keen, dataset=ds, keenkt_version="original"), one(keen, dataset=ds, keenkt_version="causal")
        z = one(retune, dataset=ds, pair="GK-RA")
        local, fixed = float(z["DA_mean"]), float(z["GK_mean"])
        base = float(pub[("KeenKT", "AUC", ds)]) - float(pub[("KeenKT", "gain over AKT", ds)])
        if abs(local - base - 100 * float(o["akt_env_shift"])) > 1e-6 or abs(fixed - local - 100 * float(c["gain"])) > 1e-6:
            raise ValueError("AKT mean, published AKT and shift disagree")
        first = float(one(rep, config="G1R", dataset=ds)["mean_auc"]) * 100
        if abs(first - local - 100 * float(o["gain"])) > 1e-6:
            raise ValueError("original margin")
        akt_pub[ds], akt_loc[ds], repaired[ds] = base, local, fixed
        mark = "$^{\\S}$" if one(combos, dataset=ds, keenkt_version="causal_zp")["spans_0"] == "True" else ""
        rows.append(f"KeenKT vs AKT, {DS[ds]} & {pub[('KeenKT', 'AUC', ds)]} & {n(base, 2, 1)} & {pub[('KeenKT', 'gain over AKT', ds)]} & "
                    f"{n(first, 2, 1)} & {n(local, 2, 1)} & {n(o['gain'], plus=True)} {ci(o['ci_low'], o['ci_high'])} & "
                    f"{n(fixed, 2, 1)} & {n(c['gain'], plus=True)} {ci(c['ci_low'], c['ci_high'])}{mark} \\\\")
    a, b = sg["non_sibling original-AKT"], sg["non_sibling causal-AKT"]
    rows.insert(1, f"\\quad first concept of each attempt & --- & --- & --- & {n(split['original']['kc_no_sibling'])} & {n(split['akt']['kc_no_sibling'])} & "
                   f"{n(a['gap'], plus=True)} {ci(a['ci_low'], a['ci_high'])} & {n(split['causal_zp']['kc_no_sibling'])} & "
                   f"{n(b['gap'], plus=True)} {ci(b['ci_low'], b['ci_high'])} \\\\")
    values["FinalKeenLead"], values["FinalKeenLag"] = (n(one(keen, dataset="assist2015", keenkt_version=v)["gain"], plus=True) for v in ("original", "causal"))
    values["FinalFirstLead"], values["FinalFirstLag"] = n(a["gap"], plus=True), n(b["gap"], plus=True)
    t3 = table("refs_evidence/24_finer_table3.csv")
    o, c, d = o_fin, c_fin, d_fin = [finer("own", own, v) for v in ("official", "fixed", "dkt")]
    dkt_pub = float(one(t3, table="I", dataset="Assist09", method="DKT")["value"])
    fin_pub = float(pub[("FINER", "AUC", own)])
    rows.append(f"FINER vs DKT, AS2009 (FINER's data) & {n(fin_pub, 2, 1)} & {n(dkt_pub, 2, 1)} & {n(fin_pub - dkt_pub, 2, 1, True)} & "
                f"{n(o['mean_auc'])} & {n(d['mean_auc'])} & {n(o['minus_dkt'], plus=True)}$^{{\\ddagger}}$ & {n(c['mean_auc'])} & {n(c['minus_dkt'], plus=True)}$^{{\\ddagger}}$ \\\\")
    out["Repair"] = rows
    values["FinalFinLead"], values["FinalFinLag"] = n(o["minus_dkt"], plus=True), n(c["minus_dkt"], plus=True)
    values["FinalDktShift"] = n(100 * float(d["mean_auc"]) - dkt_pub, 2, 1)
    values["FinalFinShift"] = n(100 * float(o["mean_auc"]) - fin_pub, 2, 1)
    if abs(akt_loc["assist2015"] - akt_pub["assist2015"]) >= 0.25:
        raise ValueError("local AKT on AS2015")
    seeds = table("supplement/crosscheck/derived/seeds.csv")
    by = [one(seeds, group="ac6", dataset="assist2009", arm="causal_zp", fixed="seed_b", seed=s)["conditional_mean"] for s in ("3407", "1", "2")]
    values["FinalSeedMargins"] = "{}, {} and {}".format(*(n(x, 2, 1, True) for x in by))
    values["FinalAktSeedSd"] = n(one(retune, dataset="assist2009", pair="GK-RA")["DA_sd"], 2, 1)
    r = one(combos, dataset="assist2015", keenkt_version="causal_zp")
    values["FinalPairsB"] = f"{n(r['min'])} to {n(r['max'])}"
    r = one(combos, dataset="assist2015", keenkt_version="original")
    values["FinalPairsBefore"] = f"{n(r['min'], plus=True)} to {n(r['max'], plus=True)}"

    # ---- Table: every KeenKT recipe
    rows = []
    def recipe(label, original, fixed, effect, interval, edit):
        rows.append(f"{label} & {n(original)} & {n(fixed)} & {n(effect)}{' ' + interval if interval else ''} & {edit} \\\\")
    for cfg, dss in (("G1R", ("assist2009", "assist2015")), ("G1P", ("assist2009", "assist2015")),
                     ("G1X", ("algebra2005", "bridge2algebra2006", "nips_task34"))):
        for ds in dss:
            e, x = one(paths, config=cfg, dataset=ds, statistic="O-C"), one(paths, config=cfg, dataset=ds, statistic="A-B")
            m = float(one(rep, config=cfg, dataset=ds)["mean_auc"])
            if not x["label"].startswith("reads future answers") or float(e["ci_low"]) <= 0 or float(x["ci_low"]) <= 0:
                raise ValueError("path label")
            recipe(DS[ds], m, m - float(e["gap"]), e["gap"], ci(e["ci_low"], e["ci_high"]), n(x["gap"]))
    for ds in ("assist2009", "assist2015"):
        e = one(paths, config="paper budget, CL off", dataset=ds, statistic="O-C")
        r = k3[ds]
        if abs(r["original"] - r["fully_causal"] - float(e["gap"])) > 1e-9:
            raise ValueError("paper budget")
        recipe(DS[ds], r["original"], r["fully_causal"], e["gap"], ci(e["ci_low"], e["ci_high"]), "---")
    for ds in ("assist2009", "assist2015"):
        a, c = budget[(ds, "original A")], budget[(ds, "gate and first-row fix A")]
        if abs(a - c - budget[(ds, "3x5 mean O-C")]) > 1e-6:
            raise ValueError("initial budget")
        recipe(DS[ds], a, c, a - c, "", n(budget[(ds, "3x5 mean A-B")]))
    out["Keen"] = rows
    three = "{}, {} and {}".format
    ext = ("algebra2005", "bridge2algebra2006", "nips_task34")
    means = {ds: float(one(rep, config="G1X", dataset=ds)["mean_auc"]) for ds in ext}
    fixed = {ds: means[ds] - float(one(paths, config="G1X", dataset=ds, statistic="O-C")["gap"]) for ds in ext}
    published = {ds: float(pub[("KeenKT", "AUC", ds)]) for ds in ext}
    if any(100 * fixed[ds] >= published[ds] for ds in ext):
        raise ValueError("extended preset: repaired model at or above the published score")
    nine = float(pub[("KeenKT", "AUC", "assist2009")])
    if repaired["assist2009"] >= nine:
        raise ValueError("AS2009: repaired model at or above the published score")
    four = "{}, {}, {} and {}".format
    values["FinalOtherPublished"] = four(n(nine, 2, 1), *(n(published[ds], 2, 1) for ds in ext))
    values["FinalOtherRepaired"] = four(n(repaired["assist2009"], 2, 1), *(n(fixed[ds]) for ds in ext))
    cl = table("results/keenkt/contrastive_off.csv")
    low = [100 * budget[("assist2015", q)] for q in ("gate-only fix A", "gate and first-row fix A")] + [repaired["assist2015"], 100 * k3["assist2015"]["fully_causal"],
           float(one(retune, dataset="assist2015", pair="RK-RA")["RK_mean"]),
           100 * (float(one(rep, config="G1P", dataset="assist2015")["mean_auc"]) - float(one(paths, config="G1P", dataset="assist2015", statistic="O-C")["gap"])),
           100 * float(one(cl, dataset="assist2015", version="causal_zp")["full_input_auc"])]
    high = [100 * budget[("assist2015", "original A")], 100 * k3["assist2015"]["original"], 100 * float(one(cl, dataset="assist2015", version="original")["full_input_auc"])] + [
            100 * float(one(rep, config=c, dataset="assist2015")["mean_auc"]) for c in ("G1R", "G1P")]
    values["FinalRepairedSpan"] = span(low, 2, 1)
    values["FinalOriginalSpan"] = span(high, 2, 1)
    if (len(low), len(high)) != (7, 5):
        raise ValueError("configurations on AS2015")
    values["FinalPublishedAbove"] = f"{82.14 - max(low):.1f}"
    values["FinalClA"], values["FinalClB"] = (n(one(cl, dataset=ds, version="original")["full_input_auc"]) for ds in ("assist2009", "assist2015"))

    # ---- Figure: one dot pair per configuration. Lists for \\foreach: row/label/original/repaired and from/to/value
    def recipe_pairs(ds):
        both = []
        for cfg in ("G1R", "G1P"):
            m = float(one(rep, config=cfg, dataset=ds)["mean_auc"])
            both.append((100 * m, 100 * (m - float(one(paths, config=cfg, dataset=ds, statistic="O-C")["gap"]))))
        both.append((100 * k3[ds]["original"], 100 * k3[ds]["fully_causal"]))
        both.append((100 * budget[(ds, "original A")], 100 * budget[(ds, "gate and first-row fix A")]))
        return both
    names = ("release-based", "paper-informed", "paper budget", "initial budget")
    dots, pubs, bases, y = [], [], [], 1
    for ds in ("assist2015", "assist2009"):
        both = recipe_pairs(ds)
        dots += [f"{y + i}/{name}/{a:.2f}/{b:.2f}" for i, (name, (a, b)) in enumerate(zip(names, both))]
        pubs.append(f"{y}/{y + 3}/{float(pub[('KeenKT', 'AUC', ds)]):.2f}")
        bases.append(f"{y}/{y + 3}/{akt_loc[ds]:.2f}")
        if ds == "assist2015" and max(b for a, b in both) - min(b for a, b in both) > 0.25:
            raise ValueError("repaired AS2015 scores differ between recipes")
        y += 5
    for i, ds in enumerate(ext):
        dots.append(f"{y + i}/{DS[ds]}/{100 * means[ds]:.2f}/{100 * fixed[ds]:.2f}")
        pubs.append(f"{y + i}/{y + i}/{published[ds]:.2f}")
    y += 4
    dots.append(f"{y}/README settings/{100 * float(o_fin['mean_auc']):.2f}/{100 * float(c_fin['mean_auc']):.2f}")
    pubs.append(f"{y}/{y}/{fin_pub:.2f}")
    bases.append(f"{y}/{y}/{100 * float(d_fin['mean_auc']):.2f}")
    values["DotRows"], values["DotPublished"], values["DotBaselines"] = ",".join(dots), ",".join(pubs), ",".join(bases)

    # ---- Table: third answer after two correct ones
    cond = table("supplement/finer/conditions.csv")
    acc = lambda model, p: float(one(cond, view="main", pattern=p, model=model)["accuracy"])
    rows = []
    for m in ("DKT", "AKT", "FINER"):
        w, r = (one(t3, table="III", dataset="Assist09", method=m, third=x)["value"] for x in ("0", "1"))
        rows.append(f"{m} & {w} & {r} \\\\")
    for model, name in (("reuse_reuse", "FINER, reuse"), ("adapter_adapter", "FINER, no reuse")):
        rows.append(f"{name} & {n(acc(model, 'b110'))} & {n(acc(model, 'b111'))} \\\\")
    out["Case"] = rows
    values["FinalCaseWrong"], values["FinalCaseRight"] = (one(t3, table="III", dataset="Assist09", method="FINER", third=x)["value"] for x in ("0", "1"))
    values["FinalHduWrong"], values["FinalHduRight"] = (one(t3, table="III", dataset="HDUOJ", method="FINER", third=x)["value"] for x in ("0", "1"))
    values["FinalDktWrong"], values["FinalDktRight"] = (one(t3, table="III", dataset="Assist09", method="DKT", third=x)["value"] for x in ("0", "1"))
    values["FinalReuseWrong"], values["FinalReuseRight"] = n(acc("reuse_reuse", "b110")), n(acc("reuse_reuse", "b111"))
    values["FinalFixedWrong"], values["FinalFixedRight"] = n(acc("adapter_adapter", "b110")), n(acc("adapter_adapter", "b111"))
    others = [float(r["value"]) for r in t3 if r["table"] == "III" and r["dataset"] == "Assist09" and r["third"] == "0" and r["method"] != "FINER"]
    if len(others) != 10:
        raise ValueError("Table III baselines")

    # ---- Table: FINER versions
    post = one(table("supplement/crosscheck/derived/bundle.csv"), arm="official_oof")
    ms = lambda r: f"{n(r['mean_auc'])} ({n(r['seed_sd'])})"
    names = (("official", "reuse"), ("fixed", "no reuse"), ("fixed_oof", "no reuse, out-of-fold"), ("official_oof", "reuse, out-of-fold"))
    rows = []
    for v, name in names:
        bundle = f"{ms(post)}$^{{*}}$" if v == "official_oof" else ms(finer("own", own, v))
        p09 = "---" if v == "official_oof" else ms(finer("port", "assist2009", v))
        rows.append(f"{name} & {bundle} & {ms(finer('port', 'assist2017', v))} & {p09} \\\\")
    rows.append(f"DKT & {ms(d)} & --- & --- \\\\")
    out["Finer"] = rows
    values["FinalOofMargin"] = n(finer("own", own, "fixed_oof")["minus_dkt"], plus=True)
    values["FinalPortNineFixed"] = n(finer("port", "assist2009", "fixed")["mean_auc"])
    values["FinalPortNineOof"] = n(finer("port", "assist2009", "fixed_oof")["mean_auc"])

    # ---- Table: audit
    pc = {r["injection"]: r for r in table("results/audit/positive_controls.csv")}
    network = ("label_in_input", "one_step_ahead", "future_mean", "sequence_mean", "off_by_one")
    hits = [f"{pc[k]['detected_strengths_1_1e-2_1e-4']}/{pc[k]['evaluable']}" for k in network]
    if set(hits) != {"48/48"}:
        raise ValueError("network faults")
    leaks = [r for r in table("results/audit/in_network.csv") if r["expected_checks"] != "pass"]
    cnt = {r["dataset"]: r for r in table("results/audit/counts.csv")}
    models = table("results/audit/models.csv")
    fails = {ds: sorted(r["model"] for r in models if r["dataset"] == ds and r["registered_outcome"].startswith("fail")) for ds in cnt}
    held = {ds: sorted(r["model"] for r in models if r["dataset"] == ds and r["registered_outcome"] == "pass" and r["in_N_nat"] == "0") for ds in cnt}
    both = lambda k: "{} & {}".format(cnt["assist2009"][k], cnt["nips_task34"][k])
    if set(map(tuple, fails.values())) != {("atkt", "skvmn")} or set(map(tuple, held.values())) != {("cgmkt", "denoisekt", "hcgkt")}:
        raise ValueError("model lists")
    venue = {r["pykt_model"] for r in table("results/audit/ir_venue_models.csv")}
    vp = [sum(r["model"] in venue and r["registered_outcome"] == "pass" for r in models if r["dataset"] == ds) for ds in ("assist2009", "nips_task34")]
    out["Audit"] = [
        f"each of five network faults & \\multicolumn{{2}}{{c}}{{{hits[0]}}} \\\\",
        f"answer in a cached table & \\multicolumn{{2}}{{c}}{{{pc['table_side']['detected_strengths_1_1e-2_1e-4']}/{pc['table_side']['evaluable']}}} \\\\",
        f"known network paths & \\multicolumn{{2}}{{c}}{{{sum(r['outcome'] == 'as_expected' for r in leaks)}/{len(leaks)}}} \\\\",
        f"pass & {both('N_nat')} \\\\",
        f"pass with unverified inputs & {len(held['assist2009'])} & {len(held['nips_task34'])} \\\\",
        f"fail (ATKT, SKVMN) & {both('fail')} \\\\",
        f"IR, web and data-mining venues: pass & {vp[0]}/{len(venue)} & {vp[1]}/{len(venue)} \\\\"]

    # ---- Table: scored rows
    km = table("results/unit/kcmask.csv")
    rows = []
    for ds in ("ednet", "algebra2005", "assist2009", "nips_task34", "bridge2algebra2006"):
        g = [r for r in km if r["dataset"] == ds]
        s = lambda k: span([float(r[k]) for r in g])
        rows.append(f"{DS[ds]} & {n(g[0]['sibling_share'], 1)}\\% & {s('kc_all')} & {s('kc_no_sibling')} & {s('question_level')} \\\\")
    out["Unit"] = rows
    gap = lambda ds, k: [float(r[k]) - float(r["question_level"]) for r in km if r["dataset"] == ds]
    for ds, name in (("ednet", "Ed"), ("algebra2005", "Alg"), ("assist2009", "As"), ("nips_task34", "Nips"), ("bridge2algebra2006", "Bridge")):
        values[f"FinalGap{name}"] = span(gap(ds, "kc_all"))
    values["FinalLeftEd"] = span(gap("ednet", "kc_no_sibling"))
    rest = [g for ds in ("algebra2005", "assist2009", "nips_task34", "bridge2algebra2006") for g in gap(ds, "kc_no_sibling")]
    values["FinalLeftMax"] = f"{math.ceil(1000 * max(rest)) / 10:.1f}"        # rounded up, printed as "at most"
    values["FinalSibOnly"] = span([float(r["sibling_only"]) for r in km if r["dataset"] in ("assist2009", "algebra2005", "ednet")], 1)
    values["FinalDedup"] = span([float(r["kc_dedup_input"]) for r in table("results/unit/kcdedup.csv")])
    est = [r for r in table("supplement/units/estimates.csv") if r["dataset"] == "ednet" and r["panel"] == "matched"]
    model = lambda key, m: n(one([r for r in est if r["score"] == key], model=m)["points"], 2, 1)
    out["Ednet"] = [f"{name} & {model('question_first', m)} & {model('question_siblings', m)} & {model('late_mean', m)} & {model('expanded_rows', m)} \\\\"
                    for m, name in (("akt", "AKT"), ("simplekt", "simpleKT"), ("sparsekt", "sparseKT"), ("dtransformer", "DTransformer"))]
    for key, name in (("question_first", "First"), ("question_siblings", "Later"), ("late_mean", "Mean")):
        g = [r for r in est if r["score"] == key]
        if len(g) != 4:
            raise ValueError(key)
        values["FinalEd" + name] = span([float(r["points"]) for r in g], 2, 1)
    if any(model("expanded_first", m) != model("question_first", m) for m in ("akt", "simplekt", "sparsekt", "dtransformer")):
        raise ValueError("first concept differs between routes")
    return out, values


def archived_values(out):
    """Numbers printed both here and in the archived tables must agree."""
    old = (ROOT / "tests/expected/manuscript_tables.tex").read_text(encoding="utf-8")
    shared = ["86.11", "92.49", "89.40", "80.77", "81.19", "80.96", "78.61", "79.97", "73.18", "+1.69 [1.48, 1.93]", "+19.92 [19.43, 20.44]",
              "$-$0.57 [$-$0.76, $-$0.38]", "$-$0.64 [$-$0.75, $-$0.53]", "+1.38 [1.21, 1.56]", "+4.72 [4.37, 5.08]", "+0.34 [0.05, 0.64]",
              "$-$0.13 [$-$0.24, $-$0.03]", "+7.06 [6.59, 7.48]", "2.27 [2.10, 2.48]", "20.56 [20.07, 21.08]", "16.17 [15.66, 16.73]",
              "10.49 [10.12, 10.90]", "6.44 [6.21, 6.67]", "93.85--94.32", "65.78--67.71", "70.75--72.10", "66.25", "77.09", "89.82", "93.44"]
    new = "\n".join(r for rows in out.values() for r in rows)
    missing = [(v, v in old, v in new) for v in shared if not (v in old and v in new)]
    if missing:
        raise ValueError(f"values that differ from the archived tables: {missing}")
    return len(shared)


def render(out, values):
    lines = ["% Rows and in-text values of the paper of 22 December 2026, written by scripts/paper_rows.py (supplement).",
             "% Formatting of archived values only (post hoc display). Inputs and SHA-256:"]
    lines += [f"% {s} {hashlib.sha256((ROOT / s).read_bytes()).hexdigest()}" for s in SOURCES]
    for name, rows in out.items():
        lines.append(f"% {name}")
        lines += [f"\\newcommand{{\\Row{name}{chr(65 + i)}}}{{{row}}}" for i, row in enumerate(rows)]
    lines.append("% values used in the text")
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in values.items()]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    out, values = build()
    shared = archived_values(out)
    text = render(out, values)
    if args.out:
        Path(args.out).write_bytes(text.encode("utf-8"))
    elif args.check:
        want = (ROOT / "tests/expected/paper_rows.tex").read_bytes().decode("utf-8")
        bad = [(i + 1, a, b) for i, (a, b) in enumerate(zip(text.splitlines(), want.splitlines())) if a != b]
        if text != want:
            print("FAIL paper rows differ from tests/expected/paper_rows.tex", bad[:3])
            return 1
        print(f"PASS paper rows: {sum(map(len, out.values()))} rows and {len(values)} in-text values rebuilt; "
              f"{shared} shared values equal the archived tables")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
