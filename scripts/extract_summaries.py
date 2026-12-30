"""Extract the summary files under results/ from the frozen outputs of the registered readings.

The frozen outputs (result.json of each registered reading, with its ledgers and logs) are shipped in
frozen_outputs/ as public copies: the compute cluster's absolute paths, user and node names were replaced by
placeholders, references to other studies and the study's own name by neutral words, and learner ids in the
audit witnesses by <uid> (frozen_outputs/MANIFEST.tsv lists, per file, the SHA-256 of the original, the SHA-256
of the public copy and the number of edits of each kind). Nothing a summary uses was changed, so

    python -I scripts/extract_summaries.py --out <dir>          # default --src frozen_outputs

reproduces results/ byte for byte (tests/test_repo.py, check 5). Each source is first checked against the
manifest; SUMMARY_SOURCES.tsv records the SHA-256 of the registered original (FROZEN.json "source_outputs"), so a
holder of the originals can run the script on them (--src <originals>) and obtain the same files.

<src> has the layout of the run folder: p2_stats2/p2_stats2.json, p2_stats3/g1r/result.json, and so on
(the list is SOURCES below). Values are copied, not recomputed: AUC and AUC differences stay on the 0-1
scale; make_tables.py multiplies by 100 and rounds. Registered labels are kept verbatim (Chinese, as
registered) in the column label_registered; the column label is the fixed English rendering in LABELS.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

SOURCES = {
    "S2": "p2_stats2/p2_stats2.json",
    "E1": "p2_stats2_err1/p2_stats2.json",
    "g1r": "p2_stats3/g1r/result.json",
    "g1p": "p2_stats3/g1p/result.json",
    "keen_akt": "p2_stats3/keen_akt/result.json",
    "g2": "p2_stats3/g2/result.json",
    "g2d": "p2_stats3/g2d/result.json",
    "g3": "p2_stats3/g3/result.json",
    "g5": "p2_stats3/g5/result.json",
    "kcdedup": "p2_stats3/kcdedup/result.json",
    "p2m7d": "p2_stats3/p2m7d/result.json",
    "p2m7b": "p2_stats3/p2m7b/result.json",
    "cl0e": "p2_stats3e/cl0e/result.json",
    "g4e": "p2_stats3e/g4e/result.json",
    "ira": "p2_stats3ir/ira/result.json",
    "ira_err1": "p2_stats3ir/ira_err1/result.json",
    "rt": "p2_stats3rt/keen_akt_rt/result.json",
    "g1x": "p2_stats3x/g1x/result.json",
    "s3": "p2_stats3s3/result.json",
    "s7": "p2_stats3s7/s7/result.json",
    "ac4": "p2_stats_ac/ac4/result.json",
    "ac5": "p2_stats_ac/ac5/result.json",
    "ac6": "p2_stats_ac/ac6/result.json",
    "g5r": "p2_stats_ac/g5r/result.json",
    "rsd": "p2_rsd/result.json",
    "rs_g1r": "p2_stats_rerun/g1r/rerun_summary.json",
    "rs_g1p": "p2_stats_rerun/g1p/rerun_summary.json",
    "rs_keen_akt": "p2_stats_rerun/keen_akt/rerun_summary.json",
    "rs_kcdedup": "p2_stats_rerun/kcdedup/rerun_summary.json",
    "rs2_g2": "p2_stats_rerun/g2/rerun_summary2.json",
    "rs2_g2d": "p2_stats_rerun/g2d/rerun_summary2.json",
    "rs2_g3": "p2_stats_rerun/g3/rerun_summary2.json",
    "rs2_p2m7d": "p2_stats_rerun/p2m7d/rerun_summary2.json",
    "rs2_p2m7b": "p2_stats_rerun/p2m7b/rerun_summary2.json",
    "abs_counts": "p2_abstract_counts/abstract_counts.tex",
}

LABELS = {
    "按发布配置复现": "reproduced in the released configuration",
    "按发布配置未复现": "not reproduced in the released configuration",
    "按论文报告的配置未复现": "not reproduced in the configuration the paper reports",
    "按论文报告的配置复现": "reproduced in the configuration the paper reports",
    "在所述协议下未复现": "not reproduced under the stated protocol",
    "not reproduced (under the stated protocol)": "not reproduced under the stated protocol",
    "预测读到了未来作答": "reads future answers",
    "预测读到了未来作答（G1P：同样的统计量，不构成第 2 节判定）": "reads future answers (G1P: same statistic, not a Section 2 verdict)",
    "符合预期": "as expected",
    "不符合预期": "not as expected",
    "完整": "complete",
    "> 0（区间不含 0）": "> 0 (interval excludes 0)",
    "增益方向复现": "direction reproduced",
    "方向相反": "opposite direction",
    "未区分": "not separated",
    "未完成": "incomplete",
    "修复后低于 AKT": "below AKT after the fix",
    "重调后仍低于 AKT": "still below AKT after the retune",
    "去掉捷径后的增益不超过 3 个种子 SD": "gain within 3 seed SD without the shortcut",
    "不成立": "not met",
    "之内": "inside",
    "之外": "outside",
    "通过": "pass",
    "通过 (a–e)": "pass",
    "不通过": "fail",
    "无法运行": "could not run",
    "已验证": "verified",
    "完整（3 x 5）": "complete (3 x 5)",
    "完整（5 折）": "complete (5 folds)",
    "已证相同": "shown identical",
    "已证不同": "shown different",
    "未核": "unverified",
    "相同": "identical",
}

RS_CASE = {"(2)": "2", "(3)": "3", "(4)": "4"}


def en(label):
    if label is None:
        return ""
    if label in LABELS:
        return LABELS[label]
    if label.startswith("不通过 "):
        return "fail " + label.split(" ", 1)[1]
    raise SystemExit(f"no English rendering for label {label!r}")


def load(src, key):
    return json.loads((src / SOURCES[key]).read_text(encoding="utf-8"))



def source_hashes(src):
    """SHA-256 of the registered original of every source. A public copy is accepted only if its SHA-256 is the one
    listed in frozen_outputs/MANIFEST.tsv; an original only if its SHA-256 is the one in FROZEN.json. Stops otherwise."""
    root = Path(__file__).resolve().parents[1]
    reg = {f["output"]: f["sha256"] for f in json.loads((root / "FROZEN.json").read_text(encoding="utf-8"))["source_outputs"]["files"]}
    man = {}
    mp = root / "frozen_outputs" / "MANIFEST.tsv"
    if mp.exists():
        for r in csv.DictReader(mp.open(encoding="utf-8"), delimiter="\t"):
            man[r["file"]] = (r["original_sha256"], r["public_sha256"])
    res = {}
    for k, rel in SOURCES.items():
        h = hashlib.sha256((src / rel).read_bytes()).hexdigest()
        if h == reg[rel]:
            res[k] = h                                    # the registered original itself
        elif rel in man and h == man[rel][1] and man[rel][0] == reg[rel]:
            res[k] = man[rel][0]                          # its public copy, listed in the manifest
        else:
            raise SystemExit(f"{rel}: SHA-256 {h[:12]}... is neither the registered original nor its listed public copy")
    return res


def write(out, rel, header, rows):
    p = out / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else (repr(v) if isinstance(v, float) else v) for v in r])
    return rel


def rs_case(text):
    for k, v in RS_CASE.items():
        if f"case {k}" in text:
            return v
    raise SystemExit(f"unknown rerun case in {text!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[1] / "frozen_outputs"))
    ap.add_argument("--out", default="results")
    A = ap.parse_args()
    src, out = Path(A.src), Path(A.out)
    orig_sha = source_hashes(src)
    written = []

    # ---------------------------------------------------------------- KeenKT
    rows = []
    for grp in ("g1r", "g1p"):
        t = load(src, grp)["tables"]
        for v in t["V_reproduction"]:
            rows.append([grp.upper(), v["dataset"], v["n"], v["mean_A_original"], v["seed_sd"], v["paper"],
                         v["paper_minus_mean_in_sd"], v["verdict"], en(v["verdict"])])
    t = load(src, "g1x")["tables"]
    for v in t["V_reproduction"]:
        rows.append(["G1X", v["dataset"], v["n"], v["mean_A_original"], v["seed_sd"], v["paper"],
                     v["paper_minus_mean_in_sd"], v["verdict"], en(v["verdict"]) + " (described only)"])
    written.append(write(out, "keenkt/reproduction.csv",
                         ["config", "dataset", "runs", "mean_auc", "seed_sd", "published", "published_minus_mean_in_sd",
                          "label_registered", "label"], rows))

    rows = []
    for grp in ("g1r", "g1p", "g1x"):
        t = load(src, grp)["tables"]
        for v in t["AB_reads_future"]:
            b = v["boot"]
            rows.append([grp.upper(), v["dataset"], "A-B", b["d"], b["ci"][0], b["ci"][1], v["p_holm"], v["verdict"],
                         en(v["verdict"])])
        for v in t["OC_original_minus_causal"]:
            b = v["boot"]
            rows.append([grp.upper(), v["dataset"], "O-C", b["d"], b["ci"][0], b["ci"][1], v["p_holm"], v["direction"],
                         en(v["direction"])])
    s2 = load(src, "S2")["tables"]
    for v in s2["K1_bootstrap"]:
        rows.append(["initial budget (seed-42 fold models)", v["dataset"], "A-B", v["boot"]["d"], v["boot"]["ci"][0],
                     v["boot"]["ci"][1], v["p_holm"], "", ""])
    for v in s2["K2_kt16_original_vs_fully_causal"]:
        rows.append(["initial budget (seed-42 fold models)", v["dataset"], "O-C", v["boot"]["d"], v["boot"]["ci"][0],
                     v["boot"]["ci"][1], v["p_holm"], "", ""])
    for v in s2["K3_p2_05_paper_budget"]:
        rows.append(["paper budget, CL off", v["dataset"], "O-C", v["boot"]["d"], v["boot"]["ci"][0],
                     v["boot"]["ci"][1], v["p_holm"], "", ""])
    written.append(write(out, "keenkt/paths.csv",
                         ["config", "dataset", "statistic", "gap", "ci_low", "ci_high", "p_holm", "label_registered",
                          "label"], rows))

    rows = []
    for v in s2["K1_keenkt_reported_vs_nofuture"]:
        rows.append([v["dataset"], "original A", v["reported"]])
        rows.append([v["dataset"], "original B (no future)", v["no_future"]])
        rows.append([v["dataset"], "gate-only fix A", v["gate_only_causal"]])
        rows.append([v["dataset"], "3x5 mean A-B", v["gap_full"]])
        rows.append([v["dataset"], "gate-only own-answer flip max, min over runs", v["gate_only_own_label_flip_max_dp_range"][0]])
        rows.append([v["dataset"], "gate-only own-answer flip max, max over runs", v["gate_only_own_label_flip_max_dp_range"][1]])
    for v in s2["K2_kt16_original_vs_fully_causal"]:
        rows.append([v["dataset"], "gate and first-row fix A", v["fully_causal"]])
        rows.append([v["dataset"], "3x5 mean O-C", v["gap"]])
    written.append(write(out, "keenkt/initial_budget.csv", ["dataset", "quantity", "value"], rows))

    rows = []
    for grp in ("g1r", "g1p", "g1x"):
        t = load(src, grp)["tables"]
        for v in t["C_own_label_flip"]:
            rows.append([grp.upper(), v["dataset"], v["original_flip_max_range"][0], v["original_flip_max_range"][1],
                         v["causal_runs_flip_below_1e-6"], v["causal_runs"]])
    written.append(write(out, "keenkt/own_answer_flip.csv",
                         ["config", "dataset", "original_max_dp_min_over_runs", "original_max_dp_max_over_runs",
                          "fixed_runs_below_1e-6", "fixed_runs"], rows))

    rows = []
    for grp in ("g1r", "g1p", "g1x"):
        t = load(src, grp)["tables"]
        for v in t["iso_checks_valid"]:
            rows.append([grp.upper(), v["dataset"], v["version"], " ".join(v["reads"]) if v["reads"] else "none",
                         v["c_responds_runs"], v["a_le_u"].get("runs", "")])
    written.append(write(out, "keenkt/validation_row_checks.csv",
                         ["config", "dataset", "version", "checks_read", "c_responds_runs", "runs"], rows))

    rows = []
    for v in load(src, "cl0e")["tables"]["cl0"]:
        reads = v["iso"].get("reads") if isinstance(v.get("iso"), dict) else None
        rows.append([v["dataset"], v["version"], v["lr"], v["A"], " ".join(reads) if reads else "none"])
    written.append(write(out, "keenkt/contrastive_off.csv", ["dataset", "version", "lr", "full_input_auc", "checks_read"],
                         rows))

    rows = []
    for v in load(src, "keen_akt")["tables"]["keen_vs_akt"]:
        for arm in ("original", "causal"):
            b = v[f"boot_{arm}_minus_akt"]
            lab = v[f"verdict_{arm}"]
            rows.append([v["dataset"], arm, v["positions_common"], b["d"], b["ci"][0], b["ci"][1], v[f"p_holm_{arm}"],
                         v["published_gain"] if arm == "original" else "", lab, en(lab), v["S10_akt_band"],
                         en(v["S10_akt_band"]), v["env_shift_akt (ours - published, described)"]])
    written.append(write(out, "keenkt/keenkt_minus_akt.csv",
                         ["dataset", "keenkt_version", "common_positions", "gain", "ci_low", "ci_high", "p_holm",
                          "published_gain", "label_registered", "label", "akt_band_registered", "akt_band",
                          "akt_env_shift"], rows))

    rows = []
    for v in load(src, "ac6")["tables"]["seed_combination_ranges (1E-AC-6)"]:
        rows.append([v["dataset"], v["version"], v["n_complete"], v["min"], v["max"], v["spans_0"]])
    written.append(write(out, "keenkt/keenkt_minus_akt_seed_combinations.csv",
                         ["dataset", "keenkt_version", "combinations", "min", "max", "spans_0"], rows))

    rows = []
    for v in load(src, "rt")["tables"]["keen_akt_rt"]:
        rt = v["RT"]
        sc = v["RT_seed_combinations (described)"]
        rows.append([v["dataset"], rt["d"], rt["ci"][0], rt["ci"][1], v["p_holm_RT"], v["rt_label"], en(v["rt_label"]),
                     sc["min"], sc["max"]])
    written.append(write(out, "keenkt/retune_rt.csv",
                         ["dataset", "gain", "ci_low", "ci_high", "p_holm", "label_registered", "label",
                          "seed_combinations_min", "seed_combinations_max"], rows))

    rows = []
    v = load(src, "keen_akt")["tables"]["S1_sibling_split_AS2009 (described)"][0]
    for arm in ("original", "causal_zp", "akt"):
        rows.append([v["dataset"], arm, v["share_sibling"], v["summary"][f"{arm}|all"]["mean"],
                     v["summary"][f"{arm}|non_sibling"]["mean"], v["summary"][f"{arm}|sibling_only"]["mean"]])
    written.append(write(out, "unit/keenkt_sibling_split.csv",
                         ["dataset", "arm", "sibling_share", "kc_all", "kc_no_sibling", "sibling_only"], rows))
    rows = []
    for k in ("non_sibling original-AKT", "non_sibling causal-AKT", "non_sibling O-C"):
        rows.append([v["dataset"], k, v["summary"][k]["d"], v["summary"][k]["ci"][0], v["summary"][k]["ci"][1]])
    written.append(write(out, "unit/keenkt_sibling_split_gaps.csv", ["dataset", "comparison", "gap", "ci_low", "ci_high"],
                         rows))

    rows = []
    for v in load(src, "ac4")["tables"]["per_dataset"]:
        rows.append([v["dataset"], v["runs_with_A"], v["A_min"], v["A_median"], v["A_max"], v["published"],
                     v["published_in_range"], v["rho"], v["rho_ci"][0], v["rho_ci"][1], v["clause"]])
    written.append(write(out, "keenkt/per_run_g1r.csv",
                         ["dataset", "runs", "A_min", "A_median", "A_max", "published", "published_in_range", "spearman_rho",
                          "rho_ci_low", "rho_ci_high", "clause"], rows))

    rows = []
    for v in load(src, "s3")["rows"]:
        cb = v["criterion_b"]
        rows.append([v["dataset"], v["criterion_a"], json.dumps(v["steps"]["loss_abs_diff_max"]),
                     json.dumps({k: x for k, x in cb.items() if not isinstance(x, (list, dict))}, sort_keys=True),
                     v["rerun_reference_valid_auc_abs_diff"]])
    written.append(write(out, "keenkt/training_loop_check_s3.csv",
                         ["dataset", "criterion_a_first_20_steps", "loss_abs_diff_max_20_steps", "criterion_b_epochs",
                          "rerun_reference_valid_auc_abs_diff"], rows))

    # ---------------------------------------------------------------- FINER
    g2 = load(src, "g2")["tables"]["finer_own"]
    g2d = load(src, "g2d")["tables"]
    rows = []
    for ver in ("official", "fixed", "fixed_oof"):
        x = g2["versions"][ver]
        p = g2d["S8_dkt_baseline"]["pairs"][f"{ver} - DKT"]
        x = x["test_auc_finer"]
        rows.append(["own", "assist2009 (FINER data)", ver, x["n"], x["mean"], x["seed_sd"], p["mean"], p["in_seed_sd_of_dkt"]])
    d = g2d["S8_dkt_baseline"]["dkt"]
    rows.append(["own", "assist2009 (FINER data)", "dkt", d["n"], d["mean"], d["seed_sd"], "", ""])
    e1 = load(src, "E1")["tables"]
    for f in e1["finer"]:
        for ver in ("official", "fixed", "fixed_oof", "official_oof"):
            if ver in f:
                rows.append(["port", f["dataset"], ver, f[ver]["n"], f[ver]["mean"], f[ver]["seed_sd"], "", ""])
    written.append(write(out, "finer/versions.csv",
                         ["pipeline", "dataset", "version", "runs", "mean_auc", "seed_sd", "minus_dkt", "minus_dkt_in_dkt_sd"],
                         rows))

    rows = []
    for k, x in g2["pairs"].items():
        rows.append(["own", k, x["mean"], x["in_sd_of_fixed"]])
    s12 = g2d["S12_official_oof"]
    rows.append(["own", "official_oof - fixed_oof (S12, described)", s12["cost_official_oof_minus_fixed_oof"],
                 s12["cost_in_seed_sd_of_fixed_oof"]])
    g3 = load(src, "g3")["tables"]["g3"]
    rows.append(["port assist2017", "official_oof - fixed_oof (G3)", g3["cost_official_oof_minus_fixed_oof"],
                 g3["cost_in_seed_sd_of_fixed_oof"]])
    written.append(write(out, "finer/differences.csv", ["pipeline", "difference", "mean", "in_seed_sd"], rows))

    rows = []
    v4 = g2["V4_83.23 (addendum 1c 7.4)"]
    rows.append(["V4: published 83.23 (own pipeline)", v4["verdict"], en(v4["verdict"])])
    c = g2["carekt_fix_incomplete (R1-G2-6)"]
    rows.append(["our reading: CaRe-KT's fix incomplete", c["claim"], en(c["claim"])])
    s8 = g2d["S8_dkt_baseline"]["verdict"]
    rows.append(["S8: shortcut-free minus DKT > 3 DKT seed SD", s8, en(s8)])
    written.append(write(out, "finer/labels.csv", ["judgement", "label_registered", "label"], rows))

    rows = []
    ec = g2["exposure_census"]["test"]
    rows.append(["test positions", ec["positions"]])
    rows.append(["test positions exposed", ec["exposed"]])
    lf = g2["label_flip_probe"]["official"]
    rows.append(["official: share of exposed positions moved by a label flip", lf["exposed_positions"]["share_gt_1e-6_mean"]])
    rows.append(["official: share of all positions moved by a label flip", lf["all_positions"]["share_gt_1e-6_mean"]])
    written.append(write(out, "finer/exposure_own_pipeline.csv", ["quantity", "value"], rows))

    # ---------------------------------------------------------------- DenoiseKT
    rows = []
    for v in e1["denoisekt"]:
        for m in ("window", "plain"):
            x = v[m]
            rows.append(["registered", v["dataset"], m, x["n"], x["mean"], x["seed_sd"], v["paper"], x["gap_in_seed_sd"],
                         x["verdict"], en(x["verdict"])])
    for grp, name in (("p2m7d", "D_released_configuration"), ("p2m7b", "B_paper_grid_reselection")):
        for v in load(src, grp)["tables"][name]:
            for m in ("window", "plain"):
                x = v[m]
                rows.append([grp[-1].upper(), v["dataset"], m, x["n"], x["mean"], x["seed_sd"], v["paper"], x["in_sd"],
                             x["within_2sd"], en(x["within_2sd"])])
    written.append(write(out, "denoisekt/absolute.csv",
                         ["config", "dataset", "metric", "runs", "mean_auc", "seed_sd", "published",
                          "published_minus_mean_in_sd", "label_registered", "label"], rows))

    g5 = load(src, "g5")["tables"]
    ranges = {(r["dataset"], r["baseline"]): r for r in load(src, "g5r")["tables"]["tabD_seed_combination_ranges (1E-G5-8 round 29)"]}
    rows = []
    for v in g5["tabD_gains"]:
        b = v["boot_plain"]
        r = ranges[(v["dataset"], v["baseline"])]
        rows.append([v["dataset"], v["baseline"], v["positions"]["common"], v["published_gain"], b["d"], b["ci"][0],
                     b["ci"][1], v["p_holm"], v["verdict"], en(v["verdict"]), v["window_gain_point"],
                     v["DiD_plain (published gain - our gain)"]["d"], r["min"], r["max"], r["spans_0"]])
    written.append(write(out, "denoisekt/gains.csv",
                         ["dataset", "baseline", "common_positions", "published_gain", "gain_plain", "ci_low", "ci_high",
                          "p_holm", "label_registered", "label", "gain_window_point", "did_plain", "seed_combinations_min",
                          "seed_combinations_max", "spans_0"], rows))
    rows = []
    for v in g5["S10_baseline_bands (described)"]:
        rows.append([v["dataset"], v["baseline"], v["metric"], v["n"], v["mean"], v["seed_sd"], v["published"], v["band"],
                     en(v["band"]), v["env_shift (ours - published, described)"]])
    written.append(write(out, "denoisekt/baseline_bands.csv",
                         ["dataset", "baseline", "metric", "runs", "mean_auc", "seed_sd", "published", "band_registered",
                          "band", "env_shift"], rows))

    # ---------------------------------------------------------------- IR anchors
    ira = load(src, "ira")["tables"]
    err = load(src, "ira_err1")["tables"]
    rows = []
    for v in ira["gains (decision cells; Holm family = the gains judged here)"]:
        b = v.get("boot") or {}
        ci = b.get("ci") or [None, None]
        rows.append(["first reading", v["family"], v["dataset"], v["published_gain"], v.get("published_gain_arxiv"),
                     b.get("d"), ci[0], ci[1], v["p_holm"], v["verdict"], en(v["verdict"])])
    pub = {(v["family"], v["dataset"]): v for v in ira["gains (decision cells; Holm family = the gains judged here)"]}
    for v in err["gains_erratum_version (Holm over five; four from the first reading)"]:
        b = v.get("boot") or {}
        ci = b.get("ci") or [None, None]
        p0 = pub[(v["family"], v["dataset"])]
        rows.append(["erratum version (" + v["source"] + ")", v["family"], v["dataset"], p0["published_gain"],
                     p0.get("published_gain_arxiv"), b.get("d"), ci[0], ci[1], v["p_holm_erratum"], v["verdict"],
                     en(v["verdict"])])
    written.append(write(out, "ir_anchors/gains.csv",
                         ["reading", "anchor", "dataset", "published_gain_record", "published_gain_arxiv", "gain", "ci_low",
                          "ci_high", "p_holm", "label_registered", "label"], rows))
    sr = err["cell (erratum reread, 1E-0-3)"]["seed_ranges (27 combinations)"]
    ds_ = [c["d"] for c in sr["combinations"]]
    written.append(write(out, "ir_anchors/seed_combinations_sparsekt_as2015.csv", ["combinations", "min", "max"],
                         [[sr["n_complete"], min(ds_), max(ds_)]]))
    rows = []
    for v in ira["absolute values (described only; C3)"]:
        if v["n"]:
            rows.append(["first reading", v["dataset"], v["arm"], v["n"], v["mean"], v["seed_sd"], v["published"],
                         v["band (described)"], en(v["band (described)"]), v["env_shift (ours - published, described)"],
                         v["published_arxiv"], en(v["band_arxiv (described)"]),
                         v["env_shift_arxiv (ours - published arXiv, described)"]])
    for v in err["absolute values of the three arms (described only)"]:
        rows.append(["erratum reread", "assist2015", v["arm"] + (" (" + v["version"] + ")"), v["n"], v["mean"],
                     v["seed_sd"], v["published"], v["band (described)"], en(v["band (described)"]),
                     v["env_shift (ours - published, described)"], "", "", ""])
    written.append(write(out, "ir_anchors/absolute.csv",
                         ["reading", "dataset", "arm", "runs", "mean_auc", "seed_sd", "published_record",
                          "band_registered", "band", "env_shift_record", "published_arxiv", "band_arxiv",
                          "env_shift_arxiv"], rows))

    # ---------------------------------------------------------------- audit
    g4e = load(src, "g4e")["tables"]
    lib = g4e["g4e (addendum 1e part 2)"]["library_models"]
    one = {}
    for v in s2["audit_main"]["per_model"].items():
        m, per = v
        for ds, x in per.items():
            one[(m, ds, 200)] = x["status"] + ((" " + ",".join(x["detail"])) if x["detail"] else "")
    for x in s2["audit_len100_skvmn"]:
        if x.get("run") == "audit_kt19b_len100":
            one[(x["model"], x["dataset"], 100)] = x["status"] + ((" " + ",".join(x["detail"])) if x["detail"] else "")
    rows = []
    for v in lib:
        reg = v["registered_R2-G4-2"]
        ci = v["counts_in"]
        rows.append([v["model"], v["dataset"], reg["status"] + ((" " + ",".join(reg["detail"])) if reg["detail"] else ""),
                     " ".join(f"{k}:{s[0]}" for k, s in reg["per_condition"].items()),
                     en(v["verified_1E-G4-4"]["label"]) if v["verified_1E-G4-4"]["label"] in LABELS else
                     v["verified_1E-G4-4"]["label"],
                     v["asset_1E-G4-6"]["class"],
                     "ok" if v["native_1E-G4-5_7"].get("consistent_and_below_1e-6") else "no witness",
                     int(ci["N_G4"]), int(ci["N_val"]), int(ci["N_up"]), int(ci["N_nat"]),
                     int(bool(ci.get("effective_coverage_pass (plan:193)"))),
                     one.get((v["model"], v["dataset"], 200), "not run"),
                     one.get((v["model"], v["dataset"], 100), "not run")])
    written.append(write(out, "audit/models.csv",
                         ["model", "dataset", "registered_outcome", "per_condition", "readout", "asset", "native_check",
                          "in_N_G4", "in_N_val", "in_N_up", "in_N_nat", "effective_coverage_pass",
                          "one_batch_len200", "one_batch_len100"], rows))
    rows = []
    for m, why in g4e["g4"]["not_audited"].items():
        rows.append([m, "cdfkt: mamba_ssm dependency did not compile" if m == "cdfkt" else why])
    written.append(write(out, "audit/not_audited.csv", ["model", "reason"], rows))

    rows = []
    for ds, n in g4e["g4e (addendum 1e part 2)"]["N_1E-G4-2"].items():
        layers = n["own_pass_by_layer (plan:202)"]
        rows.append([ds, n["denominator"], n["N_G4"], n["N_val"], n["N_up"], n["N_nat"],
                     n["effective_coverage_pass (plan:193)"], n["cross_run_pass (plan:200)"],
                     layers["抽样目标：单槽单 KC"], layers["抽样目标：单槽多 KC"], layers["抽样目标：展开题的物理首槽"],
                     g4e["g4"]["counts"][ds].get("fail", 0), len(g4e["g4"]["not_audited"])])
    written.append(write(out, "audit/counts.csv",
                         ["dataset", "audited", "N_G4", "N_val", "N_up", "N_nat", "effective_coverage", "cross_run_pass",
                          "own_b_single_slot_single_kc", "own_b_single_slot_multi_kc", "own_b_first_slot", "fail",
                          "not_audited"], rows))
    rows = []
    for c in g4e["g4"]["controls"]:
        rows.append([c["dataset"], c["model"], c["label"], " ".join(c["expected"]) if isinstance(c["expected"], list)
                     else c["expected"], c["overall"], " ".join(c.get("extra_checks_read") or [])])
    written.append(write(out, "audit/in_network.csv",
                         ["dataset", "control", "group", "expected_checks", "outcome", "extra_checks_read"], rows))
    rows = []
    for inj, x in s2["positive_controls"]["summary"].items():
        e1x = e1["positive_controls"]["summary"][inj]
        if (e1x["detected"], e1x["of"], e1x["detected_at_1e-6"]) != (x["detected"], x["of"], x["detected_at_1e-6"]):
            raise SystemExit(f"S2 and E1 differ on positive control {inj}")
        rows.append([inj, x["detected"], x["of"], x["label"], x["detected_at_1e-6"], 16])
    written.append(write(out, "audit/positive_controls.csv",
                         ["injection", "detected_strengths_1_1e-2_1e-4", "evaluable", "label", "detected_at_1e-6",
                          "evaluable_at_1e-6"], rows))
    rows = []
    g6 = g4e["g4"]["g6"]
    for k, x in g6.items():
        rows.append([k, json.dumps(x, sort_keys=True)])
    written.append(write(out, "audit/g6_described.csv", ["run", "values"], rows))
    rows = []
    for c in load(src, "s7")["cells"]:
        rows.append([c["dataset"], c["version"], c["trend"], c["expected (1F-S7-4)"], en(c["status"]) if c["status"] in LABELS
                     else c["status"], " ".join(c["reads"]) or "none", en(c["match"]),
                     c["exposure"]["detection"]["as_built"]["exposed_drawn_cuts"],
                     c["exposure"]["detection"]["as_built"]["exposed_b_ge_tol"],
                     c["exposure"]["detection"]["rerandomised"]["exposed_drawn_cuts"],
                     c["exposure"]["detection"]["rerandomised"]["exposed_b_ge_tol"]])
    written.append(write(out, "audit/finer_adapter_s7.csv",
                         ["dataset", "version", "trend_table", "expected_registered", "outcome", "checks_read",
                          "matches_expectation", "exposed_cuts_as_built", "detected_as_built", "exposed_cuts_rerandomised",
                          "detected_rerandomised"], rows))

    # ---------------------------------------------------------------- scoring unit
    rows = []
    for v in s2["eval_unit"]:
        km = v.get("kcmask")
        if not km:
            continue
        rows.append([v["dataset"], v["model"], km["share_sibling"], v["kc_level"], km["first_rows_only"],
                     km["sibling_rows_only"], v["question_level_late_mean"]])
    written.append(write(out, "unit/kcmask.csv",
                         ["dataset", "model", "sibling_share", "kc_all", "kc_no_sibling", "sibling_only", "question_level"],
                         rows))
    rows = []
    for v in load(src, "kcdedup")["tables"]["kcdedup"]:
        rows.append(["ednet", v["model"], v["n"], v["kcdedup_input_auc"], v["status"], en(v["status"])])
    written.append(write(out, "unit/kcdedup.csv", ["dataset", "model", "folds", "kc_dedup_input", "status_registered",
                                                   "status"], rows))
    a5 = load(src, "ac5")["tables"]["ednet_ranges (1E-AC-5)"]
    rows = [["all_kc_minus_question", a5["range_all_kc_minus_question"]["range"][0],
             a5["range_all_kc_minus_question"]["range"][1]],
            ["scoring_dedup_minus_question", a5["range_scoring_dedup_minus_question"]["range"][0],
             a5["range_scoring_dedup_minus_question"]["range"][1]]]
    written.append(write(out, "unit/ednet_ranges.csv", ["difference", "min", "max"], rows))

    # ---------------------------------------------------------------- reruns
    rows = []
    for key in ("rs_g1r", "rs_g1p", "rs_keen_akt", "rs_kcdedup", "rs2_g2", "rs2_g2d", "rs2_g3", "rs2_p2m7d", "rs2_p2m7b"):
        o = load(src, key)
        for j in o["judgements"]:
            n = j.get("files_n", j.get("cells_n"))
            rows.append([key.split("_", 1)[1], j["id"], f'{j.get("replaced_k")}/{n}', j["L"], j["L_rerun"], j.get("m"),
                         j.get("m_rerun"), j["case"], j["text"]])
    written.append(write(out, "rerun/labels.csv",
                         ["group", "judgement", "k_of_n", "L", "L_prime", "margin_m", "margin_m_prime", "case", "text"],
                         rows))
    rsd = load(src, "rsd")
    rows = []
    for p in rsd["pairs"]:
        g = p.get("gap_12_12 (described)") or {}
        rows.append([p["pair"], en(p["selected_state"]), en(p["per_epoch_metrics"]), p["epochs"][0], p["epochs"][1],
                     p["first_observed_metric_difference"] or "", p["class"], en(p["class"]), g.get("abs_d_A", "")])
    written.append(write(out, "rerun/rsd/pairs.csv",
                         ["pair", "selected_state", "per_epoch_metrics", "epochs_run1", "epochs_run2",
                          "first_observed_difference", "class_registered", "class", "earlier_same_seed_rerun_abs_dA"],
                         rows))
    written.append(write(out, "rerun/rsd/counts.csv", ["shown_identical", "shown_different", "unverified"],
                         [[rsd["counts"]["已证相同"], rsd["counts"]["已证不同"], rsd["counts"]["未核"]]]))

    # ---------------------------------------------------------------- abstract counts
    import re
    tex = (src / SOURCES["abs_counts"]).read_text(encoding="utf-8")
    macros = re.findall(r"\\newcommand\{\\(Tier\w+)\}\{(\d+)\}", tex)
    written.append(write(out, "abstract_counts/macros.csv", ["macro", "value"], [[k, int(v)] for k, v in macros]))

    man = out / "SUMMARY_SOURCES.tsv"
    with man.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("key\tsource_output\tsha256\n")
        for k, rel in SOURCES.items():
            fh.write(f"{k}\t{rel}\t{orig_sha[k]}\n")
    print(f"wrote {len(written)} summary files")


if __name__ == "__main__":
    main()
