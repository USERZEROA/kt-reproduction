"""This study, addendum 1e part 2, 1E-AC-4 / 1E-AC-5 / 1E-AC-6 (category (iv): the groups were read, these statistics were
not computed): the reading code, registered under 1E-AC-3 in addendum 1f part 6 before any of them is computed.
It imports the frozen p2_stats2 (d65080d936eea43ba5b7811d4d2174fe) and p2_stats3 (48fadda58fb6adddc85c9c6b8557212b),
refuses to run when either is another file, and changes neither. Registered labels (V1, V2, GN1, GN2, K4, R2-AKT-4) are
never recomputed or replaced here; ac4 lists the frozen labels as they stand in the frozen result files.
  python -I study/p2_stats_ac.py --group ac4|ac5|ac6 --names_only     ledger from file names only (opens no result file)
  python -I study/p2_stats_ac.py --group ac4|ac5|ac6                  the one reading (B = 2000, seed 2027)
  ac4 only: --rerun_view p2_results/p2_stats_rerun/g1r   adds the 12-12 rerun twins named by the registered RS view
                                                        (view_manifest.json, links of kind "replaced"); only after RS on g1r
Groups
  ac4  1E-AC-4, G1R per-run diagnostic (descriptive). Original arm at the selected lr of g1r_selection.txt, per (fold,
       seed, execution): A (A_test_auc_as_reported), B (auc_no_future), A - B, best epoch and stop epoch. kt16d stores no
       per-epoch validation AUC, so the stop epoch is len(train_monitor) and the best epoch follows from the stopping rule
       (improvement resets the counter, stop when it reaches patience): stop < epochs -> best = stop - patience; stop =
       epochs -> best in [epochs - patience, epochs] (reported as a range). Reruns enter only through the RS view; a rerun
       twin without auc_no_future gets A - B "未存". Per dataset: (1) min / median / max of A over the usable runs and
       whether the published value (V1 0.8606, V2 0.8214) lies in [min, max]; (2) Spearman rho of A and A - B over the
       runs with both, with a percentile 95% interval from resampling runs (B = 2000, seed 2027, substream "V2run|<ds>");
       (3) original - AKT on the common events of the frozen keen_akt alignment for every (fold, KeenKT seed, AKT seed):
       5 folds x 9 seed combinations = 45 differences (first runs only; no sequential pairing of seeds, as 1E-G5-6: the
       result does not depend on the order of an arm's seeds), and whether the published gain (GN1 +1.32, GN2 +9.32
       points) lies in [min, max] of the 45. Clause per dataset from (1)(2): (a) published value in range and the rho
       interval > 0; (b) published value out of range; (c) otherwise.
  ac5  1E-AC-5, EdNet summary ranges. p2_results/kcmask/ednet_<model>_f<k>.json (p2_kcmask: the pyKT default single-seed
       checkpoint of each fold re-scored at KC level): auc_all ("全部 KC 计分"), auc_first ("仅在计分时去兄弟行") and
       the question level ("题目级"): unrounded, recomputed from the checkpoint's per-position question-level prediction file
       (<ckpt>/*_test_question_predictions.txt.gz of the run record results/<run>/results.jsonl, found by name; late_mean
       over all its rows with the frozen que_keys / unit_from_gz) when that file exists and agrees with the record's
       oriauclate_mean within its 4-decimal rounding (<= 5e-5); otherwise the record's 4-decimal value, marked
       "只有 4 位小数" with the rounding bound 5e-5, and "舍入内不可分" where an endpoint is within 1e-4 of another model or
       the range is narrower than 1e-4 (1E-AC-5 asks for unrounded AUC; the mark says where that is not met). The cell is
       not used when auc_all differs from the recorded testauc beyond 2e-4 (p2_kcmask's own check, a binding condition:
       an excluded cell leaves its model incomplete and the range "未完成"). Per model,
       per fold, unrounded difference of each KC scoring minus question level, equal-weight mean over the 5 folds; range =
       [min, max] over AKT, simpleKT, sparseKT, DTransformer with the endpoint models. Never the difference of the column
       ranges (those are listed apart as marginal ranges). The input-dedup condition is not computed (no question-level
       scoring under that input).
  ac6  1E-AC-6, KeenKT - AKT seed-combination ranges for the four R2-AKT-4 items (AS2009, AS2015 x original, fully causal).
       The frozen read_keen_akt builds the aligned units (common events of all models of the three arms); it is run with
       B = 1 only to obtain them and its tables are discarded. Per item and per (KeenKT seed, AKT seed), the per-fold
       difference of the weighted AUC on the common events, equal-weight mean over the 5 folds: nine values; min and max;
       "跨 0" only when min < 0 < max (strict, as 1E-G5-8 round 29; the table-gains row gets its mark). The mean of the nine equals the frozen point
       estimate (checked in the output).
  g5r  1E-G5-8 (round-29 paragraph; category (iv): g5 was read 12-13), table D nine items: per item the
       nine (DenoiseKT seed A / 1 / 2 x baseline seed default / 1 / 2) combinations on the common events of the frozen
       read_g5 alignment, each arm fixing one seed through the five folds, per-fold difference, equal-weight mean of the
       5 folds; min and max; "跨 0" only when min < 0 < max (strict) -> table-gains mark, table note "方向取决于种子配对";
       the mean of the nine equals the frozen point estimate (checked). Inputs: the registered g5 reading's own binding
       (p2_results/p2_stats3/g5/binding.json, names and states only) and its view (p2_results/p2_stats3/g5/view, links
       to the bound files); the frozen read_g5 is run on that view with B = 1 only to obtain the aligned units (its
       tables are discarded; labels, intervals, Holm and the direction rule of the registered reading are not touched).
Output: p2_results/p2_stats_ac/<group>/{ledger_names.*, ledger.json, result.json, result.md}. Stdout: counts only (1E-0-4).
Exit codes: 0 done; 3 unrecognised names; 5 missing cells (both stop before any result file is opened); 4 frozen MD5.
"""
import argparse
import hashlib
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
import p2_stats2 as S2  # noqa: E402
import p2_stats3 as S3  # noqa: E402

S2_MD5, S3_MD5 = "d65080d936eea43ba5b7811d4d2174fe", "48fadda58fb6adddc85c9c6b8557212b"
FOLDS = S2.FOLDS
KEEN_SEEDS = (42, 1, 2)
AKT_SEEDS = ("3407", "1", "2")
AC5_MODELS = ("akt", "simplekt", "sparsekt", "dtransformer")
CLAUSE = {"a": "与发布预设利用后续作答的程度在运行间的变化一致；原因未检验",
          "b": "不能由所观察的运行间变化解释",
          "c": "未定"}


def md5_lf(p):
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


def fnum(x):
    return S2.num(x)


# ------------------------------------------------------------------------------------------------ core statistics
def spearman(x, y):
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def best_stop(block, d):
    """(best epoch or [lo, hi], stop epoch) from kt16d's train_monitor and its stopping rule."""
    mon = block.get("train_monitor") if isinstance(block, dict) else None
    if not isinstance(mon, list) or not mon:
        return None, None
    stop = len(mon); ep, pat = d.get("epochs"), d.get("patience")
    if not isinstance(ep, int) or not isinstance(pat, int):
        return None, stop
    if stop < ep:
        return stop - pat, stop
    return [ep - pat, ep], stop


def ac4_stats(rows, paper, B, rng):
    """rows: dicts with A and A_minus_B (None or "未存" when absent). Any unit (fraction or points), the same for all."""
    A = [r["A"] for r in rows if isinstance(r.get("A"), (int, float))]
    out = {"runs_with_A": len(A)}
    if not A:
        out.update(clause="c", clause_text=CLAUSE["c"], note="no usable run"); return out
    lo, med, hi = float(np.min(A)), float(np.median(A)), float(np.max(A))
    inside = bool(lo <= paper <= hi)
    out.update(A_min=lo, A_median=med, A_max=hi, published=paper, published_in_range=inside)
    pr = [(r["A"], r["A_minus_B"]) for r in rows if isinstance(r.get("A"), (int, float)) and isinstance(r.get("A_minus_B"), (int, float))]
    x = np.array([p[0] for p in pr], float); y = np.array([p[1] for p in pr], float); n = len(pr)
    rho = spearman(x, y)
    D = np.full(B, np.nan)
    if n >= 3:
        for b in range(B):
            i = rng.integers(0, n, n)
            D[b] = spearman(x[i], y[i])
    ok = np.isfinite(D)
    ci = [float(np.percentile(D[ok], 2.5)), float(np.percentile(D[ok], 97.5))] if ok.any() else [None, None]
    out.update(runs_with_A_and_B=n, rho=rho, rho_ci=ci, rho_finite_replicates=int(ok.sum()), B=int(B))
    if inside and ci[0] is not None and ci[0] > 0:
        cl = "a"
    elif not inside:
        cl = "b"
    else:
        cl = "c"
    out.update(clause=cl, clause_text=CLAUSE[cl])
    return out


def ac5_ranges(tab):
    """tab: model -> fold -> (auc_all, auc_first, question). Per model: mean over the folds of the unrounded
    differences; ranges over the models with the endpoint models; marginal ranges of the column means apart."""
    per = {}
    for mdl, fs in tab.items():
        if sorted(fs) != list(FOLDS):
            per[mdl] = None; continue
        dk = [fs[f][0] - fs[f][2] for f in FOLDS]; dfst = [fs[f][1] - fs[f][2] for f in FOLDS]
        per[mdl] = {"all_kc_minus_question": float(np.mean(dk)), "scoring_dedup_minus_question": float(np.mean(dfst)),
                    "all_kc_minus_question_per_fold": dk, "scoring_dedup_minus_question_per_fold": dfst,
                    "mean_all_kc": float(np.mean([fs[f][0] for f in FOLDS])), "mean_scoring_dedup": float(np.mean([fs[f][1] for f in FOLDS])),
                    "mean_question": float(np.mean([fs[f][2] for f in FOLDS]))}
    out = {"per_model": per}
    full = all(per.get(m) is not None for m in tab) and len(tab) > 0

    def rng_of(key):
        vals = {m: per[m][key] for m in tab}
        lo_m = min(vals, key=lambda m: vals[m]); hi_m = max(vals, key=lambda m: vals[m])
        return {"range": [vals[lo_m], vals[hi_m]], "endpoint_models": [lo_m, hi_m]}
    if not full:
        out["status"] = "未完成（模型或折不全）"; return out
    out["range_all_kc_minus_question"] = rng_of("all_kc_minus_question")
    out["range_scoring_dedup_minus_question"] = rng_of("scoring_dedup_minus_question")
    out["marginal_ranges (not differenced)"] = {k: rng_of(k)["range"] for k in ("mean_all_kc", "mean_scoring_dedup", "mean_question")}
    out["status"] = "完整"
    return out


def ac6_combos(arm, akt):
    """arm, akt: units with fold, seed and prep (or any object with .auc()). Nine (KeenKT seed, AKT seed) values."""
    a = {(u["fold"], int(u["seed"])): u["prep"].auc() for u in arm}
    b = {(u["fold"], str(u["seed"])): u["prep"].auc() for u in akt}
    combos = []
    for sk in KEEN_SEEDS:
        for sa in AKT_SEEDS:
            d = [a[(f, sk)] - b[(f, sa)] for f in FOLDS if (f, sk) in a and (f, sa) in b]
            combos.append({"keenkt_seed": sk, "akt_seed": sa, "folds": len(d), "per_fold": d,
                           "d": float(np.mean(d)) if len(d) == len(FOLDS) else None})
    vals = [c["d"] for c in combos if c["d"] is not None]
    out = {"combinations": combos, "n_complete": len(vals)}
    if len(vals) == 9:
        lo, hi = min(vals), max(vals)
        out.update(min=lo, max=hi, spans_0=bool(lo < 0 < hi), mean_of_nine=float(np.mean(vals)),
                   mark="跨 0：表 gains 该行加标记" if lo < 0 < hi else "不跨 0")
    else:
        out.update(min=None, max=None, spans_0=None, mark="未完成（组合不全）")
    return out


def seed_combo_range(a, b, seeds_a, seeds_b, folds=FOLDS):
    """a, b: (fold, seed) -> AUC of arm a and arm b on the same common events. One seed per arm through the folds;
    per-fold difference a - b; equal-weight mean over the folds. Range with the strict 1E-G5-8 mark."""
    combos = []
    for sa in seeds_a:
        for sb in seeds_b:
            d = [a[(f, sa)] - b[(f, sb)] for f in folds if (f, sa) in a and (f, sb) in b]
            combos.append({"seed_a": sa, "seed_b": sb, "per_fold": d, "d": float(np.mean(d)) if len(d) == len(folds) else None})
    vals = [c["d"] for c in combos if c["d"] is not None]
    out = {"combinations": combos, "n_complete": len(vals), "n_combinations": len(combos)}
    if vals and len(vals) == len(combos):
        lo, hi = min(vals), max(vals)
        out.update(min=lo, max=hi, spans_0=bool(lo < 0 < hi), mean_of_combinations=float(np.mean(vals)),
                   mark="跨 0：表 gains 该行加标记，表注写“方向取决于种子配对”" if lo < 0 < hi else "不跨 0")
    else:
        out.update(min=None, max=None, spans_0=None, mark="未完成（组合不全）")
    return out


# ------------------------------------------------------------------------------------------------ ledgers
G5R_BINDING = "p2_results/p2_stats3/g5/binding.json"
G5R_VIEW = "p2_results/p2_stats3/g5/view"
G5_KEYS = [(ds, m, f, s) for ds in S3.DN_DS for m in ("qikt", "denoisekt") for f in FOLDS for s in (1, 2)]


def ledger_g5r(R):
    """Names and states of the registered g5 reading's binding. binding.json (an output of the registered g5 reading that
    holds key names and states only) is opened and counted in OPENED; no prediction or result table is opened. A missing
    binding or view is a missing expected cell of the names-only ledger, so the entry refuses before full_start."""
    L = R.L
    L.expect("registered g5 binding and view (g5r)", [("g5r", "binding", "view", "present", "-", "-")])
    bp = Path(R.A.g5_binding) if R.A.g5_binding else R.kit / G5R_BINDING
    vp = Path(R.A.g5_view) if R.A.g5_view else R.kit / G5R_VIEW
    bp = bp if bp.is_absolute() else R.kit / bp; vp = vp if vp.is_absolute() else R.kit / vp
    R.g5view = vp
    if not bp.exists() or not vp.is_dir():
        L.notes.append(f"STOP: the registered g5 binding or view is missing ({L.rel(bp)}, {L.rel(vp)})"); R.view_missing = True; return
    L.add("g5r", "binding", "view", "present", "-", "-", "registered g5 binding", bp, role="selected")
    S2.OPENED.append(str(bp))
    doc = json.load(open(bp, encoding="utf-8"))
    L.containers.append({"path": L.rel(bp), "what": "binding of the registered g5 reading (names and states only)"})
    for rec in (doc.get("keys") or {}).values():
        if rec.get("state") == "绑定":
            ds, m, f, s = rec["key"]
            L.add(ds, m, "g5_bound", "rescore_r2", int(f), int(s), "registered g5 binding", vp / "p2_results" / "rescore_r2" / "g5_que" / f"{ds}_{m}_f{f}_s{s}.npz")
    L.expect("table-D re-scored keys bound by the registered g5 reading (QIKT, DenoiseKT seeds 1, 2)",
             [(ds, m, "g5_bound", "rescore_r2", f, s) for ds, m, f, s in G5_KEYS])



def ledger_ac5(R):
    L = R.L; D = R.kit / "p2_results" / "kcmask"
    for p in S2._iter(D):
        m = S2.RX_KCMASK.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        if m.group(1) != "ednet":
            L.containers.append({"path": L.rel(p), "what": "kcmask file of another dataset (not read here)"}); continue
        if m.group(4) == "npy":
            L.containers.append({"path": L.rel(p), "what": "per-position array (not read here)"}); continue
        L.add("ednet", m.group(2), "kcmask", "pykt_default", int(m.group(3)), "default", "p2_kcmask", p)
    L.expect("EdNet kcmask (all-KC, scoring-dedup, question level), 4 models x 5 folds",
             [("ednet", mdl, "kcmask", "pykt_default", f, "default") for mdl in AC5_MODELS for f in FOLDS])


def ledger_view(R):
    """ac4 --rerun_view: names of the rerun twins from the registered RS view manifest (the manifest, an output of the RS
    reading that lists names and link kinds only, is opened and counted in OPENED; no result file is opened). A missing
    manifest is a missing expected cell of the names-only ledger, so the entry refuses before full_start."""
    R.twins = {}
    if not R.A.rerun_view:
        return
    mp = Path(R.A.rerun_view)
    mp = mp if mp.is_absolute() else R.kit / mp
    mf = mp / "view_manifest.json"
    R.L.expect("RS view manifest of g1r (ac4 with rerun twins)", [("ac4", "rs_view", "view_manifest", "present", "-", "-")])
    if not mf.exists():
        R.L.notes.append(f"STOP: --rerun_view given but {R.L.rel(mf)} does not exist"); R.view_missing = True; return
    R.L.add("ac4", "rs_view", "view_manifest", "present", "-", "-", "registered RS view", mf, role="selected")
    S2.OPENED.append(str(mf))
    man = json.load(open(mf, encoding="utf-8"))
    for l in man.get("links", []):
        if l.get("kind") == "replaced" and str(l.get("path", "")).startswith("p2_results/keenkt_g1r/") and l["path"].endswith(".json"):
            R.twins[l["path"]] = l["target"]
    R.L.containers.append({"path": R.L.rel(mf), "what": f"RS view manifest: {len(R.twins)} replaced result JSONs of keenkt_g1r (names only)"})


# ------------------------------------------------------------------------------------------------ frozen alignment (keen_akt)
def kakt_units(R):
    """Run the frozen read_keen_akt with B = 1 to obtain its aligned units; discard its tables and markdown."""
    names = {}
    orig_rng = R.rng
    cap = {}

    def rng(name):
        g = orig_rng(name); names[id(g)] = name; return g
    orig_bf = S3.boot_fold

    def bf(u1, u2, nL, B, rg):
        out = orig_bf(u1, u2, nL, B, rg)
        nm = names.get(id(rg), "")
        if nm.startswith("KAKT|"):
            cap.setdefault(nm.split("|", 1)[1], []).append({"units1": u1, "units2": u2, "d": out["d"] if out else None})
        return out
    md0, tab0, notes0 = len(R.md), dict(R.res["tables"]), list(R.res["notes"])
    B0 = R.A.B
    R.rng = rng; S3.boot_fold = bf; R.A.B = 1
    try:
        S3.read_keen_akt(R)
    finally:
        S3.boot_fold = orig_bf; R.A.B = B0; R.rng = orig_rng
    frozen_notes = R.res["notes"][len(notes0):]
    del R.md[md0:]; R.res["tables"] = tab0; R.res["notes"] = notes0
    res = {}
    for ds, lst in cap.items():
        if len(lst) == 2:
            res[ds] = {"original": lst[0]["units1"], "causal_zp": lst[1]["units1"], "akt": lst[0]["units2"],
                       "frozen_d": {"original": lst[0]["d"], "causal_zp": lst[1]["d"]}}
    return res, frozen_notes


def read_g5r(R):
    """1E-G5-8 round 29: nine seed combinations per table-D item on the common events of the frozen read_g5."""
    view = R.g5view
    R2 = S3.Run(argparse.Namespace(kit=str(view), out=str(R.out), B=1, seed=R.A.seed, names_only=False, group="g5", allow_s2_md5=""), "g5")
    cap_units, names, items = {}, {}, {}
    orig_gau, orig_bf, orig_rng = S3.g5_arm_units, S3.boot_fold, R2.rng

    def gau(R_, ds, model, K):
        out, probs = orig_gau(R_, ds, model, K)
        cap_units[(ds, model)] = out
        return out, probs

    def rng(name):
        g = orig_rng(name); names[id(g)] = name; return g

    def bf(u1, u2, nL, B, rg):
        out = orig_bf(u1, u2, nL, B, rg)
        nm = names.get(id(rg), "")
        if nm.startswith("tabD|"):
            ds = nm.split("|", 1)[1]
            p2 = {id(u["prep"]) for u in u2}
            base = [b for b in S3.DN_BASE if any(id(u.get("prep")) in p2 for u in cap_units.get((ds, b), []))]
            dn = {(u["fold"], str(u["seed"])): u["prep"].auc() for u in cap_units.get((ds, "denoisekt"), []) if "prep" in u}
            if len(base) == 1:
                bb = {(u["fold"], str(u["seed"])): u["prep"].auc() for u in cap_units[(ds, base[0])] if "prep" in u}
                items[(ds, base[0])] = {"dn": dn, "base": bb, "frozen_d": out["d"] if out else None}
        return out
    S3.g5_arm_units, S3.boot_fold, R2.rng = gau, bf, rng
    try:
        S3.read_g5(R2)
    finally:
        S3.g5_arm_units, S3.boot_fold, R2.rng = orig_gau, orig_bf, orig_rng
    rows = []
    for ds in S3.DN_DS:
        for b in S3.DN_BASE:
            it = items.get((ds, b))
            if it is None:
                rows.append({"dataset": ds, "baseline": b, "mark": "未完成（冻结读取没有给出这一项的对齐单元）"}); continue
            c = seed_combo_range(it["dn"], it["base"], ("A", "1", "2"), ("default", "1", "2"))
            c.update(dataset=ds, baseline=b, frozen_point_estimate=it["frozen_d"],
                     mean_minus_frozen=(c["mean_of_combinations"] - it["frozen_d"]) if (c.get("mean_of_combinations") is not None and it["frozen_d"] is not None) else None)
            rows.append(c)
    R.res["tables"]["tabD_seed_combination_ranges (1E-G5-8 round 29)"] = rows
    R.res["tables"]["labels"] = "table-D labels, intervals, Holm (9) and the direction rule of the registered g5 reading unchanged (not recomputed here)"
    R.md += ["", "## 1E-G5-8 (round 29) table D: nine seed combinations per item (DenoiseKT seed x baseline seed; per-fold difference, mean over 5 folds)", ""]
    for r in rows:
        R.md.append(f"- {r['dataset']} DenoiseKT - {r['baseline']}: [{S3.fmt(r.get('min'))}, {S3.fmt(r.get('max'))}] ({r.get('n_complete', 0)}/9 complete); {r['mark']}")


# ------------------------------------------------------------------------------------------------ readings
def frozen_labels(R):
    """1E-AC-4: V1, V2, GN1, GN2 and K4 as they stand in the frozen outputs (listed, not recomputed)."""
    out = {}
    for grp, key in (("g1r", "V_reproduction"), ("keen_akt", "keen_vs_akt"), ("g1r", "OC_original_minus_causal")):
        p = R.kit / "p2_results" / "p2_stats3" / grp / "result.json"
        if not p.exists():
            out[f"{grp}:{key}"] = "未读（冻结结果文件不存在）"; continue
        T = S2.jload(p)["tables"]
        rows = T.get(key, [])
        out[f"{grp}:{key}"] = [{k: r.get(k) for k in ("dataset", "verdict", "verdict_original", "verdict_causal", "direction") if k in r} for r in rows]
    return out


def read_ac4(R):
    L = R.L; A = R.A; sel = L.sel
    units, fnotes = kakt_units(R)
    T = {"per_run": [], "per_dataset": [], "frozen_labels (listed, unchanged)": frozen_labels(R),
         "executions": "first runs and RS rerun twins" if A.rerun_view else "first runs only (RS on g1r not read; twins not added)"}
    for ds in S3.KEEN_DS:
        cells, probs, dv = S3.keen_cells(R, "g1r", ds, sel)
        rows = []
        for (f, s), (blk, pred, d) in sorted(cells["original"].items()):
            A_, B_ = fnum(blk.get("A_test_auc_as_reported")), fnum(blk.get("auc_no_future"))
            be, st = best_stop(blk, d)
            rows.append({"dataset": ds, "fold": f, "seed": s, "execution": "first", "A": A_, "B": B_,
                         "A_minus_B": (A_ - B_) if (A_ is not None and B_ is not None) else "未存", "best_epoch": be, "stop_epoch": st})
            r0 = L.find(dataset=ds, model="keenkt", version="original", budget=f"g1r_lr{sel[(ds, 'original')]}", fold=f, seed=s)
            tw = R.twins.get(r0[0]["path"]) if (r0 and R.twins) else None
            if tw:
                d2 = S2.jload(Path(tw))
                b2 = d2.get("original") if isinstance(d2, dict) else None
                ok = (isinstance(b2, dict) and d2.get("dataset") == ds and int(d2.get("fold", -1)) == f and int(d2.get("seed", -1)) == s
                      and fnum(d2.get("lr")) is not None and abs(float(d2["lr"]) - float(sel[(ds, "original")])) < 1e-12)
                if not ok:
                    rows.append({"dataset": ds, "fold": f, "seed": s, "execution": "rerun", "A": None, "B": None, "A_minus_B": "未存",
                                 "best_epoch": None, "stop_epoch": None, "problem": "twin content does not match its name: not used"})
                    continue
                A2, B2 = fnum(b2.get("A_test_auc_as_reported")), fnum(b2.get("auc_no_future"))
                be2, st2 = best_stop(b2, d2)
                rows.append({"dataset": ds, "fold": f, "seed": s, "execution": "rerun", "A": A2, "B": B2,
                             "A_minus_B": (A2 - B2) if (A2 is not None and B2 is not None) else "未存", "best_epoch": be2, "stop_epoch": st2})
        st = ac4_stats(rows, S3.PAPER_KEEN[ds], A.B, R.rng(f"V2run|{ds}"))
        st.update(dataset=ds, diverged_registered=[list(x) for x in dv["original"]], problems=probs["original"],
                  runs_first=sum(r["execution"] == "first" for r in rows), runs_rerun=sum(r["execution"] == "rerun" for r in rows),
                  rerun_without_B=sum(r["execution"] == "rerun" and r["A_minus_B"] == "未存" for r in rows))
        gn = S3.PAPER_KEEN[ds] - S3.PAPER_KEEN_AKT[ds]
        cell = []
        if ds in units:
            akt = {(u["fold"], str(u["seed"])): u["prep"].auc() for u in units[ds]["akt"]}
            for u in units[ds]["original"]:
                for sa in AKT_SEEDS:
                    k = (u["fold"], sa)
                    if k in akt:
                        cell.append({"fold": u["fold"], "keenkt_seed": int(u["seed"]), "akt_seed": sa, "original_minus_akt": u["prep"].auc() - akt[k]})
        cv = [c["original_minus_akt"] for c in cell]
        st["gain_cells (3)"] = {"published_gain": gn, "cells": cell, "n": len(cv), "min": min(cv) if cv else None, "max": max(cv) if cv else None,
                                "published_in_range": bool(min(cv) <= gn <= max(cv)) if cv else None,
                                "combinations": "every (fold, KeenKT seed, AKT seed): 5 x 3 x 3 = 45, first runs, common events of the frozen keen_akt alignment"}
        T["per_dataset"].append(st); T["per_run"] += rows
    T["frozen_alignment_notes"] = fnotes
    R.res["tables"].update(T)
    R.md += ["", "## 1E-AC-4 G1R per-run diagnostic (descriptive; registered labels unchanged)", "", f"- executions: {T['executions']}"]
    for st in T["per_dataset"]:
        g = st["gain_cells (3)"]
        R.md.append(f"- {st['dataset']}: runs {st['runs_with_A']} (first {st['runs_first']}, rerun {st['runs_rerun']}, rerun without B {st['rerun_without_B']}); "
                    f"A min / median / max {S3.fmt(st.get('A_min'))} / {S3.fmt(st.get('A_median'))} / {S3.fmt(st.get('A_max'))}; published "
                    f"{S3.fmt(st.get('published'))} in range {st.get('published_in_range')}; Spearman rho(A, A - B) {st.get('rho')} "
                    f"[{(st.get('rho_ci') or [None, None])[0]}, {(st.get('rho_ci') or [None, None])[1]}] over {st.get('runs_with_A_and_B')} runs; "
                    f"clause ({st['clause']}) {st['clause_text']}; per-cell original - AKT [{S3.fmt(g['min'])}, {S3.fmt(g['max'])}] vs published "
                    f"{S3.fmt(g['published_gain'])}: in range {g['published_in_range']}")


ROUND_BOUND = 5e-5         # half a unit of the 4th decimal: pyKT keeps oriauclate_mean to 4 decimals


def ac5_question(R, x, q, cache):
    """The unrounded question-level AUC of the cell's checkpoint, or the record's 4-decimal value. (value, source, note)"""
    run = x.get("run")
    rf = R.kit / "results" / str(run) / "results.jsonl"
    if not run or not rf.exists():
        return q, "record (4 dp)", "run record not found"
    recs = [r for _, r in S2.jlines(rf) if isinstance(r, dict) and r.get("rc") == 0 and "testauc" in r and r.get("ckpt")]
    if not recs:
        return q, "record (4 dp)", "no finished record with a checkpoint"
    gz = sorted(Path(recs[-1]["ckpt"]).glob("*_test_question_predictions.txt.gz"))      # by name only
    if not gz:
        return q, "record (4 dp)", "no per-position question-level prediction file"
    if "K" not in cache:
        cache["K"] = S3.que_keys(R.kit, "ednet")
    u = S3.unit_from_gz(gz[0], cache["K"])
    v = S2.AUCPrep(u["y"], u["p"]).auc()
    if not np.isfinite(v) or abs(v - q) > ROUND_BOUND + 1e-12:
        return q, "record (4 dp)", f"recomputed question-level AUC differs from the record beyond its rounding ({abs(v - q):.2e}); record kept"
    return float(v), "recomputed (unrounded)", None


def ac5_rounding_marks(res, src):
    """'只有 4 位小数' where a model's question level is the record's 4-decimal value (bound 5e-5 on its mean difference);
    '舍入内不可分' where such a model makes an endpoint within 1e-4 of another model, or the range is narrower than 1e-4."""
    rounded = sorted(m for m, fs in src.items() if any(v == "record (4 dp)" for v in fs.values()))
    marks = {"models_with_4dp_question_level": rounded,
             "note": ("只有 4 位小数：这些模型的题目级值取运行记录的 oriauclate_mean，单格舍入误差 ≤ 5e-5，五折平均差的误差也 ≤ 5e-5"
                      if rounded else "全部为未舍入的重算值")}
    if res.get("status") != "完整" or not rounded:
        return marks
    for key, col in (("range_all_kc_minus_question", "all_kc_minus_question"), ("range_scoring_dedup_minus_question", "scoring_dedup_minus_question")):
        vals = {m: res["per_model"][m][col] for m in res["per_model"]}
        lo, hi = res[key]["range"]; lo_m, hi_m = res[key]["endpoint_models"]
        ties = {"low": sorted(m for m in vals if m != lo_m and vals[m] - lo < 1e-4 and (m in rounded or lo_m in rounded)),
                "high": sorted(m for m in vals if m != hi_m and hi - vals[m] < 1e-4 and (m in rounded or hi_m in rounded))}
        narrow = (hi - lo) < 1e-4
        marks[key] = {"endpoint_ties_within_rounding": ties, "range_narrower_than_1e-4": narrow,
                      "mark": "舍入内不可分" if (ties["low"] or ties["high"] or narrow) else "无"}
    return marks


def read_ac5(R):
    L = R.L; tab = {m: {} for m in AC5_MODELS}; probs = []; src = {m: {} for m in AC5_MODELS}; qnotes = []; cache = {}
    for mdl in AC5_MODELS:
        for f in FOLDS:
            x, st = S2.resolve(L.find(model=mdl, version="kcmask", fold=f), lambda r: S2.jload(L.kit / r["path"]), "kcmask json")
            if x is None:
                probs.append(f"{mdl} f{f}: {st}"); continue
            a, fi, q, rec = fnum(x.get("auc_all")), fnum(x.get("auc_first")), fnum(x.get("question_level_late_mean")), fnum(x.get("recorded_testauc"))
            if x.get("dataset") != "ednet" or x.get("model") != mdl or str(x.get("fold")) != str(f):
                probs.append(f"{mdl} f{f}: content does not match the name"); continue
            if None in (a, fi, q) or rec is None or abs(a - rec) > 2e-4:
                probs.append(f"{mdl} f{f}: a scoring is missing or auc_all differs from the recorded testauc beyond 2e-4"); continue
            qv, s, note = ac5_question(R, x, q, cache)
            tab[mdl][f] = (a, fi, qv); src[mdl][f] = s
            if note:
                qnotes.append(f"{mdl} f{f}: {note}")
    res = ac5_ranges(tab)
    res["problems"] = probs
    res["question_level_source"] = src
    res["question_level_notes"] = qnotes
    res["rounding (1E-AC-5 unrounded AUC)"] = ac5_rounding_marks(res, src)
    res["input_dedup"] = "not computed: no question-level scoring under the input-dedup condition (1E-AC-5 last sentence; cite only with its own computation)"
    R.res["tables"]["ednet_ranges (1E-AC-5)"] = res
    R.md += ["", "## 1E-AC-5 EdNet summary ranges (same model, fold and checkpoint; mean over 5 folds; then min / max over 4 models)", ""]
    if res.get("status") == "完整":
        for k in ("range_all_kc_minus_question", "range_scoring_dedup_minus_question"):
            r = res[k]
            R.md.append(f"- {k}: [{S3.fmt(r['range'][0])}, {S3.fmt(r['range'][1])}] (endpoint models {r['endpoint_models']}); "
                        f"rounding: {res['rounding (1E-AC-5 unrounded AUC)'].get(k, {}).get('mark', '无')}")
        R.md.append(f"- {res['rounding (1E-AC-5 unrounded AUC)']['note']}")
    else:
        R.md.append(f"- {res.get('status')}; problems {probs[:8]}")


def read_ac6(R):
    units, fnotes = kakt_units(R)
    rows = []
    for ds in S3.KEEN_DS:
        for v in ("original", "causal_zp"):
            if ds not in units:
                rows.append({"dataset": ds, "version": v, "mark": "未完成（冻结对齐没有给出这一项的单元）"}); continue
            c = ac6_combos(units[ds][v], units[ds]["akt"])
            fd = units[ds]["frozen_d"][v]
            c.update(dataset=ds, version=v, frozen_point_estimate=fd,
                     mean_of_nine_minus_frozen=(c["mean_of_nine"] - fd) if (c.get("mean_of_nine") is not None and fd is not None) else None)
            rows.append(c)
    R.res["tables"]["seed_combination_ranges (1E-AC-6)"] = rows
    R.res["tables"]["frozen_alignment_notes"] = fnotes
    R.res["tables"]["labels"] = "R2-AKT-4 labels, intervals and Holm unchanged (not recomputed here)"
    R.md += ["", "## 1E-AC-6 KeenKT - AKT, nine seed combinations per item (KeenKT seed x AKT seed; per-fold difference, mean over 5 folds)", ""]
    for r in rows:
        R.md.append(f"- {r['dataset']} {r['version']}: [{S3.fmt(r.get('min'))}, {S3.fmt(r.get('max'))}] ({r.get('n_complete', 0)}/9 complete); {r['mark']}")


# ------------------------------------------------------------------------------------------------ main
def finish(R):
    S3.write_ledger(R, "ledger")
    R.res["opened_files"] = sorted(set(S2.OPENED))
    with open(R.out / "result.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(R.res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(R.out / "result.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(R.md) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["ac4", "ac5", "ac6", "g5r"]); ap.add_argument("--kit", default=str(HERE.parent))
    ap.add_argument("--out", default=""); ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--names_only", action="store_true"); ap.add_argument("--rerun_view", default="")
    ap.add_argument("--allow_md5", default="", help="tests only")
    ap.add_argument("--allow_missing", action="store_true", help="only through the entry: ALLOW_MISSING=1 after the coordinator's dated written "
                    "decision, when the missing cells equal those of the registered read (ac4 / ac6: keen_akt); the binding / view sentinels never pass")
    ap.add_argument("--g5_binding", default="", help=f"g5r: binding of the registered g5 reading (default {G5R_BINDING})")
    ap.add_argument("--g5_view", default="", help=f"g5r: view of the registered g5 reading (default {G5R_VIEW})")
    A = ap.parse_args(argv)
    ok = set(A.allow_md5.split(",")) if A.allow_md5 else set()
    if md5_lf(S2.__file__) not in {S2_MD5} | ok or md5_lf(S3.__file__) not in {S3_MD5} | ok:
        print("p2_stats2.py / p2_stats3.py are not the frozen files: refusing to run", flush=True); return 4
    if A.rerun_view and A.group != "ac4":
        print("--rerun_view is for ac4 only", flush=True); return 2
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if not A.out:
        A.out = str(Path(A.kit) / "p2_results" / "p2_stats_ac" / A.group)
    S2.OPENED.clear()
    R = S3.Run(A, A.group)
    R.md[0] = f"# This study, 1E-AC group {A.group} (study/p2_stats_ac.py over the frozen p2_stats3; AUC unless noted, x 100 in this file)"
    R.view_missing = False; R.twins = {}
    if A.group in ("ac4", "ac6"):
        S3.ledger_keen_akt(R)
        if A.group == "ac4":
            ledger_view(R)
    elif A.group == "g5r":
        ledger_g5r(R)
    else:
        ledger_ac5(R)
    names = S3.write_ledger(R, "ledger_names")
    print(f"[{A.group}] names-only ledger: {len(R.L.rows)} rows; unrecognised {len(R.L.unrecognised)}; missing groups {len(names['missing'])}; "
          f"rerun twins named {len(R.twins)}; result files opened so far {len(S2.OPENED)}", flush=True)
    if A.names_only:
        return 0
    if R.L.unrecognised:
        print(f"[{A.group}] STOP: {len(R.L.unrecognised)} unrecognised name(s); no result file opened", flush=True); return 3
    if (names["missing"] and not A.allow_missing) or R.view_missing:
        print(f"[{A.group}] STOP: missing cells or view manifest ({len(names['missing'])} groups); no result file opened", flush=True); return 5
    {"ac4": read_ac4, "ac5": read_ac5, "ac6": read_ac6, "g5r": read_g5r}[A.group](R)
    R.res["p2_stats2_md5"], R.res["p2_stats3_md5"], R.res["p2_stats_ac_md5"] = md5_lf(S2.__file__), md5_lf(S3.__file__), md5_lf(Path(__file__))
    finish(R)
    print(f"P2_STATS_AC_DONE {A.group}: opened {len(set(S2.OPENED))} result files; outputs in {R.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
