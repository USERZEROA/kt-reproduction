"""This study: statistics, version 3: the reading code for the groups registered in addenda 1a / 1b and round 2 (addendum
1c). study/p2_stats2.py is not changed and is imported for its frozen helpers (weighted AUC, seed SD, Holm, ledger,
alignment, the registered audit rule); p2_stats3 refuses to run when p2_stats2.py is not the frozen file.

Each group is read on its own, once, when its grid is complete:
  python -I study/p2_stats3.py --group <g> --names_only     ledger from file names only; opens no result file
  python -I study/p2_stats3.py --group <g>                  full reading (B = 2000, bootstrap seed 2027)
Groups (addendum 1c, section 7.x; registration items in brackets):
  g1r       KeenKT released configuration, kt16d --preset released, p2_results/keenkt_g1r       [R1-G1-5..9, 1c 7.2]
  g1p       KeenKT paper configuration, --preset paper_fig4, p2_results/keenkt_g1p              [R1-G1X-6, 1c 7.2]
  cl0       released --cl 0, p2_results/keenkt_g1r_cl0 (descriptive)                            [R1-G1-8]
  keen_akt  KeenKT vs AKT (G1R original / fully causal vs pyKT-default AKT at KC level); S1, S10 [1c 7.3]
  g2 / g2b  FINER own pipeline, p2_results/finer_own (readme / code configuration)              [R1-G2-*, 1c 7.4]
  g3        AS2017 port official + OOF, p2_results/finer_seeds/*official_oof*                    [R1-G3-*, 1c 7.5]
  g4        kt19c audit with in-network controls (and G6 when present), p2_results/audit_kt19c  [R1-G4-*, 1c 7.6]
  g4cl      G4_keen_cloff, p2_results/keenkt_cl/*_r1iso.json (descriptive)                      [R1-G4-5]
  kcdedup   EdNet input dedup, p2_results/kcmask_dedup (descriptive)                            [R1-KCD-*]
  g5        table-D gains (DenoiseKT - QIKT / AKT / simpleKT) with G5 / G5b; S10                 [R1-G5-2..4, 1c 7.7]
  p2m7d     DenoiseKT, authors' released configuration (D), results_p2m7/D_s*                   [R1-P2M7-R1..R5]
  p2m7b     DenoiseKT, paper-grid reselection (B), p2_results/p2m7/B_selection.json              [R1-P2M7-R1..R5]
Every group: names-only ledger first (unrecognised names -> the full reading stops before opening any result file);
missing cells and unresolved duplicates make the affected verdicts "未完成"; the files opened are listed in the output.
G1R / G1P / cl0: a cell whose run diverged in the original attempt and in one rerun of the identical command is listed by
the coordinator in p2_results/<group dir>/diverged.json; it is "diverged", not missing, and R2-G1-9 of addendum 1c says
how each statistic treats it (converged runs, each fold >= 2 converged seeds, pairs dropped, fill check for the band).
Output: p2_results/p2_stats3/<group>/{ledger_names.*, ledger.json, result.json, result.md}.

python -I study/p2_stats3.py --group g1r [--kit .] [--B 2000] [--seed 2027] [--out DIR] [--names_only]
"""
import argparse
import gzip
import hashlib
import json
import re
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

S2_MD5 = "d65080d936eea43ba5b7811d4d2174fe"          # p2_stats2.py as frozen on cluster (17:08 EST, used at 18:15)
TOL = 1e-6
FOLDS = S2.FOLDS
KEEN_DS = S2.KEEN_DS
KEEN_SEEDS = S2.KEEN_SEEDS
VERS = ("original", "causal_zp")
LR_GRID = ("0.01", "0.001", "0.0001")
KEENKT_PY_MD5 = "40629d594f337acb7190a9f598c57603"
PAPER_KEEN = {"assist2009": 0.8606, "assist2015": 0.8214}                    # KeenKT Table 2, KC level
PAPER_KEEN_AKT = {"assist2009": 0.8474, "assist2015": 0.7282}                # AKT row of the same table
PAPER_KEEN_NOCL = (0.8445, 0.0028)                                           # Table 4, AS2009, w/o CL
PAPER_FINER = 0.8323                                                         # FINER Table I, AS2009, FINER-DKT
CAREKT_FINER = 0.7931                                                        # CaRe-KT's FINER number (another split)
PORT_FIXED_OOF_ABOVE_FIXED_AS2017 = True     # registered v2 fact (addendum 1a 5.0, R1-G2-6): 66.25 -> 77.09 on AS2017
DN_CFG = S2.DN_CFG
PAPER_DN_TAB = S2.PAPER_TAB["DenoiseKT (IJCAI'25 Table 2, question level)"]
DN_DS = ("assist2009", "nips_task34", "ednet")
DN_BASE = ("qikt", "akt", "simplekt")
AKT_SEEDS = ("3407", "1", "2")                       # pyKT default seed (config.json of the default runs) and 1, 2
LAB = {"incomplete": "未完成", "repro": "复现", "not_repro": "在所述协议下未复现",
       "g1r_repro": "按发布配置复现", "g1r_not": "按发布配置未复现",
       "g1p_repro": "按论文报告的配置复现", "g1p_not": "按论文报告的配置未复现",
       "reads": "预测读到了未来作答", "not_met": "标准未满足",
       "gain_dir": "增益方向复现", "gain_ns": "未区分", "gain_opp": "方向相反",
       "fix_above": "修复后仍高于 AKT", "fix_ns": "修复后与 AKT 未区分", "fix_below": "修复后低于 AKT",
       "within": "之内", "outside": "之外"}
STATUS_ZH = dict(S2.STATUS_ZH)
fmt = S2.fmt


# ------------------------------------------------------------------------------------------------ small helpers
def md5_lf(p):
    """MD5 of the file with CRLF read as LF (the Windows copy of a file has CRLF; cluster's has LF)."""
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


def tab_stats(tab):
    """tab: fold -> values over seeds. (n, mean, seed SD of addendum 2, 4.4)."""
    allv = [v for xs in tab.values() for v in xs]
    return len(allv), (float(np.mean(allv)) if allv else None), S2.seed_sd(tab)


def band(paper, mean, sd, n, need=15):
    """Section 4.7: paper value within mean +- 2 seed SD; None when the premise fails."""
    if n != need or mean is None or sd is None:
        return None
    return abs(paper - mean) <= 2 * sd


def ci_label(ci, sign=+1, labels=("gain_dir", "gain_ns", "gain_opp")):
    """Gain labels of 4.7 for a published direction `sign`: CI on the published side / containing 0 / opposite."""
    if ci is None or ci[0] is None or not np.isfinite(ci[0]) or not np.isfinite(ci[1]):
        return LAB["incomplete"]
    lo, hi = (ci[0], ci[1]) if sign > 0 else (-ci[1], -ci[0])
    return LAB[labels[0]] if lo > 0 else (LAB[labels[2]] if hi < 0 else LAB[labels[1]])


def boot_fold(units1, units2, nL, B, rng):
    """Learner bootstrap of 4.5 for two arms. units: dicts with fold and prep (S2.AUCPrep with learner index).
    Estimator: mean over the folds present in both arms of (mean over the fold's arm-1 models of the weighted AUC -
    mean over its arm-2 models). With one model per arm and fold per (fold, seed) pair this is p2_stats2.cluster_boot's
    mean of per-pair differences. One weight per learner per replicate (counts of nL draws from nL learners), shared by
    every model of both arms; percentile 95% CI; two-sided p as 4.5."""
    folds = sorted({u["fold"] for u in units1} & {u["fold"] for u in units2})
    if not folds:
        return None

    def est(wl):
        d = []
        for f in folds:
            a = [u["prep"].auc() if wl is None else u["prep"].auc_learner_weights(wl) for u in units1 if u["fold"] == f]
            b = [u["prep"].auc() if wl is None else u["prep"].auc_learner_weights(wl) for u in units2 if u["fold"] == f]
            d.append(float(np.mean(a)) - float(np.mean(b)))
        return float(np.mean(d)), d

    d0, dper = est(None)
    D = np.empty(B)
    for b in range(B):
        wl = np.bincount(rng.integers(0, nL, nL), minlength=nL)
        D[b] = est(wl)[0]
    ok = np.isfinite(D); Df = D[ok]
    lo, hi = (np.percentile(Df, [2.5, 97.5]) if len(Df) else (float("nan"), float("nan")))
    pv = float(min(1.0, 2 * min((Df <= 0).mean(), (Df >= 0).mean()))) if len(Df) else None
    return {"d": d0, "d_per_fold": dper, "folds": folds, "ci": [float(lo), float(hi)], "p": pv, "n_models_arm1": len(units1),
            "n_models_arm2": len(units2), "n_learners": int(nL), "B": int(B), "n_nan_replicates": int((~ok).sum())}


def prep(y, p, lidx):
    return S2.AUCPrep(np.asarray(y).astype(int), np.asarray(p, float), lidx)


def holm_into(rows, key="boot"):
    ps = [r[key]["p"] if r.get(key) else None for r in rows]
    for r, a in zip(rows, S2.holm(ps)):
        r["p_holm"] = a


class Run:
    """One reading: ledger, output folder, markdown lines, notes."""

    def __init__(self, A, group):
        self.A = A; self.group = group
        self.kit = Path(A.kit).resolve()
        self.out = Path(A.out).resolve() if A.out else self.kit / "p2_results" / "p2_stats3" / group
        self.out.mkdir(parents=True, exist_ok=True)
        self.L = S2.Ledger(self.kit)
        self.md = [f"# This study: statistics v3, group {group} (study/p2_stats3.py; AUC x 100 unless noted)", "",
                   f"B = {A.B}, bootstrap seed {A.seed}; mode: {'names only' if A.names_only else 'full'}", ""]
        self.res = {"group": group, "args": vars(A), "tables": {}, "notes": []}

    def note(self, s):
        self.res["notes"].append(s); self.md.append(f"- {s}")

    def rng(self, name):
        return S2.rng_for(self.A.seed, name)


def write_ledger(R, fname):
    L = R.L
    dup, miss = L.duplicates(), L.missing()
    rows = [{k: v for k, v in r.items() if k != "rec"} for r in L.rows]
    by_role = {}
    for r in rows:
        by_role[r["role"]] = by_role.get(r["role"], 0) + 1
    div = sorted(f"{k[0]} | {k[1]} | f{k[2]} | s{k[3]}" for k in getattr(L, "diverged", {}))
    out = {"group": R.group, "n_rows": len(rows), "by_role": by_role, "duplicates_by_name": dup, "missing": miss, "diverged_registered": div,
           "unrecognised": L.unrecognised, "void": L.void, "containers": L.containers, "notes": L.notes, "rows": rows}
    with open(R.out / f"{fname}.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    md = [f"# This study: ledger, group {R.group} ({fname}; no metric in this file)", "",
          f"rows {len(rows)}; by role {by_role}", "", "## Duplicate keys", ""] + \
         ([f"- {k}: {v}" for k, v in dup.items()] or ["- none"]) + ["", "## Missing cells of the expected grids", ""] + \
         ([f"- {lab}: {len(v)} missing, e.g. {v[:6]}" for lab, v in miss.items()] or ["- none"]) + \
         ["", "## Cells registered as diverged (diverged.json; not missing, addendum 1c R2-G1-9)", ""] + ([f"- {d}" for d in div] or ["- none"]) + \
         ["", "## Unrecognised names (the full reading stops while any is listed)", ""] + \
         ([f"- {u}" for u in L.unrecognised] or ["- none"]) + ["", "## Containers and other groups' files (not read here)", ""] + \
         ([f"- {c['path']}: {c['what']}" for c in L.containers] or ["- none"]) + ["", "## Notes", ""] + \
         ([f"- {n}" for n in L.notes] or ["- none"])
    with open(R.out / f"{fname}.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    return out


def finish(R):
    write_ledger(R, "ledger")
    R.res["opened_files"] = sorted(set(S2.OPENED))
    with open(R.out / "result.json", "w", encoding="utf-8") as fh:
        json.dump(R.res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(R.out / "result.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(R.md) + "\n")
    print("\n".join(R.md))
    print(f"\nopened {len(set(S2.OPENED))} result files; outputs in {R.out}")


def load_jsonl(p):
    return [x for _, x in S2.jlines(p)]


def good_rec(r):
    return isinstance(r, dict) and r.get("rc") == 0 and S2.num(r.get("testauc")) is not None and "error" not in r \
        and not r.get("max_epochs")


def targs(ta):
    t = " ".join(str(ta or "").split()).split()
    get = lambda k: float(t[t.index(k) + 1]) if k in t and t.index(k) + 1 < len(t) else None
    s = get("--seed")
    return (int(s) if s is not None else None), get("--learning_rate"), get("--dropout")


# ================================================================================================ KeenKT (kt16d)
RX_K16D = re.compile(r"keenkt16d_(assist2009|assist2015)_f([0-4])_s(\d+)_(released|paper_fig4)(_ovr[0-9a-f]{6})?_inclusive_zp_"
                     r"lr([0-9.e-]+)_(original|causal)(_r1|_r1cl0)(\.json|_pred\.npz)")
KEEN_GRP = {"g1r": dict(sub="keenkt_g1r", preset="released", ovr=False, tag="_r1", sel="g1r_selection"),
            "g1p": dict(sub="keenkt_g1p", preset="paper_fig4", ovr=False, tag="_r1", sel="g1p_selection"),
            "cl0": dict(sub="keenkt_g1r_cl0", preset="released", ovr=True, tag="_r1cl0", sel=None)}


def ledger_keen(R, grp):
    c = KEEN_GRP[grp]; L = R.L; D = R.kit / "p2_results" / c["sub"]
    jsons, npzs = {}, {}
    for p in S2._iter(D):
        if c["sel"] and p.name in (f"{c['sel']}.json", f"{c['sel']}.txt"):
            L.containers.append({"path": L.rel(p), "what": "lr selection on fold-0 validation AUC (generator output)"}); continue
        if p.name == "diverged.json":
            L.containers.append({"path": L.rel(p), "what": "coordinator's register of cells that diverged twice (addendum 1c R2-G1-9; no metric)"})
            continue
        m = RX_K16D.fullmatch(p.name)
        if not m or m.group(4) != c["preset"] or bool(m.group(5)) != c["ovr"] or m.group(8) != c["tag"]:
            L.unrecognised.append(L.rel(p)); continue
        stem = p.name[: -len(m.group(9))]
        (npzs if m.group(9) == "_pred.npz" else jsons)[stem] = (p, m)
    for stem, (p, m) in sorted(jsons.items()):
        ds, f, s, lr, v = m.group(1), int(m.group(2)), int(m.group(3)), m.group(6), m.group(7)
        L.add(ds, "keenkt", "original" if v == "original" else "causal_zp", f"{grp}_lr{lr}", f, s, f"kt16d {c['preset']}", p,
              pred=(L.rel(npzs[stem][0]) if stem in npzs else None), ovr=m.group(5))
    for stem in sorted(set(npzs) - set(jsons)):
        L.unrecognised.append(L.rel(npzs[stem][0]) + "  (prediction file without its result JSON)")
    if grp not in ("g1r", "g1p"):
        load_diverged(R, grp, None)
        return
    sel, src = keen_sel(R, grp)
    L.sel, L.sel_src = sel, src
    load_diverged(R, grp, sel)
    norm = lambda k: (k[0], k[1], k[2], k[3], str(k[4]), str(k[5]))
    div = {norm((ds, "keenkt", v, f"{grp}_lr{sel[(ds, v)]}", f, s)) for (ds, v, f, s) in L.diverged}
    st1 = [(ds, "keenkt", v, f"{grp}_lr{lr}", 0, 42) for ds in KEEN_DS for v in VERS for lr in LR_GRID]
    st2 = [(ds, "keenkt", v, f"{grp}_lr{sel[(ds, v)]}", f, s) for ds in KEEN_DS for v in VERS if (ds, v) in sel
           for f in FOLDS for s in KEEN_SEEDS]
    L.expect(f"{grp} stage 1 (fold 0, seed 42, lr grid)", [k for k in st1 if norm(k) not in div])
    L.expect(f"{grp} stage 2 (selected lr from the {src}, 3 seeds x 5 folds; registered divergences excluded)",
             [k for k in st2 if norm(k) not in div])
    nosel = [(ds, v) for ds in KEEN_DS for v in VERS if (ds, v) not in sel]
    if nosel:
        L.expect(f"{grp} lr selection missing", [(ds, "keenkt", v, "selection", "-", "-") for ds, v in nosel])


def sel_from_names(L, grp):
    sel = {}
    for ds in KEEN_DS:
        for v in VERS:
            lrs = {r["budget"].split("_lr", 1)[1] for r in L.find(dataset=ds, model="keenkt", version=v)
                   if not (str(r["fold"]) == "0" and str(r["seed"]) == "42")}
            if len(lrs) == 1:
                sel[(ds, v)] = lrs.pop()
    return sel


def sel_from_file(R, grp):
    """the generator's <group>_selection.txt: lr strings only (no metric), read in names-only mode too"""
    p = R.kit / "p2_results" / KEEN_GRP[grp]["sub"] / f"{KEEN_GRP[grp]['sel']}.txt"
    if not p.exists():
        return None
    sel = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ds, v, lr = line.split()
            sel[(ds, "original" if v == "original" else "causal_zp")] = lr
    return sel


def keen_sel(R, grp):
    f = sel_from_file(R, grp)
    return (f, "selection file") if f is not None else (sel_from_names(R.L, grp), "file names")


def load_diverged(R, grp, sel):
    """addendum 1c R2-G1-9: p2_results/<group dir>/diverged.json, the coordinator's register of cells whose run diverged
    in the original attempt and in one rerun of the identical command. Each entry: dataset, version (original / causal),
    lr (the selected one), fold, seed, attempts = exactly two {task, job, node, signature}. Entries that do not meet this
    are not accepted (noted; their cells stay missing). No metric is in the file; it is read in names-only mode too."""
    L = R.L; L.diverged = {}; L.rerun_converged = []
    p = R.kit / "p2_results" / KEEN_GRP[grp]["sub"] / "diverged.json"
    if not p.exists():
        return
    try:
        doc = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        L.notes.append("diverged.json unreadable: ignored (its cells stay missing)"); return
    for e in ((doc.get("rerun_converged") or []) if isinstance(doc, dict) else []):   # reported only; the cell is used as usual
        try:
            ver = {"original": "original", "causal": "causal_zp", "causal_zp": "causal_zp"}.get(e["version"])
            L.rerun_converged.append({"dataset": e["dataset"], "version": ver, "lr": str(e["lr"]), "fold": int(e["fold"]),
                                      "seed": int(e["seed"]), "first_attempt": (e.get("attempts") or [{}])[0]})
        except (KeyError, TypeError, ValueError, AttributeError):
            L.notes.append(f"diverged.json rerun_converged entry not read: {json.dumps(e, ensure_ascii=False)[:200]}")
    for e in ((doc.get("cells") or []) if isinstance(doc, dict) else []):
        try:
            ds, lr, f, s = e["dataset"], str(e["lr"]), int(e["fold"]), int(e["seed"])
            ver = {"original": "original", "causal": "causal_zp", "causal_zp": "causal_zp"}.get(e["version"])
            att = e.get("attempts") or []
            ok = (ver is not None and ds in KEEN_DS and f in FOLDS and s in KEEN_SEEDS and len(att) == 2
                  and all(isinstance(a, dict) and a.get("task") and a.get("signature") for a in att)
                  and (sel is None or sel.get((ds, ver)) == lr))
        except (KeyError, TypeError, ValueError, AttributeError):
            ok = False
        if not ok:
            L.notes.append("diverged.json entry not accepted (needs dataset, version, the selected lr, fold, seed and exactly two "
                           f"attempts with task and signature): {json.dumps(e, ensure_ascii=False)[:300]}")
            continue
        L.diverged[(ds, ver, f, s)] = {"lr": lr, "attempts": att}


def check_k16d(d, ds, f, s, lr, ver, c):
    pr = []
    if d.get("script") != "kt16d_keenkt.py":
        pr.append("script")
    if d.get("preset") != c["preset"]:
        pr.append(f"preset {d.get('preset')}")
    if d.get("dataset") != ds or int(d.get("fold", -1)) != f or int(d.get("seed", -1)) != s:
        pr.append("dataset/fold/seed")
    if S2.num(d.get("lr")) is None or abs(float(d["lr"]) - float(lr)) > 1e-12:
        pr.append(f"lr {d.get('lr')}")
    if d.get("keenkt_py_md5") != KEENKT_PY_MD5:
        pr.append("KeenKT.py MD5")
    if c["ovr"]:
        if d.get("overrides") != {"cl": 0}:
            pr.append(f"overrides {d.get('overrides')}")
    elif d.get("overrides"):
        pr.append(f"overrides {d.get('overrides')}")
    if not d.get("zeropad_fix_causal") or d.get("se_mode") != "inclusive":
        pr.append("zero_pad / se_mode")
    if d.get("no_test") or d.get("max_steps") or d.get("eval_rows"):
        pr.append("smoke settings")
    blk = d.get("original" if ver == "original" else "causal_se")
    need = ("valid_auc", "A_test_auc_as_reported" if ver == "original" else "A_test_auc", "auc_no_future", "own_label_flip_max_dp",
            "iso_checks_valid")
    if not isinstance(blk, dict) or any(k not in blk for k in need):
        pr.append("variant block or keys missing")
    return pr


ISO = ("a_le_u", "b_at_u", "d_le_u", "e_le_u")


def iso_summary(blks):
    out = {}
    for k in ISO:
        mx = [S2.num(b[k].get("max")) for b in blks if isinstance(b, dict) and isinstance(b.get(k), dict)]
        mm = [x for x in mx if x is not None]
        out[k] = {"runs": len(blks), "runs_measured": len(mm), "runs_read": int(sum(x >= TOL for x in mm)),
                  "max": max(mm) if mm else None}
    cs = [S2.num((b.get("c_at_u") or {}).get("share_gt_1e-6")) for b in blks if isinstance(b, dict)]
    out["c_responds_runs"] = int(sum(1 for x in cs if x is not None and x > 0))
    rp = [S2.num(b.get("repeat_same_input_max_dp")) for b in blks if isinstance(b, dict)]
    rp = [x for x in rp if x is not None]
    out["repeat_same_input_max_dp"] = max(rp) if rp else None
    out["reads"] = [k[0] for k in ISO if out[k]["runs_read"] > 0]
    n = len(blks)
    if out["reads"]:
        out["label"] = "读到 " + ",".join(f"{k[0]}（{out[k]['runs_read']}/{n}）" for k in ISO if out[k]["runs_read"] > 0)
    elif not all(out[k]["runs_measured"] == n for k in ISO):
        out["label"] = "未完测"
    elif out["c_responds_runs"] == n:
        out["label"] = f"不读（a,b,d,e 在 {n}/{n} 次运行 < 1e-6，对照 c 有响应 {n}/{n}）"
    else:
        out["label"] = f"不能判定（a,b,d,e < 1e-6，但对照 c 只在 {out['c_responds_runs']}/{n} 次运行有响应）"
    return out


def keen_cells(R, grp, ds, sel):
    """(cells: version -> {(f, s): (block, pred, json)}, problems: version -> list, diverged: version -> [(f, s)])"""
    c = KEEN_GRP[grp]; L = R.L; div = getattr(L, "diverged", {})
    cells = {v: {} for v in VERS}; probs = {v: [] for v in VERS}; dv = {v: [] for v in VERS}
    for v in VERS:
        lr = sel.get((ds, v))
        if lr is None:
            probs[v].append("no selected lr"); continue
        for f in FOLDS:
            for s in KEEN_SEEDS:
                rs = L.find(dataset=ds, model="keenkt", version=v, budget=f"{grp}_lr{lr}", fold=f, seed=s)
                if (ds, v, f, s) in div:
                    if rs:
                        probs[v].append(f"f{f} s{s}: registered as diverged but a result file exists (the coordinator decides)")
                    else:
                        dv[v].append((f, s))
                    continue
                d, st = S2.resolve(rs, lambda r: S2.jload(L.kit / r["path"]), "kt16d json")
                if d is None:
                    probs[v].append(f"f{f} s{s}: {st}"); continue
                cp = check_k16d(d, ds, f, s, lr, v, c)
                if cp:
                    probs[v].append(f"f{f} s{s}: content does not match the name ({', '.join(cp)})"); continue
                cells[v][(f, s)] = (d["original" if v == "original" else "causal_se"], rs[0].get("pred"), d)
    return cells, probs, dv


def keen_valid(cells_v, probs_v, div_v):
    """addendum 1c R2-G1-9: a version's 3 x 5 grid is usable when every cell is present or registered as diverged
    (no other gap, no problem) and every fold keeps at least 2 converged seeds."""
    if probs_v or len(cells_v) + len(div_v) != len(FOLDS) * len(KEEN_SEEDS):
        return False
    return all(sum(1 for (ff, _) in cells_v if ff == f) >= 2 for f in FOLDS)


def band_div(paper, tab, div_folds, labels):
    """R1-G1-5 with registered divergences (addendum 1c R2-G1-9): the band on the converged runs, and again with each
    diverged cell filled with the lowest and with the highest converged value of the arm. The verdict is the
    converged-run label when all three agree, otherwise '未完成（取决于发散的运行）'."""
    lab = lambda ok: LAB["incomplete"] if ok is None else LAB[labels[0] if ok else labels[1]]
    n, mu, sd = tab_stats(tab)
    base = lab(band(paper, mu, sd, n, need=n) if n else None)
    if not div_folds:
        return {"converged": base, "low_fill": base, "high_fill": base, "verdict": base}
    allv = [v for xs in tab.values() for v in xs]
    fills = []
    for fill in (min(allv), max(allv)):
        t = {f: list(xs) for f, xs in tab.items()}
        for f in div_folds:
            t.setdefault(f, []).append(fill)
        n2, mu2, sd2 = tab_stats(t)
        fills.append(lab(band(paper, mu2, sd2, n2, need=n2)))
    verdict = base if fills[0] == base and fills[1] == base else "未完成（取决于发散的运行）"
    return {"converged": base, "low_fill": fills[0], "high_fill": fills[1], "verdict": verdict}


def learners(kit, ds):
    uid_rows = S2.test_uids(kit, ds)
    return uid_rows, np.unique(uid_rows)


def lidx_of(universe, uid):
    i = np.searchsorted(universe, uid)
    if len(uid) and (i.max() >= len(universe) or not np.array_equal(universe[i], uid)):
        raise ValueError("learner not in the test file")
    return i


def read_keen(R, grp):
    c = KEEN_GRP[grp]; L = R.L; A = R.A
    if grp == "cl0":
        return read_cl0(R)
    sel, src = L.sel, L.sel_src                                       # fixed by the names-only ledger (ledger_keen)
    sel_n = sel_from_names(L, grp)
    if src != "selection file":
        R.note("selection file missing: lr inferred from file names")
    elif sel_n and any(sel_n.get(k) not in (None, sel[k]) for k in sel):
        R.note(f"selection file {sel} differs from the lr seen in stage-2 file names {sel_n}: the selected cells are taken "
               "from the selection file; the coordinator decides")
    # recompute the selection from stage-1 validation AUC (consistency only; the generator's file is what was run)
    st1 = []
    for ds in KEEN_DS:
        for v in VERS:
            vals = {}
            for lr in LR_GRID:
                rs = L.find(dataset=ds, model="keenkt", version=v, budget=f"{grp}_lr{lr}", fold=0, seed=42)
                if len(rs) == 1:
                    d = S2.jload(L.kit / rs[0]["path"])
                    vals[lr] = S2.num((d.get("original" if v == "original" else "causal_se") or {}).get("valid_auc"))
            best = max((x for x in vals.values() if x is not None), default=None)
            arg = sorted(lr for lr, x in vals.items() if x is not None and x == best)
            st1.append({"dataset": ds, "version": v, "lr_selected": sel.get((ds, v)), "argmax_valid_auc": arg,
                        "consistent": sel.get((ds, v)) in arg})
    R.res["tables"]["selection"] = {"selected": {f"{k[0]}|{k[1]}": x for k, x in sel.items()}, "stage1_check": st1}
    if not all(x["consistent"] for x in st1):
        R.note("stage-1 recomputation does not reproduce every selected lr (see tables.selection): reported, not acted on")
    paper_lab = ("g1r_repro", "g1r_not") if grp == "g1r" else ("g1p_repro", "g1p_not")
    V, AB, OC, NC, CC, ISOT, AUX, DIV = [], [], [], [], [], [], [], []
    for ds in KEEN_DS:
        cells, probs, dv = keen_cells(R, grp, ds, sel)
        co, cc = cells["original"], cells["causal_zp"]
        ok_o = keen_valid(co, probs["original"], dv["original"]); ok_c = keen_valid(cc, probs["causal_zp"], dv["causal_zp"])
        for v in VERS:
            rc_ = [x for x in getattr(L, "rerun_converged", []) if x["dataset"] == ds and x["version"] == v]
            DIV.append({"dataset": ds, "version": v, "lr": sel.get((ds, v)), "converged": len(cells[v]), "diverged": len(dv[v]),
                        "cells": [{"fold": f, "seed": s, "attempts": L.diverged[(ds, v, f, s)]["attempts"]} for f, s in dv[v]],
                        "first_attempt_diverged_rerun_converged": len(rc_),
                        "rerun_converged_cells": [{"fold": x["fold"], "seed": x["seed"], "first_attempt": x["first_attempt"]} for x in rc_],
                        "grid_usable": ok_o if v == "original" else ok_c})
        tA = {}; tB = {}; tD = {}; tCa = {}
        for (f, s), (b, _, _) in sorted(co.items()):
            tA.setdefault(f, []).append(b["A_test_auc_as_reported"]); tB.setdefault(f, []).append(b["auc_no_future"])
            tD.setdefault(f, []).append(b["A_test_auc_as_reported"] - b["auc_no_future"])
        for (f, s), (b, _, _) in sorted(cc.items()):
            tCa.setdefault(f, []).append(b["A_test_auc"])
        nA, mA, sdA = tab_stats(tA)
        bd = band_div(PAPER_KEEN[ds], tA, [f for f, _ in dv["original"]], paper_lab) if ok_o else None
        V.append({"dataset": ds, "paper": PAPER_KEEN[ds], "n": nA, "diverged": len(dv["original"]), "mean_A_original": mA, "seed_sd": sdA,
                  "paper_minus_mean_in_sd": (PAPER_KEEN[ds] - mA) / sdA if (sdA and mA is not None) else None,
                  "verdict": bd["verdict"] if bd else LAB["incomplete"], "divergence_check": bd if (bd and dv["original"]) else None,
                  "problems": probs["original"]})
        # ---- A - B (original): section 2 criterion with the two halves of 4.5, on the converged runs
        uid_rows, uni = learners(R.kit, ds)
        u1, u2, drop = [], [], []
        for (f, s), (b, pred, _) in sorted(co.items()):
            if not pred:
                continue
            z = S2.nload(L.kit / pred)
            u = S2.align_unit(z, "A_original", z, "B_original", uid_rows)
            li = lidx_of(uni, u["uid"]); drop.append(u["dropped"])
            u1.append({"fold": f, "seed": s, "prep": prep(u["y"], u["p1"], li)}); u2.append({"fold": f, "seed": s, "prep": prep(u["y"], u["p2"], li)})
        bt = boot_fold(u1, u2, len(uni), A.B, R.rng(f"{grp}_AB|{ds}")) if (ok_o and len(u1) == len(co)) else None
        gap = float(np.mean([x for xs in tD.values() for x in xs])) if ok_o else None
        c1 = bool(ok_o and sdA and gap > 3 * sdA); c2 = bool(bt and bt["ci"][0] > 0)
        verdict = (LAB["incomplete"] if (bt is None or not ok_o) else LAB["reads"] if (c1 and c2) else LAB["not_met"])
        AB.append({"dataset": ds, "n": len(co), "diverged": len(dv["original"]), "A": mA, "B": tab_stats(tB)[1], "gap_3x5": gap, "seed_sd_A": sdA,
                   "gap_in_sd": gap / sdA if (gap is not None and sdA) else None, "seed_sd_of_paired_diff (secondary)": S2.seed_sd(tD),
                   "criterion_gap_gt_3sd": c1, "criterion_ci_lower_gt_0": c2, "boot": bt, "positions_dropped_A_B": drop,
                   "verdict": verdict if grp == "g1r" else f"{verdict}（G1P：同样的统计量，不构成第 2 节判定）"})
        # ---- O - C (original vs fully causal), paired by (fold, seed); a diverged cell removes its pair from both versions
        pairs = sorted(set(co) & set(cc)); u1, u2, drop, dpair = [], [], [], {}
        for (f, s) in pairs:
            dpair.setdefault(f, []).append(co[(f, s)][0]["A_test_auc_as_reported"] - cc[(f, s)][0]["A_test_auc"])
            po, pc = co[(f, s)][1], cc[(f, s)][1]
            if not po or not pc:
                continue
            u = S2.align_unit(S2.nload(L.kit / po), "A_original", S2.nload(L.kit / pc), "A_causal", uid_rows)
            li = lidx_of(uni, u["uid"]); drop.append(u["dropped"])
            u1.append({"fold": f, "seed": s, "prep": prep(u["y"], u["p1"], li)}); u2.append({"fold": f, "seed": s, "prep": prep(u["y"], u["p2"], li)})
        both = ok_o and ok_c and all(len(dpair.get(f, [])) >= 2 for f in FOLDS) and len(u1) == len(pairs)
        bt = boot_fold(u1, u2, len(uni), A.B, R.rng(f"{grp}_OC|{ds}")) if both else None
        nC, mC, sdC = tab_stats(tCa)
        g = float(np.mean([x for xs in dpair.values() for x in xs])) if both else None
        OC.append({"dataset": ds, "n_original": len(co), "n_causal": len(cc), "n_pairs": len(pairs),
                   "pairs_dropped_by_divergence": len(FOLDS) * len(KEEN_SEEDS) - len(pairs) if both else None,
                   "original": mA, "fully_causal": mC, "seed_sd_original": sdA,
                   "seed_sd_causal": sdC, "gap": g, "gap_in_sd": g / sdA if (g is not None and sdA) else None, "boot": bt,
                   "positions_dropped": drop, "direction": ci_label(bt["ci"] if bt else None, +1, ("gain_dir", "gain_ns", "gain_opp"))
                   .replace("增益方向复现", "> 0（区间不含 0）").replace("未区分", "区间含 0").replace("方向相反", "< 0（区间不含 0）"),
                   "problems": probs["causal_zp"]})
        # ---- negative control: fully causal A vs B per position (described only); C check; iso; aux
        ncs = []
        for (f, s), (b, pred, _) in sorted(cc.items()):
            if pred:
                z = S2.nload(L.kit / pred)
                if "B_causal__p" in z.files:
                    u = S2.align_unit(z, "A_causal", z, "B_causal", uid_rows)
                    ncs.append(float(np.max(np.abs(u["p1"] - u["p2"]))) if len(u["p1"]) else None)
        NC.append({"dataset": ds, "runs_with_B": len(ncs), "runs_max_abs_dp_below_1e-6": int(sum(x is not None and x < TOL for x in ncs)),
                   "max_abs_dp_max": max([x for x in ncs if x is not None], default=None)})
        cf = [S2.num(b["own_label_flip_max_dp"]) for b, _, _ in cc.values()]
        of = [S2.num(b["own_label_flip_max_dp"]) for b, _, _ in co.values()]
        osh = [S2.num(b.get("own_label_flip_share_dp_gt_1e-4")) for b, _, _ in co.values()]
        CC.append({"dataset": ds, "causal_runs": len(cf), "causal_runs_flip_below_1e-6": int(sum(x is not None and x < TOL for x in cf)),
                   "causal_flip_max": max([x for x in cf if x is not None], default=None),
                   "original_flip_max_range": [min([x for x in of if x is not None], default=None), max([x for x in of if x is not None], default=None)],
                   "original_share_gt_1e-4_mean": float(np.mean([x for x in osh if x is not None])) if any(x is not None for x in osh) else None})
        for v, cl in (("original", co), ("causal_zp", cc)):
            ISOT.append(dict(dataset=ds, version=v, **iso_summary([b.get("iso_checks_valid") for b, _, _ in cl.values()])))
            ax = [b.get("aux_check") or {} for b, _, _ in cl.values()]
            AUX.append({"dataset": ds, "version": v, "runs": len(ax),
                        **{k: {st: sum(1 for a in ax if a.get(k) == st) for st in sorted({a.get(k) for a in ax}, key=str)}
                           for k in ("augmentation", "contrastive", "diffusion")}})
    holm_into(AB); holm_into(OC)
    R.res["tables"].update({"V_reproduction": V, "AB_reads_future": AB, "OC_original_minus_causal": OC, "negative_control_causal_A_vs_B": NC,
                            "C_own_label_flip": CC, "iso_checks_valid": ISOT, "aux_check": AUX,
                            "divergence (addendum 1c R2-G1-9; reported as a finding)": DIV})
    for k, x in zip(("AB", "OC"), (AB, OC)):
        R.res["tables"][f"holm_family_{k}"] = [r["dataset"] for r in x]
    if grp == "g1p":
        R.res["tables"]["direction_vs_g1r"] = g1p_vs_g1r(R, V, AB, OC)
    md_keen(R, grp, V, AB, OC, NC, CC, ISOT, AUX)
    R.md += ["", "## Divergence after one rerun of the identical command (addendum 1c R2-G1-9; a finding, no label)", ""]
    for r in DIV:
        R.md.append(f"- {r['dataset']} {r['version']} (lr {r['lr']}): converged {r['converged']}, diverged {r['diverged']}"
                    + (f" {[(c_['fold'], c_['seed']) for c_ in r['cells']]}; signatures {[a.get('signature') for c_ in r['cells'] for a in c_['attempts']]}"
                       if r["cells"] else "")
                    + (f"; first attempt diverged, rerun converged: {r['first_attempt_diverged_rerun_converged']} "
                       f"{[(c_['fold'], c_['seed']) for c_ in r['rerun_converged_cells']]}" if r["rerun_converged_cells"] else "")
                    + f"; grid usable: {r['grid_usable']}")
    for r in V:
        if r.get("divergence_check"):
            R.md.append(f"- {r['dataset']} reproduction with the diverged cell(s) filled with the lowest / highest converged A: "
                        f"{r['divergence_check']}")


def _cat_v(lbl):
    return "repro" if lbl.endswith("复现") and "未复现" not in lbl else ("not" if "未复现" in lbl else "incomplete")


def g1p_vs_g1r(R, V, AB, OC):
    p = R.kit / "p2_results" / "p2_stats3" / "g1r" / "result.json"
    if not p.exists():
        return {"status": "G1R 还没有读取（p2_results/p2_stats3/g1r/result.json 不存在）：方向比较待 G1R"}
    g = json.load(open(p, encoding="utf-8"))["tables"]; S2.OPENED.append(str(p))
    out = []
    for ds in KEEN_DS:
        r_v = next(x for x in g["V_reproduction"] if x["dataset"] == ds); p_v = next(x for x in V if x["dataset"] == ds)
        r_ab = next(x for x in g["AB_reads_future"] if x["dataset"] == ds); p_ab = next(x for x in AB if x["dataset"] == ds)
        r_oc = next(x for x in g["OC_original_minus_causal"] if x["dataset"] == ds); p_oc = next(x for x in OC if x["dataset"] == ds)
        items = {"reproduction": (_cat_v(r_v["verdict"]), _cat_v(p_v["verdict"])),
                 "A_minus_B criterion": (r_ab["verdict"], p_ab["verdict"].split("（G1P")[0]),
                 "O_minus_C interval": (r_oc["direction"], p_oc["direction"])}
        res = {}
        for k, (a, b) in items.items():
            res[k] = (LAB["incomplete"] if (LAB["incomplete"] in (a, b) or "incomplete" in (a, b)) else ("一致" if a == b else "不一致"))
        out.append({"dataset": ds, "items": {k: {"g1r": a, "g1p": b, "result": res[k]} for k, (a, b) in items.items()}})
    return out


def md_keen(R, grp, V, AB, OC, NC, CC, ISOT, AUX):
    md = R.md
    md += ["", f"## {grp.upper()}: reproduction (R1-G1-5; paper 86.06 / 82.14; original A, 3 seeds x 5 folds)", ""]
    for r in V:
        md.append(f"- {r['dataset']}: ours {fmt(r['mean_A_original'])} over {r['n']} converged runs"
                  + (f" ({r['diverged']} diverged, registered)" if r.get("diverged") else "") + f", seed SD {fmt(r['seed_sd'], nd=3)}; paper "
                  f"{fmt(r['paper'])} = {r['paper_minus_mean_in_sd'] and round(r['paper_minus_mean_in_sd'], 1)} seed SD from the mean -> {r['verdict']}"
                  + (f"; ledger problems {r['problems'][:6]}" if r["problems"] else ""))
    md += ["", "## A - B (full input minus no-future input; section 2 criterion; Holm family = the two datasets)", ""]
    for r in AB:
        b = r["boot"]
        md.append(f"- {r['dataset']}: gap {fmt(r['gap_3x5'])} = {r['gap_in_sd'] and round(r['gap_in_sd'], 1)} seed SD of A"
                  + (f"; bootstrap {fmt(b['d'])} [{fmt(b['ci'][0])}, {fmt(b['ci'][1])}], p {b['p']:.4g}, Holm p {r['p_holm']:.4g}" if b else "; bootstrap not run")
                  + f" -> {r['verdict']}")
    md += ["", "## O - C (original minus fully causal, paired by fold and seed; Holm family = the two datasets)", ""]
    for r in OC:
        b = r["boot"]
        md.append(f"- {r['dataset']}: original {fmt(r['original'])} vs fully causal {fmt(r['fully_causal'])}; gap {fmt(r['gap'])} = "
                  f"{r['gap_in_sd'] and round(r['gap_in_sd'], 1)} seed SD of the original"
                  + (f"; bootstrap {fmt(b['d'])} [{fmt(b['ci'][0])}, {fmt(b['ci'][1])}], Holm p {r['p_holm']:.4g}" if b else "; bootstrap not run")
                  + f"; {r['direction']}")
    md += ["", "## Described only: negative control, own-label flip (C), separation checks on validation rows, auxiliary terms", ""]
    for r in NC:
        md.append(f"- {r['dataset']}: fully causal max |A - B| per position < 1e-6 in {r['runs_max_abs_dp_below_1e-6']} of {r['runs_with_B']} runs "
                  f"(largest {r['max_abs_dp_max']})")
    for r in CC:
        md.append(f"- {r['dataset']}: fully causal own-label flip < 1e-6 in {r['causal_runs_flip_below_1e-6']} of {r['causal_runs']} runs; "
                  f"original flip max range {r['original_flip_max_range']}, share > 1e-4 mean {r['original_share_gt_1e-4_mean']}")
    for r in ISOT:
        md.append(f"- {r['dataset']} {r['version']}: {r['label']}; max a {r['a_le_u']['max']} b {r['b_at_u']['max']} d {r['d_le_u']['max']} "
                  f"e {r['e_le_u']['max']}; repeat {r['repeat_same_input_max_dp']}")
    for r in AUX:
        md.append(f"- {r['dataset']} {r['version']} aux_check over {r['runs']} runs: augmentation {r['augmentation']}, contrastive "
                  f"{r['contrastive']}, diffusion {r['diffusion']}")
    if "direction_vs_g1r" in R.res["tables"]:
        md += ["", "## G1P vs G1R direction (addendum 1c 7.2)", "", f"- {json.dumps(R.res['tables']['direction_vs_g1r'], ensure_ascii=False)}"]


def read_cl0(R):
    L = R.L
    rows = []
    for ds in KEEN_DS:
        for v in VERS:
            rs = [r for r in L.find(dataset=ds, model="keenkt", version=v) if str(r["fold"]) == "0" and str(r["seed"]) == "42"]
            if (ds, v, 0, 42) in getattr(L, "diverged", {}) and not rs:
                rows.append({"dataset": ds, "version": v, "status": "发散（原任务与一次同命令重跑都发散，R2-G1-9）"}); continue
            d, st = S2.resolve(rs, lambda r: S2.jload(L.kit / r["path"]), "kt16d cl0 json")
            if d is None:
                rows.append({"dataset": ds, "version": v, "status": st}); continue
            lr = rs[0]["budget"].split("_lr", 1)[1]
            cp = check_k16d(d, ds, 0, 42, lr, v, KEEN_GRP["cl0"])
            b = d.get("original" if v == "original" else "causal_se") or {}
            rows.append({"dataset": ds, "version": v, "lr": lr, "problems": cp,
                         "A": b.get("A_test_auc_as_reported" if v == "original" else "A_test_auc"),
                         "aux_check": b.get("aux_check"), "iso": iso_summary([b.get("iso_checks_valid")])})
    R.res["tables"]["cl0"] = rows
    R.md += ["", "## released --cl 0 (R1-G1-8: described only, beside the paper's w/o CL 84.45 +- 0.28 on AS2009; no verdict)", ""]
    for r in rows:
        R.md.append(f"- {r['dataset']} {r['version']}: " + (f"A {fmt(r['A'])} (lr {r['lr']}, fold 0, seed 42); {r['iso']['label']}; aux "
                                                         f"{r['aux_check']}" + (f"; problems {r['problems']}" if r['problems'] else "")
                                                         if "A" in r else r["status"]))
    R.note("P2-05 (contrastive off, paper budget) is read from the frozen p2_stats2 output, not here; neither equals the paper's w/o CL (R1-G1-8).")


def ledger_cl0(R):
    ledger_keen(R, "cl0")
    R.L.expect("released --cl 0 (fold 0, seed 42)", [])
    have = {(r["dataset"], r["version"]) for r in R.L.rows}
    for ds in KEEN_DS:
        for v in VERS:
            if (ds, v) not in have and (ds, v, 0, 42) not in getattr(R.L, "diverged", {}):
                R.L.notes.append(f"released --cl 0 missing: {ds} {v}")


# ================================================================================================ KeenKT vs AKT (P2R2-M2)
RX_AKTKC = re.compile(r"(assist2009|assist2015)_akt_f([0-4])_s(\d+)\.(npz|status\.json)")


def ledger_keen_akt(R):
    L = R.L
    ledger_keen(R, "g1r")                                                 # the G1R files (read again; opened earlier by g1r)
    D = R.kit / "p2_results" / "rescore_r2" / "akt_kc"
    for p in S2._iter(D):
        m = RX_AKTKC.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        if m.group(4) == "npz":
            L.add(m.group(1), "akt", "kc_level", "pykt_default", int(m.group(2)), m.group(3), "p2_rescore_pred", p,
                  status=L.rel(p.with_name(p.name[:-4] + ".status.json")))
    L.expect("AKT KC-level re-scored predictions (3 seeds x 5 folds)", [(ds, "akt", "kc_level", "pykt_default", f, s) for ds in KEEN_DS
                                                                        for f in FOLDS for s in AKT_SEEDS])


def is_repeat_lookup(kit, ds):
    import pandas as pd
    repo = kit / "pykt-toolkit"
    dc = json.load(open(repo / "configs" / "data_config.json", encoding="utf-8"))[ds]
    dpath = Path(dc["dpath"]); dpath = dpath if dpath.is_absolute() else (repo / "examples" / dpath)
    df = pd.read_csv(dpath / dc["test_file"])
    df = df[df["fold"].isin([-1])] if "fold" in df.columns else df
    if "is_repeat" not in df.columns:
        return None
    return [np.array(str(x).split(","), dtype=int) for x in df["is_repeat"]]


def read_keen_akt(R):
    L = R.L; A = R.A
    if not (R.kit / "p2_results" / "p2_stats3" / "g1r" / "result.json").exists():
        R.note("STOP: G1R has not been read by --group g1r yet; the comparison would open G1R for the first time (addendum 1c 7.3)")
        return
    sel = L.sel
    out, S1 = [], []
    for ds in KEEN_DS:
        cells, probs_v, dv = keen_cells(R, "g1r", ds, sel)
        ok_v = {v: keen_valid(cells[v], probs_v[v], dv[v]) and all(p_ for _, p_, _ in cells[v].values()) for v in VERS}
        probs = [f"{v} {x}" for v in VERS for x in probs_v[v]]
        uid_rows, uni = learners(R.kit, ds)
        arms = {"original": [], "causal_zp": [], "akt": []}
        for v, key in (("original", "A_original"), ("causal_zp", "A_causal")):
            for (f, s), (_, pred, _) in sorted(cells[v].items()):
                if pred:
                    z = S2.nload(L.kit / pred)
                    arms[v].append({"fold": f, "seed": s, "row": z[f"{key}__row"].astype(np.int64), "pos": z[f"{key}__pos"].astype(np.int64),
                                    "y": z[f"{key}__y"].astype(int), "p": z[f"{key}__p"].astype(float)})
        aprob = []
        for f in FOLDS:
            for s in AKT_SEEDS:
                rs = L.find(dataset=ds, model="akt", version="kc_level", fold=f, seed=s)
                if len(rs) != 1:
                    aprob.append(f"AKT f{f} s{s}: {'missing' if not rs else 'duplicate'}"); continue
                st = json.load(open(L.kit / rs[0]["status"], encoding="utf-8")) if (L.kit / rs[0]["status"]).exists() else {}
                S2.OPENED.append(str(L.kit / rs[0]["status"]))
                if not st.get("matched") or st.get("level") != "kc" or st.get("dataset") != ds or int(st.get("fold", -1)) != f:
                    aprob.append(f"AKT f{f} s{s}: status not matched / wrong key"); continue
                z = S2.nload(L.kit / rs[0]["path"])
                arms["akt"].append({"fold": f, "seed": s, "row": z["row"].astype(np.int64), "pos": z["pos"].astype(np.int64),
                                    "y": z["y"].astype(int), "p": z["p"].astype(float)})
        complete = ok_v["original"] and ok_v["causal_zp"] and len(arms["akt"]) == 15
        row = {"dataset": ds, "n_original": len(arms["original"]), "n_causal": len(arms["causal_zp"]), "n_akt": len(arms["akt"]),
               "diverged_keenkt": {v: dv[v] for v in VERS}, "problems": probs + aprob}
        if not complete:
            row.update(verdict_original=LAB["incomplete"], verdict_causal=LAB["incomplete"]); out.append(row); continue
        # common positions over every model of the three arms (same test file, same smasks positions expected)
        keyf = lambda u: u["row"] * 100000 + u["pos"]
        allu = arms["original"] + arms["causal_zp"] + arms["akt"]
        common = keyf(allu[0])
        for u in allu[1:]:
            common = np.intersect1d(common, keyf(u))
        ref_y = None
        for u in allu:
            k = keyf(u)
            if len(np.unique(k)) != len(k):
                raise ValueError(f"{ds}: duplicate (row, position) inside one model")
            idx = np.searchsorted(k, common, sorter=np.argsort(k))
            o = np.argsort(k)[idx]
            u["y_c"], u["p_c"], u["row_c"], u["pos_c"] = u["y"][o], u["p"][o], u["row"][o], u["pos"][o]
            if ref_y is None:
                ref_y = u["y_c"]
            elif not np.array_equal(ref_y, u["y_c"]):
                raise ValueError(f"{ds}: labels differ between models on aligned positions (alignment stops)")
        uid = uid_rows[allu[0]["row_c"]]; li = lidx_of(uni, uid)
        row["positions_common"] = int(len(common))
        row["positions_per_model_min_max"] = [int(min(len(u["y"]) for u in allu)), int(max(len(u["y"]) for u in allu))]
        for u in allu:
            u["prep"] = prep(u["y_c"], u["p_c"], li)
        mean_auc = lambda arm: float(np.mean([u["prep"].auc() for u in arms[arm]]))
        tabs = {arm: {} for arm in arms}
        for arm in arms:
            for u in arms[arm]:
                tabs[arm].setdefault(u["fold"], []).append(u["prep"].auc())
        row["mean_auc"] = {arm: mean_auc(arm) for arm in arms}
        row["seed_sd"] = {arm: S2.seed_sd(tabs[arm]) for arm in arms}
        b_o = boot_fold(arms["original"], arms["akt"], len(uni), A.B, R.rng(f"KAKT|{ds}"))
        b_c = boot_fold(arms["causal_zp"], arms["akt"], len(uni), A.B, R.rng(f"KAKT|{ds}"))
        row["boot_original_minus_akt"] = b_o; row["boot_causal_minus_akt"] = b_c
        row["published_gain"] = PAPER_KEEN[ds] - PAPER_KEEN_AKT[ds]
        row["verdict_original"] = ci_label(b_o["ci"], +1)
        row["verdict_causal"] = ci_label(b_c["ci"], +1, ("fix_above", "fix_ns", "fix_below"))
        akt_all = [float(S2.AUCPrep(u["y"], u["p"]).auc()) for u in arms["akt"]]          # all positions of each AKT model
        tab_all = {}
        for u, a_ in zip(arms["akt"], akt_all):
            tab_all.setdefault(u["fold"], []).append(a_)
        n_, m_, sd_ = tab_stats(tab_all)
        row["akt_all_positions"] = {"n": n_, "mean": m_, "seed_sd": sd_}
        row["env_shift_akt (ours - published, described)"] = (m_ - PAPER_KEEN_AKT[ds]) if m_ is not None else None
        ok = band(PAPER_KEEN_AKT[ds], m_, sd_, n_)
        row["S10_akt_band"] = None if ok is None else LAB["within" if ok else "outside"]
        sh = row["env_shift_akt (ours - published, described)"]
        row["S13_trigger"] = bool(row["verdict_causal"] == LAB["fix_above"] and sh is not None and b_c["d"] < abs(sh))
        if ds == "assist2009":
            S1.append(sibling_split(R, ds, arms, uni, uid_rows))
        out.append(row)
    fam = [("original", r) for r in out if "boot_original_minus_akt" in r] + [("causal", r) for r in out if "boot_causal_minus_akt" in r]
    ps = [r[f"boot_{k}_minus_akt"]["p"] for k, r in fam]
    for (k, r), a in zip(fam, S2.holm(ps) if ps else []):
        r[f"p_holm_{k}"] = a
    R.res["tables"]["keen_vs_akt"] = out
    R.res["tables"]["holm_family"] = "4 tests: (original - AKT, fully causal - AKT) x (AS2009, AS2015); apart from table D"
    R.res["tables"]["S1_sibling_split_AS2009 (described)"] = S1
    R.md += ["", "## KeenKT vs AKT (P2R2-M2; G1R original / fully causal minus pyKT-default AKT, KC level, common positions)", ""]
    for r in out:
        if "boot_original_minus_akt" not in r:
            R.md.append(f"- {r['dataset']}: {LAB['incomplete']} ({r['n_original']}/{r['n_causal']}/{r['n_akt']} models; {r['problems'][:6]})"); continue
        bo, bc = r["boot_original_minus_akt"], r["boot_causal_minus_akt"]
        R.md.append(f"- {r['dataset']} ({r['positions_common']} common positions): original - AKT {fmt(bo['d'])} [{fmt(bo['ci'][0])}, {fmt(bo['ci'][1])}] "
                    f"Holm p {r.get('p_holm_original', float('nan')):.4g} (published +{fmt(r['published_gain'])}) -> {r['verdict_original']}; "
                    f"fully causal - AKT {fmt(bc['d'])} [{fmt(bc['ci'][0])}, {fmt(bc['ci'][1])}] Holm p {r.get('p_holm_causal', float('nan')):.4g} -> "
                    f"{r['verdict_causal']}; AKT env. shift {fmt(r['env_shift_akt (ours - published, described)'])} (described); S10 band "
                    f"{r['S10_akt_band']}; S13 trigger {r['S13_trigger']}")
    for s in S1:
        R.md.append(f"- S1 AS2009 (described): {json.dumps(s['summary'], ensure_ascii=False)}")


def sibling_split(R, ds, arms, uni, uid_rows):
    rep = is_repeat_lookup(R.kit, ds)
    if rep is None:
        return {"dataset": ds, "summary": "no is_repeat column"}
    u0 = arms["akt"][0]
    isr = np.array([rep[r][t] for r, t in zip(u0["row_c"], u0["pos_c"])], int)
    res = {"dataset": ds, "share_sibling": float(isr.mean()), "summary": {}}
    for scope, m in (("all", np.ones(len(isr), bool)), ("non_sibling", isr == 0), ("sibling_only", isr == 1)):
        li = lidx_of(uni, uid_rows[u0["row_c"][m]])
        for arm in arms:
            tab = {}
            for u in arms[arm]:
                u[f"prep_{scope}"] = prep(u["y_c"][m], u["p_c"][m], li)
                tab.setdefault(u["fold"], []).append(u[f"prep_{scope}"].auc())
            n_, mu, sd = tab_stats(tab)
            res["summary"][f"{arm}|{scope}"] = {"n": n_, "mean": mu, "seed_sd": sd}
    m = isr == 0
    for name, a1, a2 in (("O-C", "original", "causal_zp"), ("original-AKT", "original", "akt"), ("causal-AKT", "causal_zp", "akt")):
        b = boot_fold([dict(fold=u["fold"], prep=u["prep_non_sibling"]) for u in arms[a1]],
                      [dict(fold=u["fold"], prep=u["prep_non_sibling"]) for u in arms[a2]], len(uni), R.A.B, R.rng(f"S1|{ds}"))
        res["summary"][f"non_sibling {name}"] = {"d": b["d"], "ci": b["ci"]}
    res["n_non_sibling_positions"] = int(m.sum())
    return res


# ================================================================================================ FINER own pipeline (G2, G2b)
RX_FOWN = re.compile(r"finer_own_assist2009_(official|fixed)(_oof)?_d([1-5])_s(\d+)_(readme|code)(\.json|_pred\.npz)")
FOWN_VERS = ("official", "fixed", "fixed_oof")


def ledger_finer_own(R, grp):
    L = R.L; cfg = "readme" if grp == "g2" else "code"
    for p in S2._iter(R.kit / "p2_results" / "finer_own"):
        m = RX_FOWN.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        if m.group(6) == "_pred.npz":
            continue
        if m.group(5) != cfg:
            L.containers.append({"path": L.rel(p), "what": f"other group ({'g2b' if grp == 'g2' else 'g2'}), not read here"}); continue
        v = m.group(1) + (m.group(2) or "")
        L.add("assist2009_finer110", "finer_own", v, cfg, int(m.group(3)), int(m.group(4)), "finer_own", p,
              role="main" if v in FOWN_VERS else "s12")
    seeds = (1, 2, 3) if grp == "g2" else (1,)
    L.expect(f"{grp}: 3 versions x data folds 1-5 x seeds {seeds}", [("assist2009_finer110", "finer_own", v, cfg, d, s) for v in FOWN_VERS
                                                                    for d in (1, 2, 3, 4, 5) for s in seeds])


def read_finer_own(R, grp):
    L = R.L; cfg = "readme" if grp == "g2" else "code"; seeds = (1, 2, 3) if grp == "g2" else (1,)
    vals, probs, runs = {}, [], {}
    vlist = list(FOWN_VERS) + (["official_oof"] if L.find(role="s12") else [])
    for v in vlist:
        for d in (1, 2, 3, 4, 5):
            for s in seeds:
                rs = L.find(role="main" if v in FOWN_VERS else "s12", version=v, fold=d, seed=s)
                x, st = S2.resolve(rs, lambda r: S2.jload(L.kit / r["path"]), "finer_own json")
                if x is None:
                    probs.append(f"{v} d{d} s{s}: {st}"); continue
                want_var = v.replace("_oof", "+oof")
                if (x.get("dataset") != "assist2009" or int(x.get("data_fold", -1)) != d or int(x.get("train_seed", -1)) != s
                        or x.get("variant") != want_var or x.get("config") != cfg or x.get("smoke") or S2.num(x.get("test_auc_finer")) is None):
                    probs.append(f"{v} d{d} s{s}: content does not match the name"); continue
                vals.setdefault(v, {})[(d, s)] = x; runs[(v, d, s)] = x
    metric = "test_auc_finer"
    T = {}
    for v, t in vals.items():
        row = {}
        for mk in (metric, "test_auc_all_rows", "test_auc_all_rows_excl_pos0"):
            tab = {}
            for (d, s), x in t.items():
                if S2.num(x.get(mk)) is not None:
                    tab.setdefault(d, []).append(float(x[mk]))
            n, mu, sd = tab_stats(tab)
            allv = [y for ys in tab.values() for y in ys]
            row[mk] = {"n": n, "mean": mu, "sd_over_runs": float(np.std(allv, ddof=1)) if len(allv) > 1 else None, "seed_sd": sd}
        T[v] = row
    sd_fixed = T.get("fixed", {}).get(metric, {}).get("seed_sd")
    pairs = {}
    names = [("official", "fixed"), ("official", "fixed_oof"), ("fixed", "fixed_oof")] + ([("official_oof", "fixed_oof")] if "official_oof" in vals else [])
    for a, b in names:
        com = sorted(set(vals.get(a, {})) & set(vals.get(b, {})))
        if com:
            dd = {}
            for (d, s) in com:
                dd.setdefault(d, []).append(vals[a][(d, s)][metric] - vals[b][(d, s)][metric])
            mu = float(np.mean([y for ys in dd.values() for y in ys]))
            pairs[f"{a} - {b}"] = {"n_pairs": len(com), "mean": mu, "in_sd_of_fixed": (mu / sd_fixed) if sd_fixed else None,
                                   "seed_sd_of_diff (secondary)": S2.seed_sd(dd)}
    full = {v: len(vals.get(v, {})) == 5 * len(seeds) for v in FOWN_VERS}
    res = {"versions": T, "pairs": pairs, "problems": probs, "complete": full}
    if grp == "g2":
        o = T.get("official", {}).get(metric, {})
        ok = band(PAPER_FINER, o.get("mean"), o.get("seed_sd"), o.get("n") or 0) if full["official"] else None
        res["V4_83.23 (addendum 1c 7.4)"] = {"paper": PAPER_FINER, "mean": o.get("mean"), "seed_sd_official": o.get("seed_sd"),
                                             "paper_minus_mean_in_sd": ((PAPER_FINER - o["mean"]) / o["seed_sd"]) if (o.get("mean") and o.get("seed_sd")) else None,
                                             "verdict": LAB["incomplete"] if ok is None else LAB["repro" if ok else "not_repro"],
                                             "beside_only": f"CaRe-KT {CAREKT_FINER} (another split): beside, no verdict"}
        fx, fo = T.get("fixed", {}).get(metric, {}), T.get("fixed_oof", {}).get(metric, {})
        if full["fixed"] and full["fixed_oof"] and sd_fixed:
            own = (fx["mean"] - fo["mean"]) > 3 * sd_fixed
            port_same = not PORT_FIXED_OOF_ABOVE_FIXED_AS2017
            res["carekt_fix_incomplete (R1-G2-6)"] = {"fixed_minus_fixed_oof_in_sd": (fx["mean"] - fo["mean"]) / sd_fixed,
                                                     "own_data_more_than_3sd_lower": bool(own), "port_same_direction": port_same,
                                                     "claim": "成立" if (own and port_same) else "不成立"}
        else:
            res["carekt_fix_incomplete (R1-G2-6)"] = {"claim": LAB["incomplete"]}
    # exposure census (R1-G2-8): data properties, identical across runs of a data fold
    cens, incons = {}, []
    for (v, d, s), x in sorted(runs.items()):
        for split, c in (x.get("shortcut_counts") or {}).items():
            key = (split if split == "test" else f"{split}_d{d}")
            tup = (c.get("positions"), c.get("fired"), c.get("exposed"))
            if key in cens and cens[key] != tup:
                incons.append(key)
            cens.setdefault(key, tup)
    res["exposure_census"] = {k: {"positions": t[0], "fired": t[1], "exposed": t[2]} for k, t in sorted(cens.items())}
    res["exposure_census_inconsistent_across_runs"] = sorted(set(incons))
    probe = {}
    for v, t in vals.items():
        P = [x.get("label_flip_probe") or {} for x in t.values()]
        probe[v] = {k: {"share_gt_1e-6_mean": float(np.mean([p[k]["share_gt_1e-6"] for p in P if (p.get(k) or {}).get("share_gt_1e-6") is not None]))
                        if any((p.get(k) or {}).get("share_gt_1e-6") is not None for p in P) else None,
                        "max": max([p[k]["max"] for p in P if (p.get(k) or {}).get("max") is not None], default=None)}
                    for k in ("all_positions", "exposed_positions", "other_positions")}
    res["label_flip_probe"] = probe
    zf = {v: {"entries": int(sum(int((x.get("zero_frequency_entries") or {}).get("entries") or 0) for x in t.values())),
              "of_cells": int(sum(int((x.get("zero_frequency_entries") or {}).get("total") or 0) for x in t.values()))} for v, t in vals.items()}
    res["zero_frequency_entries_total"] = zf
    R.res["tables"]["finer_own"] = res
    md = R.md
    md += ["", f"## FINER own pipeline ({cfg} configuration; main metric FINER's own test AUC, R1-G2-5)", ""]
    for v, row in T.items():
        x = row[metric]
        md.append(f"- {v}: {fmt(x['mean'])} +- {fmt(x['sd_over_runs'])} over {x['n']} runs, seed SD {fmt(x['seed_sd'], nd=3)}; all test rows "
                  f"{fmt(row['test_auc_all_rows']['mean'])}, without position 0 {fmt(row['test_auc_all_rows_excl_pos0']['mean'])}")
    for k, x in pairs.items():
        md.append(f"- {k} (paired by data fold and seed): {fmt(x['mean'])} = {x['in_sd_of_fixed'] and round(x['in_sd_of_fixed'], 1)} seed SD of shortcut-free")
    if grp == "g2":
        x = res["V4_83.23 (addendum 1c 7.4)"]
        md.append(f"- 83.23 (addendum 1c 7.4): ours {fmt(x['mean'])}, seed SD of official {fmt(x['seed_sd_official'], nd=3)} -> {x['verdict']}; {x['beside_only']}; "
                  "FINER's shipped logs (0.89-0.90) were seen before this rule was written (R1-G2-3)")
        md.append(f"- CaRe-KT's fix incomplete (R1-G2-6): {res['carekt_fix_incomplete (R1-G2-6)']}")
    md.append(f"- exposure census (110 skill ids): {json.dumps(res['exposure_census'])}"
              + (f"; INCONSISTENT across runs: {res['exposure_census_inconsistent_across_runs']}" if incons else ""))
    md.append(f"- label-flip probe: {json.dumps(probe)}")
    md.append(f"- zero-frequency follow-up trends (R1-G2-9): {zf}")
    if probs:
        md.append(f"- ledger / content problems: {probs[:10]}{' ...' if len(probs) > 10 else ''}")


# ================================================================================================ G3 (AS2017 port official + OOF)
def ledger_g3(R):
    L = R.L
    for p in S2._iter(R.kit / "p2_results" / "finer_seeds"):
        m = S2.RX_FINER2.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        v = m.group(2) + (m.group(3) or "")
        if m.group(1) == "assist2017" and v == "official_oof":
            L.add("assist2017", "finer", v, "kt18", int(m.group(4)), int(m.group(5)), "kt18b (G3)", p)
        elif m.group(1) == "assist2017" and v == "fixed_oof":
            L.add("assist2017", "finer", v, "kt18", int(m.group(4)), int(m.group(5)), "kt18b (v2, opened 18:15)", p, role="reference")
        else:
            L.containers.append({"path": L.rel(p), "what": "v2 file (opened 18:15), not used by G3"})
    for p in S2._iter(R.kit / "ours_results" / "finer"):
        m = S2.RX_FINER1.fullmatch(p.name)
        if m and m.group(1) == "assist2017" and (m.group(2) + (m.group(3) or "")) == "fixed_oof":
            L.add("assist2017", "finer", "fixed_oof", "kt18", int(m.group(4)), 1, "kt18 (v2, opened 18:15)", p, role="reference")
    L.expect("G3: AS2017 official+OOF, 5 folds x seeds 1-3", [("assist2017", "finer", "official_oof", "kt18", f, s) for f in FOLDS for s in (1, 2, 3)])


def read_g3(R):
    L = R.L; vals = {"official_oof": {}, "fixed_oof": {}}; probs = []
    for v, role in (("official_oof", "main"), ("fixed_oof", "reference")):
        for f in FOLDS:
            for s in (1, 2, 3):
                x, st = S2.resolve(L.find(role=role, version=v, fold=f, seed=s), lambda r: S2.jload(L.kit / r["path"]), "kt18 json")
                if x is None:
                    probs.append(f"{v} f{f} s{s}: {st}"); continue
                if x.get("variant", "").replace("+oof", "_oof") != v or int(x.get("fold", -9)) != f:
                    probs.append(f"{v} f{f} s{s}: content says variant {x.get('variant')} fold {x.get('fold')}"); continue
                vals[v][(f, s)] = float(x["test_auc"])
    tab = lambda v: {f: [vals[v][(f, s)] for s in (1, 2, 3) if (f, s) in vals[v]] for f in FOLDS}
    no, mo, sdo = tab_stats(tab("official_oof")); nf, mf, sdf = tab_stats(tab("fixed_oof"))
    com = sorted(set(vals["official_oof"]) & set(vals["fixed_oof"]))
    dd = {}
    for (f, s) in com:
        dd.setdefault(f, []).append(vals["official_oof"][(f, s)] - vals["fixed_oof"][(f, s)])
    cost = float(np.mean([y for ys in dd.values() for y in ys])) if com else None
    complete = len(com) == 15
    res = {"official_oof": {"n": no, "mean": mo, "seed_sd": sdo}, "fixed_oof (reference arm, P2R2-S4)": {"n": nf, "mean": mf, "seed_sd": sdf},
           "cost_official_oof_minus_fixed_oof": cost if complete else None, "n_pairs": len(com),
           "cost_in_seed_sd_of_fixed_oof": (cost / sdf) if (complete and sdf) else None,
           "status": "完整（3 x 5）" if complete else LAB["incomplete"], "problems": probs,
           "note": "no interval: kt18b saves no per-position predictions (R1-G3-1, 4.6)"}
    R.res["tables"]["g3"] = res
    R.md += ["", "## G3: AS2017 port, cost of reading the current answer with the trie built out of fold (R1-G3-1)", "",
             f"- official+OOF {fmt(mo)} ({no} runs, seed SD {fmt(sdo, nd=3)}); fixed+OOF {fmt(mf)} ({nf} runs, seed SD {fmt(sdf, nd=3)}); "
             f"cost {fmt(res['cost_official_oof_minus_fixed_oof'])} = {res['cost_in_seed_sd_of_fixed_oof'] and round(res['cost_in_seed_sd_of_fixed_oof'], 1)} "
             f"seed SD of fixed+OOF; {res['status']}; no interval" + (f"; problems {probs[:6]}" if probs else "")]


# ================================================================================================ G4 / G6 (kt19c)
G4_LIB = {"g1": ["dkt", "dkt+", "dkvmn", "deep_irt", "kqn", "atkt", "atktfix", "dimkt"], "g1s": ["skvmn"], "g1g": ["gkt"],
          "g2": ["sakt", "saint", "akt", "simplekt", "sparsekt", "stablekt", "extrakt", "folibikt", "robustkt", "dtransformer"],
          "g3": ["cskt", "ukt", "hcgkt", "fluckt", "lefokt_akt", "denoisekt", "cgmkt", "atdkt"], "g4": ["qdkt", "qikt", "iekt", "rekt"]}
LIB_MODELS = [m for g in ("g1", "g1s", "g1g", "g2", "g3", "g4") for m in G4_LIB[g]]
G4_CTL = {"ctl": ["akt", "akt_shift1", "simplekt", "simplekt_shift1", "dkt", "dkt_bidir"],
          "keen": ["keenkt_original", "keenkt_gatefix", "keenkt_zpfix", "keenkt_causal"]}
LEAK_EXPECT = {"keenkt_original": {"a", "b"}, "keenkt_zpfix": {"a", "b"}, "keenkt_gatefix": {"a", "b"}, "akt_shift1": {"a", "b", "d"},
               "simplekt_shift1": {"b"}, "dkt_bidir": {"a", "b", "d"}}
PASS_REF = ("akt", "simplekt", "dkt", "keenkt_causal")
NOT_AUDITED = {"cdfkt": "env_mamba: mamba_ssm did not compile (record 08:15); direct jobs not submitted",
               "dkt_enhance_pro": "needs question text", "sakt_enhance_pro": "needs question text",
               "dkvmn_enhance_pro": "needs question text", "akt_enhance_pro_qid": "needs question text",
               "simplekt_enhance_pro_qid": "needs question text"}
G4_DS = {"ctl": ("assist2009", "nips_task34"), "keen": ("assist2009", "assist2015"),
         **{g: ("assist2009", "nips_task34") for g in G4_LIB}}
G6_FILES = {("assist2009", "g6_skvmnclone", "0", ""), ("assist2009", "g6_skvmnclone", "1", ""), ("assist2009", "g6_skvmnclone", "2", ""),
            ("nips_task34", "g6_skvmnclone", "0-1-2", ""), ("nips_task34", "g6_ukt", "0-1-2", "_f64")}
RX_K19C = re.compile(r"audit_(.+?)_init([0-9]+(?:-[0-9]+)*)(_f64)?\.json")
COND6 = tuple(f"init{s}{m}" for s in (0, 1, 2) for m in ("", "_rerand"))


def ledger_g4(R):
    L = R.L; base = R.kit / "p2_results" / "audit_kt19c"
    for dsd in S2._iter(base):
        if not dsd.is_dir():
            if dsd.name == "fixtures.json":                                  # kt19c --fixtures output (synthetic, R1-G4-7)
                L.containers.append({"path": L.rel(dsd), "what": "kt19c synthetic fixtures (no model output)"}); continue
            L.unrecognised.append(L.rel(dsd)); continue
        for p in S2._iter(dsd):
            m = RX_K19C.fullmatch(p.name)
            if not m:
                L.unrecognised.append(L.rel(p)); continue
            lab, seeds, f64 = m.group(1), m.group(2), m.group(3) or ""
            if lab in G4_DS and not f64 and dsd.name in G4_DS[lab] and seeds in ("0", "1", "2"):
                L.add(dsd.name, f"group:{lab}", "kt19c", "len200", "-", f"init{seeds}", "kt19c (G4)", p, role="audit_file", label=lab)
            elif (dsd.name, lab, seeds, f64) in G6_FILES:
                L.add(dsd.name, f"group:{lab}", "kt19c", "len200", "-", f"init{seeds}{f64}", "kt19c (G6)", p, role="g6_file", label=lab)
            elif lab == "cdfkt":
                L.add(dsd.name, "group:cdfkt", "kt19c", "len200", "-", f"init{seeds}", "kt19c (cdfKT)", p, role="audit_file", label=lab)
            else:
                L.unrecognised.append(L.rel(p))
    L.expect("G4 files (7 groups x AS2009/NIPS34 x init 0-2, keen x AS2009/AS2015 x init 0-2)",
             [(ds, f"group:{g}", "kt19c", "len200", "-", f"init{s}") for g, dss in G4_DS.items() for ds in dss for s in (0, 1, 2)])
    have = {(r["dataset"], r.get("label"), r["seed"]) for r in L.rows if r["role"] == "g6_file"}
    for ds, lab, seeds, f64 in sorted(G6_FILES):
        if (ds, lab, f"init{seeds}{f64}") not in have:
            L.notes.append(f"G6 file not present: {ds} audit_{lab}_init{seeds}{f64}.json (G6 is read when present)")


def cond_status(S):
    """Registered single-run rule (4.8) from the raw kt19c numbers; the stored verdict strings are not used."""
    if S is None:
        return "missing", []
    if not isinstance(S, dict) or "error" in S:
        return "error", []
    mx = {k: (S2.num(S[k].get("max")) if isinstance(S.get(k), dict) and (S[k].get("n") or 0) > 0 else None) for k in "abde"}
    fails = [k for k, v in mx.items() if v is not None and v >= TOL]
    if fails:
        return "fail", fails
    c = S.get("c") if isinstance(S.get("c"), dict) else {}
    cmax = S2.num(c.get("max"))
    if not ((c.get("n") or 0) > 0 and cmax is not None and cmax > TOL):
        return "c_unresponsive", []
    miss = [k for k, v in mx.items() if v is None]
    if miss:
        return "incomplete", miss
    return "pass", []


def aggregate6(sts):
    """addendum 1c 7.6 (P2R2-M4): pass only if all six conditions pass; any fail -> fail; otherwise the 4.8 order."""
    if all(s == "pass" for s, _ in sts) and len(sts) == 6:
        return "pass", []
    if any(s == "fail" for s, _ in sts):
        return "fail", sorted({c for s, cs in sts if s == "fail" for c in cs})
    for st in ("error", "c_unresponsive", "incomplete", "missing"):
        if any(s == st for s, _ in sts):
            return st, sorted({c for s, cs in sts if s == st for c in cs})
    return "missing", []


def read_g4(R):
    L = R.L
    recs = {}                                                            # (ds, label, model) -> {cond: S}; and meta problems
    metaprob = []
    for r in L.rows:
        if r["role"] not in ("audit_file", "g6_file"):
            continue
        d = S2.jload(L.kit / r["path"]); meta = d.get("_meta", {})
        lab = r["label"]; g6 = r["role"] == "g6_file"
        want_rr = "off" if g6 else "both"
        if (meta.get("dataset") != r["dataset"] or meta.get("n_batches") != 20 or meta.get("n_cuts") != 3 or meta.get("rerandomize_zero_init") != want_rr
                or S2.num(meta.get("tol")) != TOL or meta.get("cut_len") not in (0, None)):
            metaprob.append(f"{r['path']}: settings {dict((k, meta.get(k)) for k in ('dataset', 'n_batches', 'n_cuts', 'rerandomize_zero_init', 'tol', 'cut_len'))}")
            continue
        for mdl, ent in d.items():
            if mdl == "_meta":
                continue
            key = (r["dataset"], lab, mdl)
            if isinstance(ent, dict) and "error" in ent and "runs" not in ent:
                for s in meta.get("init_seeds", []):
                    for mm in (("",) if g6 else ("", "_rerand")):
                        recs.setdefault(key, {})[f"init{s}{mm}"] = {"error": ent["error"]}
                continue
            for cond, S in (ent.get("runs") or {}).items():
                if cond in recs.get(key, {}):
                    metaprob.append(f"{r['path']}: {mdl} {cond} appears twice (duplicate unresolved)")
                    recs[key][cond] = "dup"
                else:
                    recs.setdefault(key, {})[cond] = S
            L.add(r["dataset"], mdl, f"kt19c:{lab}", "len200", "-", ",".join(sorted((ent.get("runs") or {}).keys())), "kt19c", L.kit / r["path"],
                  role="audit_record")
    lib, counts, percond, nondet = {}, {}, {}, []
    for ds in ("assist2009", "nips_task34"):
        for g in ("g1", "g1s", "g1g", "g2", "g3", "g4"):
            for mdl in G4_LIB[g]:
                cr = recs.get((ds, g, mdl), {})
                sts = []
                for c in COND6:
                    S = cr.get(c)
                    st = ("error", ["duplicate unresolved"]) if S == "dup" else cond_status(S)
                    sts.append(st); percond.setdefault(ds, {}).setdefault(c, {}).setdefault(st[0], 0); percond[ds][c][st[0]] += 1
                    if isinstance(S, dict) and S2.num(S.get("repeat_same_input_max_dp")) is not None and S["repeat_same_input_max_dp"] >= TOL:
                        nondet.append(f"{ds}/{mdl}/{c}")
                agg = aggregate6(sts)
                fmax = {k: max([S2.num(cr[c].get(k)) for c in COND6 if isinstance(cr.get(c), dict) and S2.num(cr[c].get(k)) is not None], default=None)
                        for k in ("f1_reverse_order_max_dp", "f2_flip_other_rows_max_dp", "f3_small_batch_max_dp", "loader_vs_rebuilt_input_max_dp")}
                lib.setdefault(mdl, {})[ds] = {"status": agg[0], "detail": agg[1], "per_condition": {c: s for c, s in zip(COND6, sts)}, **fmax}
                counts.setdefault(ds, {}).setdefault(agg[0], 0); counts[ds][agg[0]] += 1
    both = sorted(m for m, x in lib.items() if all(x.get(ds, {}).get("status") == "pass" for ds in ("assist2009", "nips_task34")))
    cdf = {ds: recs.get((ds, "cdfkt", "cdfkt")) for ds in ("assist2009", "nips_task34")}
    # in-network controls
    ctl, misses = [], []
    for lab, mdls in G4_CTL.items():
        for ds in G4_DS[lab]:
            for mdl in mdls:
                cr = recs.get((ds, lab, mdl), {})
                per = {}
                for c in COND6:
                    S = cr.get(c)
                    if S is None or S == "dup" or not isinstance(S, dict) or "error" in S:
                        per[c] = "not_evaluable"; continue
                    st, det = cond_status(S)
                    if mdl in LEAK_EXPECT:
                        mx = {k: (S2.num(S[k].get("max")) if isinstance(S.get(k), dict) and (S[k].get("n") or 0) > 0 else None) for k in "abde"}
                        read = {k for k, v in mx.items() if v is not None and v >= TOL}
                        unmeasured = {k for k in LEAK_EXPECT[mdl] if mx[k] is None}
                        per[c] = ("as_expected" if LEAK_EXPECT[mdl] <= read else "not_evaluable" if unmeasured else "missed")
                    else:
                        per[c] = "as_expected" if st == "pass" else ("not_evaluable" if st in ("incomplete", "missing") else f"reference_{st}")
                vals = set(per.values())
                overall = ("missed" if "missed" in vals else next((v for v in vals if v.startswith("reference_")), None) or
                           ("not_evaluable" if "not_evaluable" in vals else "as_expected"))
                extra = sorted({k for c in COND6 if isinstance(cr.get(c), dict) for k in cond_status(cr[c])[1]
                                if cond_status(cr[c])[0] == "fail"} - (LEAK_EXPECT.get(mdl) or set()))
                row = {"label": lab, "dataset": ds, "model": mdl, "expected": sorted(LEAK_EXPECT[mdl]) if mdl in LEAK_EXPECT else "pass",
                       "overall": overall, "per_condition": per, "extra_checks_read": extra}
                ctl.append(row)
                if mdl in LEAK_EXPECT and overall == "missed":
                    misses.append(f"{ds}/{mdl}")
    # reference consistency: ctl's akt / simplekt / dkt vs the same model in the library groups (same seeds, batches, cuts)
    cons = []
    for mdl, g in (("akt", "g2"), ("simplekt", "g2"), ("dkt", "g1")):
        for ds in ("assist2009", "nips_task34"):
            a, b = recs.get((ds, "ctl", mdl), {}), recs.get((ds, g, mdl), {})
            diffs = [abs(S2.num(a[c][k]["max"]) - S2.num(b[c][k]["max"])) for c in COND6 for k in "abcde"
                     if isinstance(a.get(c), dict) and isinstance(b.get(c), dict) and isinstance(a[c].get(k), dict) and isinstance(b[c].get(k), dict)
                     and S2.num(a[c][k].get("max")) is not None and S2.num(b[c][k].get("max")) is not None]
            cons.append({"model": mdl, "dataset": ds, "compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None})
    n_leak = sum(1 for r in ctl if r["model"] in LEAK_EXPECT)
    n_leak_ok = sum(1 for r in ctl if r["model"] in LEAK_EXPECT and r["overall"] == "as_expected")
    g6 = g6_tables(recs)
    R.res["tables"]["g4"] = {"library_per_model": lib, "counts": counts, "N_pass": {ds: counts.get(ds, {}).get("pass", 0) for ds in counts},
                             "pass_both_datasets": both, "per_condition_counts": percond, "nondeterministic": sorted(set(nondet)),
                             "library_denominator": len(LIB_MODELS), "not_audited": NOT_AUDITED,
                             "cdfkt_records_present": {ds: cdf[ds] is not None for ds in cdf},
                             "controls": ctl, "I1_leak_controls_flagged_as_expected": f"{n_leak_ok}/{n_leak}",
                             "missed_controls": misses, "R1-G4-3_trigger_trained_weight_audit": bool(misses),
                             "reference_consistency_ctl_vs_library": cons, "file_problems": metaprob, "g6": g6}
    md = R.md
    md += ["", "## G4: library audit at random initialisation (6 conditions = init seeds 0-2 x as built / re-randomised; addendum 1c 7.6)", ""]
    for ds in ("assist2009", "nips_task34"):
        md.append(f"- {ds}: " + ", ".join(f"{STATUS_ZH.get(k, k)} {v}" for k, v in sorted(counts.get(ds, {}).items())) +
                  f" (denominator {len(LIB_MODELS)} models; N = {counts.get(ds, {}).get('pass', 0)})")
    md.append(f"- pass on both datasets: {len(both)} models; nondeterministic (listed apart): {sorted(set(nondet))}")
    md.append(f"- not audited: {NOT_AUDITED}")
    md += ["", "| model | assist2009 | nips_task34 |", "|---|---|---|"]
    for mdl in LIB_MODELS:
        x = lib.get(mdl, {})
        md.append(f"| {mdl} | " + " | ".join(f"{STATUS_ZH.get(x.get(ds, {}).get('status'), x.get(ds, {}).get('status'))}"
                                              f"{(' ' + ','.join(map(str, x[ds]['detail']))) if x.get(ds, {}).get('detail') else ''}"
                                              for ds in ("assist2009", "nips_task34")) + " |")
    md += ["", f"## In-network controls (R1-G4-1, R1-G4-3): leak controls flagged as expected in all 6 conditions {n_leak_ok}/{n_leak}", ""]
    for r in ctl:
        md.append(f"- {r['dataset']} {r['model']} (expected {r['expected']}): {r['overall']}"
                  + (f"; extra checks read {r['extra_checks_read']}" if r["extra_checks_read"] else "")
                  + ("" if r["overall"] == "as_expected" else f"; per condition {r['per_condition']}"))
    md.append(f"- R1-G4-3 / P2R2-M10 trained-weight audit becomes mandatory: {'YES: ' + str(misses) if misses else 'no'}")
    md.append(f"- reference consistency (ctl vs library run of the same model): {cons}")
    if metaprob:
        md.append(f"- file problems (not used): {metaprob[:8]}")
    if g6:
        md += ["", "## G6 (described only, R1-G6-1)", "", f"- {json.dumps(g6, default=str)[:3000]}"]


def g6_tables(recs):
    out = {}
    for ds in ("assist2009", "nips_task34"):
        cl = recs.get((ds, "g6_skvmnclone", "skvmn_clonefix"))
        if cl:
            out[f"skvmn_clonefix|{ds}"] = {c: {"clonefix": {k: (cl.get(c) or {}).get(k, {}).get("max") if isinstance(cl.get(c), dict) else None for k in "de"},
                                               "skvmn_g4": {k: (recs.get((ds, "g1s", "skvmn"), {}).get(c) or {}).get(k, {}).get("max")
                                                            if isinstance(recs.get((ds, "g1s", "skvmn"), {}).get(c), dict) else None for k in "de"},
                                               "dkvmn_g4": {k: (recs.get((ds, "g1", "dkvmn"), {}).get(c) or {}).get(k, {}).get("max")
                                                            if isinstance(recs.get((ds, "g1", "dkvmn"), {}).get(c), dict) else None for k in "de"}}
                                           for c in ("init0", "init1", "init2")}
    u = recs.get(("nips_task34", "g6_ukt", "ukt"))
    if u:
        fk = ("f1_reverse_order_max_dp", "f2_flip_other_rows_max_dp", "f3_small_batch_max_dp")
        out["ukt_float64|nips_task34"] = {c: {"float64": {k: (u.get(c) or {}).get(k) if isinstance(u.get(c), dict) else None for k in fk},
                                              "float32_g4": {k: (recs.get(("nips_task34", "g3", "ukt"), {}).get(c) or {}).get(k)
                                                             if isinstance(recs.get(("nips_task34", "g3", "ukt"), {}).get(c), dict) else None for k in fk}}
                                          for c in ("init0", "init1", "init2")}
    return out


# ================================================================================================ G4_keen_cloff (kt16c, validation rows)
RX_K16C = re.compile(r"keenkt16c_(assist2009|assist2015)_f(\d)_s(\d+)_(inclusive|exclusive)(_zp)?_lr([0-9.e-]+)_d(\d+)_b(\d+)_cl([01])_"
                     r"(original|causal)(_r1iso|_r1)(\.json|_pred\.npz)")


def ledger_g4cl(R):
    L = R.L
    for p in S2._iter(R.kit / "p2_results" / "keenkt_cl"):
        m = RX_K16C.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        if m.group(11) == "_r1":
            L.void.append(L.rel(p) + "  (G1, withdrawn: never opened, R1-G1X-0)"); continue
        if m.group(12) != ".json" or m.group(9) != "0" or m.group(1 + 5) != "0.001" or m.group(7) != "128" or m.group(8) != "128" \
                or m.group(4) != "inclusive" or not m.group(5) or m.group(2) != "0" or m.group(3) != "42":
            L.unrecognised.append(L.rel(p)); continue
        L.add(m.group(1), "keenkt", "original" if m.group(10) == "original" else "causal_zp", "kt16c_cl0_lr0.001", 0, 42, "kt16c", p)
    L.expect("G4_keen_cloff", [(ds, "keenkt", v, "kt16c_cl0_lr0.001", 0, 42) for ds in KEEN_DS for v in VERS])


def read_g4cl(R):
    L = R.L; rows = []
    for ds in KEEN_DS:
        for v in VERS:
            d, st = S2.resolve(L.find(dataset=ds, version=v), lambda r: S2.jload(L.kit / r["path"]), "kt16c json")
            if d is None:
                rows.append({"dataset": ds, "version": v, "status": st}); continue
            b = d.get("original" if v == "original" else "causal_se") or {}
            rows.append({"dataset": ds, "version": v, "no_test": d.get("no_test"), "iso": iso_summary([b.get("iso_checks_valid")])})
    R.res["tables"]["g4_keen_cloff"] = rows
    R.md += ["", "## G4_keen_cloff (R1-G4-5; contrastive off, P2-05 configuration; validation rows; wording of K1-K3 only)", ""]
    for r in rows:
        R.md.append(f"- {r['dataset']} {r['version']}: " + (r["iso"]["label"] + f"; max a {r['iso']['a_le_u']['max']} b {r['iso']['b_at_u']['max']} "
                                                        f"d {r['iso']['d_le_u']['max']} e {r['iso']['e_le_u']['max']}" if "iso" in r else r["status"]))


# ================================================================================================ kcdedup (EdNet input dedup)
def ledger_kcdedup(R):
    L = R.L
    for p in S2._iter(R.kit / "p2_results" / "kcmask_dedup"):
        m = S2.RX_KCMASK.fullmatch(p.name)
        if not m or m.group(1) != "ednet":
            L.unrecognised.append(L.rel(p)); continue
        if m.group(4) == "json":
            L.add("ednet", m.group(2), "kcdedup", "pykt_default", int(m.group(3)), "default", "p2_kcmask2", p)
    L.expect("EdNet input dedup", [("ednet", mdl, "kcdedup", "pykt_default", f, "default") for mdl in S2.KCMASK_MODELS for f in FOLDS])


def read_kcdedup(R):
    L = R.L; rows = []
    for mdl in S2.KCMASK_MODELS:
        dd, km, probs = [], [], []
        for f in FOLDS:
            x, st = S2.resolve(L.find(model=mdl, version="kcdedup", fold=f), lambda r: S2.jload(L.kit / r["path"]), "kcdedup json")
            if x is None or x.get("test_dataset") != "ednet_kcdedup" or x.get("model") != mdl:
                probs.append(f"f{f}: {st if x is None else 'content'}"); continue
            dd.append(x)
            kp = R.kit / "p2_results" / "kcmask" / f"ednet_{mdl}_f{f}.json"
            if kp.exists():
                km.append(S2.jload(kp))
        full = len(dd) == 5
        rows.append({"model": mdl, "n": len(dd), "kcdedup_input_auc": S2.nmean([x.get("auc_all") for x in dd]) if full else None,
                     "kcmask_first_rows_only (P2-08)": S2.nmean([x.get("auc_first") for x in km]) if len(km) == 5 else None,
                     "question_level_late_mean": S2.nmean([x.get("question_level_late_mean") for x in dd]) if full else None,
                     "status": "完整（5 折）" if full else LAB["incomplete"], "problems": probs})
    R.res["tables"]["kcdedup"] = rows
    R.md += ["", "## EdNet input dedup (R1-KCD-4, described only: removes sibling events, shortens the history and re-pads together)", ""]
    for r in rows:
        R.md.append(f"- {r['model']}: KC level with sibling rows removed from the input {fmt(r['kcdedup_input_auc'])}; KC level without siblings in scoring "
                    f"(P2-08) {fmt(r['kcmask_first_rows_only (P2-08)'])}; question level {fmt(r['question_level_late_mean'])}; {r['status']}")


# ================================================================================================ G5 / G5b: table-D gains
def que_keys(kit, ds, maxlen=200):
    """(uid per row, chunk offset per row, question ids per row) of test_sequences_quelevel.csv; and for test.csv rows:
    (uid per row, start of each learner's questions in pyKT's file-wide qidx). As kt26_significance.py."""
    import pandas as pd
    d = kit / "pykt-toolkit" / "data" / ds
    df = pd.read_csv(d / "test_sequences_quelevel.csv", usecols=["uid", "questions"])
    off = np.zeros(len(df), np.int64); seen = {}
    for i, u in enumerate(df["uid"].to_numpy()):
        off[i] = seen.get(u, 0); seen[u] = off[i] + maxlen
    Q = [np.array([int(x) for x in str(s).split(",")]) for s in df["questions"]]
    tu = pd.read_csv(d / "test.csv", usecols=["uid"])["uid"].to_numpy()
    tq = pd.read_csv(d / "test_quelevel.csv", usecols=["uid", "questions"])
    if not np.array_equal(tq["uid"].to_numpy(), tu):
        raise ValueError(f"{ds}: test.csv and test_quelevel.csv list the learners in different orders")
    lens = np.array([len(str(s).split(",")) for s in tq["questions"]], np.int64)
    start = np.r_[0, np.cumsum(lens)[:-1]]
    return df["uid"].to_numpy(), off, Q, tu, start


def unit_from_rows(row, pos, p, y, K):
    uidq, off, Q, _, _ = K
    q = np.array([Q[r][t] for r, t in zip(row, pos)], np.int64)
    return {"uid": uidq[row], "g": off[row] + pos, "q": q, "p": np.asarray(p, float), "y": np.asarray(y).astype(int)}


def unit_from_gz(path, K):
    import pandas as pd
    _, _, _, tu, start = K
    S2.OPENED.append(str(path))
    with gzip.open(path, "rt") as fh:
        df = pd.read_csv(fh, sep="\t", usecols=["orirow", "qidx", "questions", "late_trues", "late_mean"])
    o = df["orirow"].to_numpy()
    return {"uid": tu[o], "g": df["qidx"].to_numpy(np.int64) - start[o],
            "q": df["questions"].astype(str).str.split(",").str[0].astype(np.int64).to_numpy(),
            "p": df["late_mean"].to_numpy(float), "y": df["late_trues"].to_numpy(np.int64).astype(int)}


def ledger_g5(R):
    L = R.L
    for p in S2._iter(R.kit / "p2_results" / "rescore_r2" / "g5_que"):
        m = re.fullmatch(r"(assist2009|nips_task34|ednet)_(qikt|denoisekt)_f([0-4])_s(\d+)\.(npz|status\.json)", p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        if m.group(5) == "npz":
            L.add(m.group(1), m.group(2), "question_level_pred", "rescore_r2", int(m.group(3)), m.group(4), "p2_rescore_pred", p,
                  role="pred", status=L.rel(p.with_name(p.name[:-4] + ".status.json")))
    for s in (1, 2):
        c = R.kit / "results_seed" / f"s{s}_pykt_default" / "results.jsonl"
        if c.exists():
            L.containers.append({"path": L.rel(c), "what": f"G5 / G5b lines, seed {s} (keys read in full mode)"})
    L.expect("re-scored question-level predictions (QIKT, DenoiseKT seeds 1, 2)",
             [(ds, m_, "question_level_pred", "rescore_r2", f, s) for ds in DN_DS for m_ in ("qikt", "denoisekt") for f in FOLDS for s in (1, 2)])


def g5_arm_units(R, ds, model, K):
    """15 units of one arm: list of dicts (fold, seed, unit, recorded plain, recorded window, consistency)."""
    L = R.L; kit = R.kit; out, probs = [], []
    bl = [x for x in load_jsonl(kit / "baselines_cluster.jsonl") if x.get("dataset") == ds and x.get("model") == model and good_rec(x)
          and not " ".join(str(x.get("train_args") or "").split())] if model != "denoisekt" else []
    plain_key = "oriauclate_mean" if model in ("akt", "simplekt") else "testauc"
    win_key = "windowauclate_mean" if model in ("akt", "simplekt") else "window_testauc"
    seeds = ("A", 1, 2) if model == "denoisekt" else ("default", 1, 2)
    for f in FOLDS:
        for s in seeds:
            rec, pred = None, None
            if model == "denoisekt":
                lr, do = DN_CFG[ds]
                if s == "A":
                    rj = kit / "results_tune" / f"lr{lr}_do{do}" / f"{ds}_denoisekt_f{f}" / "results.jsonl"
                    rr = [x for x in (load_jsonl(rj) if rj.exists() else []) if good_rec(x) and x.get("fold") == f]
                    pred = kit / "ours_results" / "pykt_preds" / f"{ds}_denoisekt_f{f}__lr{lr}_do{do}.npy"
                else:
                    rj = kit / "results_seed" / f"s{s}_lr{lr}_do{do}" / "results.jsonl"
                    rr = [x for x in (load_jsonl(rj) if rj.exists() else []) if good_rec(x) and x.get("dataset") == ds
                          and x.get("model") == "denoisekt" and x.get("fold") == f]
                    pred = kit / "p2_results" / "rescore_r2" / "g5_que" / f"{ds}_denoisekt_f{f}_s{s}.npz"
            else:
                if s == "default":
                    rr = [x for x in bl if x.get("fold") == f]
                else:
                    rj = kit / "results_seed" / f"s{s}_pykt_default" / "results.jsonl"
                    rr = [x for x in (load_jsonl(rj) if rj.exists() else []) if good_rec(x) and x.get("dataset") == ds and x.get("model") == model
                          and x.get("fold") == f and targs(x.get("train_args")) == (s, None, None)]
                if model == "qikt":
                    pred = (kit / "ours_results" / "pykt_preds" / f"{ds}_qikt_f{f}.npy" if s == "default"
                            else kit / "p2_results" / "rescore_r2" / "g5_que" / f"{ds}_qikt_f{f}_s{s}.npz")
            if len(rr) != 1:
                vals = {(S2.num(x.get(plain_key)), S2.num(x.get(win_key))) for x in rr}
                if len(rr) > 1 and len(vals) == 1:
                    rr = rr[:1]                                                 # duplicates equal: first, noted
                    probs.append(f"f{f} s{s}: duplicate records equal, first used")
                else:
                    probs.append(f"f{f} s{s}: {'missing record' if not rr else 'duplicate records unresolved'}"); continue
            rec = rr[0]
            if model in ("akt", "simplekt"):
                gz = sorted(Path(rec.get("ckpt", "/nonexistent")).glob("*test_question_predictions.txt.gz"))
                if not gz:
                    probs.append(f"f{f} s{s}: no question-level prediction file"); continue
                u = unit_from_gz(gz[0], K)
            else:
                if not pred.exists():
                    probs.append(f"f{f} s{s}: no per-position predictions ({pred.name})"); continue
                if pred.suffix == ".npz":
                    stp = pred.with_name(pred.name[:-4] + ".status.json")
                    st = json.load(open(stp, encoding="utf-8")) if stp.exists() else {}
                    S2.OPENED.append(str(stp))
                    if not st.get("matched"):
                        probs.append(f"f{f} s{s}: re-scored file not matched"); continue
                    z = S2.nload(pred); u = unit_from_rows(z["row"].astype(np.int64), z["pos"].astype(np.int64), z["p"], z["y"], K)
                else:
                    a = S2.nload(pred); u = unit_from_rows(a[0].astype(np.int64), a[1].astype(np.int64), a[2], a[3], K)
            rp, rw = S2.num(rec.get(plain_key)), S2.num(rec.get(win_key))
            allauc = S2.AUCPrep(u["y"], u["p"]).auc()
            ok = rp is not None and abs(allauc - rp) <= 2e-4
            if not ok:
                probs.append(f"f{f} s{s}: per-position AUC differs from the recorded {plain_key} by {abs(allauc - rp) if rp is not None else 'n/a'}"); continue
            out.append({"fold": f, "seed": str(s), "unit": u, "plain": rp, "window": rw})
    return out, probs


def read_g5(R):
    A = R.A; rows, bands = [], []
    for ds in DN_DS:
        K = que_keys(R.kit, ds)
        uni = np.unique(np.concatenate([K[0], K[3]]))          # learners of test_sequences_quelevel.csv and test.csv
        arms = {}; prob = {}
        for m in ("denoisekt",) + DN_BASE:
            arms[m], prob[m] = g5_arm_units(R, ds, m, K)
        for b in DN_BASE:
            row = {"dataset": ds, "baseline": b, "n_denoisekt": len(arms["denoisekt"]), "n_baseline": len(arms[b]),
                   "problems": prob["denoisekt"] + prob[b], "published_gain": PAPER_DN_TAB[ds]["denoisekt"] - PAPER_DN_TAB[ds][b]}
            # window point estimate (recorded values, 15 + 15 runs)
            wd = [u["window"] for u in arms["denoisekt"]]; wb = [u["window"] for u in arms[b]]
            row["window_gain_point"] = (float(np.mean(wd)) - float(np.mean(wb))) if (len(wd) == 15 and len(wb) == 15 and None not in wd + wb) else None
            if len(arms["denoisekt"]) != 15 or len(arms[b]) != 15:
                row.update(verdict=LAB["incomplete"]); rows.append(row); continue
            units = arms["denoisekt"] + arms[b]
            kk = lambda u: (lidx_of(uni, u["unit"]["uid"]).astype(np.int64) * 10_000_000 + u["unit"]["g"].astype(np.int64))
            common = kk(units[0])
            for u in units[1:]:
                common = np.intersect1d(common, kk(u))
            ref = None; qbad = ybad = 0
            for u in units:
                k = kk(u); o = np.argsort(k)
                if len(np.unique(k)) != len(k):
                    raise ValueError(f"{ds} {b}: duplicate (uid, question index) inside one model")
                idx = o[np.searchsorted(k, common, sorter=o)]
                u["q_c"], u["y_c"], u["p_c"], u["uid_c"] = u["unit"]["q"][idx], u["unit"]["y"][idx], u["unit"]["p"][idx], u["unit"]["uid"][idx]
                if ref is None:
                    ref = u
                else:
                    qbad = max(qbad, int((u["q_c"] != ref["q_c"]).sum())); ybad = max(ybad, int((u["y_c"] != ref["y_c"]).sum()))
            if qbad > 0.001 * len(common) or ybad > 0.005 * len(common):
                raise ValueError(f"{ds} {b}: alignment stops: {qbad} positions with another question, {ybad} with another label, of {len(common)}")
            keep = np.ones(len(common), bool)
            for u in units:
                keep &= (u["q_c"] == ref["q_c"]) & (u["y_c"] == ref["y_c"])
            li = lidx_of(uni, ref["uid_c"][keep])
            for u in units:
                u["prep"] = prep(u["y_c"][keep], u["p_c"][keep], li)
            row["positions"] = {"common": int(keep.sum()), "dropped_question_or_label": int((~keep).sum()),
                                "per_model_min_max": [int(min(len(u["unit"]["y"]) for u in units)), int(max(len(u["unit"]["y"]) for u in units))]}
            bt = boot_fold([dict(fold=u["fold"], prep=u["prep"]) for u in arms["denoisekt"]], [dict(fold=u["fold"], prep=u["prep"]) for u in arms[b]],
                           len(uni), A.B, R.rng(f"tabD|{ds}"))
            row["boot_plain"] = bt
            sign = 1 if row["published_gain"] >= 0 else -1
            row["verdict"] = ci_label(bt["ci"], sign)
            row["DiD_plain (published gain - our gain)"] = {"d": row["published_gain"] - bt["d"],
                                                            "ci": [row["published_gain"] - bt["ci"][1], row["published_gain"] - bt["ci"][0]]}
            row["DiD_window_point"] = (row["published_gain"] - row["window_gain_point"]) if row["window_gain_point"] is not None else None
            rows.append(row)
        for b in DN_BASE:                                   # S10: baseline bands and environment shift (described)
            for name in ("plain", "window"):
                tab = {}
                for u in arms[b]:
                    if u[name] is not None:
                        tab.setdefault(u["fold"], []).append(u[name])
                n_, mu, sd = tab_stats(tab)
                ok = band(PAPER_DN_TAB[ds][b], mu, sd, n_)
                bands.append({"dataset": ds, "baseline": b, "metric": name, "n": n_, "mean": mu, "seed_sd": sd, "published": PAPER_DN_TAB[ds][b],
                              "band": None if ok is None else LAB["within" if ok else "outside"],
                              "env_shift (ours - published, described)": (mu - PAPER_DN_TAB[ds][b]) if mu is not None else None})
    holm_into(rows, "boot_plain")
    R.res["tables"]["tabD_gains"] = rows
    R.res["tables"]["holm_family"] = "9 tests: {QIKT, AKT, simpleKT} x {AS2009, NIPS34, EdNet} (R1-G5-3)"
    R.res["tables"]["S10_baseline_bands (described)"] = bands
    R.md += ["", "## Table D gains (R1-G5-3; addendum 1c 7.7: plain question-level AUC for intervals, window as point estimates)", ""]
    for r in rows:
        b = r.get("boot_plain")
        R.md.append(f"- {r['dataset']} DenoiseKT - {r['baseline']}: published {fmt(r['published_gain'])}; "
                    + (f"ours (plain) {fmt(b['d'])} [{fmt(b['ci'][0])}, {fmt(b['ci'][1])}], Holm p {r['p_holm']:.4g} -> {r['verdict']}; "
                       f"window point {fmt(r['window_gain_point'])}; DiD plain {fmt(r['DiD_plain (published gain - our gain)']['d'])}; "
                       f"{r['positions']['common']} common positions" if b else f"{r['verdict']} ({r['n_denoisekt']}/{r['n_baseline']} runs; {r['problems'][:6]})"))
    for x in bands:
        R.md.append(f"- S10 {x['dataset']} {x['baseline']} [{x['metric']}]: ours {fmt(x['mean'])} ({x['n']} runs, seed SD {fmt(x['seed_sd'], nd=3)}); "
                    f"published {fmt(x['published'])} -> {x['band']}; shift {fmt(x['env_shift (ours - published, described)'])}")


# ================================================================================================ P2M7: D and B
def p2m7_stats(R, label, runs_by_ds):
    rows = []
    for ds in DN_DS:
        cells = runs_by_ds.get(ds, {})
        row = {"dataset": ds, "paper": S2.PAPER_DN[ds], "n": len(cells)}
        for name, key in (("plain", "testauc"), ("window", "window_testauc")):
            tab = {}
            for (f, s), rec in cells.items():
                if S2.num(rec.get(key)) is not None:
                    tab.setdefault(f, []).append(float(rec[key]))
            n_, mu, sd = tab_stats(tab)
            ok = band(S2.PAPER_DN[ds], mu, sd, n_)
            row[name] = {"n": n_, "mean": mu, "seed_sd": sd, "paper_minus_mean": (S2.PAPER_DN[ds] - mu) if mu is not None else None,
                         "in_sd": ((S2.PAPER_DN[ds] - mu) / sd) if (mu is not None and sd) else None,
                         "within_2sd": LAB["incomplete"] if ok is None else LAB["within" if ok else "outside"]}
        row["primary"] = "window (R1-G5-1)"
        rows.append(row)
    R.res["tables"][label] = rows
    R.md += ["", f"## {label} (R1-P2M7-R1/R2: only 'paper value within / outside our mean +- 2 seed SD'; primary window)", ""]
    for r in rows:
        R.md.append(f"- {r['dataset']}: " + "; ".join(f"{nm} {fmt(r[nm]['mean'])} ({r[nm]['n']} runs, seed SD {fmt(r[nm]['seed_sd'], nd=3)}), paper "
                                                       f"{fmt(r['paper'])} -> {r[nm]['within_2sd']}" for nm in ("window", "plain")))


def ledger_p2m7d(R):
    L = R.L
    for g in S2._iter(R.kit / "results_p2m7"):
        if not g.name.startswith("D_s"):
            if not g.name.startswith(("B_s", "smoke_")):
                L.unrecognised.append(L.rel(g))
            continue
        m = re.fullmatch(r"D_s(rel|1|2)", g.name)
        if not m:
            L.unrecognised.append(L.rel(g)); continue
        for d in S2._iter(g):
            mm = re.fullmatch(r"(assist2009|nips_task34|ednet)_denoisekt_f([0-4])", d.name)
            if not mm or not (d / "results.jsonl").exists():
                L.unrecognised.append(L.rel(d)); continue
            L.add(mm.group(1), "denoisekt", "official", "released_2499805", int(mm.group(2)), m.group(1), "p2m7 D", d / "results.jsonl")
    L.expect("D (released configuration), 3 datasets x 5 folds x seeds rel, 1, 2",
             [(ds, "denoisekt", "official", "released_2499805", f, s) for ds in DN_DS for f in FOLDS for s in ("rel", "1", "2")])


def read_p2m7d(R):
    L = R.L; cfg = json.load(open(HERE / "p2m7_released_cfg.json", encoding="utf-8"))
    runs, probs = {}, []
    for r in L.rows:
        recs = [x for x in load_jsonl(L.kit / r["path"]) if good_rec(x) and x.get("dataset") == r["dataset"] and x.get("model") == "denoisekt"
                and x.get("fold") == int(r["fold"])]
        if len(recs) != 1:
            probs.append(f"{r['dataset']} f{r['fold']} s{r['seed']}: {'no finished record' if not recs else 'duplicate records'}"); continue
        rec = recs[0]
        c = cfg["configs"][r["dataset"]][str(r["fold"])]
        want_seed = c["seed"] if r["seed"] == "rel" else int(r["seed"])
        s_, _, _ = targs(rec.get("train_args"))
        ck = Path(rec.get("ckpt", "/nonexistent")) / "config.json"
        bs = None
        if ck.exists():
            S2.OPENED.append(str(ck)); bs = (json.load(open(ck, encoding="utf-8")).get("train_config") or {}).get("batch_size")
        if s_ != want_seed or bs != 64:
            probs.append(f"{r['dataset']} f{r['fold']} s{r['seed']}: seed {s_} (want {want_seed}) / batch_size {bs} (must be 64): run counted as an error")
            continue
        runs.setdefault(r["dataset"], {})[(int(r["fold"]), r["seed"])] = rec
    p2m7_stats(R, "D_released_configuration", runs)
    if probs:
        R.note(f"D problems: {probs[:10]}")


def ledger_p2m7b(R):
    L = R.L
    p = R.kit / "p2_results" / "p2m7" / "B_selection.json"
    if p.exists():
        L.containers.append({"path": L.rel(p), "what": "B selection (configuration and run locations; no metric)"})
    else:
        L.notes.append("B_selection.json missing: B cannot be read")
    v = R.kit / "p2_results" / "p2m7" / "B_selection_validauc.json"
    if v.exists():
        L.void.append(L.rel(v) + "  (sealed validation AUCs: audit only, never opened here)")


def read_p2m7b(R):
    L = R.L; p = R.kit / "p2_results" / "p2m7" / "B_selection.json"
    if not p.exists():
        R.note("B_selection.json missing"); return
    sel = S2.jload(p)
    runs, probs, sels = {}, [], {}
    for ds in DN_DS:
        x = sel["datasets"].get(ds)
        if not x:
            probs.append(f"{ds}: not in the selection"); continue
        lr, do = float(x["lr"]), float(x["dropout"]); sels[ds] = x["selected"]
        for sk, folds in x["runs"].items():
            seed = 3407 if sk == "s3407" else int(sk[1:])
            for f, loc in folds.items():
                f = int(f); path = R.kit / loc
                rj = path if path.name == "results.jsonl" else path / "results.jsonl"
                recs = [r for r in (load_jsonl(rj) if rj.exists() else []) if good_rec(r) and r.get("dataset") == ds and r.get("model") == "denoisekt"
                        and r.get("fold") == f]
                if len(recs) > 1:                                             # registered duplicate rule (4.3)
                    v0 = [(S2.num(r.get("testauc")), S2.num(r.get("window_testauc"))) for r in recs]
                    if all(a is not None and b is not None and abs(a - v0[0][0]) <= 1e-4 and abs(b - v0[0][1]) <= 1e-4 for a, b in v0):
                        probs.append(f"{ds} f{f} {sk}: {len(recs)} equal records in {loc}, first used"); recs = recs[:1]
                    else:
                        probs.append(f"{ds} f{f} {sk}: duplicate records unresolved in {loc}"); continue
                if len(recs) != 1:
                    probs.append(f"{ds} f{f} {sk}: no finished record in {loc}"); continue
                s_, lr_, do_ = targs(recs[0].get("train_args"))
                s_ = 3407 if s_ is None else s_; lr_ = 1e-3 if lr_ is None else lr_; do_ = 0.1 if do_ is None else do_
                if (s_, round(lr_, 12), round(do_, 12)) != (seed, round(lr, 12), round(do, 12)) or recs[0].get("set_param"):
                    probs.append(f"{ds} f{f} {sk}: train_args {recs[0].get('train_args')!r} do not match {x['selected']} seed {seed}"); continue
                runs.setdefault(ds, {})[(f, sk)] = recs[0]
                L.add(ds, "denoisekt", "official", f"paper_grid_{x['selected']}", f, sk, "p2m7 B", rj, role="main")
    L.expect("B (paper-grid reselection), 15 runs per dataset", [(ds, "denoisekt", "official", f"paper_grid_{sels.get(ds, '?')}", f, s)
                                                                 for ds in DN_DS for f in FOLDS for s in ("s3407", "s1", "s2")])
    R.res["tables"]["B_selected"] = sels
    p2m7_stats(R, "B_paper_grid_reselection", runs)
    if probs:
        R.note(f"B problems: {probs[:10]}")


# ================================================================================================ main
GROUPS = {
    "g1r": (lambda R: ledger_keen(R, "g1r"), lambda R: read_keen(R, "g1r")),
    "g1p": (lambda R: ledger_keen(R, "g1p"), lambda R: read_keen(R, "g1p")),
    "cl0": (ledger_cl0, lambda R: read_cl0(R)),
    "keen_akt": (ledger_keen_akt, read_keen_akt),
    "g2": (lambda R: ledger_finer_own(R, "g2"), lambda R: read_finer_own(R, "g2")),
    "g2b": (lambda R: ledger_finer_own(R, "g2b"), lambda R: read_finer_own(R, "g2b")),
    "g3": (ledger_g3, read_g3),
    "g4": (ledger_g4, read_g4),
    "g4cl": (ledger_g4cl, read_g4cl),
    "kcdedup": (ledger_kcdedup, read_kcdedup),
    "g5": (ledger_g5, read_g5),
    "p2m7d": (ledger_p2m7d, read_p2m7d),
    "p2m7b": (ledger_p2m7b, read_p2m7b),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(GROUPS))
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--names_only", action="store_true")
    ap.add_argument("--allow_s2_md5", default="", help="tests only: accept another p2_stats2.py MD5")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    got = md5_lf(Path(S2.__file__))
    if got != S2_MD5 and got != A.allow_s2_md5:
        print(f"p2_stats2.py MD5 {got} is not the frozen {S2_MD5}: refusing to run", flush=True)
        return 4
    S2.OPENED.clear()
    R = Run(A, A.group)
    led, read = GROUPS[A.group]
    led(R)
    names = write_ledger(R, "ledger_names")
    print(f"[{A.group}] names-only ledger: {len(R.L.rows)} rows; unrecognised {len(R.L.unrecognised)}; missing groups {len(names['missing'])}; "
          f"duplicate keys by name {len(names['duplicates_by_name'])}; result files opened so far {len(S2.OPENED)}", flush=True)
    if A.names_only:
        return 0
    if R.L.unrecognised:
        print(f"[{A.group}] STOP: {len(R.L.unrecognised)} unrecognised name(s); no result file opened (addendum 1c 7.1)", flush=True)
        return 3
    read(R)
    R.res["p2_stats2_md5"] = got; R.res["p2_stats3_md5"] = md5_lf(Path(__file__))
    finish(R)
    return 0


if __name__ == "__main__":
    sys.exit(main())
