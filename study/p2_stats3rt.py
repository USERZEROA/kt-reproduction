"""This study, addendum 1f part 5 (1F-RT-7..12): the reading code of the KeenKT-vs-AKT retune, a descriptive robustness
row (sensitivity analysis) printed beside the registered KeenKT-vs-AKT verdict (addendum 1c R2-AKT-4), which it never
replaces. It imports the frozen p2_stats3 (48fadda58fb6adddc85c9c6b8557212b) and p2_stats2
(d65080d936eea43ba5b7811d4d2174fe), refuses to run when either is another file, and uses their ledger, alignment,
weighted AUC, learner bootstrap (boot_fold, the estimator of R2-AKT-3 / R2-0-4) and Holm unchanged.
  python -I study/p2_stats3rt.py --names_only      ledger from file names only (opens no result file)
  python -I study/p2_stats3rt.py                   the one reading (B = 2000, seed 2027)
Arms (AS2009, AS2015; KC level; test_sequences.csv fold -1, smasks positions):
  RK  retuned repaired KeenKT: p2_results/keenkt_retune/keen, kt16d --preset released --variants causal --zeropad_fix,
      tag _rt, at the (setting, lr) of p2_results/keenkt_retune/rt_selection.txt; 5 folds x seeds {42, 1, 2}
  RA  lr-retuned AKT: p2_results/keenkt_retune/akt_kc/<ds>_akt_f<f>_s<s>.{npz,status.json} (p2_rescore_pred_rt.py,
      --src rt:rtakt_<ds>_s<s>_lr<selected lr>); 5 folds x seeds {3407, 1, 2} (the registered AKT seeds). When stage 1
      selected lr 1e-4, the cells that p2_results/keenkt_retune/akt_reuse_<ds>.json marks reuse = true (1F-RT-5a) are
      the registered re-scored files (p2_results/rescore_r2/akt_kc), the others are new; the count of reused cells is
      reported (with all 15 reused, RA = DA and RK - RA = RK - DA).
  GK  registered repaired KeenKT (G1R causal at its selected lr) and DA registered pyKT-default AKT (seeds 3407, 1, 2):
      the files the registered keen_akt reading used, through the frozen ledger_keen_akt / keen_cells
Rows per dataset (all on the positions common to every model of the four arms; learner weights shared by both arms):
  RT     RK - RA, substream "RT|<ds>": the robustness row. Label from the unadjusted 95% interval as R2-AKT-4 item 2:
         lower > 0 "重调后高于 AKT", contains 0 "重调后与 AKT 未区分", upper < 0 "重调后仍低于 AKT". Holm over the two RT
         tests {AS2009, AS2015}, a family of its own (apart from the registered 4-test keen_akt family, table D's 9, and
         the G1R / G1P / G1X families); a dataset that cannot be read keeps its place with p = 1.
  RT_KD  RK - DA and RT_GA  GK - RA: which arm's retune moves the gap; descriptive, unadjusted intervals, no label,
         no Holm. RT, RT_KD and RT_GA share one substream "RT|<ds>", i.e. the same learner weights (R2-0-4: one set of
         weights for every test of one table and dataset).
  SC     1E-AC-6 on the RT row (described): the 9 seed combinations (one seed per arm across the 5 folds), min / max.
  REG    the registered row, copied from p2_results/p2_stats3/keen_akt/result.json (never recomputed into a new
         verdict), and a consistency recomputation of GK - DA with the registered substream "KAKT|<ds>" on the common
         positions (equal to the registered value when the positions are the same).
Opening gate: a dataset is read when RK has its 15 selected keys (each present once, or registered as diverged in
p2_results/keenkt_retune/diverged.json "cells", R2-G1-9 rules, every fold >= 2 converged seeds) and RA has its 15 matched
re-scored files; otherwise none of the retune files of that dataset is opened and its row is "未完成".
KeenKT runs at an unselected (setting, lr) are never opened (role "unselected"); the AKT run folders (results.jsonl)
are read only by the selection script.
Sentences (1F-RT-10): per dataset one pre-specified sentence for the RT label, and one headline sentence generated from
the registered label and the RT label together. No label of this reading enters any count of the abstract.
Output: p2_results/p2_stats3rt/keen_akt_rt/{ledger_names.*, ledger.json, result.json, result.md}.
"""
import argparse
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
import p2_stats3 as S3  # noqa: E402

S2_MD5, S3_MD5 = "d65080d936eea43ba5b7811d4d2174fe", "48fadda58fb6adddc85c9c6b8557212b"
GROUP = "keen_akt_rt"
RD = "keenkt_retune"
DS = S3.KEEN_DS
SEEDS = S3.KEEN_SEEDS                                   # retuned KeenKT: 42, 1, 2 (as G1R)
ARM_SEEDS = {"keen": tuple(SEEDS), "akt": (3407, 1, 2)}  # lr-retuned AKT: the registered AKT seeds (R2-AKT-1; coordinator 12-13)
KCFG = {"rel": {}, "reg": {"dropout": 0.3, "d_model": 128, "d_ff": 256}}
OVR_TAG = {("_ovr" + hashlib.md5(json.dumps(o, sort_keys=True).encode()).hexdigest()[:6]) if o else "": c for c, o in KCFG.items()}
RX_RK = re.compile(r"keenkt16d_(assist2009|assist2015)_f([0-4])_s(\d+)_released(_ovr[0-9a-f]{6})?_inclusive_zp_lr([0-9.e-]+)_causal_rt"
                   r"(\.json|_pred\.npz)")
RX_RA = re.compile(r"(assist2009|assist2015)_akt_f([0-4])_s(\d+)\.(npz|status\.json)")
TOP_OK = {"keen", "akt", "akt_kc", "rt_selection.json", "rt_selection.txt", "diverged.json", "akt_reuse_assist2009.json",
          "akt_reuse_assist2015.json"}
LAB_RT = {"above": "重调后高于 AKT", "ns": "重调后与 AKT 未区分", "below": "重调后仍低于 AKT", "incomplete": "未完成"}
DSN = {"assist2009": "ASSIST2009", "assist2015": "ASSIST2015"}
SENT_RT = {
    "below": "After a symmetric, validation-only retune of both arms (six configurations each, selected on validation fold 0), the repaired KeenKT "
             "still scores below AKT on {ds} ({d} AUC points, 95% CI [{lo}, {hi}]).",
    "ns": "After a symmetric, validation-only retune of both arms, the repaired KeenKT and AKT are not distinguishable on {ds} "
          "({d} AUC points, 95% CI [{lo}, {hi}]).",
    "above": "After a symmetric, validation-only retune of both arms, the repaired KeenKT scores above AKT on {ds} "
             "({d} AUC points, 95% CI [{lo}, {hi}]).",
    "incomplete": "The symmetric retune on {ds} is incomplete; only the registered comparison is reported.",
}
SENT_HEAD = {
    "below": "With the gate and first-row fix and lr reselected per arm, KeenKT scores below pyKT-default AKT on {ds} "
             "({rd} [{rlo}, {rhi}]); the gap stays negative after a symmetric validation-only retune of both arms ({d} [{lo}, {hi}]).",
    "ns": "With the gate and first-row fix and lr reselected per arm, KeenKT scores below pyKT-default AKT on {ds} "
          "({rd} [{rlo}, {rhi}]); after a symmetric validation-only retune of both arms the difference is not distinguishable "
          "from zero ({d} [{lo}, {hi}]), so the ordering depends on the tuning budget.",
    "above": "With the gate and first-row fix and lr reselected per arm, KeenKT scores below pyKT-default AKT on {ds} "
             "({rd} [{rlo}, {rhi}]); after a symmetric validation-only retune of both arms the repaired KeenKT scores above "
             "AKT ({d} [{lo}, {hi}]), so the ordering reverses under tuning and we report both rows.",
    "incomplete": "With the gate and first-row fix and lr reselected per arm, KeenKT scores below pyKT-default AKT on {ds} "
                  "({rd} [{rlo}, {rhi}]); the symmetric retune is incomplete.",
    "other": "Registered comparison on {ds}: {reg_label} ({rd} [{rlo}, {rhi}]); symmetric retune: {rt_label} ({d} [{lo}, {hi}]).",
}
BANNED = ("fully causal", "entirely due to", "all of the advantage", "全部来自", "under the same budget")
fmt = lambda x: "–" if x is None else f"{x * 100:+.2f}"


def md5_lf(p):
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


def rt_key(ci):
    if ci is None or ci[0] is None or not np.isfinite(ci[0]) or not np.isfinite(ci[1]):
        return "incomplete"
    return "above" if ci[0] > 0 else ("below" if ci[1] < 0 else "ns")


def read_sel(R):
    """rt_selection.txt: '<ds> keen <setting> <lr>' / '<ds> akt - <lr>' (configurations only, no metric)."""
    p = R.kit / "p2_results" / RD / "rt_selection.txt"
    sel = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ds, arm, c, lr = line.split()
                sel[(ds, arm)] = (c, lr)
    return sel


def load_div(R):
    """p2_results/keenkt_retune/diverged.json "cells": stage-2 cells that diverged twice (R2-G1-9 items 1-2), each with
    arm keen|akt, dataset, fold, seed and exactly two attempts with task and signature. No metric; read in names-only mode."""
    L = R.L; L.rt_div = set()
    p = R.kit / "p2_results" / RD / "diverged.json"
    if not p.exists():
        return
    try:
        doc = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        L.notes.append("retune diverged.json unreadable: ignored"); return
    for e in (doc.get("cells") or []) if isinstance(doc, dict) else []:
        try:
            k = (e["arm"], e["dataset"], int(e["fold"]), int(e["seed"])); att = e.get("attempts") or []
            ok = (k[0] in ("keen", "akt") and k[1] in DS and k[2] in S3.FOLDS and k[3] in ARM_SEEDS.get(k[0], ()) and len(att) == 2
                  and all(isinstance(a, dict) and a.get("task") and a.get("signature") for a in att))
        except (KeyError, TypeError, ValueError, AttributeError):
            ok = False
        if ok:
            L.rt_div.add(k)
        else:
            L.notes.append(f"retune diverged.json entry not accepted: {json.dumps(e, ensure_ascii=False)[:200]}")


def ledger(R):
    S3.ledger_keen_akt(R)                                  # registered arms (G1R files and default-AKT re-scored files), names only
    L = R.L; D = R.kit / "p2_results" / RD
    sel = read_sel(R); L.rt_sel = sel
    load_div(R)
    for p in S2._iter(D):
        if p.name not in TOP_OK:
            L.unrecognised.append(L.rel(p))
        elif p.name == "akt":
            L.containers.append({"path": L.rel(p), "what": "AKT run folders (results.jsonl, logs, checkpoints' records): read by the selection script only"})
        elif p.is_file():
            L.containers.append({"path": L.rel(p), "what": "selection (configurations; the json also holds the fold-0 validation AUC) / divergence register"})
    npzs, jsons = {}, {}
    for p in S2._iter(D / "keen"):
        m = RX_RK.fullmatch(p.name)
        if not m or (m.group(4) or "") not in OVR_TAG:
            L.unrecognised.append(L.rel(p)); continue
        stem = p.name[: -len(m.group(6))]
        (npzs if m.group(6) == "_pred.npz" else jsons)[stem] = (p, m)
    for stem, (p, m) in sorted(jsons.items()):
        ds, f, s, c, lr = m.group(1), int(m.group(2)), int(m.group(3)), OVR_TAG[m.group(4) or ""], m.group(5)
        role = "main" if sel.get((ds, "keen")) == (c, lr) else "unselected"
        L.add(ds, "keenkt_rt", "causal_zp", f"rt_{c}_lr{lr}", f, s, "kt16d released (retune)", p, role=role,
              pred=(L.rel(npzs[stem][0]) if stem in npzs else None))
    for stem in sorted(set(npzs) - set(jsons)):
        L.unrecognised.append(L.rel(npzs[stem][0]) + "  (prediction file without its result JSON)")
    for p in S2._iter(D / "akt_kc"):
        m = RX_RA.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        if m.group(4) == "npz":
            L.add(m.group(1), "akt_rt", "kc_level", "rt_selected_lr", int(m.group(2)), m.group(3), "p2_rescore_pred_rt", p,
                  status=L.rel(p.with_name(p.name[:-4] + ".status.json")))
    R.gate = {}; L.rt_reuse = {}
    for ds in DS:
        why = []
        if (ds, "keen") not in sel or (ds, "akt") not in sel:
            why.append("no selection")
        else:
            c, lr = sel[(ds, "keen")]; alr = sel[(ds, "akt")][1]
            reuse = set()
            if alr == "0.0001":                      # 1F-RT-5a: registered AKT runs reused where the three conditions hold
                rp_ = D / f"akt_reuse_{ds}.json"
                if not rp_.exists():
                    why.append("selected AKT lr 1e-4 but no reuse check file")
                else:
                    try:
                        doc = json.load(open(rp_, encoding="utf-8"))
                        reuse = {(int(x["fold"]), int(x["seed"])) for x in doc["cells"] if x.get("reuse")}
                    except (OSError, ValueError, KeyError, TypeError):
                        why.append("reuse check file unreadable")
            L.rt_reuse[ds] = reuse
            L.expect(f"retuned KeenKT {ds} (selected {c} lr {lr}, 3 seeds x 5 folds; registered divergences excluded)",
                     [(ds, "keenkt_rt", "causal_zp", f"rt_{c}_lr{lr}", f, s) for f in S3.FOLDS for s in ARM_SEEDS["keen"] if ("keen", ds, f, s) not in L.rt_div])
            L.expect(f"lr-retuned AKT {ds} (lr {alr}; re-scored, seeds 3407/1/2 x 5 folds; reused registered cells and registered divergences excluded)",
                     [(ds, "akt_rt", "kc_level", "rt_selected_lr", f, s) for f in S3.FOLDS for s in ARM_SEEDS["akt"]
                      if ("akt", ds, f, s) not in L.rt_div and (f, s) not in reuse])
            for arm in ("keen", "akt"):
                for f in S3.FOLDS:
                    for s in ARM_SEEDS[arm]:
                        if arm == "keen":
                            n = len(L.find(dataset=ds, model="keenkt_rt", budget=f"rt_{c}_lr{lr}", fold=f, seed=s))
                        else:
                            n = len(L.find(dataset=ds, model="akt_rt", fold=f, seed=s))
                            if (f, s) in reuse:
                                if n:
                                    why.append(f"akt f{f} s{s}: marked as reused but a retune file exists")
                                elif len(L.find(dataset=ds, model="akt", version="kc_level", fold=f, seed=s)) != 1:
                                    why.append(f"akt f{f} s{s}: reused registered file missing")
                                continue
                        if (arm, ds, f, s) in L.rt_div:
                            if n:
                                why.append(f"{arm} f{f} s{s}: registered as diverged but a file exists")
                        elif n != 1:
                            why.append(f"{arm} f{f} s{s}: {'missing' if n == 0 else 'duplicate'}")
                for f in S3.FOLDS:
                    if sum(1 for s in ARM_SEEDS[arm] if (arm, ds, f, s) not in L.rt_div) < 2:
                        why.append(f"{arm} fold {f}: fewer than 2 converged seeds")
        R.gate[ds] = why
    L.notes.append("opening gate (1F-RT-8): " + json.dumps({ds: ("open" if not w else f"closed: {w[:4]}") for ds, w in R.gate.items()},
                                                           ensure_ascii=False))


def check_rk(d, ds, f, s, c, lr):
    pr = []
    if d.get("script") != "kt16d_keenkt.py" or d.get("preset") != "released":
        pr.append("script / preset")
    if d.get("dataset") != ds or int(d.get("fold", -1)) != f or int(d.get("seed", -1)) != s:
        pr.append("dataset/fold/seed")
    if S2.num(d.get("lr")) is None or abs(float(d["lr"]) - float(lr)) > 1e-12:
        pr.append(f"lr {d.get('lr')}")
    if d.get("keenkt_py_md5") != S3.KEENKT_PY_MD5:
        pr.append("KeenKT.py MD5")
    if (d.get("overrides") or {}) != KCFG[c]:
        pr.append(f"overrides {d.get('overrides')}")
    if not d.get("zeropad_fix_causal") or d.get("se_mode") != "inclusive":
        pr.append("zero_pad / se_mode")
    if d.get("no_test") or d.get("max_steps") or d.get("eval_rows"):
        pr.append("smoke settings")
    blk = d.get("causal_se")
    if not isinstance(blk, dict) or "A_test_auc" not in blk or "valid_auc" not in blk:
        pr.append("causal block or keys missing")
    return pr


def seed_range(a1, a2):
    """1E-AC-6 applied to the RT row (described): each arm fixed to one seed across the five folds, the within-fold
    difference averaged over the folds; one value per seed combination (9 when no cell diverged; a combination missing a
    fold is left out and counted). The mean of the 9 values is the RT point estimate."""
    vals = []
    for s1 in sorted({u["seed"] for u in a1}):
        for s2 in sorted({u["seed"] for u in a2}):
            d = []
            for f in S3.FOLDS:
                x = [u["prep"].auc() for u in a1 if u["fold"] == f and str(u["seed"]) == str(s1)]
                y = [u["prep"].auc() for u in a2 if u["fold"] == f and str(u["seed"]) == str(s2)]
                if x and y:
                    d.append(x[0] - y[0])
            if len(d) == len(S3.FOLDS):
                vals.append(float(np.mean(d)))
    return {"n_combinations": len(vals), "min": min(vals) if vals else None, "max": max(vals) if vals else None,
            "crosses_0": bool(vals) and min(vals) < 0 < max(vals)}


def arms_of(R, ds):
    """the four arms' models (row, pos, y, p) and the problems; registered arms through the frozen code."""
    L = R.L; probs = []
    cells, pv, dv = S3.keen_cells(R, "g1r", ds, L.sel)
    arms = {"RK": [], "RA": [], "GK": [], "DA": []}
    if not S3.keen_valid(cells["causal_zp"], pv["causal_zp"], dv["causal_zp"]):
        probs.append(f"registered KeenKT grid not usable: {pv['causal_zp'][:3]}")
    for (f, s), (_, pred, _) in sorted(cells["causal_zp"].items()):
        if pred:
            z = S2.nload(L.kit / pred)
            arms["GK"].append({"fold": f, "seed": s, "row": z["A_causal__row"].astype(np.int64), "pos": z["A_causal__pos"].astype(np.int64),
                               "y": z["A_causal__y"].astype(int), "p": z["A_causal__p"].astype(float)})
    for f in S3.FOLDS:
        for s in S3.AKT_SEEDS:
            rs = L.find(dataset=ds, model="akt", version="kc_level", fold=f, seed=s)
            if len(rs) != 1:
                probs.append(f"default AKT f{f} s{s}: missing or duplicate"); continue
            st = json.load(open(L.kit / rs[0]["status"], encoding="utf-8")) if (L.kit / rs[0]["status"]).exists() else {}
            S2.OPENED.append(str(L.kit / rs[0]["status"]))
            if not st.get("matched") or st.get("level") != "kc":
                probs.append(f"default AKT f{f} s{s}: status not matched"); continue
            z = S2.nload(L.kit / rs[0]["path"])
            arms["DA"].append({"fold": f, "seed": s, "row": z["row"].astype(np.int64), "pos": z["pos"].astype(np.int64),
                               "y": z["y"].astype(int), "p": z["p"].astype(float)})
    c, lr = L.rt_sel[(ds, "keen")]; alr = L.rt_sel[(ds, "akt")][1]
    for f in S3.FOLDS:
        for s in ARM_SEEDS["keen"]:
            if ("keen", ds, f, s) not in L.rt_div:
                rs = L.find(dataset=ds, model="keenkt_rt", budget=f"rt_{c}_lr{lr}", fold=f, seed=s)
                d = S2.jload(L.kit / rs[0]["path"])
                cp = check_rk(d, ds, f, s, c, lr)
                if cp or not rs[0].get("pred"):
                    probs.append(f"retuned KeenKT f{f} s{s}: {cp or 'no prediction file'}")
                else:
                    z = S2.nload(L.kit / rs[0]["pred"])
                    arms["RK"].append({"fold": f, "seed": s, "row": z["A_causal__row"].astype(np.int64), "pos": z["A_causal__pos"].astype(np.int64),
                                       "y": z["A_causal__y"].astype(int), "p": z["A_causal__p"].astype(float)})
    for f in S3.FOLDS:
        for s in ARM_SEEDS["akt"]:
            if ("akt", ds, f, s) in L.rt_div:
                continue
            reused = (f, s) in L.rt_reuse.get(ds, set())
            rs = L.find(dataset=ds, model="akt", version="kc_level", fold=f, seed=s) if reused else L.find(dataset=ds, model="akt_rt", fold=f, seed=s)
            sp = L.kit / rs[0]["status"]
            st = json.load(open(sp, encoding="utf-8")) if sp.exists() else {}
            S2.OPENED.append(str(sp))
            want_src = None if reused else f"rt:rtakt_{ds}_s{s}_lr{alr}"
            if not st.get("matched") or st.get("level") != "kc" or st.get("dataset") != ds or int(st.get("fold", -1)) != f \
                    or str(st.get("seed")) != str(s) or (want_src is not None and st.get("src") != want_src):
                probs.append(f"{'reused registered' if reused else 'retuned'} AKT f{f} s{s}: status not matched / wrong key"
                             + ("" if reused else f" / source is not {want_src}")); continue
            z = S2.nload(L.kit / rs[0]["path"])
            arms["RA"].append({"fold": f, "seed": s, "reused": reused, "row": z["row"].astype(np.int64), "pos": z["pos"].astype(np.int64),
                               "y": z["y"].astype(int), "p": z["p"].astype(float)})
    return arms, probs


def read(R):
    L = R.L; A = R.A
    regp = R.kit / "p2_results" / "p2_stats3" / "keen_akt" / "result.json"
    if not regp.exists():
        R.note("STOP: the registered keen_akt reading (p2_stats3 --group keen_akt) has no result.json; the retune row is printed "
               "only beside the registered row"); return
    reg = {r["dataset"]: r for r in S2.jload(regp)["tables"]["keen_vs_akt"]}
    out = []
    for ds in DS:
        rg = reg.get(ds, {}); bc = rg.get("boot_causal_minus_akt") or {}
        row = {"dataset": ds, "registered": {"verdict_causal": rg.get("verdict_causal"), "d": bc.get("d"), "ci": bc.get("ci"),
                                             "p_holm": rg.get("p_holm_causal"), "source": L.rel(regp)},
               "selection": {"keen": L.rt_sel.get((ds, "keen")), "akt": L.rt_sel.get((ds, "akt"))}}
        if R.gate.get(ds):
            row.update(rt_key="incomplete", gate=R.gate[ds]); out.append(row); continue
        arms, probs = arms_of(R, ds)
        n = {k: len(v) for k, v in arms.items()}
        row["n_models"] = n; row["problems"] = probs
        row["akt_cells_reused_from_registered"] = sum(1 for u in arms["RA"] if u.get("reused"))
        nk = 15 - sum(1 for f in S3.FOLDS for s in ARM_SEEDS["keen"] if ("keen", ds, f, s) in L.rt_div)
        na = 15 - sum(1 for f in S3.FOLDS for s in ARM_SEEDS["akt"] if ("akt", ds, f, s) in L.rt_div)
        if probs or n["RK"] != nk or n["RA"] != na or not n["GK"] or n["DA"] != 15:
            row["rt_key"] = "incomplete"; out.append(row); continue
        keyf = lambda u: u["row"] * 100000 + u["pos"]
        allu = arms["RK"] + arms["RA"] + arms["GK"] + arms["DA"]
        common = keyf(allu[0])
        for u in allu[1:]:
            common = np.intersect1d(common, keyf(u))
        ref_y = None
        for u in allu:
            k = keyf(u)
            if len(np.unique(k)) != len(k):
                raise ValueError(f"{ds}: duplicate (row, position) inside one model")
            o = np.argsort(k)[np.searchsorted(k, common, sorter=np.argsort(k))]
            u["y_c"], u["p_c"], u["row_c"] = u["y"][o], u["p"][o], u["row"][o]
            if ref_y is None:
                ref_y = u["y_c"]
            elif not np.array_equal(ref_y, u["y_c"]):
                raise ValueError(f"{ds}: labels differ between models on aligned positions (alignment stops)")
        uid_rows, uni = S3.learners(R.kit, ds)
        li = S3.lidx_of(uni, uid_rows[allu[0]["row_c"]])
        for u in allu:
            u["prep"] = S3.prep(u["y_c"], u["p_c"], li)
        row["positions_common"] = int(len(common))
        row["positions_per_model_min_max"] = [int(min(len(u["y"]) for u in allu)), int(max(len(u["y"]) for u in allu))]
        tabs = {a: {} for a in arms}
        for a in arms:
            for u in arms[a]:
                tabs[a].setdefault(u["fold"], []).append(u["prep"].auc())
        row["mean_auc"] = {a: float(np.mean([x for xs in tabs[a].values() for x in xs])) for a in arms}
        row["seed_sd"] = {a: S2.seed_sd(tabs[a]) for a in arms}
        nL = len(uni)
        b = S3.boot_fold(arms["RK"], arms["RA"], nL, A.B, R.rng(f"RT|{ds}"))
        row["RT"] = b; row["rt_key"] = rt_key(b["ci"]); row["rt_label"] = LAB_RT[row["rt_key"]]
        row["RT_seed_combinations (described)"] = seed_range(arms["RK"], arms["RA"])
        row["RT_KD (described)"] = S3.boot_fold(arms["RK"], arms["DA"], nL, A.B, R.rng(f"RT|{ds}"))
        row["RT_GA (described)"] = S3.boot_fold(arms["GK"], arms["RA"], nL, A.B, R.rng(f"RT|{ds}"))
        rc = S3.boot_fold(arms["GK"], arms["DA"], nL, A.B, R.rng(f"KAKT|{ds}"))
        row["registered_recomputed"] = {"d": rc["d"], "ci": rc["ci"], "p": rc["p"],
                                        "equal_to_registered": (bc.get("d") is not None and abs(rc["d"] - bc["d"]) <= 1e-9
                                                                and all(abs(x - y) <= 1e-9 for x, y in zip(rc["ci"], bc.get("ci") or [])))}
        out.append(row)
    for r, a in zip(out, S2.holm([r["RT"]["p"] if r.get("RT") and r["RT"].get("p") is not None else 1.0 for r in out])):
        r["p_holm_RT"] = a
    for r in out:
        rk = r.get("rt_key", "incomplete"); rt = r.get("RT") or {}; reg_ = r["registered"]
        ci = rt.get("ci") or [None, None]; rci = reg_.get("ci") or [None, None]
        vals = dict(ds=DSN[r["dataset"]], d=fmt(rt.get("d")), lo=fmt(ci[0]), hi=fmt(ci[1]), rd=fmt(reg_.get("d")), rlo=fmt(rci[0]),
                    rhi=fmt(rci[1]), reg_label=reg_.get("verdict_causal"), rt_label=LAB_RT[rk])
        r["sentence_rt"] = SENT_RT[rk].format(**vals)
        r["sentence_headline"] = (SENT_HEAD[rk] if reg_.get("verdict_causal") == S3.LAB["fix_below"] else SENT_HEAD["other"]).format(**vals)
        bad = [w for w in BANNED if w in r["sentence_rt"].lower() or w in r["sentence_headline"].lower()]
        if bad:
            raise ValueError(f"banned wording in a generated sentence: {bad}")
    R.res["tables"]["keen_akt_rt"] = out
    R.res["tables"]["holm_family_RT"] = [r["dataset"] for r in out]
    R.res["tables"]["status"] = ("descriptive robustness row (sensitivity analysis) beside the registered R2-AKT-4 verdict; the registered "
                                 "verdict, its 4-test Holm family and every registered label are unchanged; no RT label enters any count")
    R.md += ["", "## KeenKT vs AKT after a symmetric validation-only retune (descriptive; addendum 1f part 5)", "",
             "Registered verdict unchanged (R2-AKT-4); the RT row is a sensitivity analysis. Holm over the two RT tests only.", ""]
    for r in out:
        reg_ = r["registered"]
        line = (f"- {r['dataset']}: registered repaired - default AKT {fmt(reg_['d'])} {[fmt(x) for x in (reg_['ci'] or [])]} -> "
                f"{reg_['verdict_causal']} | selection keen {r['selection']['keen']}, akt {r['selection']['akt']}")
        if r.get("RT"):
            b = r["RT"]
            line += (f" | RT retuned - retuned {fmt(b['d'])} [{fmt(b['ci'][0])}, {fmt(b['ci'][1])}] Holm p {r['p_holm_RT']:.4g} -> {r['rt_label']}"
                     f" | seed combinations {r['RT_seed_combinations (described)']['n_combinations']}: {fmt(r['RT_seed_combinations (described)']['min'])} to "
                     f"{fmt(r['RT_seed_combinations (described)']['max'])}"
                     f" | RK - DA {fmt(r['RT_KD (described)']['d'])}, GK - RA {fmt(r['RT_GA (described)']['d'])} (described)"
                     f" | recomputed registered equal: {r['registered_recomputed']['equal_to_registered']}")
        else:
            line += f" | RT {LAB_RT['incomplete']} ({(r.get('gate') or r.get('problems') or [])[:4]})"
        R.md.append(line)
        R.md.append(f"  - {r['sentence_rt']}")
        R.md.append(f"  - headline: {r['sentence_headline']}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--names_only", action="store_true")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    g2, g3 = md5_lf(Path(S2.__file__)), md5_lf(Path(S3.__file__))
    if g2 != S2_MD5 or g3 != S3_MD5:
        print(f"p2_stats2 {g2} / p2_stats3 {g3} are not the frozen {S2_MD5} / {S3_MD5}: refusing to run", flush=True)
        return 4
    if not A.out:
        A.out = str(Path(A.kit).resolve() / "p2_results" / "p2_stats3rt" / GROUP)
    S2.OPENED.clear()
    R = S3.Run(A, GROUP)
    ledger(R)
    names = S3.write_ledger(R, "ledger_names")
    print(f"[{GROUP}] names-only ledger: {len(R.L.rows)} rows; unrecognised {len(R.L.unrecognised)}; missing groups {len(names['missing'])}; "
          f"result files opened so far {len(S2.OPENED)}", flush=True)
    if A.names_only:
        return 0
    if R.L.unrecognised:
        print(f"[{GROUP}] STOP: {len(R.L.unrecognised)} unrecognised name(s); no result file opened", flush=True)
        return 3
    read(R)
    R.res["p2_stats2_md5"] = g2; R.res["p2_stats3_md5"] = g3; R.res["p2_stats3rt_md5"] = md5_lf(Path(__file__))
    S3.finish(R)
    return 0


if __name__ == "__main__":
    sys.exit(main())
