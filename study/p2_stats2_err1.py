"""This study: statistics, version 2 (items P2M1-P2M3). study/p2_stats.py is kept unchanged; its outputs
(p2_results/p2_stats.{json,md}) are void and are never opened here.

1. Ledger (P2M2). Every finished output of this study is listed under a unique key (dataset, model, version, budget, fold,
   seed). Duplicate keys, missing cells of every expected grid and unrecognised file names are reported before any
   table is built. With --ledger_only no result file is opened: the ledger is built from file names alone.
2. Learner bootstrap, corrected (P2M1). Clusters are learners (pyKT uid of the test file). In each replicate every
   learner gets one weight (times drawn), and the same weight is used in every fold model (and seed) and in both arms
   of the comparison. The AUC difference is computed inside each fold model on the positions both arms share, then
   averaged over fold models; predictions of different fold models are never pooled into one AUC.
3. Seed SD as in v1: per fold, the variance over seeds (ddof 1), pooled as sqrt(mean over folds). The "> 3 seed SD"
   gap is the gap over the full 3 seeds x 5 folds, not the seed-42 gap. SD of paired differences: secondary only.
4. Audit pass counts and the positive-control matrix (P2M3) recomputed from the raw per-model, per-check numbers; the
   verdict strings stored by kt19b_audit.py are ignored. Pass = (c) measured and responding, and (a), (b), (d), (e)
   all measured and < 1e-6.
RobustKT is not in any table (S12).

python -I study/p2_stats2.py [--kit .] [--B 2000] [--seed 2027] [--out p2_results/p2_stats2] [--ledger_only]
                          [--include_companion_seed_files] [--denoise_primary plain|window]
"""
import argparse
import json
import math
import re
import sys
import zlib
from pathlib import Path

import numpy as np

TOL = 1e-6
FOLDS = (0, 1, 2, 3, 4)
KEEN_DS = ("assist2009", "assist2015")
KEEN_SEEDS = (42, 1, 2)
KEEN_STAGE1_LR = ("0.01", "0.001", "0.0001")
FINER_DS = ("assist2009", "assist2017")
FINER_VERSIONS = ("official", "fixed", "fixed_oof")          # official_oof (G3) is recognised when it exists
FINER_SEEDS = (1, 2, 3)
# DenoiseKT configuration chosen on fold-0 validation (v1, record P2-07); "A" = the tuning run (pyKT's default seed)
DN_CFG = {"assist2009": ("0.0001", "0.05"), "nips_task34": ("0.001", "0.05"), "ednet": ("0.0001", "0.1")}
DN_SEEDS = ("A", 1, 2)
PAPER_DN = {"assist2009": 0.7898, "nips_task34": 0.8046, "ednet": 0.7353}          # IJCAI'25 Table 2, AUC
PAPER_TAB = {                                                                      # RobustKT removed (S12)
    "DenoiseKT (IJCAI'25 Table 2, question level)": {
        "unit": "question",
        "assist2009": {"denoisekt": 0.7898, "qikt": 0.7878, "akt": 0.7853, "simplekt": 0.7744, "dtransformer": 0.7725},
        "nips_task34": {"denoisekt": 0.8046, "qikt": 0.8044, "simplekt": 0.8035, "akt": 0.8033, "dtransformer": 0.7944},
        "ednet": {"denoisekt": 0.7353, "qikt": 0.7271, "akt": 0.6721, "simplekt": 0.6599, "dtransformer": 0.6736}},
    "KeenKT (AAAI'26 Table 2, KC level)": {
        "unit": "kc",
        "assist2009": {"keenkt": 0.8606, "akt": 0.8474, "simplekt": 0.8413},
        "assist2015": {"keenkt": 0.8214, "akt": 0.7282, "simplekt": 0.7237}},
}
P211_DS = ("bridge2algebra2006", "assist2012")
P211_MODELS = ("akt", "simplekt")
COMPANION_SEED_DS = ("assist2009", "nips_task34", "ednet", "assist2017", "algebra2005")  # seeds 1, 2 belong to a companion study
KCMASK_DS = ("assist2009", "algebra2005", "ednet", "nips_task34", "bridge2algebra2006")
KCMASK_MODELS = ("akt", "simplekt", "sparsekt", "dtransformer")
AUDIT_DEFAULT = ("dkt", "dkt+", "dkvmn", "deep_irt", "skvmn", "kqn", "sakt", "saint", "atkt", "atktfix", "akt", "gkt", "simplekt",
                 "sparsekt", "stablekt", "extrakt", "folibikt", "robustkt", "dtransformer", "cskt", "ukt", "hcgkt", "fluckt",
                 "lefokt_akt", "denoisekt", "qdkt", "qikt", "iekt", "rekt", "cdfkt", "cgmkt", "dkt_enhance_pro",
                 "sakt_enhance_pro", "dkvmn_enhance_pro", "akt_enhance_pro_qid", "simplekt_enhance_pro_qid", "atdkt", "dimkt")
AUD_DS = ("assist2009", "nips_task34")
# run directory under p2_results -> (datasets, models in its task command, sequence length, role)
AUDIT_RUNS = {
    "audit_kt19b": (AUD_DS, AUDIT_DEFAULT, 200, "main"),
    "audit_kt19b_p209": (AUD_DS, ("hcgkt", "dimkt"), 200, "fix"),
    "audit_kt19b_que": (AUD_DS, ("denoisekt", "qdkt", "qikt", "iekt", "dimkt"), 200, "fix"),
    "audit_kt19b_cgmkt": (AUD_DS, ("cgmkt",), 200, "fix"),
    "audit_kt19b_len100": (AUD_DS, AUDIT_DEFAULT, 100, "len100"),
    "audit_skvmn": (("assist2017", "algebra2005"), ("skvmn", "dkvmn", "deep_irt"), 200, "skvmn"),
    "audit_skvmn_len100": (AUD_DS, ("skvmn", "dkvmn"), 100, "skvmn"),
}
POSCTL_BACKBONES = ("akt", "simplekt", "sparsekt", "dkt", "sakt", "dtransformer", "iekt", "qikt")
POSCTL_RUNS = {"posctl_kt19b": POSCTL_BACKBONES, "posctl_kt19b_que": ("iekt", "qikt")}    # que re-run supersedes
POSCTL_KINDS = ("label_in_input", "one_step_ahead", "future_mean", "sequence_mean", "off_by_one", "table_side")
POSCTL_EPS = ("1", "0.01", "0.0001", "1e-06")
REGISTERED_EPS = ("1", "0.01", "0.0001")
KT17_AUDIT = (AUD_DS, ("akt", "qdkt", "simplekt", "sparsekt"))
LEAP_MODELS = ("akt", "simplekt")
STATUS_ZH = {"pass": "通过 (a–e)", "fail": "不通过", "c_unresponsive": "c 无响应（不计入通过）", "incomplete": "未完测",
             "error": "无法运行", "missing": "缺", "conflict": "两次重跑不一致"}

OPENED = []          # every result file this run opened (for the viewing log)


# ------------------------------------------------------------------------------------------------ small helpers
def jload(p):
    OPENED.append(str(p))
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def jlines(p):
    OPENED.append(str(p))
    out = []
    with open(p, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                try:
                    out.append((i, json.loads(line)))
                except json.JSONDecodeError:
                    out.append((i, {"_unparsable": True}))
    return out


def nload(p):
    OPENED.append(str(p))
    return np.load(p, allow_pickle=False)


def num(v):
    """A finite float or None (missing / NaN / non-numeric count as not measured)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def seed_sd(tab):
    """tab: fold -> list of values over seeds. Pooled within-fold SD (v1 definition); None if no fold has >= 2 seeds."""
    v = [np.var(x, ddof=1) for x in tab.values() if len(x) >= 2]
    return float(np.sqrt(np.mean(v))) if v else None


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i]); m = len(order); adj = [None] * len(ps); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def fmt(x, s=100, nd=2):
    return "–" if x is None else f"{x * s:.{nd}f}"


def rng_for(seed, name):
    return np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(name.encode("utf-8"))]))


# ------------------------------------------------------------------------------------------------ weighted AUC
class AUCPrep:
    """Weighted AUC (ties count 1/2, as sklearn's roc_auc_score with sample_weight) with the sort done once.
    auc(w_sorted_source) takes per-position weights in the ORIGINAL order."""

    def __init__(self, y, p, lidx=None):
        y = np.asarray(y).astype(bool); p = np.asarray(p, dtype=float)
        self.order = np.argsort(p, kind="mergesort")
        ps = p[self.order]
        new = np.r_[True, ps[1:] != ps[:-1]] if len(ps) else np.zeros(0, bool)
        self.gid = np.cumsum(new) - 1
        self.ng = int(self.gid[-1] + 1) if len(ps) else 0
        self.ys = y[self.order]
        self.lidx_sorted = None if lidx is None else np.asarray(lidx)[self.order]

    def _auc_sorted(self, ws):
        wp = np.where(self.ys, ws, 0.0); wn = ws - wp
        gp = np.bincount(self.gid, wp, self.ng); gn = np.bincount(self.gid, wn, self.ng)
        below = np.cumsum(gn) - gn
        den = gp.sum() * gn.sum()
        return float((gp * (below + 0.5 * gn)).sum() / den) if den > 0 else float("nan")

    def auc(self, w=None):
        ws = np.ones(len(self.order)) if w is None else np.asarray(w, dtype=float)[self.order]
        return self._auc_sorted(ws)

    def auc_learner_weights(self, wl):
        return self._auc_sorted(wl[self.lidx_sorted].astype(float))


def auc_plain(y, p):
    return AUCPrep(y, p).auc()


def cluster_boot(units, B, rng, return_draws=False):
    """units: list of dicts with y, p1, p2 (aligned positions) and lidx (learner index, shared mapping across units).
    One weight per learner per replicate, shared by every unit and both arms; AUC difference inside each unit, then
    the mean over units. Returns point estimate, percentile 95% CI, two-sided p, and the number of NaN replicates."""
    nL = int(max(int(u["lidx"].max()) for u in units)) + 1
    preps = [(AUCPrep(u["y"], u["p1"], u["lidx"]), AUCPrep(u["y"], u["p2"], u["lidx"])) for u in units]
    d_units = [a.auc() - b.auc() for a, b in preps]
    d0 = float(np.mean(d_units))
    D = np.empty(B); draws = [] if return_draws else None
    for b in range(B):
        wl = np.bincount(rng.integers(0, nL, nL), minlength=nL)
        if return_draws:
            draws.append(wl)
        D[b] = np.mean([a.auc_learner_weights(wl) - c.auc_learner_weights(wl) for a, c in preps])
    ok = np.isfinite(D); Df = D[ok]
    lo, hi = (np.percentile(Df, [2.5, 97.5]) if len(Df) else (float("nan"), float("nan")))
    pv = float(min(1.0, 2 * min((Df <= 0).mean(), (Df >= 0).mean()))) if len(Df) else None
    out = {"d": d0, "d_per_unit": [float(x) for x in d_units], "ci": [float(lo), float(hi)], "p": pv,
           "n_units": len(units), "n_learners": nL, "B": B, "n_nan_replicates": int((~ok).sum())}
    if return_draws:
        out["_draws"] = draws; out["_D"] = D
    return out


# ------------------------------------------------------------------------------------------------ ledger
class Ledger:
    def __init__(self, kit):
        self.kit = kit; self.rows = []; self.unrecognised = []; self.void = []; self.containers = []; self.notes = []
        self.expected = {}           # label -> set of keys

    def rel(self, p):
        try:
            return Path(p).resolve().relative_to(self.kit.resolve()).as_posix()
        except ValueError:
            return str(p)

    def add(self, dataset, model, version, budget, fold, seed, source, path, role="main", **extra):
        self.rows.append(dict(dataset=dataset, model=model, version=version, budget=str(budget), fold=fold, seed=str(seed),
                              source=source, path=self.rel(path), role=role, **extra))

    @staticmethod
    def key(r):
        return (r["dataset"], r["model"], r["version"], r["budget"], str(r["fold"]), str(r["seed"]))

    def find(self, role="main", **kw):
        out = []
        for r in self.rows:
            if r["role"] != role:
                continue
            if all(str(r.get(k)) == str(v) for k, v in kw.items()):
                out.append(r)
        return out

    def duplicates(self):
        g = {}
        for r in self.rows:
            if r["role"] in ("main", "selected"):
                g.setdefault(self.key(r), []).append(r["path"] + (f"#{r['line']}" if "line" in r else ""))
        return {" | ".join(k): v for k, v in g.items() if len(v) > 1}

    def expect(self, label, keys):
        self.expected.setdefault(label, set()).update((a, b, c, str(d), str(e), str(f)) for a, b, c, d, e, f in keys)

    def missing(self):
        have = {self.key(r) for r in self.rows if r["role"] in ("main", "selected")}
        return {lab: sorted(" | ".join(k) for k in ks - have) for lab, ks in self.expected.items() if ks - have}


def _iter(d):
    d = Path(d)
    return sorted(d.iterdir(), key=lambda p: p.name) if d.is_dir() else []


RX_KT16 = re.compile(r"keenkt_leak_(assist20\d\d)(?:_f(\d))?(?:_s(\d+))?\.json")
RX_KT16B = re.compile(r"keenkt_(assist20\d\d)_f(\d)_s(\d+)_(inclusive|exclusive)(_zp)?_lr([0-9.e-]+)_d(\d+)_b(\d+)(.*?)(_pred\.npz|\.json)")
RX_FINER1 = re.compile(r"finer_(assist20\d\d)_(official|fixed)(_oof)?_f(\d)\.json")
RX_FINER2 = re.compile(r"finer_(assist20\d\d)_(official|fixed)(_oof)?_f(\d)_s(\d+)\.json")
RX_DNPRED = re.compile(r"(.+)_denoisekt_f(\d)__lr([0-9.e-]+)_do([0-9.]+)\.npy")
RX_SEEDDIR = re.compile(r"s(\d+)_(?:lr([0-9.e-]+)_do([0-9.]+)|(pykt_default))")
RX_PLUGIN = re.compile(r"plugin_(.+)_(akt|simplekt)_none(?:_s(\d+))?_f(\d)\.json")
RX_KCMASK = re.compile(r"(.+)_(akt|simplekt|sparsekt|dtransformer)_f(\d)\.(json|npy)")
RX_KT17A = re.compile(r"audit_(assist2009|nips_task34)_(\w+?)_f(\d)\.json")
RX_LEAP = re.compile(r"plugin_assist2009_leap_(akt|simplekt)_none_f(\d)\.json")


def build_ledger(kit, include_companion_seed_files=False):
    L = Ledger(kit)
    R = kit / "p2_results"
    # --- KeenKT, kt16 original runs (3 seeds x 5 folds; versions original and gate-only causal in one file)
    for p in _iter(kit / "ours" / "kt_results"):
        if not p.name.startswith("keenkt_leak_"):
            continue
        m = RX_KT16.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        ds, f, s = m.group(1), int(m.group(2) or 0), int(m.group(3) or 42)
        for v in ("original", "causal_gate"):
            L.add(ds, "keenkt", v, "kt16", f, s, "kt16", p)
    L.expect("KeenKT kt16 3x5", [(ds, "keenkt", v, "kt16", f, s) for ds in KEEN_DS for v in ("original", "causal_gate")
                                 for f in FOLDS for s in KEEN_SEEDS])
    # --- KeenKT, kt16b (p2_results/keenkt): 0021 seed-42 re-runs with predictions, 0022/0026 fully causal, P2-05
    jsons, npzs = {}, {}
    for p in _iter(R / "keenkt"):
        if p.name.startswith("p2_05_selection"):
            L.containers.append({"path": L.rel(p), "what": "P2-05 lr selection on fold-0 validation"}); continue
        m = RX_KT16B.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        stem = p.name[: -len(m.group(10))]
        (npzs if m.group(10) == "_pred.npz" else jsons)[stem] = (p, m)
    for stem, (p, m) in sorted(jsons.items()):
        ds, f, s, se, zp, lr, d, b, tag = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5), m.group(6), m.group(7), m.group(8), m.group(9)
        pred = L.rel(npzs[stem][0]) if stem in npzs else None
        if se == "inclusive" and tag == "" and lr == "0.0001" and d == "256" and b == "64":
            if zp:
                L.add(ds, "keenkt", "causal_zp", "kt16", f, s, "kt16b", p, pred=pred)
            else:
                for v in ("original", "causal_gate"):
                    L.add(ds, "keenkt", v, "kt16_rerun_pred", f, s, "kt16b", p, pred=pred)
        elif se == "inclusive" and zp and d == "128" and b == "128" and tag in ("_paperbudget_original", "_paperbudget_causal"):
            v = "original" if tag.endswith("original") else "causal_zp"      # _zp in the name only acts on the causal variant
            L.add(ds, "keenkt", v, f"paper_lr{lr}", f, s, "kt16b", p, pred=pred)
        else:
            L.unrecognised.append(L.rel(p))
    for stem in sorted(set(npzs) - set(jsons)):
        L.unrecognised.append(L.rel(npzs[stem][0]) + "  (prediction file without its result JSON)")
    L.expect("KeenKT kt16 seed-42 re-runs with predictions (0021)",
             [(ds, "keenkt", v, "kt16_rerun_pred", f, 42) for ds in KEEN_DS for v in ("original", "causal_gate") for f in FOLDS])
    L.expect("KeenKT fully causal (gate + zero_pad), kt16 budget (0022, 0026)",
             [(ds, "keenkt", "causal_zp", "kt16", f, s) for ds in KEEN_DS for f in FOLDS for s in KEEN_SEEDS])
    L.expect("P2-05 stage 1 (fold 0, seed 42, lr grid)",
             [(ds, "keenkt", v, f"paper_lr{lr}", 0, 42) for ds in KEEN_DS for v in ("original", "causal_zp") for lr in KEEN_STAGE1_LR])
    for p in _iter(R / "keenkt_smoke"):
        L.add("assist2009", "keenkt", "smoke", "smoke", 0, 42, "kt16b smoke", p, role="smoke")
    # --- FINER: seed 1 = kt18 runs (ours_results/finer), seeds 2, 3 = kt18b (p2_results/finer_seeds)
    for p in _iter(kit / "ours_results" / "finer"):
        m = RX_FINER1.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        L.add(m.group(1), "finer", m.group(2) + (m.group(3) or ""), "kt18", int(m.group(4)), 1, "kt18", p)
    for p in _iter(R / "finer_seeds"):
        m = RX_FINER2.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        L.add(m.group(1), "finer", m.group(2) + (m.group(3) or ""), "kt18", int(m.group(4)), int(m.group(5)), "kt18b", p)
    L.expect("FINER 3 versions x 5 folds x 3 seeds", [(ds, "finer", v, "kt18", f, s) for ds in FINER_DS for v in FINER_VERSIONS
                                                     for f in FOLDS for s in FINER_SEEDS])
    # --- DenoiseKT: seed A = tuning runs (pykt_preds, selected configuration); seeds 1, 2 = results_seed/*/results.jsonl
    for p in _iter(kit / "ours_results" / "pykt_preds"):
        m = RX_DNPRED.fullmatch(p.name)
        if not m:
            continue                                               # other models' prediction files: not inputs of this study
        ds, f, lr, do = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        role = "main" if DN_CFG.get(ds) == (lr, do) else "tuning"
        L.add(ds, "denoisekt", "official", f"lr{lr}_do{do}", f, "A", "pykt_preds", p, role=role)
    for p in _iter(kit / "results_seed"):
        m = RX_SEEDDIR.fullmatch(p.name)
        if not m:
            L.unrecognised.append(L.rel(p)); continue
        if (p / "results.jsonl").exists():
            L.containers.append({"path": L.rel(p / "results.jsonl"), "what": "pyKT runs, seed " + m.group(1) + "; keys inside (parsed in full mode)"})
    L.expect("DenoiseKT selected configuration, 5 folds x 3 seeds",
             [(ds, "denoisekt", "official", f"lr{lr}_do{do}", f, s) for ds, (lr, do) in DN_CFG.items() for f in FOLDS for s in DN_SEEDS])
    if (kit / "baselines_cluster.jsonl").exists():
        L.containers.append({"path": "baselines_cluster.jsonl", "what": "pyKT baselines (KC and question level); keys inside (parsed in full mode)"})
    # --- P2-11: question-level AKT / simpleKT seeds (kt17 in ours_results/gt)
    for p in _iter(kit / "ours_results" / "gt"):
        m = RX_PLUGIN.fullmatch(p.name)
        if not m:
            continue
        ds, mdl, s, f = m.group(1), m.group(2), int(m.group(3) or 0), int(m.group(4))
        if ds in P211_DS:
            L.add(ds, mdl, "question_level", "kt17_e200", f, s, "kt17 (P2-11)", p)
        elif ds in COMPANION_SEED_DS:
            L.add(ds, mdl, "question_level", "kt17_e200", f, s, "kt17 (a companion study file)", p,
                  role="main" if include_companion_seed_files else "companion_gated")
    L.expect("P2-11 question-level AKT / simpleKT, 3 seeds", [(ds, mdl, "question_level", "kt17_e200", f, s) for ds in P211_DS
                                                             for mdl in P211_MODELS for f in FOLDS for s in (0, 1, 2)])
    # --- P2-08 kcmask (+ EdNet input dedup)
    for sub, ver in (("kcmask", "kcmask"), ("kcmask_dedup", "kcdedup")):
        for p in _iter(R / sub):
            m = RX_KCMASK.fullmatch(p.name)
            if not m:
                L.unrecognised.append(L.rel(p)); continue
            if m.group(4) == "json":
                L.add(m.group(1), m.group(2), ver, "pykt_default", int(m.group(3)), "default", "p2_kcmask", p)
    L.expect("P2-08 kcmask", [(ds, mdl, "kcmask", "pykt_default", f, "default") for ds in KCMASK_DS for mdl in KCMASK_MODELS for f in FOLDS])
    L.expect("P2-08 EdNet input dedup (p2_kcmask2 names files after the checkpoint folder: ednet_<model>_f<k>)",
             [("ednet", mdl, "kcdedup", "pykt_default", f, "default") for mdl in KCMASK_MODELS for f in FOLDS])
    for p in _iter(R / "kcmask_smoke"):
        L.add("assist2009", "akt", "smoke", "smoke", 0, "default", "p2_kcmask smoke", p, role="smoke")
    # --- audits (one file per run and dataset; the per-model entries are added in full mode)
    for run, (dss, models, length, role) in AUDIT_RUNS.items():
        for ds in dss:
            p = R / run / ds / f"audit_{ds}.json"
            if p.exists():
                L.add(ds, "*", f"audit:{run}", f"len{length}", "-", "init0", "kt19b", p, role="audit_file")
            else:
                L.notes.append(f"audit file missing: {L.rel(p)}")
    for run, models in POSCTL_RUNS.items():
        for ds in AUD_DS:
            p = R / run / ds / f"positive_controls_{ds}.json"
            if p.exists():
                L.add(ds, "*", f"posctl:{run}", "len200", "-", "init0", "kt19b", p, role="audit_file")
            else:
                L.notes.append(f"positive-control file missing: {L.rel(p)}")
            q = R / run / ds / f"audit_{ds}.json"
            if q.exists():
                L.add(ds, "*", f"posctl_errors:{run}", "len200", "-", "init0", "kt19b", q, role="error_snapshot")
    for p in _iter(kit / "ours" / "kt_results" / "audit_posctl"):
        L.add("-", "*", "posctl:kt19 (6 backbones)", "len200", "-", "init0", "kt19", p, role="unused")
    for p in _iter(kit / "ours_results" / "audit_kt17"):
        m = RX_KT17A.fullmatch(p.name)
        if m:
            L.add(m.group(1), m.group(2), "audit_kt17", "kt17_e200", int(m.group(3)), 0, "kt17 --audit", p)
    L.expect("kt17 audits (P2-03)", [(ds, mdl, "audit_kt17", "kt17_e200", 0, 0) for ds in KT17_AUDIT[0] for mdl in KT17_AUDIT[1]])
    # --- P2-10 leap-kt reconciliation
    for p in _iter(R / "leap_recon"):
        m = RX_LEAP.fullmatch(p.name)
        if m:
            L.add("assist2009_leap", m.group(1), "leap_recon", "kt17_e200", int(m.group(2)), 0, "kt17", p)
        elif p.name != "plugin_pred":
            L.unrecognised.append(L.rel(p))
    L.expect("P2-10 leap reconstruction", [("assist2009_leap", mdl, "leap_recon", "kt17_e200", f, 0) for mdl in LEAP_MODELS for f in FOLDS])
    # --- void and unknown entries at the top of p2_results
    known = {"keenkt", "keenkt_smoke", "finer_seeds", "kcmask", "kcmask_dedup", "kcmask_smoke", "leap_recon", "p2_stats2",
             *AUDIT_RUNS, *POSCTL_RUNS}
    for p in _iter(R):
        if p.name in ("p2_stats.json", "p2_stats.md"):
            L.void.append(L.rel(p) + "  (v1 output, void: never opened)")
        elif p.name not in known:
            L.unrecognised.append(L.rel(p) + ("/" if p.is_dir() else ""))
    return L


def expect_stage2(L, sel):
    """sel: (dataset, version) -> lr string. Stage 2 = 3 seeds x 5 folds at the selected lr (fold 0 / seed 42 from stage 1)."""
    keys = []
    for (ds, v), lr in sel.items():
        keys += [(ds, "keenkt", v, f"paper_lr{lr}", f, s) for f in FOLDS for s in KEEN_SEEDS]
    L.expect("P2-05 stage 2 (selected lr, 3 seeds x 5 folds)", keys)


def selection_from_names(L):
    """--ledger_only: the selected lr is the stage-1 lr that has more than one run (no file is opened)."""
    sel = {}
    for ds in KEEN_DS:
        for v in ("original", "causal_zp"):
            cnt = {}
            for r in L.find(dataset=ds, model="keenkt", version=v):
                if r["budget"].startswith("paper_lr"):
                    cnt[r["budget"][8:]] = cnt.get(r["budget"][8:], 0) + 1
            big = [lr for lr, n in cnt.items() if n > 1]
            if len(big) == 1:
                sel[(ds, v)] = big[0]
    return sel


def parse_containers(L, kit):
    """Full mode: one ledger row per finished line of results.jsonl / baselines_cluster.jsonl (keys only are used here)."""
    for p in _iter(kit / "results_seed"):
        m = RX_SEEDDIR.fullmatch(p.name)
        if not m or not (p / "results.jsonl").exists():
            continue
        s = int(m.group(1))
        budget = "pykt_default" if m.group(4) else f"lr{m.group(2)}_do{m.group(3)}"
        for i, x in jlines(p / "results.jsonl"):
            ok = x.get("rc") == 0 and num(x.get("testauc")) is not None and "error" not in x
            mdl = x.get("model"); ds = x.get("dataset")
            ver = "official" if mdl == "denoisekt" else "pykt"
            L.add(ds, mdl, ver, budget, x.get("fold"), s, f"results_seed/{p.name}", p / "results.jsonl",
                  role="main" if ok else "failed_attempt", line=i, rec=x)
    if (kit / "baselines_cluster.jsonl").exists():
        for i, x in jlines(kit / "baselines_cluster.jsonl"):
            ok = x.get("rc") == 0 and num(x.get("testauc")) is not None and "error" not in x
            ta = " ".join(str(x.get("train_args") or "").split())
            L.add(x.get("dataset"), x.get("model"), "pykt", ta or "pykt_default", x.get("fold"), "default", "baselines_cluster",
                  kit / "baselines_cluster.jsonl", role="main" if ok else "failed_attempt", line=i, rec=x)


# ------------------------------------------------------------------------------------------------ resolving a key
def _flat(v, pre=""):
    """Numeric leaves of a value (dicts walked, lists indexed) -> {path: float}."""
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            out.update(_flat(x, f"{pre}/{k}"))
        return out
    if isinstance(v, (list, tuple)):
        out = {}
        for i, x in enumerate(v):
            out.update(_flat(x, f"{pre}[{i}]"))
        return out
    n = num(v)
    return {pre: n} if n is not None else {}


def resolve(rows, getter, what):
    """rows: ledger rows of one key. One row -> its value. Duplicates: every numeric field equal within 1e-4 -> the
    first, noted; otherwise None ("duplicate unresolved"): the cell stays empty until the coordinator decides."""
    if not rows:
        return None, "missing"
    vals = [getter(r) for r in rows]
    if len(rows) == 1:
        return vals[0], "ok"
    fl = [_flat(v) for v in vals]
    same = all(set(f) == set(fl[0]) and all(abs(f[k] - fl[0][k]) <= 1e-4 for k in f) for f in fl[1:])
    if same:
        return vals[0], f"duplicate ({len(rows)} files, equal within 1e-4)"
    return None, f"duplicate unresolved ({len(rows)} files: {[r['path'] + ('#' + str(r['line']) if 'line' in r else '') for r in rows]}; {what})"


def nmean(xs):
    xs = [x for x in (num(v) for v in xs) if x is not None]
    return float(np.mean(xs)) if xs else None


# ------------------------------------------------------------------------------------------------ uid mapping
def test_uids(kit, ds, cache={}):
    if (str(kit), ds) in cache:
        return cache[(str(kit), ds)]
    import pandas as pd
    repo = kit / "pykt-toolkit"
    dc = json.load(open(repo / "configs" / "data_config.json", encoding="utf-8"))[ds]
    dpath = Path(dc["dpath"])
    dpath = dpath if dpath.is_absolute() else (repo / "examples" / dpath)
    df = pd.read_csv(dpath / dc["test_file"], usecols=["uid", "fold"])
    df = df[df["fold"].isin([-1])]                         # kt16b: KTDataset(test_file, folds={-1}) keeps this row order
    cache[(str(kit), ds)] = df["uid"].to_numpy()
    return cache[(str(kit), ds)]


def align_unit(z1, arm1, z2, arm2, uid_rows):
    k = lambda z, a: z[f"{a}__row"].astype(np.int64) * 100000 + z[f"{a}__pos"].astype(np.int64)
    k1, k2 = k(z1, arm1), k(z2, arm2)
    if len(np.unique(k1)) != len(k1) or len(np.unique(k2)) != len(k2):
        raise ValueError("duplicate (row, position) inside one arm")
    _, i1, i2 = np.intersect1d(k1, k2, assume_unique=True, return_indices=True)
    y1, y2 = z1[f"{arm1}__y"][i1], z2[f"{arm2}__y"][i2]
    if not np.array_equal(np.asarray(y1).astype(int), np.asarray(y2).astype(int)):
        raise ValueError(f"labels differ between {arm1} and {arm2} on {int((y1 != y2).sum())} aligned positions")
    rows = z1[f"{arm1}__row"][i1].astype(int)
    if len(rows) and rows.max() >= len(uid_rows):
        raise ValueError(f"row index {rows.max()} beyond the {len(uid_rows)} rows of the test file")
    return {"y": np.asarray(y1).astype(int), "p1": np.asarray(z1[f"{arm1}__p"][i1], float), "p2": np.asarray(z2[f"{arm2}__p"][i2], float),
            "uid": uid_rows[rows], "dropped": [int(len(k1) - len(i1)), int(len(k2) - len(i2))]}


def share_learner_index(units):
    allu = np.unique(np.concatenate([u["uid"] for u in units]))
    for u in units:
        u["lidx"] = np.searchsorted(allu, u["uid"])
    return units


# ------------------------------------------------------------------------------------------------ audit rules
AUD_KEYS = {"kt19b": ("a_future_flip_max_dp", "b_label_flip_max_dp", "c_control_share_changed", "d_future_items_max_dp", "e_truncate_max_dp"),
            "kt17": ("a_future_flip", "b_label_flip", "c_control_share_changed", "d_future_questions", "e_truncate_future")}


def audit_status(r, flavour="kt19b"):
    """Registered pass rule (addendum 2): (c) measured and > 0; (a), (b), (d), (e) measured and < 1e-6."""
    if r is None:
        return "missing", []
    if not isinstance(r, dict) or "error" in r:
        return "error", []
    ka, kb, kc, kd, ke = AUD_KEYS[flavour]
    vals = {"a": num(r.get(ka)), "b": num(r.get(kb)), "d": num(r.get(kd)), "e": num(r.get(ke))}
    c = num(r.get(kc))
    fails = [n for n, v in vals.items() if v is not None and v >= TOL]
    if fails:
        return "fail", fails
    if c is None or c <= 0:
        return "c_unresponsive", []
    miss = [n for n, v in vals.items() if v is None]
    if miss:
        return "incomplete", miss
    return "pass", []


def combine_fix(stats):
    """Several fix re-runs of one model: any fail -> fail (union of checks); all pass -> pass; otherwise conflict."""
    if any(s == "fail" for s, _ in stats):
        return "fail", sorted({c for s, cs in stats if s == "fail" for c in cs})
    if all(s == "pass" for s, _ in stats):
        return "pass", []
    return "conflict", [s for s, _ in stats]


def audit_row(r, flavour="kt19b"):
    st, det = audit_status(r, flavour)
    out = {"status": st, "detail": det}
    if isinstance(r, dict) and "error" not in r:
        ka, kb, kc, kd, ke = AUD_KEYS[flavour]
        out.update({"a": num(r.get(ka)), "b": num(r.get(kb)), "c": num(r.get(kc)), "d": num(r.get(kd)), "e": num(r.get(ke)),
                    "rows": r.get("rows"), "repeat_same_input_max_dp": num(r.get("repeat_same_input_max_dp")),
                    "f": r.get("f_verdict") or (("error: " + str(r["f_error"])[:80]) if "f_error" in r else None)})
    elif isinstance(r, dict):
        out["error"] = str(r.get("error"))[:200]
    return out


def posctl_cell(clean, inj):
    """'D' detected / 'M' missed / 'NB' clean baseline not usable / 'NA' injected record missing."""
    if inj is None or not isinstance(inj, dict):
        return "NA"
    ca, cb, cc = (num(clean.get(k)) for k in ("a_future_flip_max_dp", "b_label_flip_max_dp", "c_control_share_changed")) \
        if isinstance(clean, dict) else (None, None, None)
    if ca is None or cb is None or ca >= TOL or cb >= TOL or cc is None or cc <= 0:
        return "NB"
    a, b = num(inj.get("a_future_flip_max_dp")), num(inj.get("b_label_flip_max_dp"))
    if (a is not None and a >= TOL) or (b is not None and b >= TOL):
        return "D"
    if a is not None and b is not None:
        return "M"
    return "NA"


# ------------------------------------------------------------------------------------------------ main analysis
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default=""); ap.add_argument("--ledger_only", action="store_true")
    ap.add_argument("--include_companion_seed_files", action="store_true",
                    help="also read the companion study's seed-1/2 kt17 files for the P2-11 table (only once a companion study allows opening them)")
    ap.add_argument("--denoise_primary", default="", choices=["", "plain", "window"])
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    kit = Path(A.kit).resolve()
    OUT = Path(A.out).resolve() if A.out else kit / "p2_results" / "p2_stats2"
    OUT.mkdir(parents=True, exist_ok=True)
    OPENED.clear()
    L = build_ledger(kit, A.include_companion_seed_files)
    MD = ["# This study: statistics v2 (study/p2_stats2.py; AUC x 100 unless noted)", "",
          f"B = {A.B}, bootstrap seed {A.seed}; mode: {'ledger only (names)' if A.ledger_only else 'full'}", ""]
    RES = {"args": vars(A), "tables": {}, "notes": []}

    def note(s):
        RES["notes"].append(s); MD.append(f"- {s}")

    if A.ledger_only:
        sel = selection_from_names(L)
        expect_stage2(L, sel)
        write_ledger(L, OUT, sel, "inferred from file names")
        print(f"ledger only: {len(L.rows)} rows; duplicates {len(L.duplicates())}; missing groups {len(L.missing())}; "
              f"unrecognised {len(L.unrecognised)}; opened files: {len(OPENED)}")
        return 0

    parse_containers(L, kit)
    selp = kit / "p2_results" / "keenkt" / "p2_05_selection.json"
    sel = {}
    if selp.exists():
        for k, v in jload(selp).items():
            ds, var = k.split("|"); sel[(ds, "original" if var == "original" else "causal_zp")] = str(v["lr"])
    else:
        sel = selection_from_names(L); note("P2-05 selection file missing; lr inferred from file names")
    expect_stage2(L, sel)
    RES["tables"]["p2_05_selection"] = {f"{k[0]}|{k[1]}": v for k, v in sel.items()}

    def one(role="main", **kw):
        return L.find(role=role, **kw)

    # ---------------------------------------------------------------- KeenKT K1: reported vs no-future (kt16 budget)
    MD += ["", "## K1. KeenKT, kt16 budget: reported (KeenKT's own evaluation on our re-run) vs no-future input", ""]
    k1, k1_boot = [], []
    for ds in KEEN_DS:
        rep, nof, cau, cflip, oshare, dif, status = {}, {}, {}, [], [], {}, []
        for f in FOLDS:
            for s in KEEN_SEEDS:
                d, st = resolve(one(dataset=ds, model="keenkt", version="original", budget="kt16", fold=f, seed=s),
                                lambda r: jload(L.kit / r["path"]), "kt16 json")
                if d is None:
                    status.append(f"f{f} s{s}: {st}"); continue
                o, c = d["original"], d["causal_se"]
                rep.setdefault(f, []).append(o["A_test_auc_as_reported"]); nof.setdefault(f, []).append(o["auc_no_future"])
                dif.setdefault(f, []).append(o["A_test_auc_as_reported"] - o["auc_no_future"])
                cau.setdefault(f, []).append(c["A_test_auc"]); cflip.append(c["own_label_flip_max_dp"])
                oshare.append(o["own_label_flip_share_dp_gt_1e-4"])
        n = sum(len(v) for v in rep.values()); complete = n == len(FOLDS) * len(KEEN_SEEDS)
        mean = lambda t: float(np.mean([v for x in t.values() for v in x])) if t else None
        sd = seed_sd(rep); gap = (mean(rep) - mean(nof)) if n else None
        row = {"dataset": ds, "n_runs": n, "complete_3x5": complete, "missing": status, "reported": mean(rep), "no_future": mean(nof),
               "gate_only_causal": mean(cau), "seed_sd_reported": sd, "gap_full": gap,
               "gap_in_seed_sd": (gap / sd) if (sd and gap is not None) else None, "seed_sd_of_paired_diff (secondary)": seed_sd(dif),
               "original_own_label_flip_share_gt_1e-4": float(np.mean(oshare)) if oshare else None,
               "gate_only_own_label_flip_max_dp_range": [float(min(cflip)), float(max(cflip))] if cflip else None}
        k1.append(row)
        # bootstrap units: seed-42 re-runs (0021) with predictions, A_original vs B_original inside each fold model
        units, ustat, cons = [], [], []
        for f in FOLDS:
            rs = one(dataset=ds, model="keenkt", version="original", budget="kt16_rerun_pred", fold=f, seed=42)
            if len(rs) != 1 or not rs[0].get("pred"):
                ustat.append(f"f{f}: {'missing' if not rs else 'duplicate' if len(rs) > 1 else 'no prediction file'}"); continue
            z = nload(L.kit / rs[0]["pred"])
            u = align_unit(z, "A_original", z, "B_original", test_uids(kit, ds)); u["unit"] = f"f{f}_s42"; units.append(u)
            dj = jload(L.kit / rs[0]["path"])["original"]
            k16 = rep.get(f, [None])[KEEN_SEEDS.index(42)] if f in rep and len(rep[f]) == len(KEEN_SEEDS) else None
            cons.append({"fold": f, "rerun_reported": dj["A_test_auc_as_reported"], "rerun_no_future": dj["auc_no_future"],
                         "kt16_seed42_reported": k16, "rerun_minus_kt16": (dj["A_test_auc_as_reported"] - k16) if k16 is not None else None,
                         "positions_dropped_A_B": u["dropped"]})
        b = None
        if len(units) == len(FOLDS):
            b = cluster_boot(share_learner_index(units), A.B, rng_for(A.seed, f"K1|{ds}"))
        k1_boot.append({"dataset": ds, "units": [u["unit"] for u in units], "unit_problems": ustat, "boot": b, "consistency_0021_vs_kt16": cons})
    for r, a in zip(k1_boot, holm([x["boot"]["p"] if x["boot"] else None for x in k1_boot])):
        r["p_holm"] = a
    for row, bt in zip(k1, k1_boot):
        b = bt["boot"]
        c1 = row["complete_3x5"] and row["seed_sd_reported"] and row["gap_full"] > 3 * row["seed_sd_reported"]
        c2 = b is not None and b["ci"][0] > 0
        row["verdict"] = ("pending (incomplete)" if (not row["complete_3x5"] or b is None) else
                          "reads its own future (pre-registered criterion met)" if (c1 and c2) else "criterion not met")
        row["criterion_gap_gt_3sd"] = bool(c1); row["criterion_ci_excludes_0"] = bool(c2)
        MD.append(f"- {row['dataset']}: {row['n_runs']} runs; reported {fmt(row['reported'])}, no-future {fmt(row['no_future'])}, "
                  f"gate-only causal {fmt(row['gate_only_causal'])}; full 3x5 gap {fmt(row['gap_full'])} = "
                  f"{row['gap_in_seed_sd'] and round(row['gap_in_seed_sd'], 1)} seed SD (seed SD {fmt(row['seed_sd_reported'], nd=3)}; "
                  f"SD of paired diff, secondary: {fmt(row['seed_sd_of_paired_diff (secondary)'], nd=3)})")
        if b:
            MD.append(f"  learner bootstrap (seed 42, {b['n_units']} fold models, {b['n_learners']} learners, one weight per learner): "
                      f"{fmt(b['d'])} [{fmt(b['ci'][0])}, {fmt(b['ci'][1])}], p {b['p']:.4g}, Holm p {bt['p_holm']:.4g} -> {row['verdict']}")
        else:
            MD.append(f"  learner bootstrap pending: {bt['unit_problems']}")
    RES["tables"]["K1_keenkt_reported_vs_nofuture"] = k1; RES["tables"]["K1_bootstrap"] = k1_boot

    # ---------------------------------------------------------------- K2: kt16 budget, original vs fully causal (gate + zero_pad)
    MD += ["", "## K2. KeenKT, kt16 budget: original vs fully causal (causal gate + zero_pad)", ""]
    k2 = []
    for ds in KEEN_DS:
        orig, caus, cnof, cflip, miss = {}, {}, {}, [], []
        for f in FOLDS:
            for s in KEEN_SEEDS:
                d, st = resolve(one(dataset=ds, model="keenkt", version="original", budget="kt16", fold=f, seed=s),
                                lambda r: jload(L.kit / r["path"]), "kt16 json")
                if d is not None:
                    orig.setdefault(f, []).append(d["original"]["A_test_auc_as_reported"])
                c, st2 = resolve(one(dataset=ds, model="keenkt", version="causal_zp", budget="kt16", fold=f, seed=s),
                                 lambda r: jload(L.kit / r["path"]), "zp json")
                if c is None:
                    miss.append(f"causal f{f} s{s}: {st2}"); continue
                cs = c["causal_se"]
                caus.setdefault(f, []).append(cs["A_test_auc"]); cnof.setdefault(f, []).append(cs["auc_no_future"])
                cflip.append(cs["own_label_flip_max_dp"])
        mean = lambda t: float(np.mean([v for x in t.values() for v in x])) if t else None
        sd = seed_sd(orig); n_o = sum(len(v) for v in orig.values()); n_c = sum(len(v) for v in caus.values())
        gap = (mean(orig) - mean(caus)) if (n_o and n_c) else None
        units, up = [], []
        for f in FOLDS:
            ro = one(dataset=ds, model="keenkt", version="original", budget="kt16_rerun_pred", fold=f, seed=42)
            rc = one(dataset=ds, model="keenkt", version="causal_zp", budget="kt16", fold=f, seed=42)
            if len(ro) != 1 or len(rc) != 1 or not ro[0].get("pred") or not rc[0].get("pred"):
                up.append(f"f{f}"); continue
            u = align_unit(nload(L.kit / ro[0]["pred"]), "A_original", nload(L.kit / rc[0]["pred"]), "A_causal", test_uids(kit, ds))
            u["unit"] = f"f{f}_s42"; units.append(u)
        b = cluster_boot(share_learner_index(units), A.B, rng_for(A.seed, f"K2|{ds}")) if len(units) == len(FOLDS) else None
        k2.append({"dataset": ds, "n_original": n_o, "n_causal": n_c, "missing": miss, "original": mean(orig), "fully_causal": mean(caus),
                   "fully_causal_no_future": mean(cnof), "seed_sd_original": sd, "gap": gap, "gap_in_seed_sd": (gap / sd) if (sd and gap is not None) else None,
                   "own_label_flip_max_dp_runs_below_1e-6": int(sum(x < TOL for x in cflip)), "own_label_flip_runs": len(cflip),
                   "own_label_flip_max_dp_max": float(max(cflip)) if cflip else None, "boot": b, "unit_problems": up})
    for r, a in zip(k2, holm([x["boot"]["p"] if x["boot"] else None for x in k2])):
        r["p_holm"] = a
        b = r["boot"]
        MD.append(f"- {r['dataset']}: original {fmt(r['original'])} ({r['n_original']} runs) vs fully causal {fmt(r['fully_causal'])} "
                  f"({r['n_causal']} runs; no-future {fmt(r['fully_causal_no_future'])}); gap {fmt(r['gap'])} = "
                  f"{r['gap_in_seed_sd'] and round(r['gap_in_seed_sd'], 1)} seed SD; own-label flip max |dp| < 1e-6 in "
                  f"{r['own_label_flip_max_dp_runs_below_1e-6']} of {r['own_label_flip_runs']} runs (max {r['own_label_flip_max_dp_max']})"
                  + (f"; bootstrap (seed 42, 5 fold models) {fmt(b['d'])} [{fmt(b['ci'][0])}, {fmt(b['ci'][1])}], Holm p {a:.4g}" if b else
                     f"; bootstrap pending ({r['unit_problems']})"))
    RES["tables"]["K2_kt16_original_vs_fully_causal"] = k2

    # ---------------------------------------------------------------- K3: P2-05 paper budget, original vs fully causal
    MD += ["", "## K3. P2-05: KeenKT paper budget (lr chosen on fold-0 validation), original vs fully causal", ""]
    st1 = []
    for ds in KEEN_DS:
        for v in ("original", "causal_zp"):
            for lr in KEEN_STAGE1_LR:
                rs = one(dataset=ds, model="keenkt", version=v, budget=f"paper_lr{lr}", fold=0, seed=42)
                if len(rs) == 1:
                    d = jload(L.kit / rs[0]["path"]); st1.append({"dataset": ds, "version": v, "lr": lr,
                                                                    "valid_auc": d["original" if v == "original" else "causal_se"]["valid_auc"]})
    RES["tables"]["K3_stage1_validation"] = st1
    k3 = []
    for ds in KEEN_DS:
        lo_, lc_ = sel.get((ds, "original")), sel.get((ds, "causal_zp"))
        vals = {"original": {}, "causal_zp": {}}; nofs = {"original": {}, "causal_zp": {}}; flips = {"original": [], "causal_zp": []}
        units, up, miss = [], [], []
        for f in FOLDS:
            for s in KEEN_SEEDS:
                got = {}
                for v, lr in (("original", lo_), ("causal_zp", lc_)):
                    rs = one(dataset=ds, model="keenkt", version=v, budget=f"paper_lr{lr}", fold=f, seed=s) if lr else []
                    d, st = resolve(rs, lambda r: jload(L.kit / r["path"]), "paper-budget json")
                    if d is None:
                        miss.append(f"{v} f{f} s{s}: {st}"); continue
                    blk = d["original" if v == "original" else "causal_se"]
                    vals[v].setdefault(f, []).append(blk["A_test_auc_as_reported" if v == "original" else "A_test_auc"])
                    nofs[v].setdefault(f, []).append(blk["auc_no_future"]); flips[v].append(blk["own_label_flip_max_dp"])
                    got[v] = rs[0]
                if len(got) == 2 and got["original"].get("pred") and got["causal_zp"].get("pred"):
                    u = align_unit(nload(L.kit / got["original"]["pred"]), "A_original", nload(L.kit / got["causal_zp"]["pred"]), "A_causal",
                                   test_uids(kit, ds))
                    u["unit"] = f"f{f}_s{s}"; units.append(u)
                else:
                    up.append(f"f{f}_s{s}")
        mean = lambda t: float(np.mean([v for x in t.values() for v in x])) if t else None
        sd = seed_sd(vals["original"]); go, gc = mean(vals["original"]), mean(vals["causal_zp"])
        gap = (go - gc) if (go is not None and gc is not None) else None
        full = len(units) == len(FOLDS) * len(KEEN_SEEDS)
        b = cluster_boot(share_learner_index(units), A.B, rng_for(A.seed, f"K3|{ds}")) if full else None
        k3.append({"dataset": ds, "lr_original": lo_, "lr_causal": lc_, "original": go, "fully_causal": gc,
                   "no_future_original": mean(nofs["original"]), "no_future_causal": mean(nofs["causal_zp"]),
                   "n_original": sum(len(x) for x in vals["original"].values()), "n_causal": sum(len(x) for x in vals["causal_zp"].values()),
                   "seed_sd_original": sd, "gap": gap, "gap_in_seed_sd": (gap / sd) if (sd and gap is not None) else None,
                   "causal_own_label_flip_runs_below_1e-6": int(sum(x < TOL for x in flips["causal_zp"])), "causal_runs": len(flips["causal_zp"]),
                   "original_own_label_flip_max_dp_range": [min(flips["original"]), max(flips["original"])] if flips["original"] else None,
                   "missing": miss, "unit_problems": up, "boot": b})
    for r, a in zip(k3, holm([x["boot"]["p"] if x["boot"] else None for x in k3])):
        r["p_holm"] = a; b = r["boot"]
        MD.append(f"- {r['dataset']} (lr original {r['lr_original']}, causal {r['lr_causal']}): original {fmt(r['original'])} ({r['n_original']} runs) "
                  f"vs fully causal {fmt(r['fully_causal'])} ({r['n_causal']} runs); gap {fmt(r['gap'])} = "
                  f"{r['gap_in_seed_sd'] and round(r['gap_in_seed_sd'], 1)} seed SD; causal own-label flip < 1e-6 in "
                  f"{r['causal_own_label_flip_runs_below_1e-6']} of {r['causal_runs']} runs"
                  + (f"; bootstrap ({b['n_units']} fold models x seeds) {fmt(b['d'])} [{fmt(b['ci'][0])}, {fmt(b['ci'][1])}], Holm p {a:.4g}" if b
                     else f"; bootstrap pending ({len(r['unit_problems'])} units without both prediction files)"))
    RES["tables"]["K3_p2_05_paper_budget"] = k3

    # ---------------------------------------------------------------- FINER (3 seeds)
    MD += ["", "## F. FINER (question level; versions official / fixed / fixed+OOF; seeds 1-3 x 5 folds)", ""]
    ftab = []
    for ds in FINER_DS:
        vers = sorted({r["version"] for r in one(dataset=ds, model="finer")})
        vals, flags = {}, []
        for v in vers:
            for f in FOLDS:
                for s in FINER_SEEDS:
                    d, st = resolve(one(dataset=ds, model="finer", version=v, fold=f, seed=s), lambda r: jload(L.kit / r["path"]), "finer json")
                    if d is None:
                        flags.append(f"{v} f{f} s{s}: {st}"); continue
                    if d.get("variant", "").replace("+oof", "_oof") != v or int(d.get("fold", -9)) != f:
                        flags.append(f"{v} f{f} s{s}: content says variant {d.get('variant')} fold {d.get('fold')}")
                    vals.setdefault(v, {})[(f, s)] = d["test_auc"]
        row = {"dataset": ds, "flags": flags}
        for v, t in vals.items():
            a = np.array(list(t.values()))
            row[v] = {"n": len(a), "mean": float(a.mean()), "sd_over_runs": float(a.std(ddof=1)) if len(a) > 1 else None,
                      "seed_sd": seed_sd({f: [t[(f, s)] for s in FINER_SEEDS if (f, s) in t] for f in FOLDS})}
        for i, v1 in enumerate(sorted(vals)):
            for v2 in sorted(vals)[i + 1:]:
                common = sorted(set(vals[v1]) & set(vals[v2]))
                if common:
                    dd = {f: [vals[v1][(f, s)] - vals[v2][(f, s)] for s in FINER_SEEDS if (f, s) in common] for f in FOLDS}
                    allv = [x for xs in dd.values() for x in xs]
                    row[f"{v1} - {v2}"] = {"n_pairs": len(allv), "mean": float(np.mean(allv)), "seed_sd_of_diff": seed_sd(dd)}
        ftab.append(row)
        MD.append(f"- {ds}: " + "; ".join(f"{v} {fmt(row[v]['mean'])} ± {fmt(row[v]['sd_over_runs'])} (n {row[v]['n']}, seed SD {fmt(row[v]['seed_sd'], nd=3)})"
                                         for v in sorted(vals)))
        MD.append("  paired by (fold, seed): " + "; ".join(f"{k} {fmt(x['mean'])}" for k, x in row.items() if " - " in k))
        if flags:
            MD.append(f"  ledger flags: {flags[:6]}{' ...' if len(flags) > 6 else ''}")
    rule = []
    for row in ftab:
        n_full = len(FOLDS) * len(FINER_SEEDS)
        if "fixed" in row and "fixed_oof" in row and row["fixed"]["seed_sd"] and row["fixed"]["n"] == n_full and row["fixed_oof"]["n"] == n_full:
            rule.append(bool(row["fixed"]["mean"] - row["fixed_oof"]["mean"] > 3 * row["fixed"]["seed_sd"]))
        else:
            rule.append(None)                                      # missing / unresolved cells: no verdict
    fin_ok = len(rule) == len(FINER_DS) and all(x is True for x in rule)
    note("FINER 'CaRe-KT's fix is incomplete' (version 3 below version 2 by > 3 seed SD of version 2, both datasets): "
         + ("criterion MET" if fin_ok else ("not met" if all(x is not None for x in rule) else "pending (incomplete)")))
    RES["tables"]["finer"] = ftab

    # ---------------------------------------------------------------- DenoiseKT absolute (ledger with model key)
    MD += ["", "## D. DenoiseKT (question level), selected configuration, 3 seeds x 5 folds vs the paper", ""]
    bl = {}
    for r in one(source="baselines_cluster"):
        bl.setdefault((r["dataset"], r["model"], str(r["fold"])), []).append(r)
    dtab = []
    for ds, (lr, do) in DN_CFG.items():
        plain, window, probs = {}, {}, []
        for f in FOLDS:
            for s in DN_SEEDS:
                rs = one(dataset=ds, model="denoisekt", version="official", budget=f"lr{lr}_do{do}", fold=f, seed=s)
                if s == "A":
                    v, st = resolve(rs, lambda r: auc_from_npy(L.kit / r["path"]), "seed-A predictions")
                    w = None
                    # R1-ERR-1 (addendum 1a, 5.10): seed A's window_testauc is read from the tuning run's own record,
                    # results_tune/lr<lr>_do<dropout>/<dataset>_denoisekt_f<k>/results.jsonl, not from baselines_cluster.jsonl.
                    # Same matching as before (finished line, learning rate and dropout from train_args; the last match wins).
                    tune = kit / "results_tune" / f"lr{lr}_do{do}" / f"{ds}_denoisekt_f{f}" / "results.jsonl"
                    for _, x in (jlines(tune) if tune.exists() else []):
                        ta = " ".join(str(x.get("train_args") or "").split()).split()
                        if x.get("dataset") == ds and x.get("model") == "denoisekt" and x.get("fold") == f and x.get("rc") == 0 \
                                and num(x.get("testauc")) is not None and "error" not in x \
                                and "--learning_rate" in ta and "--dropout" in ta and num(ta[ta.index("--learning_rate") + 1]) == num(lr) \
                                and num(ta[ta.index("--dropout") + 1]) == num(do):
                            w = num(x.get("window_testauc"))
                else:
                    v, st = resolve(rs, lambda r: r["rec"]["testauc"], "results_seed line")
                    w = num(rs[0]["rec"].get("window_testauc")) if len(rs) == 1 else None
                if v is None:
                    probs.append(f"f{f} s{s}: {st}"); continue
                plain.setdefault(f, []).append(float(v))
                if w is not None:
                    window.setdefault(f, []).append(w)
        row = {"dataset": ds, "config": f"lr {lr}, dropout {do} (dropout 0.05 is outside the paper's 0.1-0.5 grid)" if do == "0.05" else f"lr {lr}, dropout {do}",
               "paper": PAPER_DN[ds], "problems": probs}
        for name, t in (("plain", plain), ("window", window)):
            allv = [v for x in t.values() for v in x]
            if not allv:
                row[name] = None; continue
            mu, sd = float(np.mean(allv)), seed_sd(t)
            complete = len(allv) == len(FOLDS) * len(DN_SEEDS)
            verdict = ("pending (incomplete)" if not complete or sd is None else
                       "reproduced (paper within mean ± 2 seed SD)" if abs(PAPER_DN[ds] - mu) <= 2 * sd else "not reproduced (under the stated protocol)")
            row[name] = {"n": len(allv), "mean": mu, "seed_sd": sd, "paper_minus_ours": PAPER_DN[ds] - mu,
                         "gap_in_seed_sd": (PAPER_DN[ds] - mu) / sd if sd else None, "verdict": verdict}
        row["primary"] = A.denoise_primary or "not designated (P2M7 addendum)"
        dtab.append(row)
        for name in ("plain", "window"):
            x = row[name]
            MD.append(f"- {ds} [{name}{' = primary' if A.denoise_primary == name else ''}] ({row['config']}): "
                      + (f"ours {fmt(x['mean'])} over {x['n']} runs, seed SD {fmt(x['seed_sd'], nd=3)}; paper {fmt(PAPER_DN[ds])}; "
                         f"paper - ours = {x['gap_in_seed_sd'] and round(x['gap_in_seed_sd'], 1)} seed SD -> {x['verdict']}" if x else "no values"))
        if probs:
            MD.append(f"  ledger problems: {probs}")
    RES["tables"]["denoisekt"] = dtab

    # ---------------------------------------------------------------- baselines (unique keys) for P2-08 and N2.3
    def base_val(ds, mdl, field):
        """mean over the 5 folds of pyKT default runs in baselines_cluster.jsonl, one record per fold (duplicates resolved)."""
        vs, probs = [], []
        for f in FOLDS:
            rs = [r for r in bl.get((ds, mdl, str(f)), []) if r["budget"] == "pykt_default"]
            v, st = resolve(rs, lambda r: num(r["rec"].get(field)), field)
            if v is None:
                probs.append(f"f{f}: {st}")
            else:
                vs.append(v)
        return (float(np.mean(vs)) if len(vs) == len(FOLDS) else None), probs

    MD += ["", "## E. Evaluation unit (P2-08): KC level vs question level, 5-fold means; kcmask", ""]
    etab = []
    for ds in sorted({k[0] for k in bl}):
        for mdl in KCMASK_MODELS:
            if not any(bl.get((ds, mdl, str(f))) for f in FOLDS):
                continue
            kc, p1_ = base_val(ds, mdl, "testauc"); qu, p2_ = base_val(ds, mdl, "oriauclate_mean")
            row = {"dataset": ds, "model": mdl, "kc_level": kc, "question_level_late_mean": qu,
                   "inflation": (kc - qu) if (kc is not None and qu is not None) else None, "problems": p1_ + p2_}
            for ver, key in (("kcmask", "kcmask"), ("kcdedup", "kcdedup")):
                ks = []
                for f in FOLDS:
                    rs = one(model=mdl, version=ver, fold=f)
                    rs = [r for r in rs if r["dataset"] in (ds, f"{ds}_kcdedup")]
                    v, st = resolve(rs, lambda r: jload(L.kit / r["path"]), ver)
                    if v is not None:
                        ks.append(v)
                if len(ks) == len(FOLDS):
                    row[key] = {"first_rows_only": nmean([k.get("auc_first") for k in ks]),
                                "sibling_rows_only": nmean([k.get("auc_repeat") for k in ks]),
                                "share_sibling": nmean([k.get("share_repeat") for k in ks])}
            etab.append(row)
            MD.append(f"- {ds} {mdl}: KC {fmt(kc)} vs question {fmt(qu)} -> {fmt(row['inflation'])}"
                      + (f"; KC without siblings {fmt(row['kcmask']['first_rows_only'])}" if "kcmask" in row else ""))
    RES["tables"]["eval_unit"] = etab

    MD += ["", "## N. Reproduction gaps (N2.3): each method's own baselines, same split and unit (RobustKT removed)", ""]
    ntab = []
    for paper, tab in PAPER_TAB.items():
        unit = tab["unit"]
        for ds, cols in tab.items():
            if ds == "unit":
                continue
            meth = "denoisekt" if "denoisekt" in cols else "keenkt"
            if meth == "denoisekt":
                x = next((r["plain"] for r in dtab if r["dataset"] == ds), None); om = {"plain": x and x["mean"]}
                xw = next((r["window"] for r in dtab if r["dataset"] == ds), None); om["window"] = xw and xw["mean"]
            else:
                om = {"kt16_budget": next((r["reported"] for r in k1 if r["dataset"] == ds), None),
                      "paper_budget_P2_05": next((r["original"] for r in k3 if r["dataset"] == ds), None)}
            for b_, pv in cols.items():
                if b_ == meth:
                    continue
                ob, probs = base_val(ds, b_, "oriauclate_mean" if unit == "question" else "testauc")
                if ob is None and unit == "question":
                    ob, probs = base_val(ds, b_, "testauc")
                row = {"paper": paper, "dataset": ds, "baseline": b_, "paper_gain": cols[meth] - pv, "ours_method": om, "ours_baseline": ob,
                       "ours_gain": {k: (v - ob) if (v is not None and ob is not None) else None for k, v in om.items()},
                       "env_shift_baseline": (ob - pv) if ob is not None else None, "problems": probs}
                ntab.append(row)
                MD.append(f"- {paper} {ds}: {meth} vs {b_}: paper gain {fmt(row['paper_gain'])}; ours gain "
                          + ", ".join(f"{k} {fmt(v)}" for k, v in row["ours_gain"].items()) + f"; baseline shift {fmt(row['env_shift_baseline'])}")
    RES["tables"]["repro_gap"] = ntab

    # ---------------------------------------------------------------- P2-11 seeds, leap
    MD += ["", "## S. P2-11 question-level AKT / simpleKT, 3 seeds; P2-10 leap reconstruction", ""]
    stab = []
    for ds in P211_DS + ((COMPANION_SEED_DS) if A.include_companion_seed_files else ()):
        for mdl in P211_MODELS:
            t, probs = {}, []
            for f in FOLDS:
                for s in (0, 1, 2):
                    v, st = resolve(one(dataset=ds, model=mdl, version="question_level", fold=f, seed=s),
                                    lambda r: jload(L.kit / r["path"])["test"]["auc"], "kt17 plugin")
                    if v is None:
                        probs.append(f"f{f} s{s}: {st}")
                    else:
                        t.setdefault(f, []).append(v)
            allv = [v for x in t.values() for v in x]
            if allv:
                stab.append({"dataset": ds, "model": mdl, "n": len(allv), "mean": float(np.mean(allv)), "seed_sd": seed_sd(t), "problems": probs})
    for mdl in P211_MODELS:                                     # AS2015: pyKT's own model, seeds default / 1 / 2
        t, probs = {}, []
        for f in FOLDS:
            for s in ("default", 1, 2):
                rs = [r for r in bl.get(("assist2015", mdl, str(f)), []) if r["budget"] == "pykt_default"] if s == "default" else \
                    one(dataset="assist2015", model=mdl, budget="pykt_default", fold=f, seed=s)
                v, st = resolve(rs, lambda r: num(r["rec"].get("testauc")), "pyKT line")
                if v is None:
                    probs.append(f"f{f} s{s}: {st}")
                else:
                    t.setdefault(f, []).append(v)
        allv = [v for x in t.values() for v in x]
        if allv:
            stab.append({"dataset": "assist2015", "model": mdl, "n": len(allv), "mean": float(np.mean(allv)), "seed_sd": seed_sd(t), "problems": probs})
    for r in stab:
        MD.append(f"- {r['dataset']} {r['model']}: {fmt(r['mean'])} over {r['n']} runs, seed SD {fmt(r['seed_sd'], nd=3)}"
                  + (f" (missing {len(r['problems'])})" if r["problems"] else ""))
    RES["tables"]["p2_11_seeds"] = stab
    leap = []
    for mdl in LEAP_MODELS:
        vs = [jload(L.kit / r["path"])["test"]["auc"] for f in FOLDS for r in one(dataset="assist2009_leap", model=mdl, fold=f)[:1]]
        if vs:
            leap.append({"model": mdl, "n_folds": len(vs), "mean_test_auc": float(np.mean(vs))})
            MD.append(f"- leap reconstruction {mdl}: {fmt(float(np.mean(vs)))} over {len(vs)} folds (descriptive)")
    RES["tables"]["leap_recon"] = leap

    # ---------------------------------------------------------------- audits (P2M3)
    MD += ["", "## A. Prefix audit recount (pass = c responds; a, b, d, e measured and < 1e-6)", ""]
    raw = {}
    for run, (dss, models, length, role) in AUDIT_RUNS.items():
        for ds in dss:
            p = kit / "p2_results" / run / ds / f"audit_{ds}.json"
            raw[(run, ds)] = jload(p) if p.exists() else None
    for (run, ds), d in raw.items():                               # per-model ledger rows
        if d is None:
            continue
        for mdl in d:
            L.add(ds, mdl, f"audit:{run}", f"len{AUDIT_RUNS[run][2]}", "-", "init0", "kt19b", kit / "p2_results" / run / ds / f"audit_{ds}.json",
                  role="audit_record")
    main_tab, counts = {}, {}
    for ds in AUD_DS:
        models = list(AUDIT_DEFAULT) + sorted({m for (run, d_), x in raw.items() if d_ == ds and x for m in x} - set(AUDIT_DEFAULT))
        for mdl in models:
            fix = [(run, raw[(run, ds)][mdl]) for run, (dss, ms, ln, role) in AUDIT_RUNS.items()
                   if role == "fix" and ds in dss and raw.get((run, ds)) and mdl in raw[(run, ds)]]
            mrec = raw.get(("audit_kt19b", ds)) or {}
            absent = [run for run, (dss, ms, ln, role) in AUDIT_RUNS.items()
                      if role == "fix" and ds in dss and mdl in ms and not (raw.get((run, ds)) and mdl in raw[(run, ds)])]
            if fix:
                st, det = combine_fix([audit_status(r) for _, r in fix]) if len(fix) > 1 else audit_status(fix[0][1])
                src = [run for run, _ in fix]; rows = [audit_row(r) for _, r in fix]
            else:
                st, det = audit_status(mrec.get(mdl)); src = ["audit_kt19b"]; rows = [audit_row(mrec.get(mdl))]
            main_tab.setdefault(mdl, {})[ds] = {"status": st, "detail": det, "sources": src, "records": rows,
                                                "expected_in_fix_run_but_absent": absent}
            counts.setdefault(ds, {}).setdefault(st, 0); counts[ds][st] += 1
    both = sorted(m for m, x in main_tab.items() if all(x.get(ds, {}).get("status") == "pass" for ds in AUD_DS))
    RES["tables"]["audit_main"] = {"per_model": main_tab, "counts": counts, "pass_both_datasets": both}
    for ds in AUD_DS:
        MD.append(f"- {ds}, length 200: " + ", ".join(f"{STATUS_ZH[k]} {v}" for k, v in sorted(counts.get(ds, {}).items())))
    MD.append(f"- pass on both datasets: {len(both)} models")
    MD += ["", "| model | " + " | ".join(AUD_DS) + " |", "|---|" + "---|" * len(AUD_DS)]
    for mdl, x in main_tab.items():
        MD.append(f"| {mdl} | " + " | ".join(f"{STATUS_ZH[x[ds]['status']]}{(' ' + ','.join(map(str, x[ds]['detail']))) if x[ds]['detail'] else ''}"
                                            f"{' [' + '+'.join(s.replace('audit_kt19b', 'main').replace('main_', '') for s in x[ds]['sources']) + ']' if x[ds]['sources'] != ['audit_kt19b'] else ''}"
                                            for ds in AUD_DS) + " |")
    side = []
    for run, (dss, models, length, role) in AUDIT_RUNS.items():
        if role not in ("len100", "skvmn"):
            continue
        for ds in dss:
            d = raw.get((run, ds)) or {}
            for mdl in models:
                r = audit_row(d.get(mdl)); r.update({"run": run, "dataset": ds, "model": mdl, "length": length}); side.append(r)
    RES["tables"]["audit_len100_skvmn"] = side
    for run in ("audit_kt19b_len100", "audit_skvmn", "audit_skvmn_len100"):
        sub = [r for r in side if r["run"] == run]
        cnt = {}
        for r in sub:
            cnt[r["status"]] = cnt.get(r["status"], 0) + 1
        MD.append(f"- {run}: " + ", ".join(f"{STATUS_ZH[k]} {v}" for k, v in sorted(cnt.items()))
                  + "; not passing: " + ", ".join(f"{r['dataset']}/{r['model']} {STATUS_ZH[r['status']]} {','.join(map(str, r['detail']))}"
                                                  for r in sub if r["status"] != "pass")[:900])
    k17 = []
    for r in one(version="audit_kt17"):
        d = jload(L.kit / r["path"])
        for rec in (d if isinstance(d, list) else [d]):
            x = audit_row(rec, "kt17"); x.update({"dataset": r["dataset"], "model": r["model"], "tag": rec.get("tag") if isinstance(rec, dict) else None})
            k17.append(x)
    RES["tables"]["audit_kt17"] = k17
    MD.append("- kt17 re-implementations: " + "; ".join(f"{x['dataset']}/{x['model']}/{x['tag']} {STATUS_ZH[x['status']]}" for x in k17))

    # ---------------------------------------------------------------- positive-control matrix
    MD += ["", "## P. Positive controls: 8 backbones x 6 injections x 4 strengths x 2 datasets, with the clean baseline", "",
           "Cells: D detected, M missed, NB clean baseline fails (a)/(b) or (c) does not respond, NA record missing.", ""]
    pc = {}
    for run in POSCTL_RUNS:
        for ds in AUD_DS:
            p = kit / "p2_results" / run / ds / f"positive_controls_{ds}.json"
            pc[(run, ds)] = jload(p) if p.exists() else {}
    mat = {}
    for ds in AUD_DS:
        for bb in POSCTL_BACKBONES:
            src = "posctl_kt19b_que" if bb in POSCTL_RUNS["posctl_kt19b_que"] else "posctl_kt19b"
            rec = pc[(src, ds)].get(bb)
            clean = rec.get("clean") if isinstance(rec, dict) else None
            inj = rec.get("injected", {}) if isinstance(rec, dict) else {}
            cells = {f"{k}@{e}": posctl_cell(clean, inj.get(f"{k}@{e}")) for k in POSCTL_KINDS for e in POSCTL_EPS}
            mat.setdefault(ds, {})[bb] = {"source": src, "clean": audit_row(clean) if isinstance(clean, dict) else
                                          {"status": "error" if isinstance(rec, dict) and "error" in rec else "missing"},
                                          "cells": cells, "error": (rec or {}).get("error") if isinstance(rec, dict) else None}
    summ = {}
    for k in POSCTL_KINDS:
        cells = [mat[ds][bb]["cells"][f"{k}@{e}"] for ds in AUD_DS for bb in POSCTL_BACKBONES for e in REGISTERED_EPS]
        missed = [f"{ds}/{bb}@{e}" for ds in AUD_DS for bb in POSCTL_BACKBONES for e in REGISTERED_EPS if mat[ds][bb]["cells"][f"{k}@{e}"] == "M"]
        nev = [f"{ds}/{bb}@{e}" for ds in AUD_DS for bb in POSCTL_BACKBONES for e in REGISTERED_EPS if mat[ds][bb]["cells"][f"{k}@{e}"] in ("NB", "NA")]
        lab = "detectable" if all(c == "D" for c in cells) else ("missed combinations" if missed else "incomplete")
        floor = sum(mat[ds][bb]["cells"][f"{k}@1e-06"] == "D" for ds in AUD_DS for bb in POSCTL_BACKBONES)
        summ[k] = {"detected": sum(c == "D" for c in cells), "of": len(cells), "label": lab, "missed": missed, "not_evaluable": nev,
                   "detected_at_1e-6": floor}
        MD.append(f"- {k}: {summ[k]['detected']}/{summ[k]['of']} cells (strengths 1, 1e-2, 1e-4) -> {lab}"
                  + (f"; missed {missed[:8]}{' ...' if len(missed) > 8 else ''}" if missed else "")
                  + (f"; not evaluable {len(nev)}" if nev else "") + f"; at 1e-6 detected {floor}/{2 * len(POSCTL_BACKBONES)} (descriptive)")
    for ds in AUD_DS:
        MD += ["", f"### {ds}", "", "| backbone | clean a | clean b | clean c | clean d | clean e | clean status | " +
               " | ".join(f"{k[:8]}@{e}" for k in POSCTL_KINDS for e in POSCTL_EPS) + " |",
               "|---|" + "---|" * (6 + len(POSCTL_KINDS) * len(POSCTL_EPS))]
        for bb in POSCTL_BACKBONES:
            x = mat[ds][bb]; c = x["clean"]
            g = lambda k: ("–" if c.get(k) is None else f"{c[k]:.1e}")
            MD.append(f"| {bb} | {g('a')} | {g('b')} | {g('c')} | {g('d')} | {g('e')} | {STATUS_ZH[c['status']]} | "
                      + " | ".join(x["cells"][f"{k}@{e}"] for k in POSCTL_KINDS for e in POSCTL_EPS) + " |")
    RES["tables"]["positive_controls"] = {"matrix": mat, "summary": summ}

    # ---------------------------------------------------------------- write
    write_ledger(L, OUT, sel, "p2_05_selection.json (fold-0 validation)")
    RES["opened_files"] = sorted(set(OPENED))
    with open(OUT / "p2_stats2.json", "w", encoding="utf-8") as fh:
        json.dump(RES, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(OUT / "p2_stats2.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(MD) + "\n")
    print("\n".join(MD))
    print(f"\nopened {len(set(OPENED))} result files; outputs in {OUT}")
    return 0


def auc_from_npy(p):
    z = nload(p)
    return auc_plain(z[3], z[2])                                  # (row, position, p, y) layout, as v1


def write_ledger(L, OUT, sel, sel_src):
    dup, miss = L.duplicates(), L.missing()
    rows = [{k: v for k, v in r.items() if k != "rec"} for r in L.rows]
    out = {"n_rows": len(rows), "by_role": {}, "duplicates": dup, "missing": miss, "unrecognised": L.unrecognised, "void": L.void,
           "containers": L.containers, "notes": L.notes, "p2_05_selection": {f"{k[0]}|{k[1]}": v for k, v in sel.items()},
           "p2_05_selection_source": sel_src, "rows": rows}
    for r in rows:
        out["by_role"][r["role"]] = out["by_role"].get(r["role"], 0) + 1
    with open(OUT / "ledger.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    md = ["# This study: result ledger (unique key: dataset, model, version, budget, fold, seed)", "",
          f"rows {len(rows)}; by role {out['by_role']}", f"P2-05 selected lr ({sel_src}): {out['p2_05_selection']}", "",
          "## Duplicate keys", ""] + ([f"- {k}: {v}" for k, v in dup.items()] or ["- none"]) + \
         ["", "## Missing cells of the expected grids", ""] + \
         ([f"- {lab}: {len(v)} missing, e.g. {v[:5]}" for lab, v in miss.items()] or ["- none"]) + \
         ["", "## Unrecognised names (not used in any table)", ""] + ([f"- {u}" for u in L.unrecognised] or ["- none"]) + \
         ["", "## Void (never opened)", ""] + ([f"- {u}" for u in L.void] or ["- none"]) + \
         ["", "## Containers (keys inside the file)", ""] + [f"- {c['path']}: {c['what']}" for c in L.containers] + \
         ["", "## Notes", ""] + ([f"- {n}" for n in L.notes] or ["- none"]) + \
         ["", "## Rows per source and role", ""]
    cnt = {}
    for r in rows:
        k = (r["source"], r["role"], r["version"], r["budget"]); cnt[k] = cnt.get(k, 0) + 1
    md += [f"- {k[0]} | {k[1]} | {k[2]} | {k[3]}: {v}" for k, v in sorted(cnt.items())]
    with open(OUT / "ledger.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")


if __name__ == "__main__":
    sys.exit(main())
