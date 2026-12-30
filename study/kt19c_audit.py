"""Prefix audit with IN-NETWORK controls on randomly initialised networks (this study, P2M4 / G4; G6 switches).

Public perturbation driver. Construction and threshold decisions differ from the earlier injection driver.
  * more coverage: --n_batches test batches (default 20) x --n_cuts random cuts per row (default 3) x --init_seeds
    (default 0,1,2); every check is pooled over all batches and cuts;
  * --rerandomize_zero_init off|on|both: parameters that are all zero after construction (e.g. the n_pid+1 difficulty
    tables that AKT-family models and KeenKT set to 0 in reset(), which hide the question-id path at initialisation)
    are drawn again from N(0, 0.1^2); "both" audits every model twice (as built, re-randomised);
  * in-network controls (faults inside the network, not added to the output logit as kt19b --inject does):
      keenkt_original   KeenKT as released (SE gate over all steps; zero_pad ignored)       expected to read a,b
      keenkt_zpfix      only the zero_pad of the strictly-past attention applied             expected to read a,b
      keenkt_gatefix    only the causal SE gate (row 0 of the attention still uniform)      expected to read a,b
      keenkt_causal     both fixes                                                           expected to pass
      akt_shift1        pyKT AKT with every attention mask moved one step forward
                        (mask k -> k+1: the retriever sees step t, the encoders see t+1)     expected to read a,b,d
      simplekt_shift1   pyKT simpleKT, same shift (the retriever sees the response at t)    expected to read b
      dkt_bidir         pyKT DKT with a bidirectional LSTM                                   expected to read a,b,d
      akt / simplekt / dkt the unshifted references (same initial weights)                 expected to pass
      skvmn_clonefix    pyKT SKVMN with hx = hx.clone() before the in-place hidden-state copy (G6)
    KeenKT is loaded from --keenkt_dir (folder containing keenkt/) and built with the released configuration
    (d_model 128, d_ff 256, 2 blocks, use_CL on - inactive in eval mode); variants are the kt16b/kt16c patches;
  * a pass needs finite checks a-e, a finite repeat below tolerance and a responding control c.
    The four perturbations a, b, d and e must each have max |dp| below the tolerance.
    "LEAKS: reads x" if any of a/b/d/e moves; otherwise "inconclusive" (control silent or a check not measured);
    nondeterministic models (same input twice gives different outputs) are flagged;
    for the controls above, "detected_as_intended" = every expected check fails (leak controls) or the run passes
    (references, keenkt_causal), in every init seed and re-randomisation mode;
  * --float64 (G6): default dtype float64 and model.double(), predictions compared in float64;
  * --fixtures: CPU-only synthetic check of the audit itself, no pyKT needed: a constant predictor (must be
    "inconclusive"), a history-only predictor (must pass), and predictors that read r_t, later responses, the next
    item id, or the sequence mean (must fail exactly as constructed); exits 1 if any fixture is judged wrongly.
Checks (as kt19b): for a cut u per row: (a) flip responses > u, (b) flip only r_u, (c) flip responses < u (control,
must change p_u), (d) item ids > u replaced by other valid ids, (e) everything after u removed; a/d/e compare all
predictions at positions <= u, b/c the prediction at u; (f1) reversed batch order, (f2) odd rows' responses flipped,
(f3) first two rows alone (batch-mate paths; judged at 1e-5, flagged above 1e-4).

python -I kt19c_audit.py <pyKT repo> --dataset assist2009 --models ctl --init_seeds 0 --label ctl --out ../p2_results/audit_kt19c/assist2009
       model groups: ctl, keen, g1, g1s (skvmn), g1g (gkt), g2, g3, g4, enh, all (= g1..g4 incl. g1s/g1g; cdfkt needs env_mamba)
python -I kt19c_audit.py --fixtures
"""
import argparse
import ast
import contextlib
import inspect
import json
import os
import re
import sys
import textwrap
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import one_hot

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("repo", nargs="?", default=""); ap.add_argument("--models", default="all"); ap.add_argument("--dataset", default="assist2009")
ap.add_argument("--out", default=str(HERE.parent / "p2_results" / "audit_kt19c")); ap.add_argument("--label", default="")
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--n_batches", type=int, default=20); ap.add_argument("--n_cuts", type=int, default=3)
ap.add_argument("--init_seeds", default="0,1,2"); ap.add_argument("--rerandomize_zero_init", default="both", choices=["off", "on", "both"])
ap.add_argument("--keenkt_dir", default=str(HERE.parent / "downloads_untrusted" / "ext"))
ap.add_argument("--patch_skvmn_clone", action="store_true", help="also audit skvmn_clonefix whenever skvmn is audited")
ap.add_argument("--float64", action="store_true"); ap.add_argument("--cut_len", type=int, default=0)
ap.add_argument("--tol", type=float, default=1e-6); ap.add_argument("--tag", default="")
ap.add_argument("--fixtures", action="store_true")
ap.add_argument("--quiet_verdicts", action="store_true", help="smoke tests: log only ok / error per model (the JSON keeps everything)")
ap.add_argument("--no_cudnn", action="store_true", help="diagnostic: torch.backends.cudnn.enabled = False")
ap.add_argument("--allow-placeholders", action="store_true", help="Opt in to diagnostic stand-ins in a scratch tree")
A = ap.parse_args()
if min(A.n_cuts, A.n_batches, A.batch) <= 0:
    ap.error("positive cut, batch and batch-size counts required")
if not np.isfinite(A.tol) or A.tol <= 0:
    ap.error("positive finite tolerance required")
ASSETS = {}
if A.no_cudnn:
    torch.backends.cudnn.enabled = False
OUT = Path(A.out).resolve()                     # resolve before any chdir
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# kt19b's 38 models minus cdfkt (needs env_mamba: run separately); SKVMN and GKT are slow (Python loops) and get their
# own groups; the five *_enhance_pro models build only on the jiuzhang text datasets (they raise on AS2009 / NIPS34),
# so they are listed in "enh" and left out of "all"
G1 = ["dkt", "dkt+", "dkvmn", "deep_irt", "kqn", "atkt", "atktfix", "dimkt"]
G1S, G1G = ["skvmn"], ["gkt"]
G2 = ["sakt", "saint", "akt", "simplekt", "sparsekt", "stablekt", "extrakt", "folibikt", "robustkt", "dtransformer"]
G3 = ["cskt", "ukt", "hcgkt", "fluckt", "lefokt_akt", "denoisekt", "cgmkt", "atdkt"]
G4 = ["qdkt", "qikt", "iekt", "rekt"]
ENH = ["dkt_enhance_pro", "sakt_enhance_pro", "dkvmn_enhance_pro", "akt_enhance_pro_qid", "simplekt_enhance_pro_qid"]
GROUPS = {"ctl": ["akt", "akt_shift1", "simplekt", "simplekt_shift1", "dkt", "dkt_bidir"],
          "keen": ["keenkt_original", "keenkt_gatefix", "keenkt_zpfix", "keenkt_causal"],
          "g1": G1, "g1s": G1S, "g1g": G1G, "g2": G2, "g3": G3, "g4": G4, "enh": ENH, "all": G1 + G1S + G1G + G2 + G3 + G4}
EXPECT = {"keenkt_original": {"a", "b"}, "keenkt_zpfix": {"a", "b"}, "keenkt_gatefix": {"a", "b"}, "keenkt_causal": "pass",
          "akt_shift1": {"a", "b", "d"}, "simplekt_shift1": {"b"}, "dkt_bidir": {"a", "b", "d"},
          "akt": "pass", "simplekt": "pass", "dkt": "pass"}
BASE = {"akt_shift1": "akt", "simplekt_shift1": "simplekt", "dkt_bidir": "dkt", "skvmn_clonefix": "skvmn"}


# =============================================================================== perturbations (as kt19b)
def flip(dcur, mask_full):
    d = dict(dcur)
    r_full = torch.cat((dcur["rseqs"][:, 0:1], dcur["shft_rseqs"]), 1).clone()
    mask_full = mask_full.to(r_full.device)
    r_full[mask_full] = 1 - r_full[mask_full]
    d["rseqs"] = r_full[:, :-1].to(dcur["rseqs"].dtype); d["shft_rseqs"] = r_full[:, 1:].to(dcur["shft_rseqs"].dtype)
    return d


def _tensor_keys(dcur, B):
    return [k for k, v in dcur.items() if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B]


def future_items(dcur, after_full):
    d = dict(dcur)
    for k in ["qseqs", "cseqs"]:
        if k not in dcur or not torch.is_tensor(dcur[k]) or dcur[k].numel() == 0:
            continue
        full = torch.cat((dcur[k][:, 0:1], dcur["shft_" + k]), 1).clone()
        valid = full[full > 0]
        if valid.numel() == 0:
            continue
        hi = int(valid.max())
        af = after_full.to(full.device)
        af = af[..., None].expand_as(full) if full.dim() == 3 else af
        sel = af & (full > 0)
        full[sel] = (full[sel] % hi) + 1
        d[k] = full[:, :-1].to(dcur[k].dtype); d["shft_" + k] = full[:, 1:].to(dcur[k].dtype)
    return d


def truncate(dcur, after_full):
    d = dict(dcur)
    for k in ["qseqs", "cseqs", "rseqs", "tseqs", "sdseqs", "qdseqs"]:
        if k not in dcur or not torch.is_tensor(dcur[k]) or dcur[k].numel() == 0 or ("shft_" + k) not in dcur:
            continue
        full = torch.cat((dcur[k][:, 0:1], dcur["shft_" + k]), 1).clone()
        af = after_full.to(full.device)
        full[af[..., None].expand_as(full) if full.dim() == 3 else af] = 0
        d[k] = full[:, :-1]; d["shft_" + k] = full[:, 1:]
    keep = ~after_full[:, 1:].to(dcur["masks"].device)
    d["masks"] = dcur["masks"] & keep
    if "smasks" in dcur:
        d["smasks"] = dcur["smasks"] & keep.to(dcur["smasks"].device)
    return d


def batch_mates(P, dcur, y0):
    B = dcur["masks"].shape[0]; keys = _tensor_keys(dcur, B); m = dcur["masks"].bool().to(y0.device)
    out = {}
    try:
        rev = torch.arange(B - 1, -1, -1)
        d1 = dict(dcur); d1.update({k: dcur[k][rev.to(dcur[k].device)] for k in keys})
        y1 = P(d1)[rev.to(y0.device)]
        out["f1_reverse_order_max_dp"] = float((y1 - y0).abs()[m].max())
        odd = torch.zeros(B, dtype=torch.bool); odd[1::2] = True
        full_odd = torch.zeros((B, dcur["masks"].shape[1] + 1), dtype=torch.bool); full_odd[odd] = True
        full_odd = full_odd.to(dcur["masks"].device) & torch.cat((torch.ones_like(dcur["masks"][:, :1]), dcur["masks"]), 1).bool()
        y2 = P(flip(dcur, full_odd))
        ev = (~odd).to(y0.device)[:, None] & m
        out["f2_flip_other_rows_max_dp"] = float((y2 - y0).abs()[ev].max())
        k2 = min(2, B); sub = torch.arange(k2)
        d3 = dict(dcur); d3.update({k: dcur[k][sub.to(dcur[k].device)] for k in keys})
        y3 = P(d3)
        out["f3_small_batch_max_dp"] = float((y3 - y0[:k2]).abs()[m[:k2]].max())
    except Exception as e:
        out["f_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


# =============================================================================== audit core (model-agnostic)
def audit_batch(P, dcur_in, rng, n_cuts):
    """P(batch dict) -> predictions in shifted coordinates [B, L-1] (index t-1 = full position t).
    The perturbations rebuild each sequence key from its full form (first element + shifted part). pyKT's loaders
    store seqs[:-1] * mask, so the unshifted key is 0 at the last valid step while the rebuilt one carries the real
    value there. That step only feeds predictions of later (unscored) positions in a causal model, but in a model that
    reads ahead it moves every prediction, so comparing a rebuilt input with the loader's input would add a change that
    no perturbation caused (kt19b compares against the loader's input). Here the baseline is the rebuilt batch with
    nothing perturbed (truncate with an empty mask rebuilds every key); the loader-vs-rebuilt difference is reported."""
    m = dcur_in["masks"].bool()
    dcur = truncate(dcur_in, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool, device=m.device))
    valid_full = torch.cat((torch.ones_like(m[:, :1]), m), 1)
    lens = valid_full.sum(1).cpu().numpy()
    keep = np.flatnonzero(lens >= 6)
    B, L = valid_full.shape
    dv = valid_full.device
    pos = torch.arange(L, device=dv)[None, :].expand(B, L)
    with torch.no_grad():
        y0 = P(dcur); y0b = P(dcur); y_loader = P(dcur_in)
        bm = batch_mates(P, dcur, y0)
    bm["_canon"] = float((y_loader - y0).abs()[m.to(y0.device)].max()) if y_loader.shape == y0.shape else float("nan")
    md = m.to(y0.device); shp = pos[:, 1:].to(y0.device)
    acc = {k: [] for k in "abcde"}
    for cut_no in range(n_cuts):
        u = np.full(B, -1)
        for b in keep:
            u[b] = rng.integers(2, lens[b] - 2)
        ut = torch.tensor(u, device=dv)[:, None]; has = torch.tensor(u >= 0, device=dv)[:, None]
        after = (pos > ut) & valid_full & has; at = (pos == ut) & valid_full & has; before = (pos < ut) & valid_full & has
        with torch.no_grad():
            ya = P(flip(dcur, after)); yb = P(flip(dcur, at)); yc = P(flip(dcur, before))
            yd = P(future_items(dcur, after)); ye = P(truncate(dcur, after))
        ut_d, has_d = ut.to(y0.device), has.to(y0.device)
        upto = (shp <= ut_d) & has_d & md
        at_u = (shp == ut_d) & has_d
        acc["a"].append((ya - y0).abs()[upto]); acc["b"].append((yb - y0).abs()[at_u]); acc["c"].append((yc - y0).abs()[at_u])
        acc["d"].append((yd - y0).abs()[upto])
        lim = min(ye.shape[1], y0.shape[1])
        acc["e"].append((ye[:, :lim] - y0[:, :lim]).abs()[upto[:, :lim]])
        # Optional private diagnostics for new executions only. Shifted column j predicts full position j+1.
        if hasattr(P, "_witness"):
            for kind, mask in (("a", upto), ("b", at_u), ("c", at_u), ("d", upto), ("e", upto[:, :lim])):
                changes = acc[kind][-1]
                if changes.numel() and torch.isfinite(changes).all():
                    maximum, where = changes.max(dim=0)
                    value = float(maximum)
                    if value > P._witness.get(kind, {}).get("max", -1.):
                        row, col = mask.nonzero(as_tuple=False)[int(where)].tolist()
                        sm = dcur_in.get("smasks")
                        scored = None if sm is None else bool(sm[row, col].item())
                        P._witness[kind] = dict(max=value, batch=P._batch_index, row=row, cut_index=cut_no,
                                                cut_position=int(u[row]), full_position=col + 1,
                                                valid=bool(m[row, col].item()), selected=scored)
    arr = {k: torch.cat(v).double().cpu().numpy() for k, v in acc.items()}
    return arr, float((y0b - y0).abs().max()), bm, int(len(keep))


def summarize(x, tol):
    if not x.size or not np.isfinite(x).all():
        return {"n": 0, "max": None, "mean": None, "share_gt_tol": None}
    return {"n": int(x.size), "max": float(x.max()), "mean": float(x.mean()), "share_gt_tol": float((x >= tol).mean())}


def run_audit(P, batches, rng, n_cuts, tol):
    pooled = {k: [] for k in "abcde"}; nondet = 0.0; rows = 0; fmax = {}; ferr = []; canon = 0.0
    bad_numeric = set()
    for batch_index, dcur in enumerate(batches):
        if hasattr(P, "_witness"):
            P._batch_index = batch_index
        arr, nd, bm, nr = audit_batch(P, dcur, rng, n_cuts)
        for k in pooled:
            if not np.isfinite(arr[k]).all():
                bad_numeric.add(k)
            pooled[k].append(arr[k])
        rebuilt = bm.pop("_canon")
        if not np.isfinite(nd):
            bad_numeric.add("repeat")
        if not np.isfinite(rebuilt):
            bad_numeric.add("canonical")
        nondet = max(nondet, nd); rows += nr
        canon = max(canon, rebuilt)
        for k, v in bm.items():
            if k == "f_error":
                ferr.append(v)
            elif not np.isfinite(v):
                ferr.append("nonfinite " + k)
            else:
                fmax[k] = max(fmax.get(k, 0.0), v)
    S = {k: summarize(np.concatenate(v) if v else np.zeros(0), tol) for k, v in pooled.items()}
    S.update({"rows_with_cut": rows, "batches": len(batches), "cuts_per_row": n_cuts, "repeat_same_input_max_dp": nondet,
              "loader_vs_rebuilt_input_max_dp": canon})
    S.update(fmax)
    if ferr:
        S["f_error"] = ferr[0]
    if ferr or len(fmax) != 3:
        S["f_verdict"] = "incomplete"
    else:
        worst = max(fmax.values())
        S["f_verdict"] = "below 1e-5" if worst < 1e-5 else ("at least 1e-5" if worst <= 1e-4 else "above 1e-4; cause unresolved")
    fails = [k for k in "abde" if S[k]["max"] is not None and S[k]["max"] >= tol]
    unmeasured = [k for k in "abde" if S[k]["n"] == 0]
    c_resp = S["c"]["n"] > 0 and (S["c"]["share_gt_tol"] or 0) > 0
    if bad_numeric:
        S["invalid_measurements"] = sorted(bad_numeric)
        if "repeat" in bad_numeric:
            S["repeat_same_input_max_dp"] = None
        if "canonical" in bad_numeric:
            S["loader_vs_rebuilt_input_max_dp"] = None
        v = "incomplete: nonfinite measurement"
    elif fails:
        v = "LEAKS: reads " + ",".join(fails)
    elif unmeasured:
        v = "incomplete: not measured " + ",".join(unmeasured)
    elif not S["c"]["n"]:
        v = "incomplete: not measured c"
    elif not c_resp:
        v = "inconclusive: control c does not respond"
    else:
        v = "pass: prefix-invariant (a,b,d,e) and control c responds"
    if not bad_numeric and nondet >= tol:
        v = f"NONDETERMINISTIC (repeat max |dp| {nondet:.2e}) - " + v
    S["verdict"] = v; S["fails"] = fails; S["control_c_responds"] = bool(c_resp)
    return S


def judged_ok(expect, S):
    if expect is None:
        return None
    if S["verdict"].startswith(("NONDETERMINISTIC", "incomplete")):
        return False
    if S.get("invalid_measurements") or any(S[k]["n"] == 0 for k in "abcde"):
        return False
    if expect == "pass":
        return S["verdict"].startswith("pass")
    if expect == "inconclusive":
        return S["verdict"].startswith("inconclusive")
    return set(expect) <= set(S["fails"])


# =============================================================================== CPU fixtures (no pyKT)
def run_fixtures():
    torch.manual_seed(0); rng = np.random.default_rng(0)
    B, L, NQ = 16, 60, 20
    lens = torch.tensor(rng.integers(10, L + 1, B))
    valid = torch.arange(L)[None, :] < lens[:, None]
    q = torch.tensor(rng.integers(1, NQ + 1, (B, L))) * valid; r = torch.tensor(rng.integers(0, 2, (B, L))) * valid
    dcur = {"qseqs": q[:, :-1], "shft_qseqs": q[:, 1:], "cseqs": q[:, :-1].clone(), "shft_cseqs": q[:, 1:].clone(),
            "rseqs": r[:, :-1], "shft_rseqs": r[:, 1:], "masks": valid[:, 1:].clone(), "smasks": valid[:, 1:].clone()}
    W, W2 = torch.randn(NQ + 2, dtype=torch.float64), torch.randn(NQ + 2, dtype=torch.float64)
    full = lambda d, k: torch.cat((d[k][:, 0:1], d["shft_" + k]), 1)

    def make(kind):
        def P(d):
            qf = full(d, "qseqs").long(); rf = full(d, "rseqs").double()
            mf = torch.cat((torch.ones_like(d["masks"][:, :1]), d["masks"]), 1).double()
            s = (2 * rf - 1) * mf
            past = torch.cumsum(s, 1) - s; npast = (torch.cumsum(mf, 1) - mf).clamp(min=1)
            lg = W[qf] + past / npast                                  # history only: item at t, responses before t
            if kind == "const":
                return torch.full((qf.shape[0], qf.shape[1] - 1), 0.5, dtype=torch.float64)
            if kind == "label_leak":
                lg = lg + 0.5 * s
            elif kind == "future_resp":
                fut = torch.flip(torch.cumsum(torch.flip(s, [1]), 1), [1]) - s
                nf = (torch.flip(torch.cumsum(torch.flip(mf, [1]), 1), [1]) - mf).clamp(min=1)
                lg = lg + fut / nf
            elif kind == "future_item":
                nxt = torch.cat((qf[:, 1:], torch.zeros_like(qf[:, :1])), 1)
                lg = lg + 0.3 * W2[nxt]
            elif kind == "seq_mean":
                lg = lg + (s.sum(1, keepdim=True) / mf.sum(1, keepdim=True))
            return torch.sigmoid(lg)[:, 1:]
        return P

    expect = {"const": "inconclusive", "history": "pass", "label_leak": {"b"}, "future_resp": {"a"}, "future_item": {"d"},
              "seq_mean": {"a", "b"}}
    res, bad = {}, []
    batch_scope = run_audit.__globals__
    original_batch = batch_scope["audit_batch"]
    boundaries = {}
    try:
        for name, which, value, prefix in [
                ("nan", "a", np.nan, "incomplete"), ("infinity", "c", np.inf, "incomplete"),
                ("repeat_nan", "repeat", np.nan, "incomplete"), ("canonical_inf", "canonical", np.inf, "incomplete"),
                ("empty", "a", None, "incomplete"), ("empty_control", "c", None, "incomplete"),
                ("at_threshold", "a", A.tol, "LEAKS"), ("repeat_threshold", "repeat", A.tol, "NONDETERMINISTIC"),
                ("just_below", "b", np.nextafter(A.tol, 0), "pass")]:
            def fake_batch(*args):
                arr = {k: np.array([A.tol if k == "c" else 0.0]) for k in "abcde"}
                if which in arr:
                    arr[which] = np.array([] if value is None else [value], dtype=float)
                return arr, value if which == "repeat" else 0.0, {"_canon": value if which == "canonical" else 0.0}, 1
            batch_scope["audit_batch"] = fake_batch
            verdict = run_audit(None, [None], None, 1, A.tol)["verdict"]
            if not verdict.startswith(prefix):
                bad.append(name)
            boundaries[name] = {"expected": prefix, "verdict": verdict, "ok": verdict.startswith(prefix)}
    finally:
        batch_scope["audit_batch"] = original_batch
    for kind, ex in expect.items():
        S = run_audit(make(kind), [dcur, flip(dcur, torch.zeros(B, L, dtype=torch.bool))], np.random.default_rng(1), 3, A.tol)
        ok = judged_ok(ex, S)
        res[kind] = {"expected": sorted(ex) if isinstance(ex, set) else ex, "verdict": S["verdict"], "fails": S["fails"],
                     "ok": bool(ok), "c_share": S["c"]["share_gt_tol"], "f_verdict": S.get("f_verdict")}
        print(f"FIXTURE {kind:12s} expected {res[kind]['expected']!s:18s} -> {S['verdict']} | {'OK' if ok else 'WRONG'}", flush=True)
        if not ok:
            bad.append(kind)
    with (OUT / "boundaries.json").open("w") as f:
        json.dump(boundaries, f, indent=1)
    json.dump(res, open(OUT / "fixtures.json", "w"), indent=1)
    print("FIXTURES", "ALL OK" if not bad else "WRONG: " + ",".join(bad), flush=True)
    sys.exit(1 if bad else 0)


if A.fixtures:
    run_fixtures()

# =============================================================================== pyKT side
if A.float64:
    torch.set_default_dtype(torch.float64)
repo = Path(A.repo).resolve(); sys.path.insert(0, str(repo)); os.chdir(repo / "examples")
from pykt.models.init_model import init_model  # noqa: E402
from pykt.datasets.init_dataset import init_test_datasets  # noqa: E402
from pykt.config import que_type_models  # noqa: E402

KT_CONFIG = json.load(open(repo / "configs" / "kt_config.json"))


def defaults(model_name):
    f = repo / "examples" / f"wandb_{model_name.replace('+', '_plus').replace('atktfix', 'atkt')}_train.py"
    src = f.read_text(encoding="utf8")
    p = dict(KT_CONFIG.get(model_name.replace("atktfix", "atkt"), {}))
    for name, val in re.findall(r'add_argument\(\s*"--(\w+)"[^)]*?default\s*=\s*([^,)\n]+)', src):
        try:
            p[name] = ast.literal_eval(val.strip())
        except Exception:
            p[name] = val.strip().strip('"\'')
    return p


def build(model_name, data_config):
    params = defaults(model_name)
    params.update({"dataset_name": A.dataset, "fold": 0, "model_name": model_name})
    emb_type = params.get("emb_type", "qid")
    if model_name == "hcgkt":
        emb_type = {"assist2009": "qid_as09", "nips_task34": "qid_ni34", "algebra2005": "qid_al05",
                    "bridge2algebra2006": "qid_bd06"}.get(A.dataset, emb_type)
    mc = {k: v for k, v in params.items() if k not in ["model_name", "dataset_name", "emb_type", "save_dir", "fold", "seed",
                                                        "use_wandb", "learning_rate", "add_uuid", "l2", "batch_size", "num_epochs", "weight_decay"]}
    if model_name == "dimkt":
        mc["batch_size"] = A.batch
    if model_name in ["saint", "saint++", "sakt", "atdkt", "simplekt", "stablekt", "datakt", "folibikt", "mtkt"]:
        mc["seq_len"] = data_config.get("maxlen", 200)
    for _ in range(10):
        try:
            return init_model(model_name, mc, data_config, emb_type, A.dataset), mc, emb_type
        except TypeError as e:
            msg = str(e)
            mt = re.search(r"unexpected keyword argument '(\w+)'", msg)
            if mt and mt.group(1) in mc:
                mc.pop(mt.group(1)); continue
            if "seq_len" in msg and "seq_len" not in mc:
                mc["seq_len"] = data_config.get("maxlen", 200); continue
            raise
    raise RuntimeError("could not build " + model_name)


def predict(model, model_name, dcur):
    """y for the shifted positions (B, L-1), mirroring pykt evaluate() (as kt19b)."""
    q, c, r = dcur["qseqs"].to(dev), dcur["cseqs"].to(dev), dcur["rseqs"].to(dev)
    qshft, cshft, rshft = dcur["shft_qseqs"].to(dev), dcur["shft_cseqs"].to(dev), dcur["shft_rseqs"].to(dev)
    sm = dcur["smasks"].to(dev)
    cq, cc, cr = torch.cat((q[:, 0:1], qshft), 1), torch.cat((c[:, 0:1], cshft), 1), torch.cat((r[:, 0:1], rshft), 1)
    d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in dcur.items()}
    mn = model_name
    if mn == "atdkt":
        y = model(d); y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
    elif mn in ["simplekt", "stablekt", "cskt", "ukt", "hcgkt"]:
        y = model(d); y = y[:, 1:]
    elif mn == "sparsekt":
        y, _ = model(d); y = y[:, 1:]
    elif mn in ["simplekt_enhance_pro_qid"]:
        y = model(d); y = y[:, 1:]
    elif mn in ["rekt"]:
        y = model(d)
    elif mn in ["dkt", "dkt+"]:
        y = model(c.long(), r.long()); y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
    elif mn in ["dkt_enhance_pro", "sakt_enhance_pro"]:
        y = model(q.long(), r.long(), c.long(), qshft.long(), cshft.long())
    elif mn == "cgmkt":
        y, _ = model(q.long(), r.long(), c.long(), qshft.long(), cshft.long())
    elif mn == "cdfkt":
        y = model(q.long(), r.long(), qshft.long(), smask=sm)
    elif mn in ["dkvmn", "deep_irt", "skvmn"]:
        y = model(cc.long(), cr.long()); y = y[:, 1:]
    elif mn in ["dkvmn_enhance_pro"]:
        y = model(cq.long(), cr.long()); y = y[:, 1:]
    elif mn in ["kqn", "sakt"]:
        y = model(c.long(), r.long(), cshft.long())
    elif mn == "saint":
        y = model(cq.long(), cc.long(), r.long()); y = y[:, 1:]
    elif mn in ["akt", "extrakt", "folibikt", "robustkt", "lefokt_akt", "fluckt", "akt_enhance_pro_qid"]:
        y, _ = model(cc.long(), cr.long(), cq.long()); y = y[:, 1:]
    elif mn == "dtransformer":
        out, *_ = model.predict(cc.long(), cr.long(), cq.long()); y = torch.sigmoid(out)[:, 1:]
    elif mn in ["atkt", "atktfix"]:
        y, _ = model(c.long(), r.long()); y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
    elif mn == "gkt":
        y = model(cc.long(), cr.long())
    elif mn == "dimkt":
        sd, qd = d["sdseqs"], d["qdseqs"]; sdshft, qdshft = d["shft_sdseqs"], d["shft_qdseqs"]
        y = model(q.long(), c.long(), sd.long(), qd.long(), r.long(), qshft.long(), cshft.long(), sdshft.long(), qdshft.long())
    elif mn in que_type_models:
        y = model.predict_one_step(dcur)
    else:
        y = model(d)
        y = y[0] if isinstance(y, (tuple, list)) else y
        y = y[:, 1:] if y.shape[1] == cr.shape[1] else y
    return y.double() if A.float64 else y.float()


# ------------------------------------------------------------------------------- KeenKT adapter and variants
KK = None


def keenkt_module():
    global KK
    if KK is None:
        sys.path.insert(0, str(Path(A.keenkt_dir).resolve()))
        from keenkt import KeenKT as _KK  # noqa: E402
        KK = _KK
    return KK


def build_keenkt(data_config):
    K = keenkt_module()
    noq = "questions" not in data_config["input_type"]
    kw = dict(n_question=data_config["num_c"], n_pid=(data_config["num_c"] if noq else data_config["num_q"]), emb_type="qid",
                    use_uncertainty_aug=False, n_blocks=2, dropout=0.1, d_model=128, d_ff=256, final_fc_dim=512, final_fc_dim2=256,
                    seq_len=max(200, data_config.get("maxlen", 200)), use_CL=True, cl_weight=0.04, diffusion_weight=0.15,
                    noise_level=0.2, se_ratio=16)
    globals().setdefault("CONFIGS", {})["keenkt_hybrid"] = dict(kw)
    return K.KEENKT(**kw)


def predict_keenkt(model, dcur, noq):
    d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in dcur.items()}
    if noq or d["qseqs"].numel() == 0:
        d["qseqs"], d["shft_qseqs"] = d["cseqs"], d["shft_cseqs"]
    y = model(d, train=False)[:, 1:]
    return y.double() if A.float64 else y.float()


def keenkt_patches(variant):
    """kt16b/kt16c patches: causal SE gate (inclusive) and/or zero_pad of the strictly-past attention."""
    K = keenkt_module()
    se0, att0, uatt0 = K.SEBlock.forward, K.attention, K.uattention

    def causal_se(self, x):
        s = x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)[None, :, None]
        return x * self.sigmoid(self.fc2(self.relu(self.fc1(s))))

    def uatt_zp(q_mean, q_cov, k_mean, k_cov, v_mean, v_cov, d_k, mask, dropout, zero_pad, gamma):
        scores = - K.nig_distance_matmul(q_mean, q_cov, k_mean, k_cov) / K.math.sqrt(d_k)
        scores = torch.nn.functional.softmax(scores.masked_fill(mask == 0, -1e32), dim=-1)
        if zero_pad:
            scores = torch.cat([torch.zeros_like(scores[:, :, :1, :]), scores[:, :, 1:, :]], dim=2)
        scores = dropout(scores)
        return torch.matmul(scores, v_mean), torch.matmul(scores, v_cov)

    def att_zp(q_mean, q_cov, k_mean, k_cov, v_mean, v_cov, d_k, mask, dropout, zero_pad, gamma):
        om, oc = att0(q_mean, q_cov, k_mean, k_cov, v_mean, v_cov, d_k, mask, dropout, zero_pad, gamma)
        if zero_pad:
            om = torch.cat([torch.zeros_like(om[:, :, :1, :]), om[:, :, 1:, :]], dim=2)
            oc = torch.cat([torch.zeros_like(oc[:, :, :1, :]), oc[:, :, 1:, :]], dim=2)
        return om, oc

    gate = variant in ("gatefix", "causal"); zp = variant in ("zpfix", "causal")
    if gate:
        K.SEBlock.forward = causal_se
    if zp:
        K.uattention, K.attention = uatt_zp, att_zp

    def undo():
        K.SEBlock.forward, K.attention, K.uattention = se0, att0, uatt0
    return undo


def shift_mask_patch(modname):
    import importlib
    mod = importlib.import_module("pykt.models." + modname)
    orig = mod.TransformerLayer.forward

    def fwd(self, mask, *args, **kw):
        return orig(self, mask + 1, *args, **kw)
    mod.TransformerLayer.forward = fwd
    return lambda: setattr(mod.TransformerLayer, "forward", orig)


def skvmn_clone_patch():
    import pykt.models.skvmn as sk
    src = textwrap.dedent(inspect.getsource(sk.SKVMN.forward))
    new, n = re.subn(r"^(\s*)hx\[j,\s*:\]\s*=\s*hidden_state", r"\1hx = hx.clone()\n\1hx[j,:] = hidden_state", src, flags=re.M)
    if n != 1:
        raise RuntimeError(f"SKVMN clone patch: expected 1 match, found {n}")
    ns = {}
    exec(compile(new, sk.__file__ + " (kt19c clone patch)", "exec"), sk.__dict__, ns)
    orig = sk.SKVMN.forward; sk.SKVMN.forward = ns["forward"]
    return lambda: setattr(sk.SKVMN, "forward", orig)


@contextlib.contextmanager
def variant_patch(mn):
    undo = None
    try:
        if mn.startswith("keenkt_"):
            undo = keenkt_patches(mn.split("_", 1)[1])
        elif mn == "akt_shift1":
            undo = shift_mask_patch("akt")
        elif mn == "simplekt_shift1":
            undo = shift_mask_patch("simplekt")
        elif mn == "skvmn_clonefix":
            undo = skvmn_clone_patch()
        yield
    finally:
        if undo is not None:
            undo()


@contextlib.contextmanager
def data_lock(dpath):
    """Serialize optional diagnostic stand-ins within a private scratch dataset directory."""
    import fcntl
    lf = open(Path(dpath) / ".kt19c_placeholder.lock", "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX); yield
    finally:
        fcntl.flock(lf, fcntl.LOCK_UN); lf.close()


def build_any(mn, data_config):
    """Returns (model, name of the pyKT test loader it is fed from: KeenKT uses the KC-level loader of AKT)."""
    if mn.startswith("keenkt_"):
        return build_keenkt(data_config), "akt"
    base = BASE.get(mn, mn)
    with data_lock(data_config["dpath"]):
        # The lock covers provenance checks, optional stand-ins, construction and teardown.
        import hashlib
        record = globals().setdefault("ASSETS", {}).setdefault(mn, {"strict_eligible": False, "attempts": []})
        inventory = {"strict_eligible": False, "files": [], "missing": []}
        record["attempts"].append(inventory)
        def asset(path, creator):
            if not path.exists():
                inventory["missing"].append(path.name)
                if not getattr(A, "allow_placeholders", False) or path.is_symlink():
                    raise FileNotFoundError("Required asset: " + path.name)
                path.parent.mkdir(parents=True, exist_ok=True)
                creator(path)
                made.append(path)
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for part in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(part)
            inventory["files"].append({"name": path.name, "sha256": digest.hexdigest(),
                "origin": "synthetic placeholder" if path in made else "provided, unverified"})
        made = []
        try:
            if base == "denoisekt":
                nq_ = data_config["num_q"]; ii = torch.arange(nq_)
                asset(Path(data_config["dpath"]) / "questions_concepts.pt",
                      lambda f: torch.save(torch.sparse_coo_tensor(torch.stack([ii, ii]), torch.ones(nq_), (nq_, nq_)).coalesce(), f))
            if base == "hcgkt":
                dd_ = Path(data_config["dpath"]); nq_, nc_ = data_config["num_q"], data_config["num_c"]; ii = torch.arange(nq_)
                cand = [(dd_ / "ques_skill_gcn_adj.pt", lambda f: torch.save(torch.sparse_coo_tensor(torch.stack([ii, ii]), torch.ones(nq_), (nq_, nq_)).coalesce(), f)),
                        (dd_ / "question_concept_map.npy", lambda f: np.save(f, np.zeros((nq_, 1), dtype=np.int64))),
                        (repo / "KC_Text_change" / "data" / f"kc_embeddings_{A.dataset}_bge.npy",
                         lambda f: np.save(f, np.random.default_rng(0).standard_normal((nc_, 1024)).astype(np.float32)))]
                for f_, mk_ in cand:
                    asset(f_, mk_)
            if base == "cgmkt":
                dd_ = Path(data_config["dpath"]); nq_, nc_ = data_config["num_q"], data_config["num_c"]
                k_ = int(defaults(base).get("num_clusters", 4)); iq, ic = torch.arange(nq_), torch.arange(nc_)
                cand = [(dd_ / "ques_skill_gcn_adj.pt", lambda f: torch.save(torch.sparse_coo_tensor(torch.stack([iq, iq]), torch.ones(nq_), (nq_, nq_)).coalesce(), f)),
                        # also read at construction by its question / KC embedding modules (QueGraphLearing.py, SkillGraphLearning.py;
                        # kt19c smoke 2026-12-10: FileNotFoundError without them); static, as the hcgKT placeholders
                        (dd_ / "question_concept_map.npy", lambda f: np.save(f, np.zeros((nq_, 1), dtype=np.int64))),
                        (dd_ / f"kc_embeddings_{A.dataset}_bge.npy",
                         lambda f: np.save(f, np.random.default_rng(0).standard_normal((nc_, 1024)).astype(np.float32))),
                        (dd_ / "sbm" / f"kc_kc_sbm_{k_}_gcn_adj.pt", lambda f: torch.save(torch.sparse_coo_tensor(torch.stack([ic, ic]), torch.ones(nc_), (nc_, nc_)).coalesce(), f)),
                        (dd_ / "sbm" / f"kc_cluster_labels_{k_}.npy", lambda f: np.save(f, (np.arange(nc_) % k_).astype(np.int64)))]
                for f_, mk_ in cand:
                    asset(f_, mk_)
            model, mc, emb = build(base, data_config)
            globals().setdefault("CONFIGS", {})[mn] = {
                "base": base, "emb_type": emb,
                "scalar_arguments": {k: v for k, v in mc.items() if isinstance(v, (int, float, str, bool))}}
        finally:
            for f_ in made:
                if f_.exists():
                    f_.unlink()
    if mn == "dkt_bidir":
        model.lstm_layer = torch.nn.LSTM(model.emb_size, model.hidden_size, batch_first=True, bidirectional=True)
        model.out_layer = torch.nn.Linear(2 * model.hidden_size, model.num_c)
    return model, base


def get_batches(loader_name, data_config):
    if loader_name == "dimkt":
        loaders = init_test_datasets(data_config, loader_name, A.batch, diff_level=defaults("dimkt").get("difficult_levels", 100))
    else:
        loaders = init_test_datasets(data_config, loader_name, A.batch)
    out = []
    for batch in loaders[0]:
        dcur = batch[0] if isinstance(batch, (tuple, list)) else batch
        if A.cut_len:
            Lm = dcur["masks"].shape[1]; Bn = dcur["masks"].shape[0]
            dcur = {k: (v[:, :A.cut_len - 1] if torch.is_tensor(v) and v.dim() >= 2 and v.shape[0] == Bn and v.shape[1] == Lm else v)
                    for k, v in dcur.items()}
        out.append(dcur)
        if len(out) >= A.n_batches:
            break
    return out


def rerandomize(model, seed):
    g = torch.Generator(device="cpu").manual_seed(10_000 + seed); names = []
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.numel() > 1 and not bool(torch.any(p != 0)):
                p.copy_((torch.randn(tuple(p.shape), generator=g, dtype=torch.float64) * 0.1).to(p.device, p.dtype)); names.append(n)
    return names


dc_all = json.load(open(repo / "configs" / "data_config.json"))
data_config = dict(dc_all[A.dataset], dataset_name=A.dataset)
models = []
for tok in [t for t in A.models.split(",") if t]:
    for m_ in GROUPS.get(tok, [tok]):
        if m_ not in models:
            models.append(m_)
        if A.patch_skvmn_clone and m_ == "skvmn" and "skvmn_clonefix" not in models:
            models.append("skvmn_clonefix")
seeds = [int(s) for s in A.init_seeds.split(",") if s != ""]
modes = {"off": [False], "on": [True], "both": [False, True]}[A.rerandomize_zero_init]
label = A.label or ("custom" if len(models) > 3 else "-".join(models))
outf = OUT / f"audit_{label}_init{'-'.join(map(str, seeds))}{'_f64' if A.float64 else ''}{A.tag}.json"
results = {"_meta": {"script": "kt19c_audit.py", "dataset": A.dataset, "batch": A.batch, "n_batches": A.n_batches, "n_cuts": A.n_cuts,
                     "init_seeds": seeds, "rerandomize_zero_init": A.rerandomize_zero_init, "float64": A.float64, "tol": A.tol,
                     "cut_len": A.cut_len, "models": models}}
CONFIGS = {}
results["_meta"]["constructor_arguments"] = CONFIGS
results["_meta"]["asset_inventory"] = ASSETS
results["_meta"]["strict_eligible"] = False
BATCHES = {}
print(f"kt19c: {A.dataset}, {len(models)} models x seeds {seeds} x re-randomisation {modes}, {A.n_batches} batches x {A.n_cuts} cuts", flush=True)
for mn in models:
    t0 = time.time(); runs = {}
    try:
        for seed in seeds:
            for rr in modes:
                key = f"init{seed}{'_rerand' if rr else ''}"
                try:
                    torch.manual_seed(seed); np.random.seed(seed)
                    model, loader_name = build_any(mn, data_config)
                    names = rerandomize(model, seed) if rr else []
                    if rr and not names and f"init{seed}" in runs and "verdict" in runs[f"init{seed}"]:
                        # nothing was all-zero: the re-randomised network is the same network; reuse the run
                        runs[key] = dict(runs[f"init{seed}"], rerandomized_params=[], note="no all-zero parameters: identical to the init run")
                        print(f"{mn} {key}: no all-zero parameters, same network as init{seed} (run reused)", flush=True)
                        del model; continue
                    if A.float64:
                        model = model.double()
                    model = model.to(dev)
                    for an, av in list(vars(model).items()):
                        if torch.is_tensor(av):
                            setattr(model, an, av.to(dev))
                    if (BASE.get(mn, mn) in que_type_models) and hasattr(model, "model"):
                        model.model.eval()
                    else:
                        model.eval()
                    if mn.startswith("keenkt_"):
                        P0 = (lambda d, m=model, noq=("questions" not in data_config["input_type"]): predict_keenkt(m, d, noq))
                    else:
                        P0 = (lambda d, m=model, b=BASE.get(mn, mn): predict(m, b, d))

                    def P(dd, P0=P0):                     # same random stream for every call (models that sample)
                        torch.manual_seed(1234); np.random.seed(1234)
                        return P0(dd)
                    if loader_name not in BATCHES:              # same test rows; the dataset class depends on the model
                        BATCHES[loader_name] = get_batches(loader_name, data_config)
                    with variant_patch(mn):
                        P._witness = {}
                        S = run_audit(P, BATCHES[loader_name], np.random.default_rng(1000 + seed), A.n_cuts, A.tol)
                    S["private_maxima"] = P._witness
                    S["rerandomized_params"] = names
                    S["detected_as_intended"] = judged_ok(EXPECT.get(mn), S)
                    runs[key] = S
                    if A.quiet_verdicts and EXPECT.get(mn) is None:
                        print(f"{mn} {key}: ran ok ({S['rows_with_cut']} rows with a cut, rerandomised {len(names)})", flush=True)
                    else:
                        print(f"{mn} {key}: {S['verdict']} | a {S['a']['max']} b {S['b']['max']} c-share {S['c']['share_gt_tol']} "
                              f"d {S['d']['max']} e {S['e']['max']} | f {S.get('f_verdict')} | rerandomised {len(names)}"
                              + (f" | intended: {S['detected_as_intended']}" if EXPECT.get(mn) else ""), flush=True)
                    del model; torch.cuda.empty_cache()
                except Exception as e:
                    runs[key] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-1500:]}
                    print(f"{mn} {key}: ERROR {runs[key]['error']}", flush=True)
        ok_runs = [r for r in runs.values() if "verdict" in r]
        summ = {"runs": runs, "expected": (sorted(EXPECT[mn]) if isinstance(EXPECT.get(mn), set) else EXPECT.get(mn)),
                "fails_union": sorted({f for r in ok_runs for f in r["fails"]}), "n_runs": len(runs), "n_errors": len(runs) - len(ok_runs),
                "verdicts": sorted({r["verdict"] for r in ok_runs})}
        if EXPECT.get(mn) is not None:
            summ["detected_as_intended_all_runs"] = bool(ok_runs) and all(r["detected_as_intended"] for r in ok_runs) and len(ok_runs) == len(runs)
    except Exception as e:
        summ = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-1500:]}
    summ["seconds"] = round(time.time() - t0, 1)
    results[mn] = summ
    if A.quiet_verdicts and EXPECT.get(mn) is None:
        print(f"== {mn}: runs {summ.get('n_runs')}, errors {summ.get('n_errors', summ.get('error'))}, {summ['seconds']} s", flush=True)
    else:
        print(f"== {mn}: {json.dumps({k: v for k, v in summ.items() if k not in ('runs', 'trace')})}", flush=True)
    json.dump(results, open(outf, "w"), indent=1)
ctl = {m: results[m].get("detected_as_intended_all_runs") for m in models if EXPECT.get(m) is not None and isinstance(results.get(m), dict)}
if ctl:
    print("CONTROLS " + json.dumps(ctl), flush=True)
print("AUDIT_DONE", outf, flush=True)

if not A.allow_placeholders and any(v["missing"] for rec in ASSETS.values() for v in rec["attempts"]):
    raise SystemExit("Required assets missing. See asset_inventory and per-model errors.")
