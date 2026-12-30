"""Systematic future-leakage audit of the knowledge tracing models shipped in pyKT (classic and recent SOTA: UKT,
DenoiseKT, RobustKT, stableKT, extraKT, folibiKT, sparseKT, simpleKT, DTransformer, csKT, hcgKT, flucKT, ...).

For every model: default hyperparameters from its own pyKT training script (examples/wandb_<model>_train.py, parsed,
model_config built exactly as examples/wandb_train.py does), random initialisation, eval mode (no dropout), one batch
of ASSISTments2009 test sequences through pyKT's own prediction code path (mirrors pykt/models/evaluate_model.py).
For a random cut u in every row:
  (a) future flip  : flip responses at positions > u   -> predictions at positions <= u must be identical
  (b) label flip   : flip only the response at u        -> the prediction for position u must be identical
  (c) positive ctrl: flip responses at positions < u   -> the prediction for position u must change
This public driver only reports injections. It does not certify that random weights expose every path.
For prefix decisions use kt19c_audit.py. The injection settings and datasets are specified by run_audit.sh.
Additional checks:
  (d) future items : question and KC ids at positions > u replaced by other valid ids -> predictions <= u identical
  (e) truncation   : everything after u removed (ids/responses 0, masks off)          -> predictions <= u identical
  (f) batch mates  : (f1) batch order reversed, (f2) responses of the odd rows flipped (even rows compared),
                     (f3) the first two rows scored as a batch of their own            -> the target rows' predictions
                     identical; reported as max |dp|, judged at 1e-5 (batch-size dependent kernels can move the last
                     float32 digits) and reported separately above 1e-4 without causal attribution
  DIMKT: test loader built with its difficulty levels (pyKT's init_test_datasets needs diff_level for dimkt).
  the indexing fault does not depend on --eps.
"""
import argparse
import ast
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import one_hot

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("--models", default=""); ap.add_argument("--dataset", default="assist2009")
ap.add_argument("--out", default=str(HERE / "kt_results" / "audit")); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
# positive controls (default off): inject known faults into the predictions of causal backbones and check that the audit
# flags them. Kinds: label_in_input (r_t enters the logit at t), one_step_ahead (r_{t+1}), future_mean (mean of all
# later responses, like an unmasked attention / bidirectional summary), sequence_mean (mean of ALL responses, the KeenKT
# SE-gate pattern), off_by_one (prediction for t taken from the model's output for t+1), table_side (a per-question term
# computed once from the whole batch's responses before any perturbation, i.e. a preprocessing / table leak: the audit
# is expected NOT to see it). --eps: logit sizes of the injected term.
ap.add_argument("--inject", default=""); ap.add_argument("--eps", default="1,0.01,0.0001,0.000001")
ap.add_argument("--cut_len", type=int, default=0, help="second sequence length: keep only the first cut_len positions of every row")
A = ap.parse_args()
if not A.inject:
    ap.error("This public driver is for injections only. Use kt19c_audit.py for prefix verdicts.")
repo = Path(A.repo).resolve(); sys.path.insert(0, str(repo)); os.chdir(repo / "examples")
from pykt.models.init_model import init_model  # noqa: E402
from pykt.datasets.init_dataset import init_test_datasets  # noqa: E402
from pykt.config import que_type_models  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(A.out).resolve() if Path(A.out).is_absolute() else (HERE / A.out).resolve()
OUT = OUT; OUT.mkdir(parents=True, exist_ok=True)
DEFAULT = ["dkt", "dkt+", "dkvmn", "deep_irt", "skvmn", "kqn", "sakt", "saint", "atkt", "atktfix", "akt", "gkt", "simplekt", "sparsekt", "stablekt",
           "extrakt", "folibikt", "robustkt", "dtransformer", "cskt", "ukt", "hcgkt", "fluckt", "lefokt_akt", "denoisekt", "qdkt", "qikt",
           "iekt", "rekt", "cdfkt", "cgmkt", "dkt_enhance_pro", "sakt_enhance_pro", "dkvmn_enhance_pro", "akt_enhance_pro_qid",
           "simplekt_enhance_pro_qid", "atdkt", "dimkt"]
models = [m for m in A.models.split(",") if m] or DEFAULT


KT_CONFIG = json.load(open(repo / "configs" / "kt_config.json"))


def defaults(model_name):
    """Older models: kt_config.json; every model: the defaults of its own training script (these take precedence)."""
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
    if model_name == "hcgkt":                                # its graph files are chosen by a dataset token in emb_type
        emb_type = {"assist2009": "qid_as09", "nips_task34": "qid_ni34", "algebra2005": "qid_al05",
                    "bridge2algebra2006": "qid_bd06"}.get(A.dataset, emb_type)
    mc = {k: v for k, v in params.items() if k not in ["model_name", "dataset_name", "emb_type", "save_dir", "fold", "seed",
                                                        "use_wandb", "learning_rate", "add_uuid", "l2", "batch_size", "num_epochs", "weight_decay"]}
    if model_name == "dimkt":
        mc["batch_size"] = A.batch
    if model_name in ["saint", "saint++", "sakt", "atdkt", "simplekt", "stablekt", "datakt", "folibikt", "mtkt"]:
        mc["seq_len"] = data_config.get("maxlen", 200)
    for _ in range(10):                                      # drop script-only arguments the model class does not accept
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
    """y for the shifted positions (B, L-1), mirroring pykt evaluate()."""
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
    return y.float()


CUR = [None]                                                  # (kind, eps, table) while a positive control runs


def inject(y, dd, kind, eps, table):
    r_full = torch.cat((dd["rseqs"][:, 0:1], dd["shft_rseqs"]), 1).to(y.device).float()
    r_full = torch.where(r_full >= 0, r_full, torch.zeros_like(r_full))
    lg = torch.logit(y.clamp(1e-6, 1 - 1e-6))
    if kind == "off_by_one":
        return torch.cat((y[:, 1:], y[:, -1:]), 1)
    if kind == "label_in_input":
        add = 2 * r_full[:, 1:] - 1
    elif kind == "one_step_ahead":
        add = 2 * torch.cat((r_full[:, 2:], torch.zeros_like(r_full[:, :1])), 1) - 1
    elif kind == "future_mean":
        rev = torch.flip(torch.cumsum(torch.flip(r_full, [1]), 1), [1])            # sum over positions >= t
        cnt = torch.arange(r_full.shape[1], 0, -1, device=y.device)[None, :].float()
        fut = torch.cat(((rev[:, 2:] / cnt[:, 2:]), torch.zeros_like(r_full[:, :1])), 1)   # mean over positions > t
        add = 2 * fut - 1
    elif kind == "sequence_mean":
        add = (2 * r_full.mean(1, keepdim=True) - 1).expand_as(y)
    elif kind == "table_side":
        qs = torch.cat((dd["qseqs"][:, 0:1], dd["shft_qseqs"]), 1).to(y.device).long()[:, 1:]
        add = table[qs.clamp(min=0, max=table.numel() - 1)]
    else:
        raise ValueError(kind)
    return torch.sigmoid(lg + eps * add)


def flip(dcur, mask_full):
    """Flip responses (full sequence coordinates) where mask_full is True; returns a new batch dict."""
    d = dict(dcur)
    r_full = torch.cat((dcur["rseqs"][:, 0:1], dcur["shft_rseqs"]), 1).clone()
    r_full[mask_full] = 1 - r_full[mask_full]
    d["rseqs"] = r_full[:, :-1].to(dcur["rseqs"].dtype); d["shft_rseqs"] = r_full[:, 1:].to(dcur["shft_rseqs"].dtype)
    return d


def _tensor_keys(dcur, B):
    return [k for k, v in dcur.items() if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B]


def future_items(dcur, after_full):
    """Replace question / KC ids at full positions > u by other valid ids (responses untouched)."""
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
        af = af[..., None].expand_as(full) if full.dim() == 3 else af    # question-type loaders: [B, L, max_concepts]
        sel = af & (full > 0)
        full[sel] = (full[sel] % hi) + 1                     # a different valid id in 1..hi
        d[k] = full[:, :-1].to(dcur[k].dtype); d["shft_" + k] = full[:, 1:].to(dcur[k].dtype)
    return d


def truncate(dcur, after_full):
    """Remove everything after u: ids and responses set to 0, masks off (the shape stays the same)."""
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
    """(f1) reversed batch order, (f2) odd rows' responses flipped (even rows compared), (f3) rows 0-1 alone."""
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
        if not all(np.isfinite(x) for x in out.values()):
            raise ValueError("nonfinite batch diagnostic")
        worst = max(out.values())
        out["f_verdict"] = "below 1e-5" if worst < 1e-5 else ("at least 1e-5" if worst <= 1e-4 else "above 1e-4, cause unresolved")
    except Exception as e:
        out["f_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


def audit(model, model_name, dcur, rng):
    m = dcur["masks"].bool()
    valid_full = torch.cat((torch.ones_like(m[:, :1]), m), 1)
    lens = valid_full.sum(1).cpu().numpy()
    keep = np.flatnonzero(lens >= 6)
    B, L = valid_full.shape
    u = np.full(B, -1)
    for b in keep:
        u[b] = rng.integers(2, lens[b] - 2)
    dv = valid_full.device                                   # pyKT loaders may already put tensors on the GPU
    pos = torch.arange(L, device=dv)[None, :].expand(B, L)
    ut = torch.tensor(u, device=dv)[:, None]
    has = torch.tensor(u >= 0, device=dv)[:, None]
    after = (pos > ut) & valid_full & has; at = (pos == ut) & valid_full & has; before = (pos < ut) & valid_full & has
    def P(dd):                                               # same random stream for every call (models that sample)
        torch.manual_seed(1234); np.random.seed(1234)
        y_ = predict(model, model_name, dd)
        return y_ if CUR[0] is None else inject(y_, dd, *CUR[0])
    with torch.no_grad():
        y0 = P(dcur); y0b = P(dcur)
        ya = P(flip(dcur, after)); yb = P(flip(dcur, at)); yc = P(flip(dcur, before))
        yd = P(future_items(dcur, after)); ye = P(truncate(dcur, after))
        bm = batch_mates(P, dcur, y0)
    nondet = float((y0b - y0).abs().max())
    # prediction for full position t sits at shifted index t-1
    shp = pos[:, 1:].to(y0.device); ut_d = ut.to(y0.device); has_d = has.to(y0.device)
    upto = (shp <= ut_d) & has_d & m.to(y0.device)
    at_u = (shp == ut_d) & has_d
    da = (ya - y0).abs()[upto]; db = (yb - y0).abs()[at_u]; dc = (yc - y0).abs()[at_u]
    dd_ = (yd - y0).abs()[upto]
    lim = min(ye.shape[1], y0.shape[1]); de = (ye[:, :lim] - y0[:, :lim]).abs()[upto[:, :lim]]
    if not np.isfinite(nondet) or any(not t.numel() or not torch.isfinite(t).all() for t in (da, db, dc, dd_, de)):
        raise ValueError("incomplete injection measurement: empty or nonfinite")
    if nondet >= 1e-6:
        raise ValueError("incomplete injection measurement: repeat at or above threshold")
    return {"rows": int(len(keep)), "repeat_same_input_max_dp": nondet, "a_future_flip_max_dp": float(da.max()) if da.numel() else None,
            "a_positions_changed": float((da > 1e-6).float().mean()) if da.numel() else None,
            "b_label_flip_max_dp": float(db.max()) if db.numel() else None, "b_share_changed": float((db > 1e-6).float().mean()) if db.numel() else None,
            "c_control_share_changed": float((dc > 1e-6).float().mean()) if dc.numel() else None,
            "d_future_items_max_dp": float(dd_.max()) if dd_.numel() else None,
            "e_truncate_max_dp": float(de.max()) if de.numel() else None, **bm}


dc_all = json.load(open(repo / "configs" / "data_config.json"))
data_config = dict(dc_all[A.dataset], dataset_name=A.dataset)
results = {}
for mn in models:
    t0 = time.time()
    torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
    try:
        if mn in ("hcgkt", "cgmkt", "denoisekt"):
            raise ValueError("Asset-dependent models are excluded from the injection driver.")
        model, mc, emb = build(mn, data_config)
        model = model.to(dev)
        for an, av in list(vars(model).items()):             # plain tensor attributes are not moved by .to()
            if torch.is_tensor(av):
                setattr(model, an, av.to(dev))
        if mn in que_type_models and hasattr(model, "model"):
            model.model.eval()                               # QueBaseModel overrides train()
        else:
            model.eval()
        if mn == "dimkt":
            loaders = init_test_datasets(data_config, mn, A.batch, diff_level=defaults(mn).get("difficult_levels", 100))
        else:
            loaders = init_test_datasets(data_config, mn, A.batch)
        loader = loaders[0]
        batch = next(iter(loader))
        dcur = batch[0] if isinstance(batch, (tuple, list)) else batch
        if A.cut_len:
            Lm = dcur["masks"].shape[1]; Bn = dcur["masks"].shape[0]
            dcur = {k: (v[:, :A.cut_len - 1] if torch.is_tensor(v) and v.dim() >= 2 and v.shape[0] == Bn and v.shape[1] == Lm else v)
                    for k, v in dcur.items()}
        if A.inject:
            qs_ = torch.cat((dcur["qseqs"][:, 0:1], dcur["shft_qseqs"]), 1).long()
            rs_ = torch.cat((dcur["rseqs"][:, 0:1], dcur["shft_rseqs"]), 1).float()
            nq_ = int(max(data_config["num_q"], int(qs_.max()) + 1)); okm = (qs_ >= 0) & (rs_ >= 0)
            tab = torch.zeros(nq_); cnt_ = torch.zeros(nq_)
            tab.index_add_(0, qs_[okm].cpu(), (2 * rs_[okm] - 1).cpu()); cnt_.index_add_(0, qs_[okm].cpu(), torch.ones(int(okm.sum())))
            tab = (tab / cnt_.clamp(min=1)).to(dev)            # per-question mean response of the unperturbed batch
            pcs = {}
            base = audit(model, mn, dcur, np.random.default_rng(A.seed))
            for kind in A.inject.split(","):
                for eps in [float(e) for e in A.eps.split(",")]:
                    CUR[0] = (kind, eps, tab)
                    try:
                        r_ = audit(model, mn, dcur, np.random.default_rng(A.seed))
                    finally:
                        CUR[0] = None
                    det = (r_["a_future_flip_max_dp"] or 0) >= 1e-6 or (r_["b_label_flip_max_dp"] or 0) >= 1e-6
                    pcs[f"{kind}@{eps:g}"] = {"detected": bool(det), "a_future_flip_max_dp": r_["a_future_flip_max_dp"],
                                               "b_label_flip_max_dp": r_["b_label_flip_max_dp"]}
            res = {"clean": base, "injected": pcs}
            results[mn] = res; print(mn, json.dumps(pcs), flush=True)
            json.dump(results, open(OUT / f"positive_controls_{A.dataset}.json", "w"), indent=1)
            continue
    except Exception as e:
        res = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-1200:]}
    res["seconds"] = round(time.time() - t0, 1)
    results[mn] = res
    print(mn, json.dumps({k: v for k, v in res.items() if k != "trace"}), flush=True)
    json.dump(results, open(OUT / f"audit_{A.dataset}.json", "w"), indent=1)
    torch.cuda.empty_cache()
print("AUDIT_DONE")
