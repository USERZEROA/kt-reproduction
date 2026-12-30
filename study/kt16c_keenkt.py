"""KeenKT (AAAI'26) in its released configuration: original vs fully causal, with the contrastive branch ON (P2M5 / G1).

Copy of kt16b_keenkt.py (this study, P2-05) with the configuration of the released code and the paper:
  use_CL=True (KeenKT.py default), use_uncertainty_aug=False (KeenKT.py lines 321-327: the augmented target is the
  original target, so no extra data file is needed), contrastive weight cl_weight=0.04 and diffusion weight 0.15
  (paper Fig. 4: lambda_1 = 0.15 diffusion, lambda_2 = 0.04 contrastive), noise level 0.2, the paper's budget
  (embedding 128, hidden 256, batch 128, patience 10, at most 200 epochs, lr chosen in {1e-2, 1e-3, 1e-4} on the
  fold-0 validation AUC). The loss is BCE + KeenKT's own extra term (cl_weight * NCE + diffusion_weight * MSE).

Variants (as in kt16b):
  original  the released model unchanged (SE gate squeezes x.mean(dim=1) over ALL steps; the zero_pad argument of
            the strictly-past attention is ignored, so row 0 attends uniformly over the whole sequence);
  causal    "fully causal": causal SE gate (cumulative mean over steps <= t, --se_mode inclusive, or < t, exclusive)
            and, with --zeropad_fix, row 0 of the strictly-past attention zero-padded as in AKT.
Outputs per variant (as kt16b): valid AUC; A = test AUC as KeenKT evaluates it; B = no-future test AUC; C = own-label
flip on the full test input; --save_pred per-position test predictions.

New in kt16c:
  --cl / --cl_weight / --diffusion_weight / --noise_level   the released configuration (defaults above);
  CL monitor     every call of KeenKT's NIGNCELoss is counted and its value averaged per epoch, so the log shows that
                 the contrastive term is active (calls > 0, mean > 0); the diffusion part is extra - cl_weight * NCE;
  --iso_checks   separation of information sources on VALIDATION rows with the trained weights (never test rows):
                 for --iso_cuts random cuts u per row (rows with >= 6 valid steps, u in [2, len-2)):
                   a  flip only the responses at positions > u        -> |dp| at positions <= u (and at u)
                   b  flip only the response at u (the own label)     -> |dp| at u
                   c  flip the responses at positions < u (control)   -> |dp| at u  (must respond)
                   d  replace only the item ids (question and KC) at positions > u by other valid ids -> |dp| <= u
                   e  truncate after u (ids / responses 0, masks off) -> |dp| at positions <= u
                 reported as n, mean |dp|, share > 1e-6, share > 1e-4, max; "causal" means max |dp| < 1e-6 for a/b/d/e;
  --no_test      skip every test-set computation (smoke tests);  --max_steps / --eval_rows  cap steps / validation
                 rows (smoke tests);  --timing_probe N  time N training steps with the contrastive branch off and on;
  peak GPU memory per variant in the JSON.
File stem: keenkt16c_<ds>_f<fold>_s<seed>_<se_mode>[_zp]_lr<lr>_d<d>_b<b>_cl<0/1>_<variants><tag>.

python -I kt16c_keenkt.py <pyKT repo> <dir containing the keenkt folder> --dataset assist2009 --fold 0 --seed 42
       --lr 0.001 --variants original --zeropad_fix --iso_checks --save_pred --out ../p2_results/keenkt_cl
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("code_dir"); ap.add_argument("--dataset", default="assist2009")
ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--patience", type=int, default=10); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--max_rows_b", type=int, default=100000)
ap.add_argument("--fold", type=int, default=0, help="validation fold (training = the other four)")
ap.add_argument("--save_pred", action="store_true"); ap.add_argument("--se_mode", default="inclusive", choices=["inclusive", "exclusive"])
ap.add_argument("--variants", default="original,causal"); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--d_model", type=int, default=128); ap.add_argument("--d_ff", type=int, default=256); ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--tag", default=""); ap.add_argument("--out", default=""); ap.add_argument("--zeropad_fix", action="store_true")
ap.add_argument("--cl", type=int, default=1, help="1 = contrastive branch on (released configuration), 0 = off")
ap.add_argument("--cl_weight", type=float, default=0.04); ap.add_argument("--diffusion_weight", type=float, default=0.15)
ap.add_argument("--noise_level", type=float, default=0.2)
ap.add_argument("--iso_checks", action="store_true"); ap.add_argument("--iso_rows", type=int, default=2000)
ap.add_argument("--iso_cuts", type=int, default=3); ap.add_argument("--iso_batch", type=int, default=64)
ap.add_argument("--no_test", action="store_true"); ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--eval_rows", type=int, default=0); ap.add_argument("--timing_probe", type=int, default=0)
a = ap.parse_args()
if a.out:
    a.out = str(Path(a.out).resolve())          # resolve before the chdir into the pyKT examples folder
repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo)); sys.path.insert(0, str(Path(a.code_dir).resolve()))
os.chdir(repo / "examples")
from pykt.datasets.data_loader import KTDataset  # noqa: E402
from keenkt import KeenKT as KK  # noqa: E402

dev = "cuda"
t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


dc = json.load(open(repo / "configs" / "data_config.json"))[a.dataset]
dpath = Path(dc["dpath"])
mk = lambda f, folds: KTDataset(str(dpath / f), dc["input_type"], folds)
DS = {"train": mk(dc["train_valid_file"], set(range(5)) - {a.fold}), "valid": mk(dc["train_valid_file"], {a.fold})}
if not a.no_test:
    DS["test"] = mk(dc["test_file"], {-1})
if a.eval_rows:
    DS["valid"] = torch.utils.data.Subset(DS["valid"], range(min(a.eval_rows, len(DS["valid"]))))
log({k: len(v) for k, v in DS.items()})

# ---------------------------------------------------------------- variants (same patches as kt16b)
_orig_se = KK.SEBlock.forward


def causal_se(self, x):
    s = x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)[None, :, None]
    s = self.sigmoid(self.fc2(self.relu(self.fc1(s))))
    return x * s


def causal_se_excl(self, x):
    n = torch.arange(0, x.shape[1], device=x.device, dtype=x.dtype).clamp(min=1)[None, :, None]
    s = (x.cumsum(dim=1) - x) / n                       # mean over steps < t; zero vector at t = 0
    s = self.sigmoid(self.fc2(self.relu(self.fc1(s))))
    return x * s


_orig_att, _orig_uatt = KK.attention, KK.uattention


def _zero_first_row(scores):
    pad = torch.zeros_like(scores[:, :, :1, :])
    return torch.cat([pad, scores[:, :, 1:, :]], dim=2)


def uattention_zp(q_mean, q_cov, k_mean, k_cov, v_mean, v_cov, d_k, mask, dropout, zero_pad, gamma):
    scores = - KK.nig_distance_matmul(q_mean, q_cov, k_mean, k_cov) / KK.math.sqrt(d_k)
    scores = scores.masked_fill(mask == 0, -1e32)
    scores = torch.nn.functional.softmax(scores, dim=-1)
    if zero_pad:
        scores = _zero_first_row(scores)
    scores = dropout(scores)
    return torch.matmul(scores, v_mean), torch.matmul(scores, v_cov)


def attention_zp(q_mean, q_cov, k_mean, k_cov, v_mean, v_cov, d_k, mask, dropout, zero_pad, gamma):
    if not zero_pad:
        return _orig_att(q_mean, q_cov, k_mean, k_cov, v_mean, v_cov, d_k, mask, dropout, zero_pad, gamma)
    out_m, out_c = _orig_att(q_mean, q_cov, k_mean, k_cov, v_mean, v_cov, d_k, mask, dropout, zero_pad, gamma)
    out_m = torch.cat([torch.zeros_like(out_m[:, :, :1, :]), out_m[:, :, 1:, :]], dim=2)
    out_c = torch.cat([torch.zeros_like(out_c[:, :, :1, :]), out_c[:, :, 1:, :]], dim=2)
    return out_m, out_c


def set_zero_pad(on):
    KK.uattention, KK.attention = (uattention_zp, attention_zp) if on else (_orig_uatt, _orig_att)


# ---------------------------------------------------------------- contrastive-loss monitor
_orig_nce = KK.NIGNCELoss.forward
CLMON = {"n": 0, "sum": None}


def nce_monitored(self, *x):
    l_ = _orig_nce(self, *x)
    CLMON["n"] += 1
    v = l_.detach().float()
    CLMON["sum"] = v if CLMON["sum"] is None else CLMON["sum"] + v
    return l_


KK.NIGNCELoss.forward = nce_monitored

NOQ = "questions" not in dc["input_type"]      # concept-only data (AS2015): questions := concepts, as pyKT does
NQ_ITEMS = dc["num_c"] if NOQ else dc["num_q"]


def new_model(cl=None):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    return KK.KEENKT(n_question=dc["num_c"], n_pid=NQ_ITEMS, emb_type="qid", use_uncertainty_aug=False, n_blocks=2, dropout=0.1,
                     d_model=a.d_model, d_ff=a.d_ff, final_fc_dim=512, final_fc_dim2=256, seq_len=200,
                     use_CL=bool(a.cl if cl is None else cl), cl_weight=a.cl_weight, diffusion_weight=a.diffusion_weight,
                     noise_level=a.noise_level, se_ratio=16).to(dev)


def to_dev(d):
    d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}
    if NOQ:
        d["qseqs"], d["shft_qseqs"] = d["cseqs"], d["shft_cseqs"]
    return d


def predict(net, d):
    return net(d, train=False)[:, 1:]


CAP = {}


def auc_standard(net, split, cap=None):
    net.eval(); P, Y, R, T = [], [], [], []
    off = 0
    with torch.no_grad():
        for d in torch.utils.data.DataLoader(DS[split], batch_size=128, shuffle=False):
            d = to_dev(d); p = predict(net, d); m = (d["masks"] & d["smasks"]).bool()
            P.append(p[m].cpu().numpy()); Y.append(d["shft_rseqs"][m].cpu().numpy())
            if cap is not None:
                ij = torch.nonzero(m).cpu().numpy(); R.append(ij[:, 0] + off); T.append(ij[:, 1] + 1)
            off += m.shape[0]
    net.train()
    if cap is not None:
        CAP[cap] = {"row": np.concatenate(R), "pos": np.concatenate(T), "y": np.concatenate(Y), "p": np.concatenate(P)}
    return roc_auc_score(np.concatenate(Y), np.concatenate(P))


def full(d, k):     # [B, L] sequences (first element + shifted)
    return torch.cat((d[k][:, 0:1], d["shft_" + k]), 1)


def no_future_and_flip(net, split, max_rows, cap=None):
    """B: prediction at t from an input with nothing after t and r_t := 0; C: |p_t(r_t flipped) - p_t(r_t)|."""
    net.eval(); P, Y, dflip, R, T = [], [], [], [], []
    rows = 0; ri = -1
    with torch.no_grad():
        for d in torch.utils.data.DataLoader(DS[split], batch_size=1, shuffle=False):
            d = to_dev(d); m = (d["masks"] & d["smasks"]).bool()[0]; ri += 1
            pos = torch.nonzero(m).flatten() + 1                    # positions t in the full sequence
            if len(pos) == 0:
                continue
            q, c, r = full(d, "qseqs"), full(d, "cseqs"), full(d, "rseqs")
            L = q.shape[1]; n = len(pos)
            keep = (torch.arange(L, device=dev)[None, :] <= pos[:, None]).long()   # [n, L]
            qq, cc, rr = q.repeat(n, 1) * keep, c.repeat(n, 1) * keep, r.repeat(n, 1) * keep
            ar = torch.arange(n, device=dev)
            rr0 = rr.clone(); rr0[ar, pos] = 0
            mask_b = (keep[:, 1:] > 0)
            def run(qx, cx, rx):
                dd = {"qseqs": qx[:, :-1], "shft_qseqs": qx[:, 1:], "cseqs": cx[:, :-1], "shft_cseqs": cx[:, 1:],
                      "rseqs": rx[:, :-1], "shft_rseqs": rx[:, 1:], "masks": mask_b}
                return net(dd, train=False)[ar, pos]
            P.append(run(qq, cc, rr0).cpu().numpy()); Y.append(r[0, pos].cpu().numpy())
            R.append(np.full(len(pos), ri)); T.append(pos.cpu().numpy())
            rf = r.repeat(n, 1); rf2 = rf.clone(); rf2[ar, pos] = 1 - rf2[ar, pos]
            qf, cf = q.repeat(n, 1), c.repeat(n, 1)
            mk_ = d["masks"].repeat(n, 1)
            def run_full(rx):
                dd = {"qseqs": qf[:, :-1], "shft_qseqs": qf[:, 1:], "cseqs": cf[:, :-1], "shft_cseqs": cf[:, 1:],
                      "rseqs": rx[:, :-1], "shft_rseqs": rx[:, 1:], "masks": mk_}
                return net(dd, train=False)[ar, pos]
            dflip.append((run_full(rf2) - run_full(rf)).abs().cpu().numpy())
            rows += 1
            if rows >= max_rows:
                break
    net.train()
    y, p, df = np.concatenate(Y), np.concatenate(P), np.concatenate(dflip)
    if cap is not None:
        CAP[cap] = {"row": np.concatenate(R), "pos": np.concatenate(T), "y": y, "p": p, "dflip": df}
    return {"auc_no_future": roc_auc_score(y, p), "n": int(len(y)), "own_label_flip_mean_abs_dp": float(df.mean()),
            "own_label_flip_share_dp_gt_1e-4": float((df > 1e-4).mean()), "own_label_flip_max_dp": float(df.max())}


# ---------------------------------------------------------------- separation of information sources (validation rows)
def _summ(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"n": 0, "mean": None, "share_gt_1e-6": None, "share_gt_1e-4": None, "max": None}
    return {"n": int(x.size), "mean": float(x.mean()), "share_gt_1e-6": float((x > 1e-6).mean()),
            "share_gt_1e-4": float((x > 1e-4).mean()), "max": float(x.max())}


def iso_checks(net, split="valid"):
    """a/b/c/d/e on validation rows; predictions in full-sequence coordinates (net output index t = response r_t)."""
    net.eval(); rng = np.random.default_rng(a.seed + 7)
    buf = {k: [] for k in ("a_le_u", "a_at_u", "b_at_u", "c_at_u", "d_le_u", "d_at_u", "e_le_u", "repeat")}
    rows = 0

    def run(qf, cf, rf, masks):
        dd = {"qseqs": qf[:, :-1], "shft_qseqs": qf[:, 1:], "cseqs": cf[:, :-1], "shft_cseqs": cf[:, 1:],
              "rseqs": rf[:, :-1], "shft_rseqs": rf[:, 1:], "masks": masks}
        return net(dd, train=False).float()

    with torch.no_grad():
        for d in torch.utils.data.DataLoader(DS[split], batch_size=a.iso_batch, shuffle=False):
            d = to_dev(d)
            qf, cf, rf = full(d, "qseqs").long(), full(d, "cseqs").long(), full(d, "rseqs").long()
            masks = d["masks"].bool()
            vf = torch.cat((torch.ones_like(masks[:, :1]), masks), 1)            # valid positions, full coordinates
            B, L = vf.shape
            lens = vf.sum(1).cpu().numpy()
            pos = torch.arange(L, device=dev)[None, :].expand(B, L)
            y0 = run(qf, cf, rf, masks); y0b = run(qf, cf, rf, masks)
            buf["repeat"].append(float((y0b - y0).abs().max()))
            for _ in range(a.iso_cuts):
                u = np.full(B, -1)
                for b in np.flatnonzero(lens >= 6):
                    u[b] = rng.integers(2, lens[b] - 2)
                ut = torch.tensor(u, device=dev)[:, None]; has = torch.tensor(u >= 0, device=dev)[:, None]
                after = (pos > ut) & vf & has; at = (pos == ut) & has; before = (pos < ut) & vf & has
                upto = (pos <= ut) & vf & has
                ya = run(qf, cf, torch.where(after, 1 - rf, rf), masks)
                yb = run(qf, cf, torch.where(at, 1 - rf, rf), masks)
                yc = run(qf, cf, torch.where(before, 1 - rf, rf), masks)
                qd = torch.where(after, (qf + 1) % max(NQ_ITEMS, 2), qf)              # another valid id, always different
                cd = torch.where(after, (cf + 1) % max(dc["num_c"], 2), cf)
                if NOQ:
                    qd = cd
                yd = run(qd, cd, rf, masks)
                z = torch.zeros_like(qf)
                ye = run(torch.where(after, z, qf), torch.where(after, z, cf), torch.where(after, z, rf), masks & ~after[:, 1:])
                buf["a_le_u"].append((ya - y0).abs()[upto].cpu().numpy()); buf["a_at_u"].append((ya - y0).abs()[at].cpu().numpy())
                buf["b_at_u"].append((yb - y0).abs()[at].cpu().numpy()); buf["c_at_u"].append((yc - y0).abs()[at].cpu().numpy())
                buf["d_le_u"].append((yd - y0).abs()[upto].cpu().numpy()); buf["d_at_u"].append((yd - y0).abs()[at].cpu().numpy())
                buf["e_le_u"].append((ye - y0).abs()[upto].cpu().numpy())
            rows += B
            if rows >= a.iso_rows:
                break
    net.train()
    out = {k: _summ(np.concatenate(v) if v else []) for k, v in buf.items() if k != "repeat"}
    out["rows"] = int(rows); out["cuts_per_row"] = a.iso_cuts; out["split"] = split
    out["repeat_same_input_max_dp"] = max(buf["repeat"]) if buf["repeat"] else None
    fails = [k for k in ("a_le_u", "b_at_u", "d_le_u", "e_le_u") if out[k]["max"] is not None and out[k]["max"] >= 1e-6]
    ctl = out["c_at_u"]["share_gt_1e-6"]
    out["verdict"] = ("prefix-invariant (a,b,d,e max |dp| < 1e-6; control c responds)" if (not fails and ctl) else
                      ("reads " + ",".join(fails) if fails else "inconclusive (control c does not respond)"))
    return out


# ---------------------------------------------------------------- training
def train(tag):
    net = new_model(); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    best, bad, state = -1, 0, None
    mon = []
    for ep in range(a.epochs):
        CLMON["n"], CLMON["sum"] = 0, None
        ex_sum, steps, tt = 0.0, 0, time.time()
        for d in torch.utils.data.DataLoader(DS["train"], batch_size=a.batch, shuffle=True):
            d = to_dev(d)
            p, extra, _ = net(d, train=True)
            p = p[:, 1:]; m = (d["masks"] & d["smasks"]).bool()
            loss = torch.nn.functional.binary_cross_entropy(p[m].clamp(1e-6, 1 - 1e-6), d["shft_rseqs"][m].float()) + extra
            opt.zero_grad(); loss.backward(); opt.step()
            ex_sum = ex_sum + (extra.detach().float() if torch.is_tensor(extra) else torch.tensor(float(extra)))
            steps += 1
            if a.max_steps and steps >= a.max_steps:
                break
        cl_mean = float(CLMON["sum"]) / CLMON["n"] if CLMON["n"] else 0.0
        ex_mean = float(ex_sum) / max(steps, 1)
        rec = {"epoch": ep + 1, "steps": steps, "sec": round(time.time() - tt, 1), "cl_calls": CLMON["n"], "cl_nce_mean": cl_mean,
               "extra_mean": ex_mean, "diffusion_part_mean": ex_mean - (a.cl_weight * cl_mean if a.cl else 0.0)}
        mon.append(rec)
        auc = auc_standard(net, "valid")
        log(f"{tag} epoch {ep + 1}: valid AUC {auc:.4f} | steps {steps} ({rec['sec']} s) | contrastive calls {CLMON['n']} "
            f"NCE mean {cl_mean:.4f} | extra {ex_mean:.5f} (diffusion part {rec['diffusion_part_mean']:.5f})")
        if auc > best + 1e-4:
            best, bad, state = auc, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state)
    active = bool(a.cl) and all(r["cl_calls"] > 0 and r["cl_nce_mean"] > 0 for r in mon)
    log(f"CL_CHECK {tag}: use_CL={bool(a.cl)} contrastive calls per epoch {[r['cl_calls'] for r in mon][:5]} "
        f"-> {'ACTIVE' if active else ('OFF (as requested)' if not a.cl else 'INACTIVE')}")
    return net, best, mon, active


def timing_probe(n):
    """Mean seconds per training step with the contrastive branch off and on (same data, fresh models)."""
    out = {}
    batches = []
    for d in torch.utils.data.DataLoader(DS["train"], batch_size=a.batch, shuffle=False):
        batches.append(d)
        if len(batches) >= n + 1:
            break
    for cl in (0, 1):
        net = new_model(cl=cl); opt = torch.optim.Adam(net.parameters(), lr=a.lr); ts = []
        for i, d in enumerate(batches):
            d = to_dev(d); torch.cuda.synchronize(); s = time.time()
            p, extra, _ = net(d, train=True); p = p[:, 1:]; m = (d["masks"] & d["smasks"]).bool()
            loss = torch.nn.functional.binary_cross_entropy(p[m].clamp(1e-6, 1 - 1e-6), d["shft_rseqs"][m].float()) + extra
            opt.zero_grad(); loss.backward(); opt.step(); torch.cuda.synchronize()
            if i > 0:
                ts.append(time.time() - s)
        out[f"sec_per_step_cl{cl}"] = float(np.mean(ts)) if ts else None
        del net, opt; torch.cuda.empty_cache()
    if out.get("sec_per_step_cl0"):
        out["ratio_cl1_over_cl0"] = out["sec_per_step_cl1"] / out["sec_per_step_cl0"]
    out["train_rows"] = len(DS["train"]); out["steps_per_epoch"] = int(np.ceil(len(DS["train"]) / a.batch))
    log("TIMING " + json.dumps(out))
    return out


res = {"script": "kt16c_keenkt.py", "dataset": a.dataset, "fold": a.fold, "protocol": f"pyKT KC-level files, fold {a.fold} valid, test file",
       "seed": a.seed, "se_mode": a.se_mode, "lr": a.lr, "d_model": a.d_model, "d_ff": a.d_ff, "batch": a.batch,
       "epochs": a.epochs, "patience": a.patience, "use_CL": bool(a.cl), "use_uncertainty_aug": False, "cl_weight": a.cl_weight,
       "diffusion_weight": a.diffusion_weight, "noise_level": a.noise_level, "no_test": a.no_test, "max_steps": a.max_steps,
       "eval_rows": a.eval_rows}
if a.timing_probe:
    res["timing_probe"] = timing_probe(a.timing_probe)
VAR = a.variants.split(",")
res["zeropad_fix_causal"] = bool(a.zeropad_fix)
for v in VAR:
    if v == "original":
        KK.SEBlock.forward = _orig_se; set_zero_pad(False); key, tag = "original", "original"
    elif v == "causal":
        KK.SEBlock.forward = causal_se if a.se_mode == "inclusive" else causal_se_excl
        set_zero_pad(a.zeropad_fix); key, tag = "causal_se", "causal_se"
    else:
        raise SystemExit(f"unknown variant {v}")
    torch.cuda.reset_peak_memory_stats()
    net, vb, mon, active = train(tag)
    r = {"valid_auc": vb, "train_monitor": mon, "cl_active": active}
    if not a.no_test:
        sfx = "original" if v == "original" else "causal"
        r["A_test_auc" + ("_as_reported" if v == "original" else "")] = auc_standard(net, "test", f"A_{sfx}" if a.save_pred else None)
        r.update(no_future_and_flip(net, "test", a.max_rows_b, f"B_{sfx}" if a.save_pred else None))
    if a.iso_checks:
        r["iso_checks_valid"] = iso_checks(net, "valid")
        log(f"ISO {tag}: " + json.dumps({k: (x["max"] if isinstance(x, dict) else x) for k, x in r["iso_checks_valid"].items()}))
    r["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    res[key] = r
    log(f"{tag} done: peak GPU memory {r['peak_gpu_mem_gb']} GB")
    del net; torch.cuda.empty_cache()
outd = Path(a.out) if a.out else HERE / "kt_results"
outd.mkdir(parents=True, exist_ok=True)
stem = (f"keenkt16c_{a.dataset}_f{a.fold}_s{a.seed}_{a.se_mode}{'_zp' if a.zeropad_fix else ''}_lr{a.lr:g}_d{a.d_model}_b{a.batch}"
        f"_cl{a.cl}_{'-'.join(VAR)}{a.tag}")
json.dump(res, open(outd / f"{stem}.json", "w"), indent=1)
if a.save_pred and CAP:
    np.savez_compressed(outd / f"{stem}_pred.npz", **{f"{k}__{j}": v for k, dd in CAP.items() for j, v in dd.items()})
log("saved", outd / f"{stem}.json")
