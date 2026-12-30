"""Empirical leak test of KeenKT (AAAI'26): does its prediction at position t use responses at positions >= t?

KeenKT gates its knowledge states with an SE block whose squeeze is x.mean(dim=1): a mean over ALL time steps, so the
state used at step t is rescaled by states of later steps, and those have read the responses r_t, r_{t+1}, ...
Measured with KeenKT's own model class (unchanged code, loaded from its folder) on pyKT's KC-level AS2009 files (the
protocol KeenKT reports), fold 0 for validation, the test file for the report:
  A. AUC as KeenKT evaluates it: whole sequence fed at once.
  B. same trained weights, each position t predicted from an input with no future: responses and items after t
     removed (padding) and r_t itself replaced by 0.
  C. own-label sensitivity: change of the prediction at t when only r_t (the label being predicted) is flipped.
     A causal model gives exactly 0.
  D. the same model retrained with a causal SE gate (cumulative mean over steps <= t) and evaluated as in A, plus C
     (must be 0) - the honest number for this architecture.
Contrastive branch off (it needs augmented data files; it does not touch the gate), diffusion term on as in the paper.

python -I kt16_keenkt_leak_test.py <pyKT repo> <dir containing the keenkt folder> [--epochs 30] [--dataset assist2009]

p2 copy (kt16b, this study): same test, plus
  --save_pred      per-position test predictions (row, position, label, p) of A and B for each variant, so the
                   learner-level bootstrap and question-level late fusion can be computed offline;
  --se_mode        causal gate over steps <= t ("inclusive", the kt16 default) or over steps < t ("exclusive": the
                   state at t is not rescaled by anything computed from step t itself);
  --zeropad_fix    causal variant only: also apply the zero_pad its attention calls pass but never use (both
                   attention() and uattention() ignore it). Row 0 of the strictly-past mask (mask=0 block) has no
                   allowed key, so its softmax is uniform over the WHOLE sequence, future responses included, and the
                   next layers spread that to every position (the 2nd leak path, record 2026-12-08). AKT zero-pads it.
  --variants       original,causal (default both) to train only one of them;
  --lr --d_model --d_ff --batch --tag --out  for the equal-budget tuning (KeenKT paper: embedding 128, hidden 256,
                   batch 128, lr chosen among 1e-2 / 1e-3 / 1e-4, patience 10).
Defaults reproduce kt16 exactly (lr 1e-4, d_model 256, d_ff 256, batch 64, inclusive gate).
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
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--max_rows_b", type=int, default=100000)
ap.add_argument("--fold", type=int, default=0, help="validation fold (training = the other four)")
ap.add_argument("--save_pred", action="store_true"); ap.add_argument("--se_mode", default="inclusive", choices=["inclusive", "exclusive"])
ap.add_argument("--variants", default="original,causal"); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--d_model", type=int, default=256); ap.add_argument("--d_ff", type=int, default=256); ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--tag", default=""); ap.add_argument("--out", default=""); ap.add_argument("--zeropad_fix", action="store_true")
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
DS = {"train": mk(dc["train_valid_file"], set(range(5)) - {a.fold}), "valid": mk(dc["train_valid_file"], {a.fold}), "test": mk(dc["test_file"], {-1})}
log({k: len(v) for k, v in DS.items()})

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
    # same as the official dot-product attention, then the zero pad of row 0 (as in AKT)
    out_m, out_c = _orig_att(q_mean, q_cov, k_mean, k_cov, v_mean, v_cov, d_k, mask, dropout, zero_pad, gamma)
    # row 0 of the zero-padded attention output is exactly 0
    out_m = torch.cat([torch.zeros_like(out_m[:, :, :1, :]), out_m[:, :, 1:, :]], dim=2)
    out_c = torch.cat([torch.zeros_like(out_c[:, :, :1, :]), out_c[:, :, 1:, :]], dim=2)
    return out_m, out_c


def set_zero_pad(on):
    KK.uattention, KK.attention = (uattention_zp, attention_zp) if on else (_orig_uatt, _orig_att)


def new_model():
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    return KK.KEENKT(n_question=dc["num_c"], n_pid=(dc["num_c"] if NOQ else dc["num_q"]), emb_type="qid", use_uncertainty_aug=False, n_blocks=2, dropout=0.1,
                     d_model=a.d_model, d_ff=a.d_ff, final_fc_dim=512, final_fc_dim2=256, seq_len=200, use_CL=False, se_ratio=16).to(dev)


NOQ = "questions" not in dc["input_type"]      # concept-only data (AS2015): questions := concepts, as pyKT does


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
            # C on the ordinary full input: flip only r_t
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


def train(tag):
    net = new_model(); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    best, bad, state = -1, 0, None
    for ep in range(a.epochs):
        for d in torch.utils.data.DataLoader(DS["train"], batch_size=a.batch, shuffle=True):
            d = to_dev(d)
            p, extra, _ = net(d, train=True)
            p = p[:, 1:]; m = (d["masks"] & d["smasks"]).bool()
            loss = torch.nn.functional.binary_cross_entropy(p[m].clamp(1e-6, 1 - 1e-6), d["shft_rseqs"][m].float()) + extra
            opt.zero_grad(); loss.backward(); opt.step()
        auc = auc_standard(net, "valid")
        log(f"{tag} epoch {ep + 1}: valid AUC {auc:.4f}")
        if auc > best + 1e-4:
            best, bad, state = auc, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state)
    return net, best


res = {"dataset": a.dataset, "fold": a.fold, "protocol": f"pyKT KC-level files, fold {a.fold} valid, test file",
       "seed": a.seed, "se_mode": a.se_mode, "lr": a.lr, "d_model": a.d_model, "d_ff": a.d_ff, "batch": a.batch,
       "epochs": a.epochs, "patience": a.patience}
VAR = a.variants.split(",")
res["zeropad_fix_causal"] = bool(a.zeropad_fix)
if "original" in VAR:
    KK.SEBlock.forward = _orig_se; set_zero_pad(False)
    net, vb = train("original")
    res["original"] = {"valid_auc": vb, "A_test_auc_as_reported": auc_standard(net, "test", "A_original" if a.save_pred else None),
                       **no_future_and_flip(net, "test", a.max_rows_b, "B_original" if a.save_pred else None)}
    log(json.dumps(res["original"]))
if "causal" in VAR:
    KK.SEBlock.forward = causal_se if a.se_mode == "inclusive" else causal_se_excl
    set_zero_pad(a.zeropad_fix)
    net, vb = train("causal_se")
    res["causal_se"] = {"valid_auc": vb, "A_test_auc": auc_standard(net, "test", "A_causal" if a.save_pred else None),
                        **no_future_and_flip(net, "test", a.max_rows_b, "B_causal" if a.save_pred else None)}
    log(json.dumps(res["causal_se"]))
outd = Path(a.out) if a.out else HERE / "kt_results"
outd.mkdir(parents=True, exist_ok=True)
stem = f"keenkt_{a.dataset}_f{a.fold}_s{a.seed}_{a.se_mode}{'_zp' if a.zeropad_fix else ''}_lr{a.lr:g}_d{a.d_model}_b{a.batch}{a.tag}"
json.dump(res, open(outd / f"{stem}.json", "w"), indent=1)
if a.save_pred:
    np.savez_compressed(outd / f"{stem}_pred.npz", **{f"{k}__{j}": v for k, dd in CAP.items() for j, v in dd.items()})
log("saved", outd / f"{stem}.json")
