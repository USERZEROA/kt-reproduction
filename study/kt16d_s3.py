"""KeenKT (AAAI'26) re-run with the training set-up of the official release: original vs fully causal (this study, G1R/G1P).

study/kt16d_s3.py (this study, addendum 1f, S3 = P2R3-S3, 1F-S3-2): a copy of study/kt16d_keenkt.py (MD5
7b5838d305d278d89a36b81cd44f93dc) with recording hooks only. Every line of kt16d_keenkt.py is kept, in order; the added
lines observe (no added line changes an input, a weight, a random draw or the order of the computation):
  * per epoch: the full-precision validation AUC and the epoch's training loss;
  * at every improvement (the state kt16d keeps as "state"): a content hash of the named parameters and buffers, and
    the model's probabilities on a fixed validation batch (the first 64 rows of the validation fold, built once
    before training without a DataLoader; positions masks & smasks; eval mode, no gradient);
  * after net.load_state_dict(state) (the state the scoring entry uses): the same hash and probabilities, and their
    comparison with the last selected state (1F-S3-4 (c));
  * the content hash of the state the model is constructed with.
They go to the JSON under "s3" and to <stem>_s3_fixedbatch.npz. Two opt-in inputs exist only for the step-level
fixture (1F-S3-4 (a)); the full S3 runs do not use them:
  --s3_init_state F   load the state in F (the release's initial state) into the model right after construction
  --s3_reseed S       call set_seed(S) right before the first training step (both sides of the fixture do this)
  --s3_step_log F     record each step's loss and BCE (double) and, at --max_steps, save the state to F.final_state.pt
The S3 runs (job J12) are started by study/keenkt_s3_official.py --side ours, which sets the deterministic switches.

Copy of kt16c_keenkt.py (MD5 544377b3f9e1957b3f63caece10243a7); the variants, the A/B/C test metrics, --iso_checks and
--save_pred are unchanged. The model code is imported unchanged from <code_dir>/keenkt/KeenKT.py, which must be
models/KeenKT.py of github.com/HubuKG/KeenKT at commit 911e4e460b0e2ddb25142fb3c7e46123c1043690 (MD5 checked at start).
What kt16d adds is the training configuration of that release, read as text from train/KeenKT-train.py (the README
command), train/wandb_train.py, models/train_model.py, datasets/init_dataset.py and datasets/KeenKT_dataloader.py.

--preset (every value below can be overridden by its own flag; overrides are recorded and change the file stem):
  released      all launcher defaults of KeenKT-train.py: emb_type stoc_qid; d_model 256, d_ff 512, n_blocks 4,
                dropout 0.2, final_fc_dim 256 / 256, 8 heads; use_CL 1, cl_weight 0.02, use_uncertainty_aug 1,
                use_diffusion 1, diffusion_weight 0.08, noise_level 0.3. From wandb_train.py: batch 64 (line 44), Adam with
                weight_decay 1e-5 (line 139), n_pid = num_q of the data config (0 on AS2015, so no Rasch term there).
                From init_dataset.py line 78: the training loader is not shuffled. From train_model.py: the loss is
                cal_loss (lines 54-58): BCE in double precision on smasks + cl_weight * ys[1], where ys[1] is the model's
                own auxiliary term cl_weight * NCE + diffusion_weight * MSE (KeenKT.py line 428). The auxiliary term is
                therefore weighted twice: effective weights cl_weight^2 on NCE and cl_weight * diffusion_weight on MSE
                (0.0004 and 0.0016 here). With use_CL 0, model_forward keeps only the predictions (lines 88-89), so the
                diffusion term is not trained either. Early stopping: valid AUC > best + 1e-4, patience 10, 200 epochs.
  paper_fig4    the paper where it states a value, the release otherwise. Paper: Eq. 16 L = BCE + l1 MSE + l2 NIGNCE
                with Fig. 4's l1 = 0.15 (diffusion) and l2 = 0.04 (contrastive), no extra factor; noise level 0.20
                (Fig. 5, best on AS2009; AS2015 is not reported, the AS2009 value is used); embedding 128, hidden 256
                (d_ff and both predictor layers), batch 128 (Sec. 4.1). Release: stoc_qid, uncertainty augmentation on,
                n_blocks 4, dropout 0.2, weight decay 1e-5, unshuffled loader, n_pid = num_q, BCE in double on smasks.
  kt16c_hybrid  exactly kt16c (qid, augmentation off, 0.04 / 0.15 / noise 0.2, d 128 / 256, 2 blocks, dropout 0.1,
                fc 512 / 256, batch 128, no weight decay, shuffled loader, float BCE on masks & smasks + the model's
                auxiliary term, n_pid = num_c on concept-only data). Only for the regression smoke test.
The learning rate stays a grid factor (--lr; release default 1e-4; the paper reports 1e-3 as best of 1e-2, 1e-3, 1e-4).
The seed stays a design factor (release default 3407); seeding follows the release's utils.set_seed.

Uncertainty augmentation (--uncertainty_aug 1; KeenKT_dataloader.py lines 102-123 and KeenKT.py lines 321-335): a second
view of each training row for the contrastive branch. It keeps every question and every response except the first two
responses of the row, which are set to 1 - r_last, where r_last is the response at the row's last valid position:
  r_last = 1: r_aug[0] := 0 and shft_r_aug[0] := 0;   r_last = 0: r_aug[0] := 1 and shft_r_aug[0] := 1.
(The release loops over i but tests rshft_aug[0] instead of rshft_aug[i], so only element 0 can change; r_aug[0] is
set by the same rule.) The view is deterministic, built from the row's own responses, and used only in training: the
model embeds it (base_emb with target_aug), runs it through the encoder and pools it against the original view in the
NIG contrastive loss. Predictions, the BCE and every evaluation use the original responses, so the augmentation adds
no inference-time path; it does put each row's final response into the training objective of positions 0 and 1.
add_uncertainty_aug() is the release logic vectorised over the batch; --aug_check_release <KeenKT_dataloader.py of the
pinned commit> compares it row by row with the release's own KEENKTDataset.__getitem__ (smoke tests only).

Monitors (per epoch in the log and the JSON): NIGNCE calls and mean, diffusion-module calls and MSE, augmentation pairs,
share of rows whose second view differs and positions changed per row, BCE and the auxiliary part actually added to the
loss; at the first step, the gradient norm of the weighted contrastive term and of the diffusion module.
AUX_CHECK <variant>: augmentation / contrastive / diffusion ACTIVE (computed every step and with a nonzero gradient in
the loss), OFF (as requested) or INACTIVE.

File stem: keenkt16d_<ds>_f<fold>_s<seed>_<preset>[_ovr<hash>]_<se_mode>[_zp]_lr<lr>_<variants><tag>.

python -I kt16d_keenkt.py <pyKT repo> <dir containing the keenkt folder> --preset released --dataset assist2009
       --fold 0 --seed 42 --lr 0.0001 --variants original --zeropad_fix --iso_checks --save_pred --out ../p2_results/x
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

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
RELEASE = {"repo": "github.com/HubuKG/KeenKT", "commit": "911e4e460b0e2ddb25142fb3c7e46123c1043690",
           "KeenKT.py_md5": "40629d594f337acb7190a9f598c57603", "KeenKT_dataloader.py_md5": "a55f992b5fc820bfe8a4e2206d66a4de"}
PRESETS = {
    "released": dict(emb_type="stoc_qid", uncertainty_aug=1, cl=1, diffusion=1, cl_weight=0.02, diffusion_weight=0.08,
                     noise_level=0.3, d_model=256, d_ff=512, n_blocks=4, dropout=0.2, final_fc_dim=256, final_fc_dim2=256,
                     batch=64, weight_decay=1e-5, shuffle=0, loss_form="release", n_pid="num_q", release_kwargs=1),
    "paper_fig4": dict(emb_type="stoc_qid", uncertainty_aug=1, cl=1, diffusion=1, cl_weight=0.04, diffusion_weight=0.15,
                       noise_level=0.2, d_model=128, d_ff=256, n_blocks=4, dropout=0.2, final_fc_dim=256, final_fc_dim2=256,
                       batch=128, weight_decay=1e-5, shuffle=0, loss_form="eq16", n_pid="num_q", release_kwargs=1),
    "kt16c_hybrid": dict(emb_type="qid", uncertainty_aug=0, cl=1, diffusion=1, cl_weight=0.04, diffusion_weight=0.15,
                         noise_level=0.2, d_model=128, d_ff=256, n_blocks=2, dropout=0.1, final_fc_dim=512, final_fc_dim2=256,
                         batch=128, weight_decay=0.0, shuffle=1, loss_form="kt16c", n_pid="kt16c", release_kwargs=0),
}
ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("code_dir"); ap.add_argument("--dataset", default="assist2009")
ap.add_argument("--preset", default="released", choices=sorted(PRESETS))
ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--patience", type=int, default=10); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--max_rows_b", type=int, default=100000)
ap.add_argument("--fold", type=int, default=0, help="validation fold (training = the other four)")
ap.add_argument("--save_pred", action="store_true"); ap.add_argument("--se_mode", default="inclusive", choices=["inclusive", "exclusive"])
ap.add_argument("--variants", default="original,causal"); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--tag", default=""); ap.add_argument("--out", default=""); ap.add_argument("--zeropad_fix", action="store_true")
# preset-controlled settings (None = the preset's value)
ap.add_argument("--emb_type", choices=["qid", "stoc_qid"]); ap.add_argument("--uncertainty_aug", type=int, choices=[0, 1])
ap.add_argument("--cl", type=int, choices=[0, 1], help="use_CL"); ap.add_argument("--diffusion", type=int, choices=[0, 1], help="use_diffusion")
ap.add_argument("--cl_weight", type=float); ap.add_argument("--diffusion_weight", type=float); ap.add_argument("--noise_level", type=float)
ap.add_argument("--d_model", type=int); ap.add_argument("--d_ff", type=int); ap.add_argument("--n_blocks", type=int)
ap.add_argument("--dropout", type=float); ap.add_argument("--final_fc_dim", type=int); ap.add_argument("--final_fc_dim2", type=int)
ap.add_argument("--batch", type=int); ap.add_argument("--weight_decay", type=float); ap.add_argument("--shuffle", type=int, choices=[0, 1])
ap.add_argument("--loss_form", choices=["release", "eq16", "kt16c"]); ap.add_argument("--n_pid", choices=["num_q", "kt16c"])
ap.add_argument("--release_kwargs", type=int, choices=[0, 1])
ap.add_argument("--iso_checks", action="store_true"); ap.add_argument("--iso_rows", type=int, default=2000)
ap.add_argument("--iso_cuts", type=int, default=3); ap.add_argument("--iso_batch", type=int, default=64)
ap.add_argument("--no_test", action="store_true"); ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--eval_rows", type=int, default=0); ap.add_argument("--timing_probe", type=int, default=0)
ap.add_argument("--aug_check_release", default="", help="smoke only: path of the release's KeenKT_dataloader.py")
ap.add_argument("--aug_check_rows", type=int, default=0, help="0 = all training rows")
ap.add_argument("--s3_init_state", default="", help="S3 step fixture only: state to load right after construction")
ap.add_argument("--s3_reseed", type=int, default=None, help="S3 step fixture only: set_seed(S) before the first step")
ap.add_argument("--s3_step_log", default="", help="S3 step fixture only: per-step losses; state saved at --max_steps")
a = ap.parse_args()
P = dict(PRESETS[a.preset]); OVR = {}
for k in list(P):
    v = getattr(a, k)
    if v is not None:
        if v != P[k]:
            OVR[k] = v
        P[k] = v
if a.out:
    a.out = str(Path(a.out).resolve())          # resolve before the chdir into the pyKT examples folder
if a.aug_check_release:
    a.aug_check_release = str(Path(a.aug_check_release).resolve())
repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo)); sys.path.insert(0, str(Path(a.code_dir).resolve()))
os.chdir(repo / "examples")
from pykt.datasets.data_loader import KTDataset  # noqa: E402
from keenkt import KeenKT as KK  # noqa: E402

KMD5 = _reg_md5(open(KK.__file__, "rb").read())
if KMD5 != RELEASE["KeenKT.py_md5"]:
    raise SystemExit(f"{KK.__file__} has MD5 {KMD5}, not the release's {RELEASE['KeenKT.py_md5']}")

dev = "cuda"
t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


log(f"preset {a.preset}: " + json.dumps(P) + (f" | overrides {json.dumps(OVR)}" if OVR else ""))
dc = json.load(open(repo / "configs" / "data_config.json"))[a.dataset]
dpath = Path(dc["dpath"])
mk = lambda f, folds: KTDataset(str(dpath / f), dc["input_type"], folds)
DS = {"train": mk(dc["train_valid_file"], set(range(5)) - {a.fold}), "valid": mk(dc["train_valid_file"], {a.fold})}
if not a.no_test:
    DS["test"] = mk(dc["test_file"], {-1})
if a.eval_rows:
    DS["valid"] = torch.utils.data.Subset(DS["valid"], range(min(a.eval_rows, len(DS["valid"]))))
log({k: len(v) for k, v in DS.items()})

# ---------------------------------------------------------------- variants (same patches as kt16b / kt16c)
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


# ---------------------------------------------------------------- monitors (observe only; no effect on the computation)
MON = {}


def mon_reset():
    MON.update(nce_n=0, nce_sum=None, nce_last=None, diff_n=0, fwd_train=0, aug_pairs=0, aug_rows=0,
               aug_rows_changed=None, aug_pos_changed=None, aug_norow=0, targets=[])


mon_reset()
_orig_nce = KK.NIGNCELoss.forward


def nce_monitored(self, *x):
    l_ = _orig_nce(self, *x)
    MON["nce_n"] += 1; MON["nce_last"] = l_
    v = l_.detach().float()
    MON["nce_sum"] = v if MON["nce_sum"] is None else MON["nce_sum"] + v
    return l_


_orig_diff = KK.DiffusionModule.forward


def diff_monitored(self, x):
    MON["diff_n"] += 1
    return _orig_diff(self, x)


_orig_base = KK.KEENKT.base_emb


def base_monitored(self, q_data, target):
    MON["targets"].append(target.detach())
    return _orig_base(self, q_data, target)


_orig_fwd = KK.KEENKT.forward


def fwd_monitored(self, dcur, qtest=False, train=False):
    MON["targets"] = []
    out = _orig_fwd(self, dcur, qtest=qtest, train=train)
    if train:
        MON["fwd_train"] += 1
        t = MON["targets"]
        if len(t) >= 2:                                 # base_emb(q, target), then base_emb(q, target_aug)
            ch = t[0] != t[1]
            MON["aug_pairs"] += 1; MON["aug_rows"] += ch.shape[0]
            r_, p_ = ch.any(1).sum(), ch.sum()
            MON["aug_rows_changed"] = r_ if MON["aug_rows_changed"] is None else MON["aug_rows_changed"] + r_
            MON["aug_pos_changed"] = p_ if MON["aug_pos_changed"] is None else MON["aug_pos_changed"] + p_
    MON["targets"] = []
    return out


KK.NIGNCELoss.forward = nce_monitored
KK.DiffusionModule.forward = diff_monitored
KK.KEENKT.base_emb = base_monitored
KK.KEENKT.forward = fwd_monitored

NOQ = "questions" not in dc["input_type"]      # concept-only data (AS2015): questions := concepts, as kt16c did
NQ_ITEMS = dc["num_c"] if NOQ else dc["num_q"]
N_PID = dc["num_q"] if P["n_pid"] == "num_q" else NQ_ITEMS   # release: init_model passes data_config["num_q"]


def set_seed(s):                                # as the release's utils/utils.py set_seed
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s); random.seed(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


S3 = {"epochs": [], "selected": [], "steps": [], "handoff": None, "init_state_hash": None, "init_state_loaded": None,
      "init_state_hash_used": None, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
      "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
S3_FIX = {}
S3_ALL = {}


def s3_state_hash(sd):
    hs = hashlib.sha256()
    for name in sorted(sd):
        t = sd[name].detach().cpu()
        hs.update(name.encode()); hs.update(str(t.dtype).encode()); hs.update(str(tuple(t.shape)).encode())
        hs.update(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return hs.hexdigest()


def s3_fixed_probs(net):
    if "batch" not in S3_FIX:
        n = min(64, len(DS["valid"]))
        S3_FIX["batch"] = torch.utils.data.default_collate([DS["valid"][i] for i in range(n)])
    was_training = net.training
    net.eval()
    with torch.no_grad():
        d = to_dev(dict(S3_FIX["batch"]))
        p = predict(net, d); m = (d["masks"] & d["smasks"]).bool()
        out = p[m].double().cpu().numpy()
    if was_training:
        net.train()
    return out


def new_model(cl=None):
    set_seed(a.seed)
    kw = dict(n_question=dc["num_c"], n_pid=N_PID, emb_type=P["emb_type"], use_uncertainty_aug=bool(P["uncertainty_aug"]),
              n_blocks=P["n_blocks"], dropout=P["dropout"], d_model=P["d_model"], d_ff=P["d_ff"],
              final_fc_dim=P["final_fc_dim"], final_fc_dim2=P["final_fc_dim2"], seq_len=200,
              use_CL=bool(P["cl"] if cl is None else cl), cl_weight=P["cl_weight"], diffusion_weight=P["diffusion_weight"],
              noise_level=P["noise_level"], se_ratio=16)
    if P["release_kwargs"]:     # the other keys wandb_train.py passes; all unused by KEENKT except use_diffusion
        kw.update(use_diffusion=bool(P["diffusion"]), num_attn_heads=8, loss1=0.5, loss2=0.5, loss3=0.5, start=50,
                  num_layers=2, nheads=4, atten_type="w2", emb_path="")
    elif not P["diffusion"]:
        kw["use_diffusion"] = False
    return KK.KEENKT(**kw).to(dev)


def to_dev(d):
    d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}
    if NOQ:
        d["qseqs"], d["shft_qseqs"] = d["cseqs"], d["shft_cseqs"]
    return d


def add_uncertainty_aug(d):
    """r_aug / shft_r_aug of the release's KEENKTDataset.__getitem__, vectorised over the batch (see the module doc)."""
    r, rs, m = d["rseqs"], d["shft_rseqs"], d["masks"].bool()
    B, L1 = m.shape
    idx = torch.arange(L1, device=m.device).expand(B, L1)
    has = m.any(1)                                                                 # the release raises on rows without
    last_i = torch.where(m, idx, torch.full_like(idx, -1)).amax(1).clamp(min=0)   # any valid position; none in pyKT data
    first_i = torch.where(m, idx, torch.full_like(idx, L1)).amin(1).clamp(max=L1 - 1)
    last = rs.gather(1, last_i[:, None])[:, 0]          # rshft_aug[mseqs][-1]
    first = r.gather(1, first_i[:, None])[:, 0]         # r_aug[mseqs][0]
    ca, cb = has & (last == 1), has & (last == 0)
    r0, s0 = r[:, 0], rs[:, 0]
    r_aug, rs_aug = r.clone(), rs.clone()
    r_aug[:, 0] = torch.where((ca & (first == 1)) | (cb & (first == 0)), 1 - r0, r0)
    rs_aug[:, 0] = torch.where((ca & (s0 == 1)) | (cb & (s0 == 0)), 1 - s0, s0)
    d["r_aug"], d["shft_r_aug"] = r_aug, rs_aug
    return int((~has).sum())


def eff_weights(cl_on):
    """(weight on NCE, weight on MSE) as the two terms enter the training loss."""
    dif = 1.0 if P["diffusion"] else 0.0
    if P["loss_form"] == "release":
        return (P["cl_weight"] ** 2, P["cl_weight"] * P["diffusion_weight"] * dif) if cl_on else (0.0, 0.0)
    return (P["cl_weight"] if cl_on else 0.0, P["diffusion_weight"] * dif)


def loss_terms(net, d, cl_on):
    p, extra, _ = net(d, train=True)
    p = p[:, 1:]
    if P["loss_form"] == "kt16c":
        m = (d["masks"] & d["smasks"]).bool()
        bce = torch.nn.functional.binary_cross_entropy(p[m].clamp(1e-6, 1 - 1e-6), d["shft_rseqs"][m].float())
        return bce + extra, bce, extra
    sm = d["smasks"].bool()                             # train_model.cal_loss: BCE in double on smasks
    bce = torch.nn.functional.binary_cross_entropy(p[sm].double(), d["shft_rseqs"][sm].double())
    if P["loss_form"] == "release":
        return bce + (P["cl_weight"] * extra if cl_on else 0.0), bce, extra
    return bce + extra, bce, extra                      # eq16


def grad_norm(gs):
    s = [(g.double() ** 2).sum() for g in gs if g is not None]
    return float(torch.sqrt(sum(s))) if s else 0.0


def predict(net, d):
    return net(d, train=False)[:, 1:]


CAP = {}


def auc_standard(net, split, cap=None):
    net.eval(); P_, Y, R, T = [], [], [], []
    off = 0
    with torch.no_grad():
        for d in torch.utils.data.DataLoader(DS[split], batch_size=128, shuffle=False):
            d = to_dev(d); p = predict(net, d); m = (d["masks"] & d["smasks"]).bool()
            P_.append(p[m].cpu().numpy()); Y.append(d["shft_rseqs"][m].cpu().numpy())
            if cap is not None:
                ij = torch.nonzero(m).cpu().numpy(); R.append(ij[:, 0] + off); T.append(ij[:, 1] + 1)
            off += m.shape[0]
    net.train()
    if cap is not None:
        CAP[cap] = {"row": np.concatenate(R), "pos": np.concatenate(T), "y": np.concatenate(Y), "p": np.concatenate(P_)}
    return roc_auc_score(np.concatenate(Y), np.concatenate(P_))


def full(d, k):     # [B, L] sequences (first element + shifted)
    return torch.cat((d[k][:, 0:1], d["shft_" + k]), 1)


def no_future_and_flip(net, split, max_rows, cap=None):
    """B: prediction at t from an input with nothing after t and r_t := 0; C: |p_t(r_t flipped) - p_t(r_t)|."""
    net.eval(); P_, Y, dflip, R, T = [], [], [], [], []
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
            P_.append(run(qq, cc, rr0).cpu().numpy()); Y.append(r[0, pos].cpu().numpy())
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
    y, p, df = np.concatenate(Y), np.concatenate(P_), np.concatenate(dflip)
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
    S3.update(epochs=[], selected=[], steps=[], handoff=None); S3_FIX.pop("selected_p", None); S3_FIX.pop("handoff_p", None)
    cl_on = bool(P["cl"]); aug_on = bool(P["uncertainty_aug"]) and cl_on
    w_cl, w_diff = eff_weights(cl_on)
    net = new_model(); opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=P["weight_decay"])
    S3["init_state_hash"] = s3_state_hash(net.state_dict())
    if a.s3_init_state:
        net.load_state_dict(torch.load(a.s3_init_state, map_location=dev))
        S3["init_state_loaded"] = a.s3_init_state
    S3["init_state_hash_used"] = s3_state_hash(net.state_dict())
    if a.s3_reseed is not None:
        set_seed(a.s3_reseed)
    best, bad, state = -1, 0, None
    mon, first = [], None
    for ep in range(a.epochs):
        mon_reset(); net.train()
        acc_loss = acc_bce = acc_ex = 0.0
        steps, tt = 0, time.time()
        for d in torch.utils.data.DataLoader(DS["train"], batch_size=P["batch"], shuffle=bool(P["shuffle"])):
            d = to_dev(d)
            if aug_on:
                MON["aug_norow"] += add_uncertainty_aug(d)
            loss, bce, extra = loss_terms(net, d, cl_on)
            if first is None:                           # first step: do both auxiliary terms reach the gradient?
                g_cl = 0.0
                if cl_on and w_cl > 0 and MON["nce_last"] is not None:
                    ps = [p_ for p_ in net.parameters() if p_.requires_grad]
                    g_cl = grad_norm(torch.autograd.grad(w_cl * MON["nce_last"], ps, retain_graph=True, allow_unused=True))
            opt.zero_grad(); loss.backward()
            if first is None:
                dm = getattr(net, "diffusion_module", None)
                first = {"grad_norm_weighted_nce": g_cl,
                         "grad_norm_diffusion_module": grad_norm([p_.grad for p_ in dm.parameters()]) if dm is not None else 0.0}
            opt.step(); MON["nce_last"] = None
            acc_loss = acc_loss + loss.detach(); acc_bce = acc_bce + bce.detach()
            acc_ex = acc_ex + (extra.detach().float() if torch.is_tensor(extra) else torch.tensor(float(extra)))
            steps += 1
            if a.s3_step_log:
                S3["steps"].append({"epoch": ep + 1, "step": steps, "loss": float(loss.detach()), "bce": float(bce.detach())})
                if a.max_steps and steps == a.max_steps:
                    torch.save({k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, a.s3_step_log + ".final_state.pt")
            if a.max_steps and steps >= a.max_steps:
                break
        n = max(steps, 1)
        nce_mean = float(MON["nce_sum"]) / MON["nce_n"] if MON["nce_n"] else 0.0
        ex_mean = float(acc_ex) / n
        diff_part = ex_mean - (P["cl_weight"] * nce_mean if cl_on else 0.0)   # = diffusion_weight * MSE (KeenKT.py 428/431)
        mse_mean = diff_part / P["diffusion_weight"] if (P["diffusion"] and P["diffusion_weight"]) else 0.0
        loss_mean, bce_mean = float(acc_loss) / n, float(acc_bce) / n
        rows_aug = MON["aug_rows"]
        rec = {"epoch": ep + 1, "steps": steps, "sec": round(time.time() - tt, 1), "loss_mean": loss_mean, "bce_mean": bce_mean,
               "aux_in_loss_mean": loss_mean - bce_mean, "aux_expected": w_cl * nce_mean + w_diff * mse_mean,
               "model_extra_mean": ex_mean, "nce_calls": MON["nce_n"], "nce_mean": nce_mean,
               "diffusion_calls": MON["diff_n"], "mse_mean": mse_mean, "train_forwards": MON["fwd_train"],
               "aug_pairs": MON["aug_pairs"],
               "aug_rows_changed_share": float(MON["aug_rows_changed"]) / rows_aug if rows_aug else 0.0,
               "aug_positions_changed_per_row": float(MON["aug_pos_changed"]) / rows_aug if rows_aug else 0.0,
               "aug_rows_without_valid_position": MON["aug_norow"]}
        mon.append(rec)
        auc = auc_standard(net, "valid")
        S3["epochs"].append({"epoch": ep + 1, "valid_auc": float(auc), "loss_mean": loss_mean, "bce_mean": bce_mean, "steps": steps})
        log(f"{tag} epoch {ep + 1}: valid AUC {auc:.4f} | steps {steps} ({rec['sec']} s) | NCE calls {rec['nce_calls']} mean "
            f"{nce_mean:.4f} | model extra {ex_mean:.5f} (diffusion part {diff_part:.5f}) | diffusion calls "
            f"{rec['diffusion_calls']} MSE {mse_mean:.5f} | aug rows changed "
            f"{rec['aug_rows_changed_share']:.3f} ({rec['aug_positions_changed_per_row']:.2f} pos/row) | loss {loss_mean:.5f} = "
            f"BCE {bce_mean:.5f} + aux {rec['aux_in_loss_mean']:.6f} (expected {rec['aux_expected']:.6f})")
        if auc > best + 1e-4:
            best, bad, state = auc, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
            S3["selected"].append({"epoch": ep + 1, "valid_auc": float(auc), "state_hash": s3_state_hash(state)})
            S3_FIX["selected_p"] = s3_fixed_probs(net)
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state)
    hp = s3_fixed_probs(net)
    S3["handoff"] = {"selected_epoch": S3["selected"][-1]["epoch"], "selected_state_hash": S3["selected"][-1]["state_hash"],
                     "handoff_state_hash": s3_state_hash(net.state_dict()), "n_fixed_positions": int(len(hp)),
                     "fixed_batch_max_abs_dp": float(np.max(np.abs(hp - S3_FIX["selected_p"]))) if len(hp) else None}
    S3["handoff"]["hash_equal"] = S3["handoff"]["selected_state_hash"] == S3["handoff"]["handoff_state_hash"]
    S3_FIX["handoff_p"] = hp
    chk = {"w_nce_in_loss": w_cl, "w_mse_in_loss": w_diff, **first}
    chk["augmentation"] = ("OFF (as requested)" if not aug_on else
                           "ACTIVE" if all(r["aug_pairs"] == r["steps"] and r["aug_rows_changed_share"] > 0 for r in mon) else "INACTIVE")
    chk["contrastive"] = ("OFF (as requested)" if not cl_on else
                          "ACTIVE" if (w_cl > 0 and first["grad_norm_weighted_nce"] > 0 and
                                       all(r["nce_calls"] == r["steps"] and r["nce_mean"] > 0 for r in mon)) else "INACTIVE")
    chk["diffusion"] = ("OFF (as requested)" if not P["diffusion"] else
                        "ACTIVE" if (w_diff > 0 and first["grad_norm_diffusion_module"] > 0 and
                                     all(r["diffusion_calls"] == r["steps"] and r["mse_mean"] > 0 for r in mon))
                        else "INACTIVE (computed, not in the loss)" if all(r["diffusion_calls"] > 0 for r in mon) else "INACTIVE")
    log(f"AUX_CHECK {tag}: augmentation {chk['augmentation']} | contrastive {chk['contrastive']} (weight in loss {w_cl:g}, "
        f"first-step grad norm {first['grad_norm_weighted_nce']:.3e}) | diffusion {chk['diffusion']} (weight in loss {w_diff:g}, "
        f"first-step grad norm {first['grad_norm_diffusion_module']:.3e})")
    return net, best, mon, chk


def timing_probe(n):
    """Mean seconds per training step with the contrastive branch off and on (same data, fresh models)."""
    out = {}
    batches = []
    for d in torch.utils.data.DataLoader(DS["train"], batch_size=P["batch"], shuffle=False):
        batches.append(d)
        if len(batches) >= n + 1:
            break
    for cl in (0, 1):
        net = new_model(cl=cl); opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=P["weight_decay"]); ts = []
        for i, d in enumerate(batches):
            d = to_dev(d); torch.cuda.synchronize(); s = time.time()
            if cl and P["uncertainty_aug"]:
                add_uncertainty_aug(d)
            loss, _, _ = loss_terms(net, d, bool(cl))
            opt.zero_grad(); loss.backward(); opt.step(); torch.cuda.synchronize()
            if i > 0:
                ts.append(time.time() - s)
        out[f"sec_per_step_cl{cl}"] = float(np.mean(ts)) if ts else None
        del net, opt; torch.cuda.empty_cache()
    if out.get("sec_per_step_cl0"):
        out["ratio_cl1_over_cl0"] = out["sec_per_step_cl1"] / out["sec_per_step_cl0"]
    out["train_rows"] = len(DS["train"]); out["steps_per_epoch"] = int(np.ceil(len(DS["train"]) / P["batch"]))
    out["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    log("TIMING " + json.dumps(out))
    return out


def aug_check_release(path, max_rows):
    """Smoke only: add_uncertainty_aug vs the release's own KEENKTDataset.__getitem__ on the training rows. The release
    class reads the same pyKT pickle cache as KTDataset; it is not run if that cache is missing (it would write one)."""
    md5 = _reg_md5(open(path, "rb").read())
    if md5 != RELEASE["KeenKT_dataloader.py_md5"]:
        return {"skipped": f"{path} has MD5 {md5}, not {RELEASE['KeenKT_dataloader.py_md5']}"}
    folds = sorted(set(range(5)) - {a.fold})
    fpath = str(dpath / dc["train_valid_file"])
    if not os.path.exists(fpath + "_" + "_".join(str(f) for f in folds) + ".pkl"):
        return {"skipped": "no pickle cache for these folds"}
    spec = importlib.util.spec_from_file_location("keenkt_release_dataloader", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rel = mod.KEENKTDataset(fpath, dc["input_type"], set(folds))
    n = len(rel) if not max_rows else min(max_rows, len(rel))
    if len(rel) != len(DS["train"]):
        return {"skipped": f"row counts differ: release {len(rel)}, KTDataset {len(DS['train'])}"}
    mism = changed = rows = 0
    pos_changed = []
    for lo in range(0, n, 256):
        ids = range(lo, min(n, lo + 256))
        bt = to_dev(torch.utils.data.default_collate([DS["train"][i] for i in ids]))
        add_uncertainty_aug(bt)
        for j, i in enumerate(ids):
            rd = rel[i]
            ra, sa = rd["r_aug"].to(dev).float(), rd["shft_r_aug"].to(dev).float()
            r_, s_ = rd["rseqs"].to(dev).float(), rd["shft_rseqs"].to(dev).float()
            ok = (torch.equal(ra, bt["r_aug"][j].float()) and torch.equal(sa, bt["shft_r_aug"][j].float())
                  and torch.equal(r_, bt["rseqs"][j].float()) and torch.equal(s_, bt["shft_rseqs"][j].float()))
            mism += int(not ok)
            k = int((ra != r_).sum()) + int((sa != s_).sum())
            changed += int(k > 0); pos_changed.append(k); rows += 1
    out = {"rows": rows, "mismatches": mism, "rows_changed_share": changed / max(rows, 1),
           "positions_changed_hist": {str(k): pos_changed.count(k) for k in sorted(set(pos_changed))},
           "release_file_md5": md5}
    log("AUG_CHECK vs release KEENKTDataset: " + json.dumps(out))
    return out


res = {"script": "kt16d_keenkt.py", "release": RELEASE, "keenkt_py_md5": KMD5, "preset": a.preset, "config": P,
       "overrides": OVR, "dataset": a.dataset, "fold": a.fold,
       "protocol": f"pyKT KC-level files, fold {a.fold} valid, test file", "seed": a.seed, "se_mode": a.se_mode,
       "lr": a.lr, "epochs": a.epochs, "patience": a.patience, "n_pid": N_PID,
       "aux_weights_in_loss": {"cl_on": eff_weights(True), "cl_off": eff_weights(False)},
       "no_test": a.no_test, "max_steps": a.max_steps, "eval_rows": a.eval_rows}
if a.aug_check_release:
    res["aug_check_release"] = aug_check_release(a.aug_check_release, a.aug_check_rows)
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
    net, vb, mon, chk = train(tag)
    r = {"valid_auc": vb, "train_monitor": mon, "aux_check": chk, "cl_active": chk["contrastive"] == "ACTIVE"}
    if not a.no_test:
        sfx = "original" if v == "original" else "causal"
        r["A_test_auc" + ("_as_reported" if v == "original" else "")] = auc_standard(net, "test", f"A_{sfx}" if a.save_pred else None)
        r.update(no_future_and_flip(net, "test", a.max_rows_b, f"B_{sfx}" if a.save_pred else None))
    if a.iso_checks:
        r["iso_checks_valid"] = iso_checks(net, "valid")
        log(f"ISO {tag}: " + json.dumps({k: (x["max"] if isinstance(x, dict) else x) for k, x in r["iso_checks_valid"].items()}))
    r["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    res[key] = r
    r["s3"] = json.loads(json.dumps(S3))
    S3_ALL[key] = {"selected_p": S3_FIX.get("selected_p"), "handoff_p": S3_FIX.get("handoff_p")}
    log(f"{tag} done: peak GPU memory {r['peak_gpu_mem_gb']} GB")
    del net; torch.cuda.empty_cache()
outd = Path(a.out) if a.out else HERE / "kt_results"
outd.mkdir(parents=True, exist_ok=True)
ovr = ("_ovr" + hashlib.md5(json.dumps(OVR, sort_keys=True).encode()).hexdigest()[:6]) if OVR else ""
stem = (f"keenkt16d_{a.dataset}_f{a.fold}_s{a.seed}_{a.preset}{ovr}_{a.se_mode}{'_zp' if a.zeropad_fix else ''}_lr{a.lr:g}"
        f"_{'-'.join(VAR)}{a.tag}")
if S3_ALL:
    np.savez_compressed(outd / f"{stem}_s3_fixedbatch.npz", **{f"{k}__{n}": v for k, d in S3_ALL.items() for n, v in d.items() if v is not None})
if a.s3_step_log:
    json.dump({"steps": {k: v.get("s3", {}).get("steps") for k, v in res.items() if isinstance(v, dict) and "s3" in v},
               "init_state_hash": S3["init_state_hash"], "init_state_hash_used": S3["init_state_hash_used"]},
              open(a.s3_step_log, "w"), indent=1)
json.dump(res, open(outd / f"{stem}.json", "w"), indent=1)
if a.save_pred and CAP:
    np.savez_compressed(outd / f"{stem}_pred.npz", **{f"{k}__{j}": v for k, dd in CAP.items() for j, v in dd.items()})
log("saved", outd / f"{stem}.json")
