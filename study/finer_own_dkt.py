"""FINER's own pipeline with FINER's DKT baseline on FINER's own AS2009 data (this study, P2R2-S8, addendum 1d).

Same as study/finer_own.py (G2) in everything but the model: FINER's own data files (110 skill ids; the shipped 5-fold
train / valid files and the shared test file), FINER's loader (KTDATA.load_data, rows longer than 200 cut into chunks),
FINER's model_select / optim_select with model_type 'DKT' (Model/dkt_all.py), FINER's epoch loop (Utils/run.py
run_one_epoch) and main.py's selection rule (train max_iter epochs, keep the epoch with the strictly highest validation
AUC, report that epoch's test result). As FINER's main.py does for every model that is not FINER, no follow-up trends are
built or passed (FPT = []), so run_one_epoch calls DKTMODEL.forward(q, qa, target, t). Nothing is written into the FINER
folder.

Reported per run: valid AUC of the selected epoch; test AUC / ACC exactly as FINER reports them (run_one_epoch on the
test rows: every position with an answer, position 0 included, the last incomplete batch dropped), the same AUC on all
test rows (last batch filled with real rows, their outputs dropped; described only), the configuration and the rows.

Configurations (--config) as finer_own.py: readme = Adam (betas 0.9 / 0.99), lr 0.01, wd 5e-5, batch 32, 25 epochs;
code = Adagrad, lr 0.01, wd 5e-5, batch 128, 100 epochs. Training seed: --train_seed seeds torch / numpy / random.

python -I finer_own_dkt.py <FINER code dir> <FINER data dir with assist2009_*.csv> --data_fold 1 --train_seed 1 \
       --config readme --out ../p2_results/finer_own_dkt
Smoke: --max_iter 1 --max_steps 10 --no_test
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("finer"); ap.add_argument("data_dir"); ap.add_argument("--dataset", default="assist2009")
ap.add_argument("--data_fold", type=int, required=True, help="FINER's --seed: data fold 1-5")
ap.add_argument("--train_seed", type=int, default=1)
ap.add_argument("--config", default="readme", choices=["readme", "code"])
ap.add_argument("--max_iter", type=int, default=0); ap.add_argument("--max_steps", type=int, default=0, help="smoke: keep only max_steps * batch training rows")
ap.add_argument("--no_test", action="store_true")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "p2_results" / "finer_own_dkt")); ap.add_argument("--tag", default="")
A = ap.parse_args()
FIN = Path(A.finer).resolve(); DATA = Path(A.data_dir).resolve(); OUT = Path(A.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(FIN))
from Utils.data_loader import KTDATA  # noqa: E402
from Utils.run import run_one_epoch  # noqa: E402
from Utils.utils import model_select, optim_select  # noqa: E402

t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


CFG = {"readme": dict(optim="Adam", init_lr=0.01, wd=5e-5, batch_size=32, max_iter=25),
       "code": dict(optim="Adagrad", init_lr=0.01, wd=5e-5, batch_size=128, max_iter=100)}[A.config]
if A.max_iter:
    CFG["max_iter"] = A.max_iter
NQ, L = {"assist2009": (110, 200), "assist2015": (110, 200), "assist2012": (198, 200)}[A.dataset]
# the same Namespace as finer_own.py; only model_type differs
params = argparse.Namespace(gpu=0, seed=A.data_fold, model_type="DKT", maxgradnorm=50.0, date="00_00", lr_decay=0, momentum=0.9,
                            generate_followup_trends=1, num_learningpattern=2, num_followup_attempts=2, q_embed_dim=50,
                            qa_embed_dim=200, final_fc_dim=100, memory_size=20, vis_pred=0, record_result_over_timestamp_test=0,
                            test_differentpattern=0, dataset_type=A.dataset, datascalability=1, num_train_test_valid=-1,
                            n_question=NQ, seqlen=L, data_dir=str(DATA), data_name=A.dataset, **CFG)

dat = KTDATA(n_question=NQ, seqlen=L, separate_char=",")
fn = lambda kind: DATA / f"{A.dataset}_{kind}.csv"
Qtr, QAtr = dat.load_data(str(fn(f"train{A.data_fold}"))); Qva, QAva = dat.load_data(str(fn(f"valid{A.data_fold}")))
Qte, QAte = dat.load_data(str(fn("test")))
if A.max_steps:
    keep = min(len(Qtr), A.max_steps * params.batch_size)
    Qtr, QAtr = Qtr[:keep], QAtr[:keep]
log(f"{A.dataset} data fold {A.data_fold}: rows train {len(Qtr)} valid {len(Qva)} test {len(Qte)}; config {A.config} {CFG}; "
    f"model DKT (no follow-up trends, as FINER's main.py for non-FINER models); train seed {A.train_seed}")

random.seed(A.train_seed); np.random.seed(A.train_seed); torch.manual_seed(A.train_seed); torch.cuda.manual_seed_all(A.train_seed)
torch.cuda.set_device(0)
model = model_select(params); model.init_embeddings(); model.cuda()
opt = optim_select(params, model)
B = params.batch_size
NO_FPT = []


@torch.no_grad()
def predict(Q, QA):
    """Per-position probabilities for every row (last batch filled with real rows, their outputs dropped)."""
    model.eval(); n = len(Q); out = np.zeros((n, L), np.float32)
    for s in range(0, n, B):
        e = min(s + B, n); pad = B - (e - s)
        ix = np.concatenate([np.arange(s, e), np.arange(pad) % n])
        q = torch.LongTensor(Q[ix]).cuda(); qa = torch.LongTensor(QA[ix]).cuda()
        tgt = torch.zeros(B * L, 1).cuda()
        res = model.forward(q, qa, tgt, -1)                  # (loss, sigmoid(filtered), filtered target, sigmoid(all) [B, L])
        out[s:e] = res[3].detach().cpu().numpy()[: e - s]
    return out


def label(QA):
    return np.floor((QA - 1) / NQ)          # FINER's target: -1 padding, 0 wrong, 1 right


best, best_state, best_ep, hist = 0.0, None, 0, []
for ep in range(params.max_iter):
    tl, tacc, tauc, _ = run_one_epoch("train", model, params, [Qtr, QAtr], NO_FPT, optimizer=opt)
    vl, vacc, vauc, _ = run_one_epoch("valid", model, params, [Qva, QAva], NO_FPT)
    hist.append({"epoch": ep + 1, "train_loss": tl, "valid_auc": vauc})
    log(f"epoch {ep + 1}/{params.max_iter}: train loss {tl:.4f} | valid AUC {vauc:.4f} ACC {vacc:.4f}")
    if vauc > best:                                  # main.py: strictly greater
        best, best_ep, best_state = vauc, ep + 1, {k: v.detach().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
res = {"script": "finer_own_dkt.py", "dataset": A.dataset, "data_fold": A.data_fold, "train_seed": A.train_seed, "model_type": "DKT",
       "followup_trends": "none (FPT = [], as FINER's main.py for non-FINER models)", "config": A.config, **CFG,
       "best_epoch": best_ep, "valid_auc": best, "valid_history": hist, "rows": {"train": len(Qtr), "valid": len(Qva), "test": len(Qte)},
       "smoke": bool(A.max_steps or A.no_test)}
if not A.no_test:
    _, acc_o, auc_o, _ = run_one_epoch("test", model, params, [Qte, QAte], NO_FPT)
    Pte = predict(Qte, QAte); Y = label(QAte); M = Y >= 0
    res.update({"test_auc_finer": auc_o, "test_acc_finer": acc_o, "test_rows_scored_finer": (len(Qte) // B) * B,
                "test_auc_all_rows": float(roc_auc_score(Y[M], Pte[M])), "test_positions_all_rows": int(M.sum())})
stem = f"finer_own_dkt_{A.dataset}_d{A.data_fold}_s{A.train_seed}_{A.config}{A.tag}"
json.dump(res, open(OUT / f"{stem}.json", "w"), indent=1)
log("saved", OUT / f"{stem}.json")
