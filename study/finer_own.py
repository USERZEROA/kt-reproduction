"""FINER (Liu et al., arXiv 2508.08019, official code) through its OWN main pipeline on its OWN ASSISTments2009 data
(this study, P2M6a / G2): 110 skill ids, the shipped 5-fold files Data/assist2009/assist2009_train{k}.csv /
assist2009_valid{k}.csv and the shared assist2009_test.csv; FINER's own data loader (KTDATA.load_data: rows longer than
200 are cut into chunks of 200), FINER's own trie (get_LearningPatternTrie on the training rows), follow-up trends
(load_followup_trend), model (model_select), optimiser (optim_select) and epoch loop (run_one_epoch), with main.py's
model selection: train max_iter epochs, keep the epoch with the best validation AUC (strictly greater), report the
test result of that epoch. Nothing is written into the FINER folder.

Versions (--variant / --oof):
  official        the released lookup (LearningPatternTrie.search_in_4). Its reuse shortcut at position t ("same
                  (question, answer) as the two previous steps") tests the answer at t, the label being predicted;
  fixed           the same lookup without that shortcut: every position is looked up from the trie node of the pattern
                  up to t-1 (public adapter described in THIRD_PARTY.md);
  fixed --oof     additionally, the follow-up trends of the TRAINING rows come from tries built on the other inner folds
                  of the training students (--oof_k folds, split by student before FINER's 200-step chunking), so a
                  training row never reads its own future answers; validation / test rows use the full training trie
                  as in the official code.
  (official --oof is also accepted.)

Reported per run: valid AUC of the selected epoch; test AUC / ACC exactly as FINER reports them (run_one_epoch on the
test rows: every position with an answer, position 0 included, the last incomplete batch dropped) and the same metrics
on all test rows (last batch filled with real rows, their outputs dropped); --save_pred per-position test predictions;
label-flip probe on EVERY scored position of the probe rows (--probe_split test, --probe_rows 0 = all): flip only the
answer at t, recompute that row's follow-up trends with the run's own lookup, report |p_t(flipped) - p_t|
(n, share > 1e-6, max), overall and at the positions where the official shortcut depends on the answer at t;
counts of those positions with the 110 skill ids on train / valid / test:
  fired     qa_t == qa_{t-1} == qa_{t-2}                       (the official shortcut is taken)
  exposed   q_t == q_{t-1} == q_{t-2} and qa_{t-1} == qa_{t-2} (whether the shortcut is taken depends on the answer at t)
Follow-up trends whose frequency sum is 0 (log2(0) -> invalid embedding index) get frequency 1 = FINER's padding
embedding (as kt18b); their number is logged (0 expected on FINER's own data).

Configurations (--config), read from FINER's Results/Log/DKT/assist2009:
  readme  Adam (FINER's Adam branch, betas 0.9 / 0.99), lr 0.01, wd 5e-5, batch 32, 25 epochs: the README sentence
          ("Adam ... learning rate 0.01, batch size 32") and the older shipped logs (batch_size=32, max_iter=25, five
          data folds at wd 5e-5 and at 1e-4);
  code    main.py / get_parser defaults: Adagrad, lr 0.01, wd 5e-5, batch 128, 100 epochs (the shipped log written by
          the current code, data fold 1 only).
  --optim / --lr / --wd / --batch / --max_iter override single settings.
Training seed: main.py sets none (its --seed is the DATA fold); here --train_seed seeds torch / numpy / random.

python -I finer_own.py <FINER code dir> <FINER data dir with assist2009_*.csv> --data_fold 1 --train_seed 1
       --variant official [--oof] --config readme --save_pred --out ../p2_results/finer_own
Smoke: --max_iter 1 --max_steps 10 --no_test --probe_split valid --probe_rows 16
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("finer"); ap.add_argument("data_dir"); ap.add_argument("--dataset", default="assist2009")
ap.add_argument("--data_fold", type=int, required=True, help="FINER's --seed: data fold 1-5")
ap.add_argument("--train_seed", type=int, default=1)
ap.add_argument("--variant", default="official", choices=["official", "fixed"]); ap.add_argument("--oof", action="store_true")
ap.add_argument("--oof_k", type=int, default=4); ap.add_argument("--model_type", default="FINER-DKT")
ap.add_argument("--config", default="readme", choices=["readme", "code"])
ap.add_argument("--optim", default=""); ap.add_argument("--lr", type=float, default=0); ap.add_argument("--wd", type=float, default=-1)
ap.add_argument("--batch", type=int, default=0); ap.add_argument("--max_iter", type=int, default=0)
ap.add_argument("--save_pred", action="store_true"); ap.add_argument("--no_test", action="store_true")
ap.add_argument("--max_steps", type=int, default=0, help="smoke: keep only max_steps * batch training rows")
ap.add_argument("--probe_split", default="test", choices=["test", "valid", "none"]); ap.add_argument("--probe_rows", type=int, default=0)
ap.add_argument("--probe_chunk", type=int, default=1024)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "p2_results" / "finer_own")); ap.add_argument("--tag", default="")
A = ap.parse_args()
FIN = Path(A.finer).resolve(); DATA = Path(A.data_dir).resolve(); OUT = Path(A.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(FIN))
import Utils.LearningPatternTrie as LPT  # noqa: E402
from Utils.data_loader import KTDATA  # noqa: E402
from Utils.run import run_one_epoch  # noqa: E402
from Utils.utils import model_select, optim_select  # noqa: E402

t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


CFG = {"readme": dict(optim="Adam", init_lr=0.01, wd=5e-5, batch_size=32, max_iter=25),
       "code": dict(optim="Adagrad", init_lr=0.01, wd=5e-5, batch_size=128, max_iter=100)}[A.config]
if A.optim:
    CFG["optim"] = A.optim
if A.lr:
    CFG["init_lr"] = A.lr
if A.wd >= 0:
    CFG["wd"] = A.wd
if A.batch:
    CFG["batch_size"] = A.batch
if A.max_iter:
    CFG["max_iter"] = A.max_iter
NQ, L = {"assist2009": (110, 200), "assist2015": (110, 200), "assist2012": (198, 200)}[A.dataset]
params = argparse.Namespace(gpu=0, seed=A.data_fold, model_type=A.model_type, maxgradnorm=50.0, date="00_00", lr_decay=0, momentum=0.9,
                            generate_followup_trends=1, num_learningpattern=2, num_followup_attempts=2, q_embed_dim=50,
                            qa_embed_dim=200, final_fc_dim=100, memory_size=20, vis_pred=0, record_result_over_timestamp_test=0,
                            test_differentpattern=0, dataset_type=A.dataset, datascalability=1, num_train_test_valid=-1,
                            n_question=NQ, seqlen=L, data_dir=str(DATA), data_name=A.dataset, **CFG)

# ---------------------------------------------------------------- data (FINER's own loader) + student index per row
dat = KTDATA(n_question=NQ, seqlen=L, separate_char=",")
fn = lambda kind: DATA / f"{A.dataset}_{kind}.csv"
Qtr, QAtr = dat.load_data(str(fn(f"train{A.data_fold}"))); Qva, QAva = dat.load_data(str(fn(f"valid{A.data_fold}")))
Qte, QAte = dat.load_data(str(fn("test")))


def student_of_rows(path):
    """FINER's chunking replicated to know which student each row of load_data comes from (for the out-of-fold split)."""
    sid, k = [], 0
    for i, line in enumerate(open(path)):
        if i % 3 == 1:
            q = line.strip().split(",")
            q = q[:-1] if len(q[-1]) == 0 else q
            n_split = 1 if len(q) <= L else math.floor(len(q) / L) + (1 if len(q) % L else 0)
            sid += [k] * n_split; k += 1
    return np.array(sid)


S_tr = student_of_rows(fn(f"train{A.data_fold}"))
assert len(S_tr) == len(Qtr), (len(S_tr), len(Qtr))
if A.max_steps:
    keep = min(len(Qtr), A.max_steps * params.batch_size)
    Qtr, QAtr, S_tr = Qtr[:keep], QAtr[:keep], S_tr[:keep]
log(f"{A.dataset} data fold {A.data_fold}: rows train {len(Qtr)} ({len(np.unique(S_tr))} students) valid {len(Qva)} test {len(Qte)}; "
    f"config {A.config} {CFG}; variant {A.variant}{' + OOF' if A.oof else ''}; train seed {A.train_seed}")


def shortcut_counts(Q, QA):
    m = QA > 0
    t = np.zeros_like(m); t[:, 2:] = True
    fired = m & t & (QA == np.roll(QA, 1, 1)) & (QA == np.roll(QA, 2, 1))
    exposed = m & t & (Q == np.roll(Q, 1, 1)) & (Q == np.roll(Q, 2, 1)) & (np.roll(QA, 1, 1) == np.roll(QA, 2, 1))
    return fired, exposed, m


TRIG = {}
for nm, (Q_, QA_) in {"train": (Qtr, QAtr), "valid": (Qva, QAva), "test": (Qte, QAte)}.items():
    fi, ex, m = shortcut_counts(Q_, QA_)
    TRIG[nm] = {"positions": int(m.sum()), "fired": int(fi.sum()), "exposed": int(ex.sum()),
                "share_fired": float(fi.sum() / max(m.sum(), 1)), "share_exposed": float(ex.sum() / max(m.sum(), 1))}
log("shortcut counts (110 skill ids): " + json.dumps(TRIG))

# ---------------------------------------------------------------- lookup variant
if A.variant == "fixed":
    def search_causal(self, seq, similar_user, future_sequence, question_num):
        """Public adapter for an authorized, digest-matched FINER checkout.
        Disable only the conditional reuse at the reviewed statement. Never write to the checkout.
        This adapter has not been validated against the historical training implementation.
        """
        import ast
        import hashlib
        from pathlib import Path
        if not hasattr(search_causal, "_target"):
            source = Path(LPT.__file__)
            content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != "2e9a0b42c8a45a79db7194e403c56e0727ccd7c8ea7e718e16c1a9aecdf66260":
                raise ValueError("FINER source differs from frozen/finer_tree.sha256")
            definitions = [node for node in ast.walk(ast.parse(content))
                           if isinstance(node, ast.FunctionDef) and node.name == "search_in_4"]
            method, = definitions
            branch, = [node for node in ast.walk(method) if isinstance(node, ast.If) and node.lineno == 164]
            if branch.orelse or not isinstance(branch.body[-1], ast.Continue):
                raise ValueError("Unrecognized reuse branch")
            branch.test = ast.copy_location(ast.Constant(value=False), branch.test)
            experiment = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
            scope = vars(LPT).copy()
            exec(compile(experiment, str(source), "exec", dont_inherit=True), scope)
            search_causal._target = scope[method.name]
        return search_causal._target(self, seq, similar_user, future_sequence, question_num)

    LPT.LearningPatternTrie.search_in_4 = search_causal

random.seed(A.train_seed); np.random.seed(A.train_seed); torch.manual_seed(A.train_seed); torch.cuda.manual_seed_all(A.train_seed)
ZERO = {"entries": 0, "total": 0}


def fpt(QA, trie):
    out = list(LPT.load_followup_trend(trie, QA, params.num_learningpattern, params.num_followup_attempts, NQ))
    w = out[0]; z = w.sum(-1) == 0
    ZERO["entries"] += int(z[QA > 0].sum()); ZERO["total"] += int((QA > 0).sum() * z.shape[2] * z.shape[3])
    w[..., 0] = np.where(z, 1, w[..., 0])
    return out


tt = time.time()
trie = LPT.get_LearningPatternTrie(QAtr, params)
log(f"trie on {len(QAtr)} training rows built in {time.time() - tt:.0f} s")
F_va, F_te = fpt(QAva, trie), fpt(QAte, trie)
if A.oof:
    rng = np.random.default_rng(0)
    studs = np.unique(S_tr); perm = rng.permutation(studs)
    inner_of = {s: i % A.oof_k for i, s in enumerate(perm)}
    inner = np.array([inner_of[s] for s in S_tr])
    F_tr = [None] * 4
    for k in range(A.oof_k):
        tk = LPT.get_LearningPatternTrie(QAtr[inner != k], params)
        part = fpt(QAtr[inner == k], tk)
        for j in range(4):
            if F_tr[j] is None:
                F_tr[j] = np.zeros((len(QAtr),) + part[j].shape[1:], part[j].dtype)
            F_tr[j][inner == k] = part[j]
    log(f"out-of-fold follow-up trends for the training rows from {A.oof_k} inner folds (split by student)")
else:
    F_tr = fpt(QAtr, trie)
log(f"follow-up trends ready; zero-frequency entries fixed to the padding embedding: {ZERO['entries']} of {ZERO['total']}")

torch.cuda.set_device(0)
model = model_select(params); model.init_embeddings(); model.cuda()
opt = optim_select(params, model)
B = params.batch_size


@torch.no_grad()
def predict(Q, QA, F):
    """Per-position probabilities for every row (last batch filled with real rows, their outputs dropped)."""
    model.eval(); n = len(Q); out = np.zeros((n, L), np.float32)
    for s in range(0, n, B):
        e = min(s + B, n); pad = B - (e - s)
        ix = np.concatenate([np.arange(s, e), np.arange(pad) % n])     # a short last batch is filled with real rows
        sl = lambda X: X[ix]
        q = torch.LongTensor(sl(Q)).cuda(); qa = torch.LongTensor(sl(QA)).cuda()
        f = [torch.LongTensor(sl(F[0])).cuda(), torch.FloatTensor(sl(F[1])).cuda(), torch.LongTensor(sl(F[2])).cuda(), torch.LongTensor(sl(F[3])).cuda()]
        tgt = torch.zeros(B * L, 1).cuda()
        res = model.forward(q, qa, f, tgt, -1)
        out[s:e] = res[3][1].detach().cpu().numpy()[: e - s]
    return out


def label(QA):
    return np.floor((QA - 1) / NQ)          # FINER's target: -1 padding, 0 wrong, 1 right


best, best_state, best_ep, hist = 0.0, None, 0, []
for ep in range(params.max_iter):
    tl, tacc, tauc, _ = run_one_epoch("train", model, params, [Qtr, QAtr], F_tr, optimizer=opt)
    vl, vacc, vauc, _ = run_one_epoch("valid", model, params, [Qva, QAva], F_va)
    hist.append({"epoch": ep + 1, "train_loss": tl, "valid_auc": vauc})
    log(f"epoch {ep + 1}/{params.max_iter}: train loss {tl:.4f} | valid AUC {vauc:.4f} ACC {vacc:.4f}")
    if vauc > best:                                  # main.py: strictly greater
        best, best_ep, best_state = vauc, ep + 1, {k: v.detach().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
res = {"script": "finer_own.py", "dataset": A.dataset, "data_fold": A.data_fold, "train_seed": A.train_seed,
       "variant": A.variant + ("+oof" if A.oof else ""), "oof_k": A.oof_k if A.oof else None, "model_type": A.model_type,
       "config": A.config, **{k: CFG[k] for k in CFG}, "best_epoch": best_ep, "valid_auc": best, "valid_history": hist,
       "shortcut_counts": TRIG, "zero_frequency_entries": dict(ZERO), "rows": {"train": len(Qtr), "valid": len(Qva), "test": len(Qte)},
       "smoke": bool(A.max_steps or A.no_test)}

if not A.no_test:
    _, acc_o, auc_o, _ = run_one_epoch("test", model, params, [Qte, QAte], F_te)
    Pte = predict(Qte, QAte, F_te); Y = label(QAte); M = Y >= 0
    res.update({"test_auc_finer": auc_o, "test_acc_finer": acc_o, "test_rows_scored_finer": (len(Qte) // B) * B,
                "test_auc_all_rows": float(roc_auc_score(Y[M], Pte[M])),
                "test_acc_all_rows": float(accuracy_score(Y[M].astype(int), (Pte[M] >= 0.5).astype(int))),
                "test_positions_all_rows": int(M.sum()),
                "test_auc_all_rows_excl_pos0": float(roc_auc_score(Y[:, 1:][M[:, 1:]], Pte[:, 1:][M[:, 1:]]))})
    if A.save_pred:
        r_, t_ = np.nonzero(M)
        stem_p = f"finer_own_{A.dataset}_{A.variant}{'_oof' if A.oof else ''}_d{A.data_fold}_s{A.train_seed}_{A.config}{A.tag}"
        np.savez_compressed(OUT / f"{stem_p}_pred.npz", row=r_, pos=t_, y=Y[M].astype(np.int8), p=Pte[M])

# ---------------------------------------------------------------- label-flip probe on every scored position
if A.probe_split != "none" and not (A.probe_split == "test" and A.no_test):
    Qp, QAp, Fp = (Qte, QAte, F_te) if A.probe_split == "test" else (Qva, QAva, F_va)
    rows = np.arange(len(Qp)) if not A.probe_rows else np.arange(min(A.probe_rows, len(Qp)))
    P0 = predict(Qp[rows], QAp[rows], [x[rows] for x in Fp])
    _, ex, mm = shortcut_counts(Qp[rows], QAp[rows])
    pairs = np.argwhere(mm)                          # (row index within rows, position t)
    dps, exps = [], []
    tt = time.time()
    for s in range(0, len(pairs), A.probe_chunk):
        pr = pairs[s:s + A.probe_chunk]
        QA2 = QAp[rows][pr[:, 0]].copy(); Q2 = Qp[rows][pr[:, 0]]
        ar = np.arange(len(pr)); cur = QA2[ar, pr[:, 1]]
        QA2[ar, pr[:, 1]] = np.where(cur > NQ, cur - NQ, cur + NQ)
        F2 = fpt(QA2, trie)
        P2 = predict(Q2, QA2, F2)
        dps.append(np.abs(P2[ar, pr[:, 1]] - P0[pr[:, 0], pr[:, 1]])); exps.append(ex[pr[:, 0], pr[:, 1]])
    dp = np.concatenate(dps) if dps else np.zeros(0); exm = np.concatenate(exps) if exps else np.zeros(0, bool)
    summ = lambda x: {"n": int(x.size), "share_gt_1e-6": float((x > 1e-6).mean()) if x.size else None,
                      "max": float(x.max()) if x.size else None, "mean": float(x.mean()) if x.size else None}
    res["label_flip_probe"] = {"split": A.probe_split, "rows": int(len(rows)), "all_positions": summ(dp),
                               "exposed_positions": summ(dp[exm]), "other_positions": summ(dp[~exm]),
                               "seconds": round(time.time() - tt, 1)}
    log("label-flip probe: " + json.dumps(res["label_flip_probe"]))

stem = f"finer_own_{A.dataset}_{A.variant}{'_oof' if A.oof else ''}_d{A.data_fold}_s{A.train_seed}_{A.config}{A.tag}"
json.dump(res, open(OUT / f"{stem}.json", "w"), indent=1)
log("saved", OUT / f"{stem}.json")
