"""FINER (Liu et al., arXiv 2508.08019, official code) as a baseline under the pyKT question-level protocol.

FINER is supplied externally. In addition to the numerical and optional lookup changes below, data and evaluation
are adapted to pyKT: the rows of train_valid_sequences_quelevel.csv (folds != f) train it, fold f is the validation set
for early stopping, test_sequences_quelevel.csv is the test set; items are question ids; every evaluated position is
t >= 1 with selectmask 1 (position 0 of a row is never scored); all test rows are scored (FINER's own loop drops the last
incomplete batch). Settings follow its README command: --model_type FINER-DKT --num_learningpattern 2
--num_followup_attempts 2, other defaults of its get_parser (Adagrad lr 0.01, wd 5e-5, batch 128, ...).

--variant fixed: the follow-up-trend lookup at position t is made strictly causal. In the official search_in_4 the
decision to reuse the previous lookup ("same (question, answer) as the two previous steps") reads the answer at t,
i.e. the label being predicted; the fixed variant always looks up with the pattern up to t-1 (same trie, same model).

python -I study/kt18b_finer.py <pyKT data dir> <dataset> <FINER code dir> <fold> [--variant official|fixed] [--max_epochs 60]

p2 copy (kt18b): --seed replaces the hard-coded training seed 1 (params.seed and torch / numpy seeds); seed 1 reproduces
kt18 exactly. Used for 3 seeds per fold (pre-registration: seed-SD units before any "fix incomplete" claim).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("data_dir"); ap.add_argument("dataset"); ap.add_argument("finer"); ap.add_argument("fold", type=int)
ap.add_argument("--variant", default="official", choices=["official", "fixed"]); ap.add_argument("--model_type", default="FINER-DKT")
ap.add_argument("--max_epochs", type=int, default=60); ap.add_argument("--diag", action="store_true")
ap.add_argument("--oof", action="store_true"); ap.add_argument("--subset", type=int, default=0); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--tag", default=""); ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "kt_results" / "finer"))
A = ap.parse_args()
sys.path.insert(0, str(Path(A.finer).resolve()))
import Utils.LearningPatternTrie as LPT  # noqa: E402
from Utils.run import run_one_epoch  # noqa: E402
from Utils.utils import model_select, optim_select  # noqa: E402

t0 = time.time()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


d = Path(A.data_dir) / A.dataset
tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv"); te = pd.read_csv(d / "test_sequences_quelevel.csv")
arr = lambda s: np.array([int(x) for x in str(s).split(",")])
nq = 1 + max(max(arr(s).max() for s in df["questions"]) for df in (tv, te))
L = 200


def encode(df):
    """FINER arrays: q = question id + 1 (0 = padding), qa = q + response * n_question; plus the scoring mask."""
    Q = np.zeros((len(df), L)); QA = np.zeros((len(df), L)); M = np.zeros((len(df), L), bool)
    for i, (qs, rs, sm) in enumerate(zip(df["questions"], df["responses"], df["selectmasks"])):
        q, r, s = arr(qs), arr(rs), arr(sm)
        ok = (q >= 0) & (r >= 0)
        n = len(q)
        Q[i, :n] = np.where(ok, q + 1, 0); QA[i, :n] = np.where(ok, q + 1 + r.clip(0) * nq, 0)
        M[i, 1:n] = (s[1:] == 1) & ok[1:]
    return Q, QA, M


tr_df, va_df = tv[tv["fold"] != A.fold], tv[tv["fold"] == A.fold]
if A.subset:
    tr_df, va_df = tr_df.sample(A.subset, random_state=0), va_df.sample(min(len(va_df), max(64, A.subset // 4)), random_state=0)
(Qtr, QAtr, _), (Qva, QAva, Mva), (Qte, QAte, Mte) = encode(tr_df), encode(va_df), encode(te)
log(f"{A.dataset} fold {A.fold}: n_question {nq}, rows train {len(Qtr)} valid {len(Qva)} test {len(Qte)}, scored test positions {Mte.sum()}")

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

params = argparse.Namespace(gpu=0, seed=A.seed, model_type=A.model_type, max_iter=A.max_epochs, maxgradnorm=50.0, date="00_00", optim="Adagrad",
                            wd=5e-5, init_lr=0.01, lr_decay=0, momentum=0.9, generate_followup_trends=1, num_learningpattern=2,
                            num_followup_attempts=2, batch_size=A.batch, q_embed_dim=50, qa_embed_dim=200, final_fc_dim=100, memory_size=20,
                            vis_pred=0, record_result_over_timestamp_test=0, test_differentpattern=0, n_question=int(nq), seqlen=L,
                            dataset_type=A.dataset, datascalability=1, num_train_test_valid=-1)
torch.manual_seed(A.seed); np.random.seed(A.seed)
trie = LPT.get_LearningPatternTrie(QAtr, params)                  # FINER builds the trie from the training rows only


def fpt(QA, trie=trie):
    """FINER's follow-up trends. Adapter: FINER embeds floor(10 * log2(frequency)); with question ids many patterns have
    no follow-up in the training rows (frequency 0 -> log2 = -inf -> invalid index, a CUDA assert). Such entries get
    frequency 1, i.e. index 0 = FINER's own padding embedding ("no information"); their probabilities stay 0."""
    out = list(LPT.load_followup_trend(trie, QA, 2, 2, int(nq)))
    w = out[0]; z = w.sum(-1) == 0
    w[..., 0] = np.where(z, 1, w[..., 0])
    return out
F_va, F_te = fpt(QAva), fpt(QAte)
if A.oof:
    # out-of-fold follow-up trends for the training rows: each inner fold is looked up in a trie built from the other
    # training folds, so a row never reads its own future answers (FINER's own code builds one trie from all training
    # rows and looks the training rows up in it)
    inner = tr_df["fold"].to_numpy()
    F_tr = [None] * 4
    for k in np.unique(inner):
        tk = LPT.get_LearningPatternTrie(QAtr[inner != k], params)
        part = fpt(QAtr[inner == k], tk)
        for j in range(4):
            if F_tr[j] is None:
                F_tr[j] = np.zeros((len(QAtr),) + part[j].shape[1:], part[j].dtype)
            F_tr[j][inner == k] = part[j]
else:
    F_tr = fpt(QAtr)
log("follow-up trends computed")
if A.diag:
    for nm, F_ in (("train", F_tr), ("valid", F_va), ("test", F_te)):
        w = F_[0].astype(np.float64).sum(-1); fi = np.floor(np.log2(np.maximum(w, 1e-12)) * 10)
        print(nm, "shapes", [x.shape for x in F_], "freq-index min/max", fi.min(), fi.max(), "dep min/max", F_[2].min(), F_[2].max(),
              "p min/max", F_[1].min(), F_[1].max(), "zero-sum share", float((w == 0).mean()), flush=True)
    print("Q max", max(Qtr.max(), Qva.max(), Qte.max()), "QA max", max(QAtr.max(), QAva.max(), QAte.max()), "n_question", nq)
    raise SystemExit
torch.cuda.set_device(0)
model = model_select(params); model.init_embeddings(); model.cuda()
opt = optim_select(params, model)


@torch.no_grad()
def predict(Q, QA, F):
    model.eval(); B = params.batch_size; n = len(Q); out = np.zeros((n, L), np.float32)
    for s in range(0, n, B):
        e = min(s + B, n); pad = B - (e - s)
        sl = lambda X: np.concatenate([X[s:e], X[:pad]]) if pad else X[s:e]      # fill the last batch with real rows (outputs dropped)
        q = torch.LongTensor(sl(Q)).cuda(); qa = torch.LongTensor(sl(QA)).cuda()
        f = [torch.LongTensor(sl(F[0])).cuda(), torch.FloatTensor(sl(F[1])).cuda(), torch.LongTensor(sl(F[2])).cuda(), torch.LongTensor(sl(F[3])).cuda()]
        tgt = torch.zeros(B * L, 1).cuda()
        res = model.forward(q, qa, f, tgt, -1)
        out[s:e] = res[3][1].detach().cpu().numpy()[: e - s]
    return out


def score(P, QA, M):
    y = (QA[M] > nq).astype(int); p = P[M]
    return roc_auc_score(y, p), accuracy_score(y, p >= 0.5), int(M.sum())


best, bad, best_state = -1, 0, None
for ep in range(A.max_epochs):
    tl, tacc, tauc, _ = run_one_epoch("train", model, params, [Qtr, QAtr], F_tr, optimizer=opt)
    Pva = predict(Qva, QAva, F_va)
    auc, acc, _ = score(Pva, QAva, Mva)
    log(f"epoch {ep + 1}: train loss {tl:.4f} train AUC {tauc:.4f} | valid AUC {auc:.4f} | valid pred mean {Pva[Mva].mean():.3f} sd {Pva[Mva].std():.3f}")
    if auc > best + 1e-4:
        best, bad, best_state = auc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= A.patience:
            break
model.load_state_dict(best_state)
Pte = predict(Qte, QAte, F_te)
auc, acc, n = score(Pte, QAte, Mte)
# future-leak check on test rows: flip the answer at a random scored position t and see whether p_t moves
rng = np.random.default_rng(0); rows = rng.choice(len(Qte), min(200, len(Qte)), replace=False)
QA2 = QAte[rows].copy(); ts = []
for k, i in enumerate(rows):
    cand = np.flatnonzero(Mte[i])
    if len(cand):
        t = rng.choice(cand); ts.append((k, t))
        QA2[k, t] = QA2[k, t] - nq if QA2[k, t] > nq else QA2[k, t] + nq
F2 = fpt(QA2)
P1, P2 = predict(QAte[rows] * 0 + Qte[rows], QAte[rows], fpt(QAte[rows])), predict(Qte[rows], QA2, F2)
dp = np.array([abs(P2[k, t] - P1[k, t]) for k, t in ts])
res = {"dataset": A.dataset, "fold": A.fold, "variant": A.variant + ("+oof" if A.oof else ""), "model_type": A.model_type, "valid_auc": best, "test_auc": auc, "test_acc": acc,
       "n_test_positions": n, "label_flip_share_changed": float((dp > 1e-6).mean()), "label_flip_max_dp": float(dp.max())}
log(json.dumps(res))
json.dump(res, open(OUT / f"finer_{A.dataset}_{A.variant}{'_oof' if A.oof else ''}_f{A.fold}{A.tag}.json", "w"), indent=1)
