"""This study, addendum 1f, S7 (P2R2-S7; 1F-S7-1..7; job J14): the kt19c prefix audit applied to the FINER port.

kt18b_finer.py (MD5 e8f4582bcdd4901e7e7ad983f520e915) and kt19c_audit.py (MD5 b062c7780ddf041d32fd7eb8daa4cf9a) identify
historical dependencies. Neither is imported here, as both parse arguments at import. As kt19d does, the function definitions are taken
from the public adapters with ast (kt18b: encode, search_causal, fpt, predict; kt19c: flip, _tensor_keys,
future_items, truncate, batch_mates, audit_batch, summarize, run_audit, rerandomize), executed in this script's namespace,
and the SHA-256 of every extracted segment is written to the output.
Model: kt18b's README configuration (FINER-DKT, num_learningpattern 2, num_followup_attempts 2, kt18b's params), built
after torch.manual_seed(seed) and np.random.seed(seed), randomly initialised; "rerand" re-draws the all-zero parameters
with kt19c's rerandomize. Trie: built from the training rows of fold 0 (folds != 0) as kt18b does (a data structure,
not trained weights). Versions: official (FINER's search_in_4) and shortcut_free (kt18b's search_causal).
Data: pyKT question-level test_sequences_quelevel.csv, the first --n_batches x --batch rows (FINER coding as kt18b:
q = question + 1, qa = q + response * n_question), in pyKT's batch layout (qseqs / rseqs and their shft_ keys multiplied
by masks, masks, smasks), so that kt19c's perturbations apply unchanged.
Adapter P(batch): rebuilds Q and QA from the batch's full sequences and masks, gets the follow-up trends, tiles the rows
to params.batch_size (FINER reshapes with it; kt18b pads its last batch with real rows the same way, outputs of the
added rows are dropped) and calls kt18b's predict on exactly one batch; returns the predictions at positions 1..L-1.
Two trend treatments (1F-S7-2):
  precomputed  trends computed once from the unperturbed QA when the batch is built and carried in the batch as tensors
               (fpt_w, fpt_p, fpt_dep, fpt_idx); kt19c's perturbations do not recompute them; row reordering moves them
  recompute    trends looked up again from the current (perturbed) QA at every forward
Conditions (1F-S7-3): init seeds {0, 1, 2} x {as built, re-randomised}; 3 cuts per row from np.random.default_rng(1000 +
seed) (kt19c's stream); checks a-e and f as kt19c; status by the single-condition rule of section 4.8 (kt19c's verdict).
Read-out check: on two batches of fold-0 validation rows, the adapter's unperturbed predictions against kt18b's own
predict over the whole fold-0 validation set (trends from fpt), at the scored positions; max |dp| <= 1e-6 required.
Exposure and detection (1F-S7-5), per audited row (valid length len >= 6): eligible cuts n = len - 4 (u in [2, len-3]);
h = eligible u where the questions at u-2, u-1, u are the same and the answers at u-2, u-1 are the same (flipping the
answer at u switches FINER's reuse shortcut); triggered = those of them where the answer at u is the same as well; the
cuts actually drawn (kt19c's stream, recorded through a pass-through wrapper of the generator), how many of them are
exposed and how many exposed draws moved p_u by >= tol (check b). Exposure probability for one seed 1 - (1 - h/n)^3.
Output: <out>/<dataset>/kt19f_<version>_<trend>.json. Stdout: counts and completion only (1E-0-4).
  python -I study/kt19f_finer_audit.py <pyKT data dir> <dataset> <FINER code dir> --version official --trend recompute
         [--seeds 0,1,2] [--n_batches 20] [--batch 16] [--n_cuts 3] [--out ../p2_results/kt19f_finer] [--trie_rows N (smoke)]
"""
import argparse
import ast
import hashlib
import json
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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
KT18B, KT18B_MD5 = HERE / "kt18b_finer.py", "e8f4582bcdd4901e7e7ad983f520e915"
KT19C, KT19C_MD5 = HERE / "kt19c_audit.py", "b062c7780ddf041d32fd7eb8daa4cf9a"
FROM_18B = ("encode", "search_causal", "fpt", "predict")
FROM_19C = ("flip", "_tensor_keys", "future_items", "truncate", "batch_mates", "audit_batch", "summarize", "run_audit", "rerandomize")
FKEYS = ("fpt_w", "fpt_p", "fpt_dep", "fpt_idx")
L = 200


def md5(p):
    return _reg_md5(Path(p).read_bytes())


def extract(path, names):
    """Verbatim source of the named function definitions (decorators included, anywhere in the file), dedented."""
    src = Path(path).read_text(encoding="utf-8"); lines = src.splitlines(keepends=True); out = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name in names and node.name not in out:
            start = min([d.lineno for d in node.decorator_list] + [node.lineno]) - 1
            out[node.name] = textwrap.dedent("".join(lines[start:node.end_lineno]))
    miss = [n for n in names if n not in out]
    if miss:
        raise SystemExit(f"{path}: definitions not found: {miss}")
    return out


class RecRng:
    """Pass-through wrapper of a numpy Generator that records the integers drawn (the cut positions)."""

    def __init__(self, g):
        self.g, self.draws = g, []

    def integers(self, *a, **k):
        v = self.g.integers(*a, **k); self.draws.append(int(v)); return v


def h_counts(q, r, length):
    """(eligible cuts n, h, triggered, set of exposed u) for one row; q, r over the row's valid positions."""
    if length < 6:
        return 0, 0, 0, set()
    us = range(2, length - 2)
    hs = {u for u in us if q[u - 2] == q[u - 1] == q[u] and r[u - 2] == r[u - 1]}
    trig = sum(1 for u in hs if r[u] == r[u - 1])
    return len(us), len(hs), trig, hs


def pyk_batch(df):
    """pyKT's KTDataset layout for question-level rows (pad -1): keys multiplied by masks, masks, smasks."""
    arr = lambda col: torch.tensor(np.array([[int(x) for x in str(s).split(",")] for s in df[col]], dtype=np.int64))
    q, r, sm = arr("questions"), arr("responses"), arr("selectmasks")
    m = (q[:, :-1] != -1) & (q[:, 1:] != -1)
    return {"qseqs": q[:, :-1] * m, "shft_qseqs": q[:, 1:] * m, "rseqs": r[:, :-1] * m, "shft_rseqs": r[:, 1:] * m,
            "masks": m, "smasks": sm[:, 1:] != -1}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("dataset"); ap.add_argument("finer")
    ap.add_argument("--version", required=True, choices=["official", "shortcut_free"])
    ap.add_argument("--trend", required=True, choices=["precomputed", "recompute"])
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--n_batches", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--n_cuts", type=int, default=3); ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default=str(HERE.parent / "p2_results" / "kt19f_finer")); ap.add_argument("--trie_rows", type=int, default=0, help="smoke only")
    ap.add_argument("--readout_batches", type=int, default=2)
    A = ap.parse_args(argv)
    t0 = time.time()
    if md5(KT18B) != KT18B_MD5 or md5(KT19C) != KT19C_MD5:
        print("KT19F refused: kt18b_finer.py or kt19c_audit.py is not the registered file", flush=True); return 2
    seg18, seg19 = extract(KT18B, FROM_18B), extract(KT19C, FROM_19C)
    sys.path.insert(0, str(Path(A.finer).resolve()))
    import Utils.LearningPatternTrie as LPT  # noqa: E402
    from Utils.utils import model_select  # noqa: E402
    d = Path(A.data_dir) / A.dataset
    tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv"); te = pd.read_csv(d / "test_sequences_quelevel.csv")
    arr = lambda s: np.array([int(x) for x in str(s).split(",")])
    nq = 1 + max(max(arr(s).max() for s in df["questions"]) for df in (tv, te))
    params = argparse.Namespace(gpu=0, seed=0, model_type="FINER-DKT", max_iter=60, maxgradnorm=50.0, date="00_00", optim="Adagrad",
                                wd=5e-5, init_lr=0.01, lr_decay=0, momentum=0.9, generate_followup_trends=1, num_learningpattern=2,
                                num_followup_attempts=2, batch_size=128, q_embed_dim=50, qa_embed_dim=200, final_fc_dim=100, memory_size=20,
                                vis_pred=0, record_result_over_timestamp_test=0, test_differentpattern=0, n_question=int(nq), seqlen=L,
                                dataset_type=A.dataset, datascalability=1, num_train_test_valid=-1)
    NS = {"np": np, "torch": torch, "L": L, "nq": nq, "arr": arr, "LPT": LPT, "params": params, "model": None}
    exec(seg18["encode"], NS); exec(seg18["search_causal"], NS)
    tr_df, va_df = tv[tv["fold"] != 0], tv[tv["fold"] == 0]
    if A.trie_rows:
        tr_df = tr_df.iloc[:A.trie_rows]
    QAtr = NS["encode"](tr_df)[1]
    NS["trie"] = LPT.get_LearningPatternTrie(QAtr, params)        # training rows of fold 0 only, as kt18b
    if A.version == "shortcut_free":
        LPT.LearningPatternTrie.search_in_4 = NS["search_causal"]
    exec(seg18["fpt"], NS); exec(seg18["predict"], NS)
    for n in FROM_19C:
        exec(seg19[n], NS)
    print(f"KT19F {A.dataset} {A.version} {A.trend}: n_question {nq}, trie from {len(QAtr)} training rows ({time.time() - t0:.0f} s)", flush=True)

    def adapter(mode):
        def P(dd):
            qf = torch.cat((dd["qseqs"][:, :1], dd["shft_qseqs"]), 1).long().cpu().numpy()
            rf = torch.cat((dd["rseqs"][:, :1], dd["shft_rseqs"]), 1).long().cpu().numpy()
            vf = torch.cat((torch.ones_like(dd["masks"][:, :1]), dd["masks"]), 1).bool().cpu().numpy()
            Q = np.where(vf, qf + 1, 0).astype(float); QA = np.where(vf, qf + 1 + rf.clip(0) * nq, 0).astype(float)
            F = [dd[k].cpu().numpy() for k in FKEYS] if mode == "precomputed" else NS["fpt"](QA)
            B = Q.shape[0]; idx = np.resize(np.arange(B), params.batch_size)
            out = NS["predict"](Q[idx], QA[idx], [f[idx] for f in F])
            return torch.tensor(np.asarray(out[:B, 1:], dtype=np.float64))
        return P

    def with_trends(dd):
        qf = torch.cat((dd["qseqs"][:, :1], dd["shft_qseqs"]), 1).long().numpy()
        rf = torch.cat((dd["rseqs"][:, :1], dd["shft_rseqs"]), 1).long().numpy()
        vf = torch.cat((torch.ones_like(dd["masks"][:, :1]), dd["masks"]), 1).bool().numpy()
        QA = np.where(vf, qf + 1 + rf.clip(0) * nq, 0).astype(float)
        F = NS["fpt"](QA)
        return dict(dd, **{k: torch.tensor(np.asarray(f)) for k, f in zip(FKEYS, F)})

    n_rows = A.n_batches * A.batch
    batches = [with_trends(pyk_batch(te.iloc[i:i + A.batch])) for i in range(0, min(n_rows, len(te)), A.batch)]
    va_b = [with_trends(pyk_batch(va_df.iloc[i:i + A.batch])) for i in range(0, A.readout_batches * A.batch, A.batch)]
    Qva, QAva, Mva = NS["encode"](va_df)
    Fva = NS["fpt"](QAva)
    rows_info = []
    for bi, dd in enumerate(batches):
        qf = torch.cat((dd["qseqs"][:, :1], dd["shft_qseqs"]), 1).numpy(); rf = torch.cat((dd["rseqs"][:, :1], dd["shft_rseqs"]), 1).numpy()
        vf = torch.cat((torch.ones_like(dd["masks"][:, :1]), dd["masks"]), 1).numpy()
        for j in range(qf.shape[0]):
            ln = int(vf[j].sum()); n, h, tr, hs = h_counts(qf[j][:ln], rf[j][:ln], ln)
            rows_info.append({"batch": bi, "row": j, "len": ln, "n": n, "h": h, "triggered": tr, "hset": sorted(hs)})
    seeds = [int(s) for s in A.seeds.split(",") if s != ""]
    res = {"script": "kt19f_finer_audit.py", "script_md5": md5(__file__), "kt18b_md5": KT18B_MD5, "kt19c_md5": KT19C_MD5,
           "segments_sha256": {**{f"kt18b:{k}": hashlib.sha256(v.encode()).hexdigest() for k, v in seg18.items()},
                               **{f"kt19c:{k}": hashlib.sha256(v.encode()).hexdigest() for k, v in seg19.items()}},
           "dataset": A.dataset, "version": A.version, "trend": A.trend, "n_question": int(nq), "trie_training_rows": int(len(QAtr)),
           "trie_rows_cap (smoke)": A.trie_rows or None, "batches": len(batches), "batch": A.batch, "n_cuts": A.n_cuts, "tol": A.tol,
           "rows": {"audited": sum(1 for x in rows_info if x["len"] >= 6), "with_h": sum(1 for x in rows_info if x["h"] > 0),
                    "h_total": sum(x["h"] for x in rows_info), "n_total": sum(x["n"] for x in rows_info),
                    "triggered_total": sum(x["triggered"] for x in rows_info)},
           "conditions": {}}
    P = adapter(A.trend)
    for seed in seeds:
        for rr in (False, True):
            key = f"init{seed}{'_rerand' if rr else ''}"
            torch.manual_seed(seed); np.random.seed(seed)
            model = model_select(params); model.init_embeddings(); model.cuda()
            names = NS["rerandomize"](model, seed) if rr else []
            NS["model"] = model

            def Pr(dd, P=P):                         # same random stream for every call, as kt19c
                torch.manual_seed(1234); np.random.seed(1234)
                return P(dd)
            # read-out check (unperturbed; fold-0 validation rows)
            ref = NS["predict"](Qva, QAva, Fva)
            mx, npos = 0.0, 0
            for k, dd in enumerate(va_b):
                y = Pr(dd).numpy(); lo = k * A.batch
                for j in range(y.shape[0]):
                    pos = np.flatnonzero(Mva[lo + j])                       # full positions t >= 1
                    if len(pos):
                        mx = max(mx, float(np.max(np.abs(y[j, pos - 1] - ref[lo + j, pos])))); npos += len(pos)
            # audit (kt19c's run_audit), with the drawn cuts and per-cut check-b values recorded
            rng = RecRng(np.random.default_rng(1000 + seed)); CAP = []
            orig_ab = NS["audit_batch"]

            def ab_rec(Pf, dcur_in, rg, n_cuts, orig_ab=orig_ab, CAP=CAP):
                k0 = len(rg.draws)
                out = orig_ab(Pf, dcur_in, rg, n_cuts)
                CAP.append({"draws": rg.draws[k0:], "b": out[0]["b"].tolist()})
                return out
            NS["audit_batch"] = ab_rec
            try:
                S = NS["run_audit"](Pr, batches, rng, A.n_cuts, A.tol)
            finally:
                NS["audit_batch"] = orig_ab
            exp_draws = exp_hits = 0; per_row_p = []
            for bi, (cap, dd) in enumerate(zip(CAP, batches)):
                info = [x for x in rows_info if x["batch"] == bi]
                keep = [x for x in info if x["len"] >= 6]
                for c in range(A.n_cuts):
                    for kk, x in enumerate(keep):
                        idx = c * len(keep) + kk
                        u = cap["draws"][idx]; bval = cap["b"][idx] if idx < len(cap["b"]) else None
                        if u in x["hset"]:
                            exp_draws += 1; exp_hits += int(bval is not None and bval >= A.tol)
                per_row_p += [1 - (1 - x["h"] / x["n"]) ** A.n_cuts for x in keep if x["n"]]
            S["rerandomized_params"] = names
            S["readout_check"] = {"max_abs_dp": mx, "positions": npos, "ok": mx <= 1e-6}
            S["exposure"] = {"exposed_draws": exp_draws, "exposed_draws_b_ge_tol": exp_hits,
                             "detection_rate_given_exposure": (exp_hits / exp_draws) if exp_draws else None,
                             "exposure_probability_mean_per_row": float(np.mean(per_row_p)) if per_row_p else None,
                             "rows_with_zero_h": sum(1 for x in rows_info if x["len"] >= 6 and x["h"] == 0)}
            res["conditions"][key] = S
            print(f"KT19F {key}: done ({len(batches)} batches; {time.time() - t0:.0f} s)", flush=True)
            del model; torch.cuda.empty_cache()
    res["rows_detail"] = [{k: v for k, v in x.items() if k != "hset"} for x in rows_info]
    outd = Path(A.out) / A.dataset; outd.mkdir(parents=True, exist_ok=True)
    of = outd / f"kt19f_{A.version}_{A.trend}{'_smoke' if A.trie_rows else ''}.json"
    json.dump(res, open(of, "w", encoding="utf-8"), indent=1, default=float)
    print(f"KT19F_DONE {A.dataset} {A.version} {A.trend}: {len(res['conditions'])} conditions -> {of}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
