"""This study, round 2 (addendum 1c): per-position test predictions of finished pyKT runs, re-scored from their saved
checkpoints, in one layout that study/p2_stats3.py reads. No training. Used for
  * P2R2-M2 (KeenKT vs AKT): AKT at KC level on AS2009 / AS2015, seeds 3407 (pyKT default), 1, 2 x 5 folds;
  * the table-D gain bootstrap (R1-G5-3): QIKT seeds 1, 2 and DenoiseKT seeds 1, 2 at question level (pyKT never
    wrote per-position predictions for question-type models; see cluster_pkg/<ROOT>/rescore_kc.py).
Nothing about the level of any metric is printed or stored: stdout and the status file carry counts, the absolute
difference between the re-scored and the recorded AUC, and pass / fail. The predictions go to the .npz file only.

For one run (dataset, model, fold) and one source:
  --src baselines    baselines_cluster.jsonl, pyKT default configuration (empty train_args): the default-seed runs
  --src seed1|seed2  results_seed/s<s>_pykt_default/results.jsonl, train_args '--seed <s>' (G5 / G5b / P2-11)
  --src cfg:<dir>    results_seed/<dir>/results.jsonl, <dir> = s<seed>_lr<lr>_do<dropout> (DenoiseKT's selected
                     configuration, seeds 1 and 2); train_args must give the same seed, lr and dropout
  --src rt:<dir>     (p2_rescore_pred_rt.py, addendum 1f part 5, 1F-RT-6) the lr-retuned AKT of the KeenKT-vs-AKT
                     retune: p2_results/keenkt_retune/akt/<dir>/results.jsonl, <dir> = rtakt_<dataset>_s<seed>_lr<lr>
                     (written by study/p2rt_akt_run.py through the unchanged kt20); train_args must give the same seed and
                     lr and no dropout; the 2e-4 rule is checked against that run's own recorded testauc
  1. the source must hold exactly one finished record for the key (rc 0, testauc, no error, not a smoke run, with a
     checkpoint path); none -> "no finished record", two or more -> "duplicate records"; nothing is scored then;
  2. the checkpoint named in the record is loaded and pyKT's own evaluate() scores the plain test file, the save path
     passed by keyword (as rescore_kc.py and p2_kcmask2.py): KC-type models on data_config test_file (KC level),
     question-type models on test_file_quelevel;
  3. each row's scored positions are matched with the file: positions t >= 1 with selectmask 1 and response >= 0,
     same labels in the same order; at most 0.1% of rows may fail this (they are dropped and counted), else nothing
     is written;
  4. the AUC of the saved predictions and the AUC evaluate() returns must both equal the recorded testauc within 2e-4
     (IEKT 1e-3, as rescore_kc.py); otherwise only the status file is written (matched false).
Output: <out>/<dataset>_<model>_f<fold>_s<seed>.npz with row, pos, y, p (+ is_repeat when the file has that column)
and <same stem>.status.json. <seed> is params.seed of the checkpoint's config.json. An existing status file with
matched true means the run is skipped.

python -I study/p2_rescore_pred.py --out p2_results/rescore_r2/akt_kc --dataset assist2009 --model akt --folds 0,1,2,3,4 \
       --src baselines            (cwd: kit root; --kit DIR for another kit; --dry: find the records, score nothing)
"""
import argparse
import ast
import copy
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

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

ap = argparse.ArgumentParser()
ap.add_argument("--kit", default=str(Path(__file__).resolve().parent.parent))
ap.add_argument("--out", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--src", required=True)
ap.add_argument("--dry", action="store_true", help="only locate the records and checkpoints; score nothing")
A = ap.parse_args()
KIT = Path(A.kit).resolve()
OUTD = Path(A.out) if Path(A.out).is_absolute() else KIT / A.out
OUTD.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


def good(r):
    return isinstance(r, dict) and r.get("rc") == 0 and "testauc" in r and "error" not in r and not r.get("max_epochs") \
        and bool(r.get("ckpt"))


def targs(ta):
    """(seed, lr, dropout) of a kt20 train_args string; None where the flag is absent."""
    t = " ".join(str(ta or "").split()).split()
    get = lambda k: float(t[t.index(k) + 1]) if k in t and t.index(k) + 1 < len(t) else None
    s = get("--seed")
    return (int(s) if s is not None else None), get("--learning_rate"), get("--dropout")


def find_record(ds, model, fold):
    """(record, file, line) or (None, file, problem)."""
    if A.src == "baselines":
        f = KIT / "baselines_cluster.jsonl"
        want = lambda r: not " ".join(str(r.get("train_args") or "").split())
    elif re.fullmatch(r"seed\d+", A.src):
        s = int(A.src[4:])
        f = KIT / "results_seed" / f"s{s}_pykt_default" / "results.jsonl"
        want = lambda r: targs(r.get("train_args")) == (s, None, None)
    elif A.src.startswith("cfg:"):
        dname = A.src[4:]
        m = re.fullmatch(r"s(\d+)_lr([0-9.e-]+)_do([0-9.]+)", dname)
        if not m:
            return None, dname, f"--src cfg:<dir> must name s<seed>_lr<lr>_do<dropout>, got {dname}"
        s, lr, do = int(m.group(1)), float(m.group(2)), float(m.group(3))
        f = KIT / "results_seed" / dname / "results.jsonl"
        want = lambda r: (lambda x: x[0] == s and x[1] is not None and abs(x[1] - lr) < 1e-12 and x[2] is not None
                          and abs(x[2] - do) < 1e-12)(targs(r.get("train_args")))
    elif A.src.startswith("rt:"):
        dname = A.src[3:]
        m = re.fullmatch(r"rtakt_([a-z0-9_]+)_s(\d+)_lr([0-9.e-]+)", dname)
        if not m or m.group(1) != ds:
            return None, dname, f"--src rt:<dir> must name rtakt_{ds}_s<seed>_lr<lr>, got {dname}"
        s, lr = int(m.group(2)), float(m.group(3))
        f = KIT / "p2_results" / "keenkt_retune" / "akt" / dname / "results.jsonl"
        want = lambda r: (lambda x: x[0] == s and x[1] is not None and abs(x[1] - lr) < 1e-12 and x[2] is None)(targs(r.get("train_args")))
    else:
        return None, A.src, f"unknown --src {A.src}"
    if not f.exists():
        return None, str(f), "source file missing"
    hits = []
    with open(f, encoding="utf8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("dataset") == ds and r.get("model") == model and r.get("fold") == fold and good(r) and want(r):
                hits.append((r, i))
    if not hits:
        return None, str(f), "no finished record"
    if len(hits) > 1:
        return None, str(f), f"duplicate records (lines {[i for _, i in hits]}): not scored, the coordinator decides"
    return hits[0][0], str(f), hits[0][1]


def md5(p):
    return _reg_md5(open(p, "rb").read())


def rel(p):
    try:
        return Path(p).resolve().relative_to(KIT).as_posix()
    except ValueError:
        return str(p)


folds = [int(x) for x in A.folds.split(",") if x != ""]
plan = []
for fold in folds:
    rec, src_file, line = find_record(A.dataset, A.model, fold)
    if rec is None:
        log(f"{A.dataset} {A.model} fold {fold} ({A.src}): {line} [{rel(src_file)}]")
        plan.append((fold, None, src_file, line)); continue
    ck = Path(rec["ckpt"])
    if not (ck / "config.json").exists() or not list(ck.glob("*model.ckpt")):
        log(f"{A.dataset} {A.model} fold {fold}: checkpoint folder lacks config.json or the model file: {ck}")
        plan.append((fold, None, src_file, "checkpoint missing")); continue
    plan.append((fold, rec, src_file, line))
    log(f"{A.dataset} {A.model} fold {fold}: record {rel(src_file)}#{line}, checkpoint {rel(ck)}")
if A.dry:
    log("dry run: nothing scored"); sys.exit(0)

repo = KIT / "pykt-toolkit"; ex = repo / "examples"
sys.path[:0] = [str(repo), str(ex)]; os.chdir(ex)
import pandas as pd  # noqa: E402
import torch  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{"map_location": dev, **k})        # checkpoints were saved on GPUs
from pykt.config import que_type_models  # noqa: E402
from pykt.datasets import init_test_datasets  # noqa: E402
from pykt.models import evaluate, load_model  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

n_ok = n_bad = 0
for fold, rec, src_file, line in plan:
    if rec is None:
        n_bad += 1; continue
    ck = Path(rec["ckpt"])
    config = json.load(open(ck / "config.json"))
    seed = config["params"].get("seed")
    stem = f"{A.dataset}_{A.model}_f{fold}_s{seed}"
    stp = OUTD / f"{stem}.status.json"
    if stp.exists() and json.load(open(stp)).get("matched"):
        log(stem, "already done (matched), skipped"); n_ok += 1; continue
    status = {"dataset": A.dataset, "model": A.model, "fold": fold, "seed": seed, "src": A.src, "record_file": rel(src_file),
              "record_line": line, "ckpt": rel(ck), "device": dev, "script": "p2_rescore_pred.py",
              "script_md5": md5(Path(__file__).resolve())}
    status["script_copy"] = "p2_rescore_pred_rt.py (= p2_rescore_pred.py + --src rt:<dir>)"
    model_config = copy.deepcopy(config["model_config"])
    for k in ["use_wandb", "learning_rate", "add_uuid", "l2"]:
        model_config.pop(k, None)
    tp = config["params"]; model_name, ds, emb_type = tp["model_name"], tp["dataset_name"], tp["emb_type"]
    if model_name != A.model or ds != A.dataset or int(tp.get("fold", -1)) != fold:
        status.update(matched=False, problem=f"checkpoint config says {model_name} / {ds} / fold {tp.get('fold')}")
        json.dump(status, open(stp, "w"), indent=1); log(stem, status["problem"]); n_bad += 1; continue
    data_config = copy.deepcopy(json.load(open("../configs/data_config.json"))[ds]); data_config["dataset_name"] = ds
    fq = "test_file_quelevel" if model_name in que_type_models else "test_file"
    status["level"] = "question" if fq == "test_file_quelevel" else "kc"
    status["scored_file"] = data_config[fq]
    test_loader = init_test_datasets(data_config, model_name, 64)[0]
    model = load_model(model_name, model_config, data_config, emb_type, str(ck))
    model_file = sorted(ck.glob("*model.ckpt"))[0]
    status["ckpt_model_md5"] = md5(model_file)
    tmp = OUTD / f".{stem}.{os.getpid()}.txt"
    auc, _ = evaluate(model, test_loader, model_name, save_path=str(tmp))     # keyword: see rescore_kc.py
    lines = [ast.literal_eval(x.replace("nan", "None")) for x in open(tmp, encoding="utf8") if x.strip()]
    tmp.unlink()
    df = pd.read_csv(Path(data_config["dpath"]) / data_config[fq])
    has_rep = "is_repeat" in df.columns
    if len(lines) != len(df):
        status.update(matched=False, problem=f"row count: scored {len(lines)}, file {len(df)}")
        json.dump(status, open(stp, "w"), indent=1); log(stem, status["problem"]); n_bad += 1; continue
    rows, poss, ps, ys, rep, bad = [], [], [], [], [], 0
    for i, ln in enumerate(lines):
        r = np.array(str(df["responses"].iloc[i]).split(","), dtype=int)
        s = np.array(str(df["selectmasks"].iloc[i]).split(","), dtype=int)
        pp = [t for t in range(1, len(r)) if s[t] == 1 and r[t] >= 0]
        ts, pr = ln[3], ln[4]
        if len(ts) != len(pp) or any(int(a) != int(r[t]) for a, t in zip(ts, pp)):
            bad += 1; continue
        rows += [i] * len(pp); poss += pp; ps += list(pr); ys += list(ts)
        if has_rep:
            isr = np.array(str(df["is_repeat"].iloc[i]).split(","), dtype=int)
            rep += [int(isr[t]) for t in pp]
    status.update(n_rows=len(lines), bad_rows=bad)
    if bad > 0.001 * len(lines):
        status.update(matched=False, problem=f"alignment failed on {bad} of {len(lines)} rows")
        json.dump(status, open(stp, "w"), indent=1); log(stem, status["problem"]); n_bad += 1; continue
    ys = np.array(ys, float); ps = np.array(ps, float)
    want = float(rec["testauc"]); got = float(roc_auc_score(ys, ps))
    tol = 1e-3 if model_name == "iekt" else 2e-4
    status.update(n_positions=int(len(ys)), tol=tol, abs_diff_saved_vs_recorded=abs(got - want),
                  abs_diff_evaluate_vs_recorded=abs(float(auc) - want))
    status["matched"] = bool(abs(got - want) <= tol and abs(float(auc) - want) <= tol)
    if status["matched"]:
        arrs = {"row": np.array(rows, np.int32), "pos": np.array(poss, np.int32), "y": ys.astype(np.int8), "p": ps}
        if has_rep:
            arrs["is_repeat"] = np.array(rep, np.int8)
        np.savez_compressed(OUTD / f"{stem}.npz", **arrs)
        status["npz"] = f"{stem}.npz"; n_ok += 1
    else:
        status["problem"] = "AUC of the re-scored predictions differs from the recorded testauc beyond the tolerance"
        n_bad += 1
    json.dump(status, open(stp, "w"), indent=1)
    log(f"{stem}: matched {status['matched']} | positions {status['n_positions']:,} | rows dropped {bad} | "
        f"|saved - recorded| {status['abs_diff_saved_vs_recorded']:.1e} | |evaluate - recorded| {status['abs_diff_evaluate_vs_recorded']:.1e}")
    del model
log(f"RESCORE_PRED_DONE ok {n_ok}, not written {n_bad}")
sys.exit(0 if n_bad == 0 else 1)
