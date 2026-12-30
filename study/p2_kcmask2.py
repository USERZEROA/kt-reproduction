"""This study, P2-08 (evaluation unit): KC-level AUC of finished pyKT KC-type baselines, with and without the
same-question sibling rows, from the saved checkpoints. No training.

pyKT expands a question with k knowledge components (KCs) into k consecutive rows of the KC-level test file; rows 2..k
carry is_repeat = 1 and the same response as row 1. At KC level the model sees the response of the sibling row just
before it, so the sibling positions are trivial to predict. This script re-scores each checkpoint on the KC-level test
file (pyKT's own evaluate(), the path passed by keyword - see rescore_kc.py for the positional-argument bug) and reports
  auc_all      every evaluated KC position (must equal the recorded testauc within 2e-4, otherwise nothing is written)
  auc_first    only positions with is_repeat = 0 (one per question occurrence: the KC-level number without the siblings)
  auc_repeat   only the sibling positions
  share_repeat share of evaluated positions that are siblings
The question-level number (pyKT late fusion, oriauclate_mean) is taken from the run record.
Per-position arrays (row, position, p, y, is_repeat) are saved for the learner-level bootstrap.

python -I study/p2_kcmask.py <out dir> <results dir> [<results dir> ...]      (run from the kit root)

p2_kcmask2: env P2_TEST_DS=<data_config name> scores the same checkpoints on another test set of the same vocabulary
(here <ds>_kcdedup, the KC-level test file with sibling rows removed from the input); the testauc check is skipped then.

2026-12-10 (p2_fill, after a failed job): with the sibling rows removed, one row of the EdNet kcdedup test file
keeps a single position and so has no scored position; pyKT's save_cur_predict_result then calls accuracy_score on an
empty row and raises. In P2_TEST_DS mode only, evaluate_model's `metrics` is swapped for a proxy whose accuracy_score
returns -1 for an empty row (pyKT already writes auc = -1 for such a row); every other call goes to sklearn.metrics
unchanged, so rows with scored positions are written exactly as before. Without P2_TEST_DS nothing changes.
"""
import ast
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

KIT = Path(__file__).resolve().parent.parent
repo = KIT / "pykt-toolkit"; ex = repo / "examples"
OUTD = Path(sys.argv[1]).resolve(); RUNS = [Path(p).resolve() for p in sys.argv[2:]]
OUTD.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(repo), str(ex)]; os.chdir(ex)
import torch  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{"map_location": dev, **k})
from pykt.config import que_type_models  # noqa: E402
from pykt.datasets import init_test_datasets  # noqa: E402
from pykt.models import evaluate, load_model  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

if os.environ.get("P2_TEST_DS"):                    # see the 2026-12-10 note in the docstring
    import pykt.models.evaluate_model as _em  # noqa: E402
    from sklearn import metrics as _skm  # noqa: E402

    class _EmptyRowSafeMetrics:
        def __getattr__(self, k):
            return getattr(_skm, k)

        @staticmethod
        def accuracy_score(y_true, y_pred, *a, **k):
            return -1 if len(y_true) == 0 else _skm.accuracy_score(y_true, y_pred, *a, **k)

    _em.metrics = _EmptyRowSafeMetrics()

t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(y) and 0 < y.mean() < 1 else None


for rdir in RUNS:
    name = rdir.name if rdir.parent.name == "results" else f"{rdir.name}__{rdir.parent.name}"
    dst = OUTD / f"{name}.json"
    if dst.exists():
        log(name, "exists, skipped"); continue
    rec = [json.loads(x) for x in open(rdir / "results.jsonl", encoding="utf8") if x.strip()]
    rec = [r for r in rec if r.get("rc") == 0 and "testauc" in r and r.get("ckpt")]
    if not rec:
        log(name, "NO FINISHED RECORD"); continue
    r0 = rec[-1]; ck = Path(r0["ckpt"]); want = float(r0["testauc"])
    config = json.load(open(ck / "config.json"))
    model_config = copy.deepcopy(config["model_config"])
    for k in ["use_wandb", "learning_rate", "add_uuid", "l2"]:
        model_config.pop(k, None)
    tp = config["params"]; model_name, ds, emb_type = tp["model_name"], tp["dataset_name"], tp["emb_type"]
    if model_name in que_type_models:
        log(name, "question-type model: KC level not defined, skipped"); continue
    TDS = os.environ.get("P2_TEST_DS", ds)
    data_config = copy.deepcopy(json.load(open("../configs/data_config.json"))[TDS]); data_config["dataset_name"] = TDS
    test_loader = init_test_datasets(data_config, model_name, 64)[0]
    model = load_model(model_name, model_config, data_config, emb_type, str(ck))
    tmp = OUTD / f".{name}.{os.getpid()}.txt"
    auc, _ = evaluate(model, test_loader, model_name, save_path=str(tmp))
    lines = [ast.literal_eval(x.replace("nan", "None")) for x in open(tmp, encoding="utf8") if x.strip()]
    tmp.unlink()
    df = pd.read_csv(Path(data_config["dpath"]) / data_config["test_file"])
    if len(lines) != len(df):
        log(name, f"ROW COUNT MISMATCH scored {len(lines)} file {len(df)}"); continue
    rows, poss, ps, ys, rep, bad = [], [], [], [], [], 0
    for i, (ln, rr, sm, ir) in enumerate(zip(lines, df["responses"], df["selectmasks"], df["is_repeat"])):
        r = np.array(str(rr).split(","), dtype=int); s = np.array(str(sm).split(","), dtype=int)
        isr = np.array(str(ir).split(","), dtype=int)
        pp = [t for t in range(1, len(r)) if s[t] == 1 and r[t] >= 0]
        ts, pr = ln[3], ln[4]
        if len(ts) != len(pp) or any(int(a) != int(r[t]) for a, t in zip(ts, pp)):
            bad += 1; continue
        rows += [i] * len(pp); poss += pp; ps += list(pr); ys += list(ts); rep += [int(isr[t]) for t in pp]
    if bad > 0.001 * len(lines):
        log(name, f"ALIGNMENT FAILED bad rows {bad} of {len(lines)}"); continue
    ys = np.array(ys, float); ps = np.array(ps, float); rep = np.array(rep, int)
    a_all = safe_auc(ys, ps)
    if a_all is None or (TDS == ds and abs(a_all - want) > 2e-4):
        log(name, f"AUC MISMATCH saved {a_all} recorded {want:.6f} evaluate {auc:.6f}"); continue
    out = {"run": name, "test_dataset": TDS, "dataset": ds, "model": model_name, "fold": r0.get("fold"), "recorded_testauc": want,
           "auc_all": a_all, "auc_first": safe_auc(ys[rep == 0], ps[rep == 0]), "auc_repeat": safe_auc(ys[rep == 1], ps[rep == 1]),
           "share_repeat": float(rep.mean()), "n": int(len(ys)), "bad_rows": bad,
           "question_level_late_mean": r0.get("oriauclate_mean"), "question_level_concepts": r0.get("oriaucconcepts")}
    np.save(OUTD / f"{name}.npy", np.stack([np.array(rows, float), np.array(poss, float), ps, ys, rep.astype(float)]))
    json.dump(out, open(dst, "w"), indent=1)
    log(name, json.dumps(out))
log("KCMASK_DONE")
