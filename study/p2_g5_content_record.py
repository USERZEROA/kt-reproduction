"""This study, G5 erratum ERR-G5-10 (plan_p2.md:493; round 23, numbered :469 then): an independent checkpoint-to-output
content record of the 60 first-run re-scored QIKT / DenoiseKT vectors of table D (p2_results/rescore_r2/g5_que/).

Independent of the vectors it vouches for: it never opens p2_results/rescore_r2/g5_que/ (neither the .npz nor the
status files).  For each key (dataset, model, fold, seed) it finds the registered training record by the same rules
as p2_rescore_pred.py (99ec20dc...; results_seed/s<s>_pykt_default/ for QIKT, results_seed/s<s>_lr<lr>_do<do>/ with the
registered DenoiseKT configuration), loads the checkpoint named there, scores the question-level test file with pyKT's
own evaluate() and aligns the positions exactly as p2_rescore_pred.py does (t >= 1, selectmask 1, response >= 0).
Only digests leave the process:
  struct_sha256   SHA-256 over the arrays row, pos, y (and is_repeat) in name order (name, dtype, shape, bytes)
  q_sha256        SHA-256 over floor(p * G) at the positions that are not within m of a cell edge, followed by the
                  indices of those ambiguous positions (G = 256 cells, margin m = 2e-5 by default)
  ambiguous_idx   the indices of the ambiguous positions (no value)
A stored vector whose predictions differ from the recomputed ones by less than m at every position gives the same
q_sha256 (so a CPU rescoring can vouch for the GPU-written vectors); a swapped or altered vector does not.
No AUC, accuracy or other metric is computed, printed or written: sklearn's metric functions inside pyKT's evaluate()
are replaced by stubs that return NaN without computing, the per-row prediction text evaluate() writes goes to a
private temporary file that is deleted at once, and the 'testauc' field of the training records is only tested for
presence (as p2_rescore_pred.py does), never read.
Runs only through study/P2G5RECORD.sbatch, after the G5 erratum is stamped; the job records its access in the access ledger.
python -I study/p2_g5_content_record.py --kit . --out p2_results/g5_content_record/content_record.json [--keys K1,K2]
       [--p_grid 256] [--p_margin 2e-5] [--access_ledger logs/p2_access_ledger.tsv]
"""
import argparse
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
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

HERE = Path(__file__).resolve().parent
S3_MD5 = "48fadda58fb6adddc85c9c6b8557212b"          # p2_stats3.py (DN_CFG only)
DN_DS = ("assist2009", "nips_task34", "ednet")
ARMS = ("qikt", "denoisekt")
KEYS = [(ds, m, f, s) for ds in DN_DS for m in ARMS for f in range(5) for s in (1, 2)]
SCAN = "p2_results/rescore_r2/g5_que"


def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


def struct_digest(arrs):
    h = hashlib.sha256()
    for name in sorted(k for k in arrs if k != "p"):
        a = np.ascontiguousarray(arrs[name])
        h.update(name.encode() + b"\0" + a.dtype.str.encode() + b"\0" + repr(tuple(a.shape)).encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


def quantized_digest(p, grid, margin):
    """(q_sha256, ambiguous indices) of a prediction vector; no value is returned."""
    p = np.asarray(p, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        return None, None
    x = p * grid
    q = np.floor(x)
    frac = x - q
    amb = (frac < margin * grid) | (frac > 1.0 - margin * grid)
    idx = np.flatnonzero(amb).astype("<i8")
    h = hashlib.sha256(b"q" + q[~amb].astype("<i8").tobytes() + b"|amb" + idx.tobytes())
    return h.hexdigest(), idx


def good(r):
    return isinstance(r, dict) and r.get("rc") == 0 and "testauc" in r and "error" not in r and not r.get("max_epochs") and bool(r.get("ckpt"))


def targs(ta):
    t = " ".join(str(ta or "").split()).split()
    get = lambda k: float(t[t.index(k) + 1]) if k in t and t.index(k) + 1 < len(t) else None
    s = get("--seed")
    return (int(s) if s is not None else None), get("--learning_rate"), get("--dropout")


def find_record(kit, ds, model, fold, seed, dn_cfg):
    """(checkpoint path, record file, line) or (None, record file, problem); 'testauc' is only tested for presence."""
    if model == "qikt":
        f = kit / "results_seed" / f"s{seed}_pykt_default" / "results.jsonl"
        want = lambda r: targs(r.get("train_args")) == (seed, None, None)
    else:
        lr, do = dn_cfg[ds]
        f = kit / "results_seed" / f"s{seed}_lr{lr}_do{do}" / "results.jsonl"
        want = lambda r: (lambda x: x[0] == seed and x[1] is not None and abs(x[1] - float(lr)) < 1e-12 and x[2] is not None
                          and abs(x[2] - float(do)) < 1e-12)(targs(r.get("train_args")))
    if not f.exists():
        return None, f, "source file missing"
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
                hits.append((r["ckpt"], i))
            del r
    if not hits:
        return None, f, "no finished record"
    if len(hits) > 1:
        return None, f, f"duplicate records (lines {[i for _, i in hits]})"
    return Path(hits[0][0]), f, hits[0][1]


class _NoMetrics:
    """Stands in for sklearn.metrics inside pyKT's evaluate(): nothing is computed."""
    calls = 0

    def roc_auc_score(self, *a, **k):
        _NoMetrics.calls += 1
        return float("nan")

    def accuracy_score(self, *a, **k):
        _NoMetrics.calls += 1
        return float("nan")


def append_ledger(path, step, me, extra=""):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\tg5\t{step}\tp2_g5_content_record.py {me}\tjob {os.environ.get('SLURM_JOB_ID', '')}\t{extra}\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default="", help="comma-separated dataset|model|fold|seed (default: all 60)")
    ap.add_argument("--p_grid", type=int, default=256); ap.add_argument("--p_margin", type=float, default=2e-5)
    ap.add_argument("--access_ledger", default="")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if md5_raw(HERE / "p2_stats3.py") != S3_MD5:
        print("p2_stats3.py is not the registered file: refusing to run (nothing opened)", flush=True)
        return 4
    sys.path.insert(0, str(HERE))
    import p2_stats3 as S3
    dn_cfg = S3.DN_CFG
    me = md5_raw(__file__)
    kit = Path(A.kit).resolve()
    led = Path(A.access_ledger) if A.access_ledger else None
    keys = [tuple(int(x) if i >= 2 else x for i, x in enumerate(k.split("|"))) for k in A.keys.split(",") if k] if A.keys else KEYS
    append_ledger(led, "content_record_start", me, f"keys {len(keys)}; g5_que opened 0")
    repo = kit / "pykt-toolkit"; ex = repo / "examples"
    sys.path[:0] = [str(repo), str(ex)]
    cwd = os.getcwd(); os.chdir(ex)
    import pandas as pd
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    _load = torch.load
    torch.load = lambda *a, **k: _load(*a, **{"map_location": "cpu", **k})
    from pykt.config import que_type_models
    from pykt.datasets import init_test_datasets
    import pykt.models.evaluate_model as EM
    from pykt.models import evaluate, load_model
    EM.metrics = _NoMetrics()
    dc_all = json.load(open("../configs/data_config.json"))
    tmpd = Path(tempfile.mkdtemp(prefix="g5rec_"))
    out, problems, secs = {}, {}, {}
    try:
        for key in keys:
            ds, model, fold, seed = key
            k = "|".join(map(str, key))
            t0 = time.time()
            ck, src, line = find_record(kit, ds, model, fold, seed, dn_cfg)
            if ck is None:
                problems[k] = f"{line} [{src.relative_to(kit) if str(src).startswith(str(kit)) else src}]"; continue
            if not (ck / "config.json").exists() or not list(ck.glob("*model.ckpt")):
                problems[k] = "checkpoint folder lacks config.json or the model file"; continue
            config = json.load(open(ck / "config.json"))
            tp = config["params"]
            if (tp["model_name"], tp["dataset_name"], int(tp.get("fold", -1)), tp.get("seed")) != (model, ds, fold, seed):
                problems[k] = f"checkpoint config says {tp['model_name']} / {tp['dataset_name']} / fold {tp.get('fold')} / seed {tp.get('seed')}"; continue
            model_config = copy.deepcopy(config["model_config"])
            for x in ["use_wandb", "learning_rate", "add_uuid", "l2"]:
                model_config.pop(x, None)
            data_config = copy.deepcopy(dc_all[ds]); data_config["dataset_name"] = ds
            fq = "test_file_quelevel" if model in que_type_models else "test_file"
            loader = init_test_datasets(data_config, model, 64)[0]
            net = load_model(model, model_config, data_config, tp["emb_type"], str(ck))
            mf = sorted(ck.glob("*model.ckpt"))[0]
            tmp = tmpd / f"{k.replace('|', '_')}.txt"
            evaluate(net, loader, model, save_path=str(tmp))
            lines = [ast.literal_eval(x.replace("nan", "None")) for x in open(tmp, encoding="utf8") if x.strip()]
            tmp.unlink()
            df = pd.read_csv(Path(data_config["dpath"]) / data_config[fq])
            has_rep = "is_repeat" in df.columns
            if len(lines) != len(df):
                problems[k] = f"row count: scored {len(lines)}, file {len(df)}"; continue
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
            if bad > 0.001 * len(lines):
                problems[k] = f"alignment failed on {bad} of {len(lines)} rows"; continue
            arrs = {"row": np.array(rows, np.int32), "pos": np.array(poss, np.int32), "y": np.array(ys, float).astype(np.int8)}
            if has_rep:
                arrs["is_repeat"] = np.array(rep, np.int8)
            qd, amb = quantized_digest(np.array(ps, float), A.p_grid, A.p_margin)
            if qd is None:
                problems[k] = "non-finite prediction"; continue
            out[k] = {"kind": "quantized", "n": int(len(ps)), "struct_sha256": struct_digest(arrs), "q_sha256": qd,
                      "ambiguous_idx": [int(x) for x in amb], "p_grid": A.p_grid, "p_margin": A.p_margin, "rows_dropped": bad,
                      "checkpoint": str(ck), "ckpt_model_md5": md5_raw(mf), "record_file": str(src), "record_line": line}
            del net, lines, ps, arrs
            secs[k] = round(time.time() - t0, 2)
            print(f"[g5 record] {k}: digests written ({secs[k]} s)", flush=True)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
        os.chdir(cwd)
    rec = {"source": "independent checkpoint-to-output record (G5 erratum ERR-G5-10; plan_p2.md:493)", "script": "p2_g5_content_record.py",
           "script_md5": me, "p2_stats3_md5": S3_MD5, "p_grid": A.p_grid, "p_margin": A.p_margin, "device": "cpu",
           "metric_stub_calls": _NoMetrics.calls, "keys": out, "problems": problems, "seconds": secs}
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(A.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    append_ledger(led, "content_record_end", me, f"keys recorded {len(out)}; problems {len(problems)}; g5_que opened 0")
    print(f"P2_G5_CONTENT_RECORD_DONE: {len(out)} keys recorded, {len(problems)} problems; {A.out}", flush=True)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
