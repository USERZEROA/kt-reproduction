"""Re-run published KT baselines with pyKT's own training and prediction scripts on the identical folds we use, so that
other models can be compared fold by fold (paired tests) instead of against numbers copied from papers.

For each (dataset, model, fold): examples/wandb_<model>_train.py with its default hyperparameters (use_wandb 0,
add_uuid 0, the script's early stopping), then examples/wandb_predict.py on the saved model, which reports the
test-file AUC, the window AUC and the question-level late-fusion AUCs. Results are appended to a JSON-lines file; a run
already in it is skipped, so the job can be stopped and resumed. Up to --parallel runs share the GPU.

python -I kt20_pykt_baselines.py <pyKT repo> --datasets nips_task34,assist2012 --models akt,simplekt --folds 0,1,2,3,4
       [--parallel 2] [--out kt_results/baselines] [--warm]

kt20b (this study, P2M7, 2026-12-10) = kt20_pykt_baselines.py (MD5 d899812e1ebf3d24cabfc2bc5b483b08) plus one option,
--set_param KEY=VALUE (repeatable): KEY is set on the namespace returned by the train script's argparse, the same way
kt20 already sets num_epochs for --max_epochs. It is for settings the pyKT train script has no flag for; here only
batch_size (pyKT's wandb_train.main uses params["batch_size"] when present, else kt_config.json, 256 for DenoiseKT).
wandb_train.main drops batch_size / num_epochs from the model arguments before building the model, but the saved
config.json keeps them in model_config, which wandb_predict.py would pass to the model class: they are popped from
model_config after training (train_config and params keep the record). A run whose saved train_config does not show the
injected batch_size is recorded as an error. Without --set_param, kt20b does what kt20 does; the result row has one
more key, set_param.
"""
import argparse
import gzip
import shutil
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("--datasets", required=True); ap.add_argument("--models", required=True)
ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--parallel", type=int, default=2)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "kt_results" / "baselines"))
ap.add_argument("--max_epochs", type=int, default=0, help="smoke test only: cap pyKT's epochs (0 = pyKT default, 200 with early stopping)")
ap.add_argument("--train_args", default="", help="extra arguments for pyKT's train script, e.g. '--learning_rate 1e-3 --dropout 0.3' "
                "(baseline tuning on the validation fold); empty = pyKT's defaults")
ap.add_argument("--warm", action="store_true", help="build pyKT's dataset caches (.pkl) for each dataset once, serially, "
                "before any parallel run: two runs creating the same cache file at the same time can read a half-written file")
ap.add_argument("--set_param", action="append", default=[], help="KEY=VALUE set on the train script's parsed arguments "
                "(repeatable; VALUE read as a Python literal, else kept as text), e.g. batch_size=64")
A = ap.parse_args()


def _literal(v):
    import ast
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


SETP = {}
for kv in A.set_param:
    k, sep, v = kv.partition("=")
    if not sep or not k.isidentifier():
        ap.error(f"--set_param needs KEY=VALUE, got {kv!r}")
    SETP[k] = _literal(v)
repo = Path(A.repo).resolve(); ex = repo / "examples"
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
RES = OUT / "results.jsonl"
PY = sys.executable
done = set()
if RES.exists():
    for line in open(RES, encoding="utf8"):
        r = json.loads(line)
        if "error" not in r and r.get("rc") == 0 and "testauc" in r:   # failed runs are retried on the next start
            done.add((r["dataset"], r["model"], r["fold"]))


def run_script(script, argv, log, max_epochs=0, inject=None):
    pre = ""
    inj = dict(inject or {})
    if max_epochs:   # the train scripts have no --num_epochs flag; wandb_train.main reads params["num_epochs"] if present
        inj["num_epochs"] = max_epochs
    if inj:          # kt20b: the same mechanism for every injected key (--set_param), e.g. batch_size
        pre = ("import argparse; _pa = argparse.ArgumentParser.parse_args\n"
               f"def _p2m7_parse(self, *x, **k): _ns = _pa(self, *x, **k); [setattr(_ns, _k, _v) for _k, _v in {inj!r}.items()]; return _ns\n"
               "argparse.ArgumentParser.parse_args = _p2m7_parse; ")
    # -I leaves the script's folder off sys.path, but the train scripts import wandb_train from examples/
    code = (f"import sys, runpy; sys.path[:0] = [{str(repo)!r}, {str(ex)!r}]; sys.argv = {[script] + argv!r}; {pre}"
            f"runpy.run_path({script!r}, run_name='__main__')")
    with open(log, "a", encoding="utf8") as fh:
        return subprocess.run([PY, "-I", "-X", "utf8", "-c", code], cwd=ex, stdout=fh, stderr=subprocess.STDOUT).returncode


KEYS = ("testauc", "testacc", "window_testauc", "window_testacc", "oriauclate_mean", "windowauclate_mean",
        "oriacclate_mean", "windowacclate_mean", "oriaucconcepts", "windowaucconcepts")


def parse_metrics(txt):
    """Read the full-precision result dict that wandb_predict.py prints last; fall back to exact-name matches
    (a bare 'testauc' pattern would also match inside 'window_testauc')."""
    import ast
    for line in reversed(txt.splitlines()):
        line = line.strip()
        if line.startswith("{") and "'testauc'" in line:
            try:
                d = ast.literal_eval(line)
                return {k: float(d[k]) for k in KEYS if k in d}
            except (ValueError, SyntaxError):
                pass
    nums = {}
    for key in KEYS:
        mt = re.findall(rf"(?<![A-Za-z_])['\"]?{key}['\"]?\s*[:=]\s*([0-9.]+)", txt)
        if mt:
            nums[key] = float(mt[-1])
    return nums


def one(job):
    ds, model, fold = job
    tag = f"{ds}_{model}_f{fold}"
    # pyKT puts the save_dir string into the checkpoint folder name, so it must be a plain relative path (no drive letter, no "..")
    rel = f"ckpt_kt20/{OUT.parent.name}_{OUT.name}/{tag}"
    sd = ex / rel; sd.mkdir(parents=True, exist_ok=True)
    log = OUT / f"{tag}.log"
    t0 = time.time()
    rc = run_script(f"wandb_{model.replace('+', '_plus')}_train.py",
                    ["--dataset_name", ds, "--fold", str(fold), "--use_wandb", "0", "--add_uuid", "0", "--save_dir", rel]
                    + A.train_args.split(), log, A.max_epochs, SETP)
    # validation AUC of the best epoch, from pyKT's closing table (used to pick hyperparameters; never the test score)
    vm = re.findall(r"^\d+\t\S+\t\S+\t\S+\t\S+\t\S+\t\S+\t([0-9.]+)\t", open(log, encoding="utf8", errors="replace").read(), re.M)
    validauc = float(vm[-1]) if vm else None
    (OUT / "TRAIN_DONE").write_text(str(rc))   # lets a scheduler hand this run's GPU memory to the next training
    ck = sorted((p.parent for p in sd.rglob("config.json")), key=lambda p: p.stat().st_mtime)
    if rc != 0 or not ck:
        return {"dataset": ds, "model": model, "fold": fold, "error": f"train rc {rc}", "minutes": round((time.time() - t0) / 60, 1)}
    if A.max_epochs:   # smoke test only: the injected num_epochs lands in the saved model_config, which the model class rejects
        cf = ck[-1] / "config.json"; cfg = json.load(open(cf, encoding="utf8"))
        cfg["model_config"].pop("num_epochs", None); json.dump(cfg, open(cf, "w", encoding="utf8"))
    if SETP:           # kt20b: same for injected batch_size / num_epochs; check the injection reached the training
        cf = ck[-1] / "config.json"; cfg = json.load(open(cf, encoding="utf8"))
        bad = [k for k in ("batch_size", "num_epochs") if k in SETP and cfg["train_config"].get(k) != SETP[k]]
        if bad:
            return {"dataset": ds, "model": model, "fold": fold, "error": f"set_param not applied: {bad}",
                    "minutes": round((time.time() - t0) / 60, 1), "set_param": SETP}
        for k in ("batch_size", "num_epochs"):
            if k in SETP:
                cfg["model_config"].pop(k, None)
        json.dump(cfg, open(cf, "w", encoding="utf8"))
    # Scoring needs much more GPU memory than training for some models (DTransformer: 21 GB + 4.9 GB on assist2009 at
    # pyKT's default batch of 256). The scoring batch size does not change any prediction (eval mode), so on a CUDA
    # out-of-memory error the same checkpoint is scored again with smaller batches instead of training again.
    # QIKT / IEKT / DTransformer asked for 20-26 GB at the default batch: start them at 64 (same predictions, less memory)
    for bz in ((64, 16) if model in ("qikt", "iekt", "dtransformer") else (None, 64, 16)):
        start = log.stat().st_size if log.exists() else 0
        rc = run_script("wandb_predict.py", ["--save_dir", str(ck[-1]), "--use_wandb", "0", "--fusion_type", "late_fusion"]
                        + ([] if bz is None else ["--bz", str(bz)]), log)
        txt = open(log, "rb").read()[start:].decode("utf8", errors="replace")   # this scoring attempt only
        if rc == 0 or not ("OutOfMemoryError" in txt or "CUDA out of memory" in txt):
            break
        if bz == 16:
            break
        with open(log, "a", encoding="utf8") as fh:
            fh.write(f"\n[kt20] scoring ran out of GPU memory; scoring the same checkpoint again with batch size {64 if bz is None else 16}\n")
    nums = parse_metrics(txt)
    # pyKT writes every prediction of the four test files as text; the window ones reach several GB on the large
    # datasets. Keep the plain test predictions, KC-level and question-level (the level all models are scored on), gzipped
    # for paired learner-level bootstrap; drop the window files.
    for pf in ck[-1].glob("*_predictions.txt"):
        if pf.name.endswith("_test_predictions.txt") or pf.name.endswith("_test_question_predictions.txt"):
            with open(pf, "rb") as src, gzip.open(str(pf) + ".gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
        pf.unlink()
    return {"dataset": ds, "model": model, "fold": fold, "rc": rc, "ckpt": str(ck[-1]), "minutes": round((time.time() - t0) / 60, 1),
            "validauc": validauc, "train_args": A.train_args,
            "max_epochs": A.max_epochs or None, "set_param": SETP, **nums}


WARM = """
import json, sys
sys.path.insert(0, {repo!r})
from pykt.datasets import init_test_datasets
from pykt.datasets.init_dataset import init_dataset4train
cfg = json.load(open('../configs/data_config.json'))
for i in cfg[{ds!r}]['folds']:
    init_dataset4train({ds!r}, 'akt', cfg, i, 64)
c = dict(cfg[{ds!r}]); c['dataset_name'] = {ds!r}
init_test_datasets(c, 'akt', 64)
print('WARM_DONE', {ds!r}, flush=True)
"""
if A.warm:
    for ds in A.datasets.split(","):
        with open(OUT / f"warm_{ds}.log", "a", encoding="utf8") as fh:
            rc = subprocess.run([PY, "-I", "-X", "utf8", "-c", WARM.format(repo=str(repo), ds=ds)], cwd=ex, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        print(f"warm {ds}: rc {rc}", flush=True)

jobs = [(d, m, int(f)) for d in A.datasets.split(",") for m in A.models.split(",") for f in A.folds.split(",") if (d, m, int(f)) not in done]
print(f"{len(jobs)} runs to do ({len(done)} already done)", flush=True)
with ThreadPoolExecutor(A.parallel) as pool:
    for r in pool.map(one, jobs):
        with open(RES, "a", encoding="utf8") as fh:
            fh.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
print("BASELINES_DONE", flush=True)
