"""This study, addendum 1f part 5 (KeenKT-vs-AKT retune, 1F-RT-*): one (dataset, fold, seed, lr) run of pyKT's AKT with its
default configuration except the learning rate, through the unchanged kt20_pykt_baselines.py (MD5
d899812e1ebf3d24cabfc2bc5b483b08, checked at start). Derived from study/p2ir_run.py (d8070a4782bfe777ee367dbee23e7699):
same logging and return-code rules, one model (akt), the lr as a grid factor, no cache warming (the AKT caches of
AS2009 / AS2015 exist from the registered AKT runs; kt20 and pyKT build any missing one as usual).

  python -I study/p2rt_akt_run.py <dataset> <fold> <seed> <lr> <output root>                     (cwd: ours/, as every wq task)
  python -I study/p2rt_akt_run.py <dataset> <fold> <seed> <lr> <output root> --smoke [--smoke_epochs 2]

Run folder: <output root>/rtakt_<dataset>_s<seed>_lr<lr>/ (kt20 --out). kt20 skips a (dataset, model, fold) that has a
finished record in its results.jsonl whatever the seed or lr, so every (dataset, seed, lr) has its own folder; kt20 names
the checkpoint folder pykt-toolkit/examples/ckpt_kt20/<root name>_rtakt_<dataset>_s<seed>_lr<lr>/<dataset>_akt_f<fold>/.
kt20 is called as
  kt20_pykt_baselines.py ../pykt-toolkit --datasets <ds> --models akt --folds <fold> --parallel 1 --out <run folder>
                         --train_args "--seed <seed> --learning_rate <lr>"
Every other setting is the default of pyKT's wandb_akt_train.py (d_model 256, d_ff 512, n_blocks 4, dropout 0.2, 8 heads,
emb_type qid; batch 64; Adam; 200 epochs, early stopping on validation AUC) - the configuration of the registered AKT arm
(addendum 1c R2-AKT-1), whose lr is the script default 1e-4.
Logs (1F-0-3, 1E-0-4): kt20's stdout and stderr go to <run folder>/p2rt_<ds>_f<fold>.stdout (kt20 also writes its own
<ds>_akt_f<fold>.log there). This wrapper prints one line, "P2RT_RC <rc> <status>", and nothing with a metric. It then
checks the run folder's results.jsonl (kt20 exits 0 even when a training failed): exactly one finished record for the
key (rc 0, testauc present, no error, not a smoke run, the same train_args) -> rc 0; none -> rc 3, or, when the
run-folder logs show a CUDA out-of-memory error, rc 1 (the worker's OOM retry), or, when a process was killed, rc 137
(the worker's host-RAM retry); more than one -> rc 4 (duplicate records; the coordinator decides). A marker
<run folder>/p2rt_<ds>_f<fold>.rc.json records the key, the return codes, the number of finished records, the checkpoint
folder, the seed / learning_rate / model / emb_type of its config.json against the requested ones, and the MD5s of kt20
and of this file; no metric.
--smoke (no test file is opened, nothing is scored): pyKT's training script alone with the argv kt20 would pass, num_epochs
capped at --smoke_epochs (as kt20 --max_epochs), checkpoint folder ckpt_kt20/p2rt_smoke_<ds>_s<seed>_lr<lr>/. It records
in <output root>/smoke_<ds>_f<fold>_s<seed>_lr<lr>.json: seed, learning_rate, model and emb_type of the saved config.json
against the requested ones, peak GPU memory (torch.cuda.max_memory_allocated of the training process) and seconds per
epoch (training plus validation). The training script's own stdout (it prints validation AUCs) goes to the .stdout file
next to it and is not read by this wrapper. Prints one summary line without any AUC.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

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
KIT = HERE.parent
KT20 = KIT / "kt20_pykt_baselines.py"
KT20 = KT20 if KT20.exists() else HERE / KT20.name  # public layout: the trainer sits next to this script (study/); on the cluster it sat in the kit root
KT20_MD5 = "d899812e1ebf3d24cabfc2bc5b483b08"
DATASETS = ("assist2009", "assist2015")
OOM = re.compile(r"OutOfMemoryError|CUDA out of memory|CUDA error: out of memory")
KILLED = re.compile(r"^Killed\b|returned non-zero exit status -9|rc -9\b", re.M)


def md5(p):
    return _reg_md5(open(p, "rb").read())


def norm(ta):
    return " ".join(str(ta or "").split())


def train_args(seed, lr):
    return f"--seed {seed} --learning_rate {lr}"


def records(res_file, ds, fold, targs):
    out = []
    if res_file.exists():
        for line in open(res_file, encoding="utf8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("dataset") == ds and r.get("model") == "akt" and r.get("fold") == fold and norm(r.get("train_args")) == norm(targs):
                out.append(r)
    return out


def finished(r):
    return r.get("rc") == 0 and "testauc" in r and "error" not in r and not r.get("max_epochs")


def grep_logs(paths, rx):
    for p in paths:
        if Path(p).exists():
            with open(p, encoding="utf8", errors="replace") as fh:
                for line in fh:
                    if rx.search(line):
                        return True
    return False


def config_check(ck, seed, lr):
    """seed, learning_rate, model and emb_type of the checkpoint's config.json (training settings only, no metric)."""
    try:
        cfg = json.load(open(Path(ck) / "config.json", encoding="utf8"))
        p = cfg.get("params", {})
        got_lr = p.get("learning_rate")
        return {"config_seed": p.get("seed"), "config_learning_rate": got_lr, "config_model": p.get("model_name"),
                "config_emb_type": p.get("emb_type"), "seed_ok": p.get("seed") == seed,
                "lr_ok": got_lr is not None and abs(float(got_lr) - float(lr)) < 1e-12,
                "model_ok": p.get("model_name") == "akt" and p.get("emb_type") == "qid"}
    except (OSError, ValueError, TypeError):
        return {"config_seed": None, "config_learning_rate": None, "config_model": None, "config_emb_type": None,
                "seed_ok": False, "lr_ok": False, "model_ok": False}


def formal(A):
    targs = train_args(A.seed, A.lr)
    run = Path(A.out_root).resolve() / f"rtakt_{A.dataset}_s{A.seed}_lr{A.lr}"
    run.mkdir(parents=True, exist_ok=True)
    repo = KIT / "pykt-toolkit"
    stdout = run / f"p2rt_{A.dataset}_f{A.fold}.stdout"
    marker = run / f"p2rt_{A.dataset}_f{A.fold}.rc.json"
    info = {"dataset": A.dataset, "model": "akt", "fold": A.fold, "seed": A.seed, "lr": A.lr, "train_args": targs,
            "run_folder": str(run), "kt20_md5": md5(KT20), "wrapper": "p2rt_akt_run.py", "wrapper_md5": md5(__file__),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    kargs = [str(repo), "--datasets", A.dataset, "--models", "akt", "--folds", str(A.fold), "--parallel", "1", "--out", str(run),
             "--train_args", targs]
    cmd = [sys.executable, "-I", "-X", "utf8", str(KT20)] + kargs
    with open(stdout, "a", encoding="utf8") as fh:
        fh.write(f"[p2rt_akt_run {time.strftime('%Y-%m-%d %H:%M:%S')}] {' '.join(cmd)}\n"); fh.flush()
        krc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    info["kt20_rc"] = krc
    recs = records(run / "results.jsonl", A.dataset, A.fold, targs)
    good = [r for r in recs if finished(r)]
    info["records_for_key"] = len(recs); info["finished_records"] = len(good)
    logs = [stdout, run / f"{A.dataset}_akt_f{A.fold}.log"]
    if len(good) == 1:
        ck = good[0].get("ckpt")
        cc = config_check(ck, A.seed, A.lr)
        info.update(status="finished", ckpt=ck, **cc)
        rc = 0
        if not (cc["seed_ok"] and cc["lr_ok"] and cc["model_ok"]):
            info["status"] = "finished, but config.json does not show the requested seed / lr / model (the coordinator decides)"; rc = 5
    elif len(good) > 1:
        info["status"] = "duplicate finished records (the coordinator decides)"; rc = 4
    elif grep_logs(logs, OOM):
        info["status"] = "CUDA out of memory"; rc = 1
    elif krc in (-9, 137) or any(r.get("rc") in (-9, 137) or str(r.get("error", "")).endswith(("-9", "137")) for r in recs) \
            or grep_logs(logs, KILLED):
        info["status"] = "killed (host memory?)"; rc = 137
    else:
        info["status"] = "no finished record"; rc = 3
    info["rc"] = rc; info["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(info, open(marker, "w", encoding="utf8"), indent=1)
    if rc == 1:
        print("OutOfMemoryError (in the run-folder log)", flush=True)
    elif rc == 137:
        print("Killed (in the run-folder log)", flush=True)
    print(f"P2RT_RC {rc} {info['status']}", flush=True)
    return rc


SMOKE = r"""
import argparse, atexit, json, runpy, sys, time
sys.path[:0] = [{repo!r}, {ex!r}]
import importlib
import torch
REC = {{"epoch_end": [], "peak_gpu_mem_gb": None, "t0": time.time()}}
TM = importlib.import_module("pykt.models.train_model")
_ev = TM.evaluate
def _evaluate(*a, **k):
    out = _ev(*a, **k); REC["epoch_end"].append(time.time()); return out
TM.evaluate = _evaluate
def _dump():
    if torch.cuda.is_available():
        REC["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
    json.dump(REC, open({rec!r}, "w"))
atexit.register(_dump)
_pa = argparse.ArgumentParser.parse_args
argparse.ArgumentParser.parse_args = lambda self, *x, **k: setattr(_ns := _pa(self, *x, **k), 'num_epochs', {ne}) or _ns
sys.argv = {argv!r}
runpy.run_path("wandb_akt_train.py", run_name="__main__")
"""


def smoke(A):
    root = Path(A.out_root).resolve(); root.mkdir(parents=True, exist_ok=True)
    repo = KIT / "pykt-toolkit"; ex = repo / "examples"
    stem = f"smoke_{A.dataset}_f{A.fold}_s{A.seed}_lr{A.lr}"
    rel = f"ckpt_kt20/p2rt_smoke_{A.dataset}_s{A.seed}_lr{A.lr}"
    argv = ["wandb_akt_train.py", "--dataset_name", A.dataset, "--fold", str(A.fold), "--use_wandb", "0", "--add_uuid", "0",
            "--save_dir", rel] + train_args(A.seed, A.lr).split()
    rec = root / f".{stem}.rec.json"
    code = SMOKE.format(repo=str(repo), ex=str(ex), rec=str(rec), ne=int(A.smoke_epochs), argv=argv)
    t0 = time.time()
    with open(root / f"{stem}.stdout", "w", encoding="utf8") as fh:
        rc = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", code], cwd=ex, stdout=fh, stderr=subprocess.STDOUT).returncode
    info = {"dataset": A.dataset, "fold": A.fold, "seed": A.seed, "lr": A.lr, "smoke_epochs": A.smoke_epochs, "rc": rc,
            "wall_seconds": round(time.time() - t0, 1), "wrapper_md5": md5(__file__), "test_file_opened": False}
    r = json.load(open(rec)) if rec.exists() else {}
    ends = r.get("epoch_end") or []
    info["peak_gpu_mem_gb"] = r.get("peak_gpu_mem_gb")
    info["epochs_done"] = len(ends)
    info["sec_per_epoch"] = [round(b - a, 1) for a, b in zip([r.get("t0")] + ends[:-1], ends)] if ends and r.get("t0") else []
    cks = sorted((ex / rel).rglob("config.json"))
    info.update(config_check(cks[-1].parent, A.seed, A.lr) if cks else {"config": "missing"})
    json.dump(info, open(root / f"{stem}.json", "w", encoding="utf8"), indent=1)
    ok = rc == 0 and info.get("seed_ok") and info.get("lr_ok") and info.get("model_ok") and len(ends) == A.smoke_epochs
    print(f"P2RT_SMOKE {'OK' if ok else 'FAIL'} {A.dataset} f{A.fold} s{A.seed} lr{A.lr}: rc {rc}, epochs {len(ends)}, "
          f"sec/epoch {info['sec_per_epoch']}, peak GPU {info['peak_gpu_mem_gb']} GB, config seed/lr/model ok "
          f"{info.get('seed_ok')}/{info.get('lr_ok')}/{info.get('model_ok')}", flush=True)
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=DATASETS); ap.add_argument("fold", type=int, choices=range(5))
    ap.add_argument("seed", type=int); ap.add_argument("lr"); ap.add_argument("out_root")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--smoke_epochs", type=int, default=2)
    A = ap.parse_args()
    if not re.fullmatch(r"[0-9.e-]+", A.lr) or not (0 < float(A.lr) < 1):
        print(f"P2RT_RC 2 bad lr {A.lr}", flush=True); return 2
    got = md5(KT20)
    if got != KT20_MD5:
        print(f"P2RT_RC 2 kt20_pykt_baselines.py has MD5 {got}, not {KT20_MD5}", flush=True); return 2
    return smoke(A) if A.smoke else formal(A)


if __name__ == "__main__":
    sys.exit(main())
