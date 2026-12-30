"""This study, addendum 1f, IR conference anchors (1F-IRA-2..4; jobs J10, J10b; smoke J11): one (dataset, arm, fold,
seed) run of the unchanged kt20_pykt_baselines.py (MD5 d899812e1ebf3d24cabfc2bc5b483b08, checked at start).

  python -I study/p2ir_run.py <dataset> <arm> <fold> <seed> <output root>          (cwd: ours/, as every wq task)
  python -I study/p2ir_run.py <dataset> <arm> <fold> <seed> <output root> --smoke [--smoke_epochs 2]

Arms (1F-IRA-2 table; emb_type approved by the coordinator 12-12, decision 1f-3):
  sparsekt_topk  pyKT sparsekt, the training script's defaults (emb_type qid_sparseattn, k_index 5)   default seed 42
  sparsekt_soft  sparsekt with --emb_type qid_accumulative_attn (soft threshold, sparse_ratio 0.8)       42
  sakt           sakt, defaults                                                                        42
  atdkt          atdkt with --emb_type qiddelxembhistranscembpredcurc (full model: both auxiliary tasks) 3407
  dkt            dkt, defaults                                                                         42
Run folder: <output root>/<arm>_s<seed>/ (kt20 --out). kt20 skips a (dataset, model, fold) that has a finished record
in its results.jsonl whatever the seed, so every (arm, seed) has its own folder; kt20 names the checkpoint folder
pykt-toolkit/examples/ckpt_kt20/<root name>_<arm>_s<seed>/<dataset>_<model>_f<fold>/. kt20 is called as
  kt20_pykt_baselines.py ../pykt-toolkit --datasets <ds> --models <model> --folds <fold> --parallel 1
                         --out <run folder> --train_args "--seed <seed>[ --emb_type <emb>]"
Logs (1F-0-3, 1E-0-4): kt20's stdout and stderr go to <run folder>/p2ir_<ds>_f<fold>.stdout (kt20 also writes its own
<ds>_<model>_f<fold>.log there). This wrapper prints one line, "P2IR_RC <rc> <status>", and nothing with a metric. It
then checks the run folder's results.jsonl itself (kt20 exits 0 even when a training failed): exactly one finished
record for the key (rc 0, testauc present, no error, not a smoke run, the same train_args) -> rc 0; none -> rc 3, or,
when the run-folder logs show a CUDA out-of-memory error, the line "OutOfMemoryError (in the run-folder log)" and rc 1
(the worker's OOM retry), or, when a process was killed (rc -9 / 137 / "Killed"), the line "Killed (in the run-folder
log)" and rc 137 (the worker's host-RAM retry); more than one -> rc 4 (duplicate records; the coordinator decides).
A marker <run folder>/p2ir_<ds>_<arm>_f<fold>_s<seed>.rc.json records the key, the return codes, the number of finished
records, the checkpoint folder, the emb_type and seed of its config.json against the arm's, the prediction files kept,
and the MD5s of kt20 and of this file; no metric.
AT-DKT device shim: pyKT 0.0.38 keeps AT-DKT's batch tensors on the CPU and hands them to ATDKT.forward unmoved, which
torch 2.11 refuses on a GPU; for AT-DKT only, kt20 (unchanged) is started by a small launcher that adds, to the training
and scoring processes kt20 starts, a shim moving the batch's tensors to the model's device at the entry of
ATDKT.forward (nothing else changes; see ATDKT_SHIM). The smoke uses the same shim.
Cache warming: before kt20 starts, the pyKT dataset caches the run needs (train and validation folds; the four test
files of wandb_predict) are built if missing, under an exclusive lock <output root>/.p2ir_locks/<ds>_<loader>.lock, so
two runs never write the same cache at once (kt20 --warm builds only the KTDataset caches; AT-DKT has its own
*_atdkt*.pkl files, none of which exist yet for AL2005 / BD2006 or for the NIPS34 training folds).
--smoke (J11; no test file is opened, nothing is scored): pyKT's training script alone (as kt20 calls it), num_epochs
capped at --smoke_epochs (as kt20 --max_epochs), run in a private copy of the pyKT layout under
<output root>/smoke/<arm>_s<seed>/kit/ whose data folder links the dataset's files (caches that do not exist yet are
written there, not into the shared data folder). It records, in <output root>/smoke/<arm>_s<seed>/smoke_<ds>_f<fold>.json:
the emb_type and seed of the saved config.json against the arm's; the attention branch sparseKT actually ran (first
call); AT-DKT's l1, l2, l3, start and whether both auxiliary losses were > 0 at the first step; peak GPU memory; seconds
per epoch (training plus validation). Prints one summary line without any AUC.
"""
import argparse
import fcntl
import hashlib
import json
import os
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
ARMS = {"sparsekt_topk": ("sparsekt", "", 42), "sparsekt_soft": ("sparsekt", "--emb_type qid_accumulative_attn", 42),
        "sakt": ("sakt", "", 42), "atdkt": ("atdkt", "--emb_type qiddelxembhistranscembpredcurc", 3407),
        "dkt": ("dkt", "", 42)}
EMB = {"sparsekt_topk": "qid_sparseattn", "sparsekt_soft": "qid_accumulative_attn", "sakt": "qid",
       "atdkt": "qiddelxembhistranscembpredcurc", "dkt": "qid"}
DATASETS = ("assist2015", "nips_task34", "algebra2005", "bridge2algebra2006")
# pyKT 0.0.38's AT-DKT keeps its batch tensors on the CPU (atdkt_dataloader imports torch.FloatTensor / LongTensor,
# unlike data_loader.py) and passes the batch to ATDKT.forward unmoved (train_model.model_forward, evaluate,
# evaluate_question), so on a GPU torch 2.11 stops with "index is on cpu, different from other tensors on cuda:0"
# (smoke 12-12). The shim moves the batch's tensors to the model's device at the entry of ATDKT.forward and changes nothing
# else; it is added only for AT-DKT, to the training and scoring processes kt20 starts (kt20 and pyKT files unchanged).
ATDKT_SHIM = ("import torch as _t, importlib as _il\n_A = _il.import_module('pykt.models.atdkt')\n_f0 = _A.ATDKT.forward\n"
              "def _fwd(self, dcur, *a, **k):\n    _d = next(self.parameters()).device\n"
              "    return _f0(self, {kk: (v.to(_d) if _t.is_tensor(v) else v) for kk, v in dcur.items()}, *a, **k)\n"
              "_A.ATDKT.forward = _fwd\n")
KT20_WITH_SHIM = r"""
import runpy, subprocess, sys
_run = subprocess.run
SHIM = {shim!r}
def run(args, *a, **k):
    if isinstance(args, list) and "-c" in args[:-1]:
        i = args.index("-c") + 1
        if isinstance(args[i], str) and "; sys.argv = " in args[i]:
            args = list(args); args[i] = args[i].replace("; sys.argv = ", "; exec(" + repr(SHIM) + "); sys.argv = ", 1)
    return _run(args, *a, **k)
subprocess.run = run
sys.argv = [{kt20!r}] + {args!r}
runpy.run_path({kt20!r}, run_name="__main__")
"""
OOM = re.compile(r"OutOfMemoryError|CUDA out of memory|CUDA error: out of memory")
KILLED = re.compile(r"(^|[^A-Za-z])Killed|rc -9\b|rc 137\b")


def md5(p):
    return _reg_md5(Path(p).read_bytes())


def norm(s):
    return " ".join(str(s or "").split())


def loader_of(model):
    return "atdkt" if model == "atdkt" else "kt"


def needed_caches(dc, dpath, fold, loader, with_test):
    """(file, folds, qtest, cache path) for every dataset object the run builds (pyKT's naming)."""
    suf = "_atdkt" if loader == "atdkt" else ""
    out = []
    allf = set(dc["folds"])
    for folds in (allf - {fold}, {fold}):
        fs = "_" + "_".join(str(x) for x in sorted(folds))
        out.append((dc["train_valid_file"], sorted(folds), False, dpath / (dc["train_valid_file"] + fs + suf + ".pkl")))
    if with_test:
        for key in ("test_file", "test_window_file"):
            out.append((dc[key], [-1], False, dpath / (dc[key] + "_-1" + suf + ".pkl")))
        if "test_question_file" in dc:
            for key in ("test_question_file", "test_question_window_file"):
                out.append((dc[key], [-1], True, dpath / (dc[key] + "_-1" + suf + "_qtest.pkl")))
    return out


WARM = r"""
import json, os, sys
sys.path.insert(0, {repo!r})
from pykt.datasets.data_loader import KTDataset
from pykt.datasets.atdkt_dataloader import ATDKTDataset
C = ATDKTDataset if {loader!r} == "atdkt" else KTDataset
dc = json.load(open("../configs/data_config.json"))[{ds!r}]
for fname, folds, qtest in {todo!r}:
    C(os.path.join(dc["dpath"], fname), dc["input_type"], set(folds), qtest)
    print("P2IR_WARM built", fname, folds, qtest, flush=True)
print("P2IR_WARM_DONE", flush=True)
"""


def warm(repo, examples, ds, dc, dpath, fold, loader, with_test, lockdir, log):
    """Build missing caches under an exclusive lock. Returns the subprocess rc (0 when nothing was missing)."""
    if all(c[3].exists() for c in needed_caches(dc, dpath, fold, loader, with_test)):
        return 0
    lockdir.mkdir(parents=True, exist_ok=True)
    with open(lockdir / f"{ds}_{loader}.lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            todo = [(f, fo, q) for f, fo, q, p in needed_caches(dc, dpath, fold, loader, with_test) if not p.exists()]
            if not todo:
                return 0
            with open(log, "a", encoding="utf8") as fh:
                fh.write(f"[p2ir_run {time.strftime('%Y-%m-%d %H:%M:%S')}] building {len(todo)} cache(s): {todo}\n"); fh.flush()
                return subprocess.run([sys.executable, "-I", "-X", "utf8", "-c",
                                       WARM.format(repo=str(repo), loader=loader, ds=ds, todo=todo)],
                                      cwd=examples, stdout=fh, stderr=subprocess.STDOUT).returncode
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def records(res_file, ds, model, fold, targs):
    out = []
    if res_file.exists():
        for line in open(res_file, encoding="utf8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("dataset") == ds and r.get("model") == model and r.get("fold") == fold and norm(r.get("train_args")) == norm(targs):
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


def config_check(ck, arm, seed):
    """emb_type and seed of the checkpoint's config.json (training settings only, no metric)."""
    try:
        cfg = json.load(open(Path(ck) / "config.json", encoding="utf8"))
        p = cfg.get("params", {})
        return {"config_emb_type": p.get("emb_type"), "config_seed": p.get("seed"),
                "emb_type_ok": p.get("emb_type") == EMB[arm], "seed_ok": p.get("seed") == seed}
    except (OSError, ValueError):
        return {"config_emb_type": None, "config_seed": None, "emb_type_ok": False, "seed_ok": False}


def formal(A, model, targs):
    run = Path(A.out_root).resolve() / f"{A.arm}_s{A.seed}"
    run.mkdir(parents=True, exist_ok=True)
    repo = KIT / "pykt-toolkit"; ex = repo / "examples"
    stdout = run / f"p2ir_{A.dataset}_f{A.fold}.stdout"
    marker = run / f"p2ir_{A.dataset}_{A.arm}_f{A.fold}_s{A.seed}.rc.json"
    dc = json.load(open(repo / "configs" / "data_config.json", encoding="utf8"))[A.dataset]
    dpath = (ex / dc["dpath"]).resolve()
    info = {"dataset": A.dataset, "arm": A.arm, "model": model, "fold": A.fold, "seed": A.seed, "train_args": targs,
            "run_folder": str(run), "kt20_md5": md5(KT20), "wrapper": "p2ir_run.py", "wrapper_md5": md5(__file__),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    wrc = 0 if A.no_warm else warm(repo, ex, A.dataset, dc, dpath, A.fold, loader_of(model), True,
                                    Path(A.out_root).resolve() / ".p2ir_locks", stdout)
    info["warm_rc"] = wrc
    krc = None
    if wrc == 0:
        kargs = [str(repo), "--datasets", A.dataset, "--models", model, "--folds", str(A.fold), "--parallel", "1", "--out", str(run),
                 "--train_args", targs]
        cmd = [sys.executable, "-I", "-X", "utf8", str(KT20)] + kargs
        if model == "atdkt":                 # kt20 unchanged, run by a launcher that adds the device shim to its children
            cmd = [sys.executable, "-I", "-X", "utf8", "-c", KT20_WITH_SHIM.format(kt20=str(KT20), args=kargs, shim=ATDKT_SHIM)]
            info["atdkt_device_shim"] = True
        with open(stdout, "a", encoding="utf8") as fh:
            fh.write(f"[p2ir_run {time.strftime('%Y-%m-%d %H:%M:%S')}] {' '.join(cmd)}\n"); fh.flush()
            krc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    info["kt20_rc"] = krc
    recs = records(run / "results.jsonl", A.dataset, model, A.fold, targs)
    good = [r for r in recs if finished(r)]
    info["records_for_key"] = len(recs); info["finished_records"] = len(good)
    logs = [stdout, run / f"{A.dataset}_{model}_f{A.fold}.log"]
    if len(good) == 1:
        ck = good[0].get("ckpt")
        info.update(status="finished", ckpt=ck, **config_check(ck, A.arm, A.seed))
        info["prediction_files"] = sorted(p.name for p in Path(ck).glob("*_predictions.txt.gz")) if ck else []
        rc = 0
    elif len(good) > 1:
        info["status"] = "duplicate finished records (the coordinator decides)"; rc = 4
    elif grep_logs(logs, OOM):
        info["status"] = "CUDA out of memory"; rc = 1
    elif wrc in (-9, 137) or (krc in (-9, 137)) or any(str(r.get("error", "")).endswith(("-9", "137")) or r.get("rc") in (-9, 137) for r in recs) \
            or grep_logs(logs, KILLED):
        info["status"] = "killed (host memory?)"; rc = 137
    else:
        info["status"] = "no finished record" + (f" (cache build rc {wrc})" if wrc else ""); rc = 3
    info["rc"] = rc; info["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(info, open(marker, "w", encoding="utf8"), indent=1)
    if rc == 1:
        print("OutOfMemoryError (in the run-folder log)", flush=True)
    elif rc == 137:
        print("Killed (in the run-folder log)", flush=True)
    print(f"P2IR_RC {rc} {info['status']}", flush=True)
    return rc


SMOKE = r"""
import argparse, atexit, json, runpy, sys, time
sys.path[:0] = [{repo!r}, {ex!r}]
T0 = time.time()
REC = {{"epoch_end": [], "atdkt": None, "sparsekt_branch": None, "peak_gpu_mem_gb": None, "t0": T0}}
import importlib
import torch
TM = importlib.import_module("pykt.models.train_model")       # pykt.models.train_model as an attribute is the function
_ev = TM.evaluate
def _evaluate(*a, **k):
    out = _ev(*a, **k); REC["epoch_end"].append(time.time()); return out
TM.evaluate = _evaluate
_cl = TM.cal_loss
def _cal_loss(model, ys, *a, **k):
    if REC["atdkt"] is None and getattr(model, "model_name", "") == "atdkt":
        g = lambda x: float(x.detach()) if torch.is_tensor(x) else float(x)
        REC["atdkt"] = {{"emb_type": model.emb_type, "l1": getattr(model, "l1", None), "l2": getattr(model, "l2", None),
                         "l3": getattr(model, "l3", None), "start": getattr(model, "start", None),
                         "y2_positive": g(ys[1]) > 0 if len(ys) > 1 else None, "y3_positive": g(ys[2]) > 0 if len(ys) > 2 else None}}
    return _cl(model, ys, *a, **k)
TM.cal_loss = _cal_loss
SK = importlib.import_module("pykt.models.sparsekt")
_att = SK.attention
def _attention(*a, **k):
    if REC["sparsekt_branch"] is None:
        emb = a[7] if len(a) > 7 else k.get("emb_type", "qid")
        sr = k.get("sparse_ratio", a[8] if len(a) > 8 else 0.8); ki = k.get("k_index", a[9] if len(a) > 9 else 5)
        br = ("top-k (qid_sparseattn branch)" if emb.find("sparseattn") != -1 else
              "soft threshold (accumulative branch)" if (emb.find("accumulative") != -1 and sr < 1.0) else "dense")
        REC["sparsekt_branch"] = {{"emb_type": emb, "sparse_ratio": sr, "k_index": ki, "branch": br}}
    return _att(*a, **k)
SK.attention = _attention
def _dump():
    if torch.cuda.is_available():
        REC["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
    json.dump(REC, open({rec!r}, "w"), indent=1)
atexit.register(_dump)
_pa = argparse.ArgumentParser.parse_args
argparse.ArgumentParser.parse_args = lambda self, *x, **k: setattr(_ns := _pa(self, *x, **k), "num_epochs", {epochs}) or _ns
{shim}
sys.argv = {argv!r}
runpy.run_path({script!r}, run_name="__main__")
"""


def smoke(A, model, targs):
    root = Path(A.out_root).resolve() / "smoke" / f"{A.arm}_s{A.seed}"
    kit = root / "kit"; ex = kit / "examples"; ex.mkdir(parents=True, exist_ok=True)
    repo = KIT / "pykt-toolkit"
    if not (kit / "configs").exists():
        (kit / "configs").symlink_to(repo / "configs", target_is_directory=True)
    dc = json.load(open(repo / "configs" / "data_config.json", encoding="utf8"))[A.dataset]
    src = (repo / "examples" / dc["dpath"]).resolve()
    dd = (ex / dc["dpath"]).resolve(); dd.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.is_file() and not (dd / p.name).exists():
            (dd / p.name).symlink_to(p)
    log = root / f"smoke_{A.dataset}_f{A.fold}.log"
    recf = root / f"smoke_{A.dataset}_f{A.fold}.rec.json"
    out = {"dataset": A.dataset, "arm": A.arm, "model": model, "fold": A.fold, "seed": A.seed, "train_args": targs,
           "epochs": A.smoke_epochs, "kit": str(kit), "wrapper_md5": md5(__file__)}
    t0 = time.time()
    out["warm_rc"] = warm(repo, ex, A.dataset, dc, dd, A.fold, loader_of(model), False, root / ".locks", log)
    out["warm_seconds"] = round(time.time() - t0, 1)
    sd = f"smoke_ckpt/{A.dataset}_{model}_f{A.fold}"
    argv = [f"wandb_{model}_train.py", "--dataset_name", A.dataset, "--fold", str(A.fold), "--use_wandb", "0", "--add_uuid", "0",
            "--save_dir", sd] + targs.split()
    code = SMOKE.format(repo=str(repo), ex=str(repo / "examples"), rec=str(recf), epochs=A.smoke_epochs, argv=argv,
                        script=str(repo / "examples" / f"wandb_{model}_train.py"),
                        shim=f"exec({ATDKT_SHIM!r})" if model == "atdkt" else "")
    out["atdkt_device_shim"] = model == "atdkt"
    with open(log, "a", encoding="utf8") as fh:
        rc = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", code], cwd=ex, stdout=fh, stderr=subprocess.STDOUT).returncode
    out["train_rc"] = rc
    rec = json.load(open(recf, encoding="utf8")) if recf.exists() else {}
    ends = rec.get("epoch_end") or []
    out["seconds_per_epoch"] = [round(b - a, 1) for a, b in zip([rec.get("t0", t0)] + ends[:-1], ends)] if ends else None
    out["seconds_per_epoch_note"] = "first entry includes data loading and model construction"
    out["peak_gpu_mem_gb"] = rec.get("peak_gpu_mem_gb")
    out["atdkt_first_step"] = rec.get("atdkt"); out["sparsekt_attention"] = rec.get("sparsekt_branch")
    cks = sorted((p.parent for p in (ex / "smoke_ckpt").rglob("config.json")), key=lambda p: p.stat().st_mtime)
    out.update(config_check(cks[-1], A.arm, A.seed) if cks else {"emb_type_ok": False, "config_emb_type": None})
    if A.arm == "atdkt":
        x = out["atdkt_first_step"] or {}
        out["atdkt_both_aux_active"] = bool(x.get("y2_positive") and x.get("y3_positive") and (x.get("l2") or 0) > 0 and (x.get("l3") or 0) > 0)
    if A.arm.startswith("sparsekt"):
        b = (out["sparsekt_attention"] or {}).get("branch", "")
        out["sparsekt_branch_ok"] = b.startswith("top-k") if A.arm == "sparsekt_topk" else b.startswith("soft")
    json.dump(out, open(root / f"smoke_{A.dataset}_f{A.fold}.json", "w", encoding="utf8"), indent=1)
    ok = rc == 0 and out.get("emb_type_ok") and out.get("atdkt_both_aux_active", True) and out.get("sparsekt_branch_ok", True)
    print(f"P2IR_SMOKE {A.arm} {A.dataset} f{A.fold} s{A.seed}: train rc {rc}, emb_type {out.get('config_emb_type')} "
          f"(ok {out.get('emb_type_ok')}), peak GPU {out['peak_gpu_mem_gb']} GB, s/epoch {out['seconds_per_epoch']}"
          + (f", AT-DKT both auxiliary losses active {out['atdkt_both_aux_active']}" if "atdkt_both_aux_active" in out else "")
          + (f", attention branch {(out['sparsekt_attention'] or {}).get('branch')}" if "sparsekt_branch_ok" in out else "")
          + f" -> {'SMOKE_OK' if ok else 'SMOKE_PROBLEM'}", flush=True)
    return 0 if ok else 5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=DATASETS); ap.add_argument("arm", choices=sorted(ARMS))
    ap.add_argument("fold", type=int, choices=range(5)); ap.add_argument("seed", type=int); ap.add_argument("out_root")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--smoke_epochs", type=int, default=2)
    ap.add_argument("--no_warm", action="store_true", help="skip the cache warming (tests only)")
    A = ap.parse_args(argv)
    if md5(KT20) != KT20_MD5:
        print(f"P2IR_RC 2 refused: {KT20.name} is not the registered file", flush=True)
        return 2
    model, extra, _ = ARMS[A.arm]
    targs = norm(f"--seed {A.seed} {extra}")
    return smoke(A, model, targs) if A.smoke else formal(A, model, targs)


if __name__ == "__main__":
    sys.exit(main())
