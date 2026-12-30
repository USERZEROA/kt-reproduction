"""This study, addendum 1f, S3 (P2R3-S3; 1F-S3-1..4; job J12): KeenKT's released training loop vs kt16d on the
validation set. One launcher for the three kinds of S3 task, so that both sides run under the same switches:
CUBLAS_WORKSPACE_CONFIG=:4096:8 and torch.use_deterministic_algorithms(True, warn_only=True); every warning
(the "does not have a deterministic implementation" ones in particular) is recorded with its count.

  python -I study/keenkt_s3_official.py --side official --dataset assist2009 --out ../p2_results/keenkt_s3
  python -I study/keenkt_s3_official.py --side ours     --dataset assist2009 --out ../p2_results/keenkt_s3
  python -I study/keenkt_s3_official.py --side steps    --dataset assist2009 --out ../p2_results/keenkt_s3 [--steps 20]
  smoke only: --max_epochs N --train_batches N (official) / --max_epochs N --max_steps N (ours); --tag _smoke

--side official (1F-S3-1): the release's own launcher train/KeenKT-train.py (MD5 79dcbf0e...) is run with runpy from the
released code (default downloads_untrusted/ext/keenkt_full_911e4e46/KeenKT_Code, fetched by study/fetch_keenkt_full.sh;
the seven registered MD5s are checked and the run refuses otherwise), with --dataset_name <ds> --fold 0 and every
other default (seed 3407, lr 1e-4, batch 64, 200 epochs, patience 10, no wandb). The module wandb_train is replaced
by the patched copy study/wandb_train_p2s3.py (MD5 2f1c39859ec391634f7fb13b38a5f097; historical changes described below
against wandb_train.py 506a2613...): line 162 (train_model returns a dict, not eight values), line 168 (the file loaded
after training is the one train_model saved last, KEENKT_epoch<best>.pth; the released name <emb_type>_model.ckpt is
never written) and lines 175-176 (undefined names). The public copy also includes a licence notice. No test evaluation is added. The released
folder is only read: the run works in <run>/work/ (train/ is the working directory; configs/ links the release's
configs, data/ links pyKT's data folder, so both sides read the same pyKT pickle caches), no bytecode is written.
Recorded without changing the computation (hooks on the release's train_model, evaluate, torch.save and
KEENKT.load_state_dict): the full-precision validation AUC of every epoch; at every KEENKT_epoch<n>.pth save, a content
hash of the state being saved and the probabilities of the in-memory model on a fixed validation batch (the first 64
rows of the validation fold, positions smasks, eval mode); after the release loads the last saved file into a new
model, the same hash and probabilities (1F-S3-4 (c)); the initial state's hash (and the state itself, for --side
steps); the best epoch; the CUBLAS setting in force when training starts.
--side ours (1F-S3-2): study/kt16d_s3.py --preset released --lr 0.0001 --seed 3407 --fold 0 --variants original --no_test
--epochs 200 --patience 10 (its own hooks record the same quantities).
--side steps (1F-S3-4 (a)): the release builds its model and optimizer through its own main() (seed 3407); at the entry
of its train_model the initial state is saved, set_seed(3407) is called, the loader is cut to its first --steps batches
(unshuffled) and train_model runs one epoch: per-step loss (double) and the state after the last step are recorded.
Then kt16d_s3.py trains --steps steps from the release's initial state (--s3_init_state, after comparing the two
constructed states' hashes), after the same set_seed(3407) (--s3_reseed), on its own unshuffled loader. Compared:
per-step |loss difference| (criterion <= 1e-6) and the largest parameter difference after the last step (<= 1e-5).
Outputs: <out>/<side>_<dataset><tag>/ (run.log = all output of the run; s3_<side>.json; fixed-batch .npz). The worker
log gets one line "P2S3_RC <rc> <side> <dataset>" (plus "OutOfMemoryError ..." / "Killed ..." for the worker's retries).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import runpy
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
RELEASE_DEFAULT = KIT / "downloads_untrusted" / "ext" / "keenkt_full_911e4e46" / "KeenKT_Code"
REL_MD5 = {"train/KeenKT-train.py": "79dcbf0e90cef3d00ce2508086ca8a47", "train/wandb_train.py": "506a261348cc00703136c00e932474ac",
           "models/train_model.py": "5cc067cdb630ce6fd499ce6bdacfd0c4", "datasets/init_dataset.py": "b246d882cf8365f596488dda36618275",
           "datasets/KeenKT_dataloader.py": "a55f992b5fc820bfe8a4e2206d66a4de", "models/evaluate_model.py": "5221fa99184b3333ecca5ce52b67ea20",
           "models/KeenKT.py": "40629d594f337acb7190a9f598c57603", "configs/data_config.json": "68df9cd57a6680159a60621b3db4b39d"}
PATCHED = HERE / "wandb_train_p2s3.py"
PATCHED_MD5 = "2f1c39859ec391634f7fb13b38a5f097"
OOM = re.compile(r"OutOfMemoryError|CUDA out of memory|CUDA error: out of memory")
KILLED = re.compile(r"(^|[^A-Za-z])Killed")


def md5(p):
    return _reg_md5(Path(p).read_bytes())


# ------------------------------------------------------------------------------------------------ child helpers
def det_setup(rec):
    """Same switches on both sides; every warning is counted (and printed into run.log)."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import warnings
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    rec["warnings"] = {}
    _show = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        k = f"{category.__name__}: {str(message)[:300]}"
        rec["warnings"][k] = rec["warnings"].get(k, 0) + 1
        _show(message, category, filename, lineno, file, line)
    warnings.showwarning = show
    warnings.simplefilter("always")
    rec["torch"] = torch.__version__
    rec["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    rec["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
    return torch


def state_hash(sd):
    import torch
    hs = hashlib.sha256()
    for name in sorted(sd):
        t = sd[name].detach().cpu()
        hs.update(name.encode()); hs.update(str(t.dtype).encode()); hs.update(str(tuple(t.shape)).encode())
        hs.update(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return hs.hexdigest()


def release_child(A, run, rec, mode):
    """mode: 'official' (full run) or 'steps' (official half of the step fixture)."""
    torch = det_setup(rec)
    import numpy as np
    rel = Path(A.release).resolve()
    bad = {f: md5(rel / f) for f in REL_MD5 if not (rel / f).exists() or md5(rel / f) != REL_MD5[f]}
    if bad or md5(PATCHED) != PATCHED_MD5:
        raise SystemExit(f"refused: release files {bad} / patched copy MD5 {md5(PATCHED)}")
    rec["release_dir"] = str(rel); rec["release_md5"] = REL_MD5; rec["patched_copy_md5"] = PATCHED_MD5
    work = run / "work"; (work / "train").mkdir(parents=True, exist_ok=True)
    for name, target in (("configs", rel / "configs"), ("data", KIT / "pykt-toolkit" / "data")):
        if not (work / name).exists():
            (work / name).symlink_to(target, target_is_directory=True)
    os.chdir(work / "train")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(rel / "train"), str(rel)]
    spec = importlib.util.spec_from_file_location("wandb_train", PATCHED)
    wt = importlib.util.module_from_spec(spec); sys.modules["wandb_train"] = wt; spec.loader.exec_module(wt)
    import models.train_model as TMR
    from models.KeenKT import KEENKT
    from utils.utils import set_seed as rel_set_seed
    CAP, FIX = {}, {}
    rec.update(epochs=[], selected=[], handoff=None, steps=[])

    def fixed_probs(model):
        if "batch" not in FIX:
            ds = CAP["valid_loader"].dataset
            FIX["batch"] = torch.utils.data.default_collate([ds[i] for i in range(min(64, len(ds)))])
        was = model.training; model.eval(); dev = next(model.parameters()).device
        with torch.no_grad():
            d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in FIX["batch"].items()}
            y = model(d)[:, 1:]
            out = torch.masked_select(y, d["smasks"].bool()).double().cpu().numpy()
        if was:
            model.train()
        return out

    _tm, _ev, _save, _lsd, _mf = TMR.train_model, TMR.evaluate, torch.save, KEENKT.load_state_dict, TMR.model_forward

    def evaluate_hook(*a, **k):
        out = _ev(*a, **k)
        rec["epochs"].append({"epoch": len(rec["epochs"]) + 1, "valid_auc": float(out[0]), "valid_acc": float(out[1])})
        return out

    def save_hook(obj, f, *a, **k):
        _save(obj, f, *a, **k)
        m = re.search(r"_epoch(\d+)\.pth$", str(f))
        if m and isinstance(obj, dict) and "model" in CAP:
            rec["selected"].append({"epoch": int(m.group(1)), "file": os.path.basename(str(f)), "state_hash": state_hash(obj)})
            FIX["selected_p"] = fixed_probs(CAP["model"])

    def lsd_hook(self, sd, *a, **k):
        out = _lsd(self, sd, *a, **k)
        if rec.get("training_done") and rec["handoff"] is None:
            hp = fixed_probs(self); FIX["handoff_p"] = hp
            last = rec["selected"][-1] if rec["selected"] else {}
            rec["handoff"] = {"selected_epoch": last.get("epoch"), "selected_state_hash": last.get("state_hash"),
                              "handoff_state_hash": state_hash(self.state_dict()), "n_fixed_positions": int(len(hp)),
                              "fixed_batch_max_abs_dp": float(np.max(np.abs(hp - FIX["selected_p"]))) if (len(hp) and "selected_p" in FIX) else None}
            rec["handoff"]["hash_equal"] = rec["handoff"]["selected_state_hash"] == rec["handoff"]["handoff_state_hash"]
        return out

    def mf_hook(model, data, *a, **k):
        out = _mf(model, data, *a, **k)
        if mode == "steps":
            loss = out[0] if isinstance(out, tuple) else out
            rec["steps"].append({"step": len(rec["steps"]) + 1, "loss": float(loss.detach())})
        return out

    def train_model_hook(model, train_loader, valid_loader, num_epochs, optimizer, ckpt_path, *a, **k):
        CAP["model"], CAP["valid_loader"] = model, valid_loader
        rec["init_state_hash"] = state_hash(model.state_dict())
        rec["n_train_rows"], rec["batch_size"], rec["num_epochs_release"] = len(train_loader.dataset), train_loader.batch_size, num_epochs
        rec["optimizer"] = {"type": type(optimizer).__name__, **{kk: vv for kk, vv in optimizer.param_groups[0].items() if kk != "params"}}
        if mode == "steps":
            _save({kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}, run / "official_init_state.pt")
            rel_set_seed(A.seed_steps)
            train_loader = [b for _, b in zip(range(A.steps), train_loader)]
            num_epochs = 1
            _step = optimizer.step

            def step_hook(*sa, **sk):
                r = _step(*sa, **sk)
                CAP["n_steps"] = CAP.get("n_steps", 0) + 1
                if CAP["n_steps"] == A.steps:
                    _save({kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}, run / "official_final_state.pt")
                return r
            optimizer.step = step_hook
        else:
            if A.max_epochs:
                num_epochs = A.max_epochs
            if A.train_batches:
                train_loader = [b for _, b in zip(range(A.train_batches), train_loader)]
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"          # the release's set_seed had set :16:8
        rec["cublas_at_train_start"] = os.environ["CUBLAS_WORKSPACE_CONFIG"]
        out = _tm(model, train_loader, valid_loader, num_epochs, optimizer, ckpt_path, *a, **k)
        rec["best_epoch"], rec["best_valid_auc"] = out.get("best_epoch"), out.get("valid_auc")
        rec["training_done"] = True
        return out

    TMR.train_model, TMR.evaluate, TMR.model_forward = train_model_hook, evaluate_hook, mf_hook
    torch.save = save_hook
    KEENKT.load_state_dict = lsd_hook
    sys.argv = ["KeenKT-train.py", "--dataset_name", A.dataset, "--fold", "0"]
    runpy.run_path(str(rel / "train" / "KeenKT-train.py"), run_name="__main__")
    torch.save = _save
    if FIX.get("selected_p") is not None:
        np.savez_compressed(run / "s3_official_fixedbatch.npz", **{k: v for k, v in FIX.items() if k != "batch" and v is not None})
    rec["work_files"] = sorted(str(p.relative_to(work)) for p in (work / "train").rglob("*") if p.is_file())


def ours_child(A, run, rec, steps_mode):
    det_setup(rec)
    argv = ["kt16d_s3.py", str(KIT / "pykt-toolkit"), str(KIT / "downloads_untrusted" / "ext"), "--preset", "released",
            "--dataset", A.dataset, "--fold", "0", "--seed", "3407", "--lr", "0.0001", "--variants", "original", "--no_test",
            "--patience", "10", "--out", str(run), "--tag", "_s3" + A.tag]
    if steps_mode:
        argv += ["--epochs", "1", "--max_steps", str(A.steps), "--s3_init_state", str(run / "official_init_state.pt"),
                 "--s3_reseed", str(A.seed_steps), "--s3_step_log", str(run / "ours_steps.json")]
    else:
        argv += ["--epochs", str(A.max_epochs or 200)] + (["--max_steps", str(A.max_steps)] if A.max_steps else [])
    rec["argv"] = argv
    sys.argv = argv
    runpy.run_path(str(HERE / "kt16d_s3.py"), run_name="__main__")


def compare_steps(run, rec):
    import numpy as np
    import torch
    off = json.load(open(run / "s3_steps_official.json", encoding="utf-8"))
    ours = json.load(open(run / "ours_steps.json", encoding="utf-8"))
    lo = [s["loss"] for s in off["steps"]]
    lu = [s["loss"] for s in (ours["steps"].get("original") or [])]
    n = min(len(lo), len(lu))
    d = [abs(a - b) for a, b in zip(lo[:n], lu[:n])]
    so = torch.load(run / "official_final_state.pt", map_location="cpu")
    su = torch.load(run / "ours_steps.json.final_state.pt", map_location="cpu")
    keys_equal = sorted(so) == sorted(su)
    pmax = max((float((so[k].double() - su[k].double()).abs().max()) for k in so if k in su and so[k].numel()), default=None)
    first_bad = next((i + 1 for i, x in enumerate(d) if x > 1e-6), None)
    rec["compare"] = {"steps_official": len(lo), "steps_ours": len(lu), "loss_abs_diff": d, "loss_abs_diff_max": max(d) if d else None,
                      "first_step_loss_diff_gt_1e-6": first_bad, "param_max_abs_diff_after_last_step": pmax, "state_keys_equal": keys_equal,
                      "init_hash_official": off.get("init_state_hash"), "init_hash_ours_constructed": ours.get("init_state_hash"),
                      "init_hash_ours_used": ours.get("init_state_hash_used"),
                      "constructed_init_states_equal": off.get("init_state_hash") == ours.get("init_state_hash"),
                      "ours_started_from_the_official_state": off.get("init_state_hash") == ours.get("init_state_hash_used")}
    c = rec["compare"]
    c["criterion_a"] = bool(n == rec["steps_requested"] and len(lo) == len(lu) and keys_equal and c["ours_started_from_the_official_state"]
                            and c["loss_abs_diff_max"] is not None and c["loss_abs_diff_max"] <= 1e-6 and pmax is not None and pmax <= 1e-5)


def child(A):
    run = Path(A.run).resolve()
    rec = {"side": A.side, "dataset": A.dataset, "script_md5": md5(__file__), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "kt16d_s3_md5": md5(HERE / "kt16d_s3.py")}
    name = {"official": "s3_official.json", "ours": "s3_ours.json", "steps_official": "s3_steps_official.json",
            "steps_ours": "s3_steps_ours.json"}[A.side]
    try:
        if A.side in ("official", "steps_official"):
            release_child(A, run, rec, "official" if A.side == "official" else "steps")
        else:
            ours_child(A, run, rec, A.side == "steps_ours")
        rec["status"] = "done"
    finally:
        rec["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(rec, open(run / name, "w", encoding="utf-8"), indent=1, default=str)


# ------------------------------------------------------------------------------------------------ parent
def spawn(A, run, side):
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), "--_child", "--run", str(run), "--side", side,
           "--dataset", A.dataset, "--release", A.release, "--steps", str(A.steps), "--seed_steps", str(A.seed_steps),
           "--max_epochs", str(A.max_epochs), "--train_batches", str(A.train_batches), "--max_steps", str(A.max_steps), "--tag", A.tag]
    with open(run / "run.log", "a", encoding="utf-8") as fh:
        fh.write(f"[keenkt_s3 {time.strftime('%Y-%m-%d %H:%M:%S')}] {' '.join(cmd)}\n"); fh.flush()
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(KIT / "ours")).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=["official", "ours", "steps", "steps_official", "steps_ours"])
    ap.add_argument("--dataset", required=True, choices=["assist2009", "assist2015"])
    ap.add_argument("--out", default=str(KIT / "p2_results" / "keenkt_s3")); ap.add_argument("--release", default=str(RELEASE_DEFAULT))
    ap.add_argument("--steps", type=int, default=20); ap.add_argument("--seed_steps", type=int, default=3407)
    ap.add_argument("--max_epochs", type=int, default=0, help="smoke only"); ap.add_argument("--train_batches", type=int, default=0, help="smoke only (official)")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke only (ours)"); ap.add_argument("--tag", default="")
    ap.add_argument("--_child", action="store_true"); ap.add_argument("--run", default="")
    A = ap.parse_args()
    if A._child:
        child(A); return 0
    if A.side not in ("official", "ours", "steps"):
        print("P2S3_RC 2 use --side official|ours|steps"); return 2
    run = Path(A.out).resolve() / f"{A.side}_{A.dataset}{A.tag}"
    run.mkdir(parents=True, exist_ok=True)
    if A.side == "steps":
        rc = spawn(A, run, "steps_official")
        if rc == 0:
            rc = spawn(A, run, "steps_ours")
        if rc == 0:
            rec = {"side": "steps", "dataset": A.dataset, "steps_requested": A.steps, "script_md5": md5(__file__)}
            try:
                compare_steps(run, rec); rec["status"] = "done"
            except Exception as e:                                   # reported in the JSON, not in the worker log
                rec["status"] = f"compare failed: {type(e).__name__}: {str(e)[:300]}"; rc = 6
            json.dump(rec, open(run / "s3_steps_compare.json", "w", encoding="utf-8"), indent=1, default=str)
    else:
        rc = spawn(A, run, A.side)
    logtxt = (run / "run.log").read_text(encoding="utf-8", errors="replace") if (run / "run.log").exists() else ""
    if rc != 0 and OOM.search(logtxt):
        print("OutOfMemoryError (in the run-folder log)", flush=True)
    elif rc != 0 and (rc in (-9, 137) or KILLED.search(logtxt)):
        print("Killed (in the run-folder log)", flush=True); rc = 137
    print(f"P2S3_RC {rc} {A.side} {A.dataset}{A.tag}", flush=True)
    return 0 if rc == 0 else (rc if rc > 0 else 1)


if __name__ == "__main__":
    sys.exit(main())
