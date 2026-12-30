"""This study, addendum 1f, group RSD (why same-seed reruns of KeenKT on AS2015 differ; cross-check N2): run one training
command with or without a deterministic switch.

  python -I study/rsd_det_run.py [--deterministic] --record <json> [--log <file>] script <path.py> [args ...]
  python -I study/rsd_det_run.py [--deterministic] --record <json> [--log <file>] pykt <model> [training-script args ...]
--log: all output of the target (stdout and stderr, file-descriptor level) goes to <file>; the worker log then gets only
"RSD_RC <rc>" (and "OutOfMemoryError ..." for the worker's OOM retry), as 1E-0-4 asks of new tasks.

script: a Python training script (kt16d_keenkt.py, kt16d_s3.py, ...) with its arguments, cwd as given (ours/ for wq).
pykt:   pyKT's examples/wandb_<model>_train.py with the given arguments, exactly as kt20_pykt_baselines.py runs it
        (cwd pykt-toolkit/examples, sys.path = repo, examples; training only, nothing is scored).
Switch off: the record file is written, then this process is replaced (os.execv) by the plain command: for script,
  "python -I -X utf8 <path.py> args"; for pykt, kt20's own "-c" launcher string. Nothing else differs.
Switch on (--deterministic): CUBLAS_WORKSPACE_CONFIG=:4096:8, torch.use_deterministic_algorithms(True, warn_only=True),
  torch.backends.cudnn.deterministic = True, torch.backends.cudnn.benchmark = False, then the target runs in this
  process (runpy). The scripts' own fixed seeds are unchanged. pyKT's wandb_train sets CUBLAS_WORKSPACE_CONFIG=:4096:2 at
  import: it is imported first and the variable set back to :4096:8, and its set_seed is wrapped so that the variable is
  :4096:8 again after the call (before the first cuBLAS call of training). Every warning is counted by message (the
  "does not have a deterministic implementation" warnings name the operations); the GPU name, torch version, the
  variable's value at the end and the return code go to the record file (JSON). No metric is printed by this wrapper.
"""
import json
import os
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
REPO = KIT / "pykt-toolkit"
EX = REPO / "examples"


def kt20_code(script, argv):
    """The launcher string kt20_pykt_baselines.run_script builds (without the --max_epochs injection)."""
    return (f"import sys, runpy; sys.path[:0] = [{str(REPO)!r}, {str(EX)!r}]; sys.argv = {[script] + argv!r}; "
            f"runpy.run_path({script!r}, run_name='__main__')")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    det = False
    if argv and argv[0] == "--deterministic":
        det = True; argv = argv[1:]
    if len(argv) < 4 or argv[0] != "--record":
        print(__doc__); return 2
    record = Path(argv[1]).resolve(); argv = argv[2:]
    log = None
    if argv and argv[0] == "--log":
        log = Path(argv[1]).resolve(); argv = argv[2:]
    if len(argv) < 2 or argv[0] not in ("script", "pykt"):
        print(__doc__); return 2
    kind, target, rest = argv[0], argv[1], argv[2:]
    record.parent.mkdir(parents=True, exist_ok=True)
    rec = {"wrapper": "rsd_det_run.py", "deterministic": det, "kind": kind, "target": target, "args": rest,
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "cwd": os.getcwd(), "log": str(log) if log else None}
    out_fd = os.dup(1)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout.flush(); sys.stderr.flush()
        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 1); os.dup2(fd, 2); os.close(fd)
    if not det:
        rec["mode"] = "plain command via os.execv"
        json.dump(rec, open(record, "w", encoding="utf-8"), indent=1)
        sys.stdout.flush(); sys.stderr.flush()
        if kind == "script":
            os.execv(sys.executable, [sys.executable, "-I", "-X", "utf8", target] + rest)
        os.chdir(EX)
        os.execv(sys.executable, [sys.executable, "-I", "-X", "utf8", "-c", kt20_code(f"wandb_{target.replace('+', '_plus')}_train.py", rest)])
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import warnings
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    rec["warnings"] = {}
    _show = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        k = f"{category.__name__}: {str(message)[:300]}"
        rec["warnings"][k] = rec["warnings"].get(k, 0) + 1
        _show(message, category, filename, lineno, file, line)
    warnings.showwarning = show
    warnings.simplefilter("always")
    rec.update(torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    rc = 0
    try:
        if kind == "script":
            sys.argv = [target] + rest
            runpy.run_path(target, run_name="__main__")
        else:
            script = f"wandb_{target.replace('+', '_plus')}_train.py"
            os.chdir(EX); sys.path[:0] = [str(REPO), str(EX)]
            import wandb_train                                     # sets CUBLAS_WORKSPACE_CONFIG=:4096:2 at import
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            _ss = wandb_train.set_seed

            def set_seed(s):
                _ss(s); os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
                torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
            wandb_train.set_seed = set_seed
            sys.argv = [script] + rest
            runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException as e:                                     # the traceback goes to the target's log
        import traceback
        traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"; rc = 1
    rec.update(rc=rc, ended=time.strftime("%Y-%m-%d %H:%M:%S"), cublas_env_at_end=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    json.dump(rec, open(record, "w", encoding="utf-8"), indent=1)
    sys.stdout.flush(); sys.stderr.flush()
    msg, err = "", rec.get("error") or ""
    if rc and ("out of memory" in err.lower() or "OutOfMemoryError" in err):
        msg += "OutOfMemoryError (in the run log)\n"
    os.write(out_fd, (msg + f"RSD_RC {rc}\n").encode())
    return rc


if __name__ == "__main__":
    sys.exit(main())
