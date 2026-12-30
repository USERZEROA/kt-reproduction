"""This study, G5 erratum ERR-G5-11 (fourth revision; coordinator decision 1 of 2026-12-13, about 10:35 EST): the content
record of the 30 first-run QIKT keys of table D, recomputed on an NVIDIA RTX A5000, the card type on which the 12
producer tasks 0045_p2r2_g5pred_* wrote the vectors (first route of ERR-G5-10 item 8).

This file does not re-implement the record.  It checks the MD5 of p2_g5_content_record.py (ERR-G5-10, 7691c83f...,
unchanged), imports it and calls its main() with exactly two differences:
  * device: the run must see one CUDA device named 'NVIDIA RTX A5000'.  pyKT's init_model and evaluate_model then put
    the model and the batches on 'cuda' by their own module-level rule, as in the producer runs (p2_rescore_pred.py,
    99ec20dc...).  The inner script writes the constant device 'cpu' into its record; this wrapper replaces that one
    bookkeeping field with 'cuda' and adds the card, the driver, the torch / CUDA / cuDNN versions and the TF32 and
    cuDNN flags.  Torch defaults: the producer runs set no backend flag (p2_rescore_pred.py sets none; pyKT's set_seed,
    which sets cudnn.deterministic / benchmark, is called only by training).  This run refuses unless every flag still
    has torch's default and none of the environment overrides listed in ENV_OVERRIDES is set.
  * keys: the 30 QIKT keys (3 datasets x folds 0-4 x seeds 1, 2), passed with the inner --keys option.
Everything else is the inner script's: the digest rules (struct_sha256; q_sha256 of floor(p x 256) outside the
positions within 2e-5 of a cell edge, followed by those indices; the inner defaults p_grid 256, p_margin 2e-5), the NaN
stand-ins for sklearn's metrics inside pyKT's evaluate(), the private temporary prediction text deleted at once, and the
per-key entries, which are copied verbatim.  No AUC, accuracy or prediction value is computed, printed or written.
Added here:
  * refuses if --out exists (exit 2) before anything else is opened;
  * the MD5 of this file and of the fixture must equal the latest G5-CONTENT-RECORD-A5000 entry of the stamped erratum
    copy (--erratum; CR or LF line ends); none, or two at the latest stamp -> refused (exit 4);
  * an audit hook refuses every open / listdir / scandir under p2_results/rescore_r2/g5_que while the record runs;
  * access-ledger lines content_record_a5000_start and content_record_a5000_end (the inner script writes none here).
python -I study/p2_g5_content_record_a5000.py --kit . --out p2_results/g5_content_record_a5000/content_record.json \
       --erratum ours/prereg/<stamped copy> [--fixture study/tests_1e/test_p2_g5_content_record_a5000.py] \
       [--access_ledger logs/p2_access_ledger.tsv] [--check_only]
Exit codes: 0 recorded; 1 the inner script reported a per-key problem (record written, problems listed); 2 the output
exists; 4 a digest or the erratum entry refused; 5 the device, a torch flag or an environment override refused.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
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
REC_FILE = HERE / "p2_g5_content_record.py"
REC_MD5 = "7691c83f43ba4d6706ada10b3e8f7288"          # p2_g5_content_record.py (ERR-G5-10)
FIXTURE = HERE / "tests_1e" / "test_p2_g5_content_record_a5000.py"
GPU_NAME = "NVIDIA RTX A5000"
SCAN = "p2_results/rescore_r2/g5_que"
DN_DS = ("assist2009", "nips_task34", "ednet")
QIKT_KEYS = [(ds, "qikt", f, s) for ds in DN_DS for f in range(5) for s in (1, 2)]
RX_ENTRY = re.compile(r"^G5-CONTENT-RECORD-A5000 \| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) [A-Z]{3} \| script (\S+) ([0-9a-f]{32}) "
                      r"\| fixture (\S+) ([0-9a-f]{32})\s*$")
# torch's defaults (torch 2.11.0+cu128, cuDNN 9.19); the producer runs changed none of them
DEFAULT_FLAGS = {"cudnn.allow_tf32": True, "cuda.matmul.allow_tf32": False, "cudnn.benchmark": False, "cudnn.deterministic": False,
                 "float32_matmul_precision": "highest", "deterministic_algorithms": False}
ENV_OVERRIDES = ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING")
_GUARD = {"on": False, "roots": (), "blocked": 0, "installed": False, "busy": False}


def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


def key_str(key):
    return "|".join(map(str, key))


def latest_entry(text, rx, label):
    """(match of the latest entry, problem or None).  Lines are stripped, so CRLF copies parse as LF copies."""
    ent = [m for m in (rx.match(line.strip()) for line in text.splitlines()) if m]
    if not ent:
        return None, f"the copy has no {label} entry"
    last = max(m.group(1) for m in ent)
    top = [m for m in ent if m.group(1) == last]
    if len(top) > 1:
        return None, f"{len(top)} {label} entries share the latest stamp {last}"
    return top[0], None


def check_entry(erratum, script, fixture):
    """(ok, info): this file and the fixture against the latest G5-CONTENT-RECORD-A5000 entry of the copy."""
    info = {"erratum": str(erratum), "script": str(script), "fixture": str(fixture)}
    for nm, p in (("erratum", erratum), ("script", script), ("fixture", fixture)):
        if not p or not Path(p).is_file():
            info["problem"] = f"{nm} file absent: {p}"
            return False, info
    m, prob = latest_entry(Path(erratum).read_text(encoding="utf-8", errors="replace"), RX_ENTRY, "G5-CONTENT-RECORD-A5000")
    if prob:
        info["problem"] = prob
        return False, info
    info.update(stamp=m.group(1), want_script=m.group(3), want_fixture=m.group(5), erratum_md5=md5_raw(erratum),
                script_md5=md5_raw(script), fixture_md5=md5_raw(fixture))
    bad = [n for n, g, w in (("script", info["script_md5"], m.group(3)), ("fixture", info["fixture_md5"], m.group(5))) if g != w]
    if bad:
        info["problem"] = f"{' and '.join(bad)} not the effective G5-CONTENT-RECORD-A5000 entry of {m.group(1)}"
        return False, info
    return True, info


def _attr(path):
    import torch  # noqa: F401
    try:
        return eval(path, {"torch": sys.modules["torch"]})
    except Exception as e:                                   # attribute absent in this torch build
        return f"absent ({type(e).__name__})"


def device_state():
    """(state, problem or None) of the visible CUDA device, the torch flags and the environment overrides."""
    import torch
    st = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
          "cuda_available": bool(torch.cuda.is_available()), "hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
          "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
    flags = {"cudnn.allow_tf32": torch.backends.cudnn.allow_tf32, "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
             "cudnn.benchmark": torch.backends.cudnn.benchmark, "cudnn.deterministic": torch.backends.cudnn.deterministic,
             "float32_matmul_precision": torch.get_float32_matmul_precision(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    st["flags"] = flags
    st["fp32_precision"] = {p: _attr(p) for p in ("torch.backends.fp32_precision", "torch.backends.cuda.matmul.fp32_precision",
                                                  "torch.backends.cudnn.fp32_precision", "torch.backends.cudnn.rnn.fp32_precision",
                                                  "torch.backends.cudnn.conv.fp32_precision")}
    st["env_overrides"] = {k: os.environ.get(k) for k in ENV_OVERRIDES}
    if not st["cuda_available"]:
        return st, "no CUDA device visible (this record runs on an NVIDIA RTX A5000 only)"
    st["device_count"] = torch.cuda.device_count()
    st["gpu_name"] = torch.cuda.get_device_name(0)
    st["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        st["nvidia_smi"] = q.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError) as e:
        st["nvidia_smi"] = f"unavailable ({type(e).__name__})"
    if st["device_count"] != 1:
        return st, f"{st['device_count']} CUDA devices visible; the record runs with exactly one"
    if st["gpu_name"] != GPU_NAME:
        return st, f"the visible device is {st['gpu_name']}, not {GPU_NAME}"
    if flags != DEFAULT_FLAGS:
        return st, f"torch flags {flags} differ from torch's defaults {DEFAULT_FLAGS} (the producer runs changed none)"
    if any(v is not None for v in st["env_overrides"].values()):
        return st, f"environment overrides set: { {k: v for k, v in st['env_overrides'].items() if v is not None} }"
    return st, None


def _guard(event, args):
    """Audit hook: while the record runs, nothing under g5_que may be opened or listed."""
    if not _GUARD["on"] or _GUARD["busy"] or event not in ("open", "os.listdir", "os.scandir") or not args:
        return
    a = args[0]
    if a is None or isinstance(a, int):
        return
    _GUARD["busy"] = True
    try:
        p = os.fsdecode(a)
        cands = {os.path.abspath(p), os.path.realpath(p)}
    except (TypeError, ValueError):
        cands = set()
    finally:
        _GUARD["busy"] = False
    if any(c == r or c.startswith(r + os.sep) for c in cands for r in _GUARD["roots"]):
        _GUARD["blocked"] += 1
        raise PermissionError(f"ERR-G5-11: {SCAN} may not be opened by the content record")


def guard(kit, on):
    if not _GUARD["installed"]:
        sys.addaudithook(_guard)
        _GUARD["installed"] = True
    root = Path(kit) / SCAN
    _GUARD["roots"] = tuple(sorted({os.path.abspath(root), os.path.realpath(root)}))
    _GUARD["on"] = bool(on)


def append_ledger(path, step, me, extra=""):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\tg5\t{step}\tp2_g5_content_record_a5000.py {me}\tjob {os.environ.get('SLURM_JOB_ID', '')}\t{extra}\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", required=True)
    ap.add_argument("--erratum", required=True, help="the stamped erratum copy with the G5-CONTENT-RECORD-A5000 entry")
    ap.add_argument("--fixture", default=str(FIXTURE)); ap.add_argument("--access_ledger", default="")
    ap.add_argument("--check_only", action="store_true", help="the refusal checks only; the kit is not opened")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    out = Path(A.out)
    if out.exists() or out.is_symlink():
        print(f"REFUSED: {A.out} exists (one record only; the coordinator decides); nothing opened", flush=True)
        return 2
    got = md5_raw(REC_FILE) if REC_FILE.is_file() else "missing"
    if got != REC_MD5:
        print(f"REFUSED: p2_g5_content_record.py MD5 {got} is not the registered {REC_MD5}; nothing opened", flush=True)
        return 4
    me = md5_raw(__file__)
    ok, info = check_entry(A.erratum, Path(__file__).resolve(), A.fixture)
    print(f"[g5 a5000] entry {'accepted' if ok else 'REFUSED'}: script {info.get('script_md5', '?')} fixture {info.get('fixture_md5', '?')}; "
          f"effective {info.get('stamp')}" + ("" if ok else f"; {info.get('problem')}"), flush=True)
    if not ok:
        return 4
    st, prob = device_state()
    print(f"[g5 a5000] device {st.get('gpu_name', 'none')}; torch {st['torch']} CUDA {st['torch_cuda']} cuDNN {st['cudnn']}; flags {st['flags']}; "
          f"fp32_precision {st['fp32_precision']}" + ("" if not prob else f"; REFUSED: {prob}"), flush=True)
    if prob:
        return 5
    if A.check_only:
        print("[g5 a5000] check_only: accepted; nothing opened in the kit", flush=True)
        return 0
    kit = Path(A.kit).resolve()
    led = Path(A.access_ledger) if A.access_ledger else None
    sys.path.insert(0, str(HERE))
    import p2_g5_content_record as REC
    if Path(REC.__file__).resolve() != REC_FILE.resolve() or md5_raw(REC.__file__) != REC_MD5:
        print("REFUSED: the imported p2_g5_content_record is not the checked file", flush=True)
        return 4
    if [k for k in REC.KEYS if k[1] == "qikt"] != QIKT_KEYS or REC.SCAN != SCAN:
        print("REFUSED: the inner script's key list or scan folder is not the one this wrapper expects", flush=True)
        return 4
    import torch
    append_ledger(led, "content_record_a5000_start", me, f"keys {len(QIKT_KEYS)} (QIKT); inner p2_g5_content_record.py {REC_MD5}; "
                                                         f"{st['gpu_name']} on {st['hostname']}; g5_que opened 0")
    tmpd = Path(tempfile.mkdtemp(prefix="g5rec_a5000_"))
    inner = tmpd / "inner_record.json"
    torch.cuda.reset_peak_memory_stats()
    blocked0 = _GUARD["blocked"]
    guard(kit, True)
    try:
        rc = REC.main(["--kit", str(kit), "--out", str(inner), "--keys", ",".join(key_str(k) for k in QIKT_KEYS)])
    finally:
        guard(kit, False)
    try:
        EM = sys.modules.get("pykt.models.evaluate_model")          # the modules (pykt.models re-exports functions of the same names)
        IM = sys.modules.get("pykt.models.init_model")
        used = {"pykt.models.evaluate_model.device": getattr(EM, "device", None), "pykt.models.init_model.device": getattr(IM, "device", None),
                "cuda_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated())}
        if not inner.is_file():
            append_ledger(led, "content_record_a5000_end", me, f"inner exit {rc}; no record written; g5_que opened 0")
            print(f"P2_G5_A5000_RECORD_DONE: inner script exit {rc}; no record written", flush=True)
            return rc or 4
        rec = json.load(open(inner, encoding="utf-8"))
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
    if used["pykt.models.evaluate_model.device"] != "cuda" or used["pykt.models.init_model.device"] != "cuda" or used["cuda_max_memory_allocated_bytes"] <= 0:
        append_ledger(led, "content_record_a5000_end", me, f"device check failed {used}; no record written; g5_que opened 0")
        print(f"REFUSED: the record did not run on the GPU ({used}); no record written", flush=True)
        return 5
    keys_seen = set(rec.get("keys", {})) | set(rec.get("problems", {}))
    if not keys_seen <= {key_str(k) for k in QIKT_KEYS} or rec.get("p_grid") != 256 or rec.get("p_margin") != 2e-5:
        append_ledger(led, "content_record_a5000_end", me, "inner record outside the 30 QIKT keys or other digest parameters; no record written; g5_que opened 0")
        print("REFUSED: the inner record has keys outside the 30 QIKT keys or other digest parameters; no record written", flush=True)
        return 4
    rec["source"] = ("independent checkpoint-to-output record of the 30 QIKT keys recomputed on an NVIDIA RTX A5000 "
                     "(G5 erratum ERR-G5-11; digest rules of ERR-G5-10)")
    rec["device"] = "cuda"
    rec.update({"inner_device_field": "the inner script writes the constant 'cpu'; replaced by 'cuda' (pyKT's device globals below)",
                "wrapper": "p2_g5_content_record_a5000.py", "wrapper_md5": me, "inner_script_md5": REC_MD5,
                "erratum_copy": str(A.erratum), "erratum_copy_md5": info["erratum_md5"], "entry_stamp": info["stamp"],
                "fixture": str(A.fixture), "fixture_md5": info["fixture_md5"], "key_subset": "the 30 QIKT keys (3 datasets x folds 0-4 x seeds 1, 2)",
                "gpu": {k: st.get(k) for k in ("gpu_name", "gpu_capability", "device_count", "nvidia_smi", "hostname", "slurm_job_id",
                                                "cuda_visible_devices", "omp_num_threads")},
                "torch_state": {k: st.get(k) for k in ("torch", "torch_cuda", "cudnn", "flags", "fp32_precision", "env_overrides")},
                "pykt_device": used, "g5_que_guard_blocked": _GUARD["blocked"] - blocked0})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False)
    om = md5_raw(out)
    n, np_ = len(rec.get("keys", {})), len(rec.get("problems", {}))
    append_ledger(led, "content_record_a5000_end", me, f"keys recorded {n}; problems {np_}; record md5 {om}; g5_que opened 0")
    print(f"P2_G5_A5000_RECORD_DONE: {n} keys recorded, {np_} problems; {A.out} md5 {om}", flush=True)
    return 0 if rc == 0 and not np_ else 1


if __name__ == "__main__":
    sys.exit(main())
