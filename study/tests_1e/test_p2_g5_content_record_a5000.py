"""Fixtures of G5 erratum ERR-G5-11 on synthetic data only; no real checkpoint, data file, record or result is opened.
Files under test: study/p2_g5_content_record_a5000.py (the A5000 record of the 30 QIKT keys, a wrapper of the unchanged
p2_g5_content_record.py) and study/p2_g5_content_merge.py (the merged --content_evidence file of the g5 reading).

GPU part (needs one NVIDIA RTX A5000; synthetic pyKT kit and checkpoints built by test_p2_g5_content_record.py's own
builders, the registered p2_rescore_pred.py writing the 60 'producer' vectors on this card, as the 0045 tasks did):
  G1  the wrapper records exactly the 30 QIKT keys (exit 0); entries hold only the record's digest, index and bookkeeping
      fields; the real sklearn metrics are never called; bookkeeping says cuda / NVIDIA RTX A5000 with torch's default
      flags, and pyKT's device globals were 'cuda' with GPU memory used
  G2  the wrapper opens and lists nothing under p2_results/rescore_r2/g5_que (audit hook); its guard refuses such an open
  G3  same device, same keys: the per-key entries equal those of p2_g5_content_record.py itself called with --keys
  G4  GPU and CPU (p2_g5_content_record.py in a process without CUDA) agree on every device-independent field of the 30
      QIKT keys (n, struct_sha256, rows_dropped, checkpoint, ckpt_model_md5, record_file, record_line)
  G5  the A5000 record accepts the 30 producer vectors written on the same card type; a 1e-7 shift still matches; a
      1e-3 shift, the DenoiseKT vector of the same fold and seed and one changed label do not
  G6  wrapper refusals on the GPU: a card other than the RTX A5000, a changed torch flag and a TF32 environment override
      (exit 5); the output exists (exit 2, file unchanged, no ledger line)
  G7  the merge of the CPU record and the A5000 record: 60 entries, and every one of the 60 producer vectors is accepted
      against the merged file (QIKT by the A5000 entries, DenoiseKT by the CPU entries)
CPU part (also alone with --cpu_part; synthetic table-D kit of test_p2_stats3g5d.py):
  E1  the wrapper's entry check: LF and CRLF copies accepted; a later entry with another digest, two entries at the
      latest stamp, no entry, a digest only in a table, a wrong fixture digest refused; a changed inner script (exit 4)
      and no visible CUDA device (exit 5) refused before the kit is opened
  M1  merge correctness: 60 keys, DenoiseKT from the CPU record, QIKT from the A5000 record, entries verbatim; the same
      inputs give the same bytes; the key map does not depend on the input order; LF; MD5 printed and in the ledger
  M2  merge refusals (exit 4, no file): two sources for a key, a repeated JSON key, a missing QIKT or DenoiseKT key, a
      key outside the 60, listed problems, an unpinned CPU record, a wrong device or card, a wrong wrapper digest, other
      digest parameters, other provenance, a wrong merge entry; output exists (exit 2)
  M3  the version 4 reader accepts the merged file (direct and through its registered --entry): exit 0, all nine
      comparisons 预测字节已核, table-D rows identical to the reading without evidence; a QIKT or a DenoiseKT vector
      moved by 0.01 -> exit 7; the CPU-only record whose QIKT entries do not fit -> exit 7 on exactly the 30 QIKT keys
  M4  the frozen entry P2STATS3G5d.sbatch passes CONTENT_EVIDENCE=<merged file> to the reader unchanged (its own lines run
      by bash); without it the default CPU record path is used
python -I study/tests_1e/test_p2_g5_content_record_a5000.py [--cpu_part] [--keep]
"""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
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

TE = Path(__file__).resolve().parent
P2 = TE.parent
WANT = {P2 / "p2_g5_content_record.py": "7691c83f43ba4d6706ada10b3e8f7288", TE / "test_p2_g5_content_record.py": "3bd14723bd003ff1f305cd4c445f52a7",
        P2 / "p2_stats3g5d.py": "c0f33499b7759a8861a398e89e3ca8d8", P2 / "test_p2_stats3g5d.py": "3b284728abb7a36e9d5e1070c87d3191",
        P2 / "p2_rescore_pred.py": "99ec20dc0e84dcf02481b8f4a54eac88", P2 / "P2STATS3G5d.sbatch": "0c475d6ab2d571567c099c68d16585da"}
for _f, _w in WANT.items():
    if _reg_md5(_f.read_bytes()) != _w:
        print(f"{_f.name} is not the registered file ({_w}): refusing to build fixtures from it", flush=True)
        sys.exit(4)
sys.path[:0] = [str(P2), str(TE)]
import p2_stats3 as S3  # noqa: E402
import p2_stats3g5d as G5  # noqa: E402
import p2_g5_content_record as REC  # noqa: E402
import p2_g5_content_record_a5000 as W  # noqa: E402
import p2_g5_content_merge as M  # noqa: E402
import test_p2_g5_content_record as OLD  # noqa: E402   (builders only; its main() is not run)
import test_p2_stats3g5d as T5D  # noqa: E402   (builders only; its main() is not run)

D = G5.SCAN
RES = []
OPENED = []
WATCH = {"on": False}
MD5 = {"W": W.md5_raw(W.__file__), "M": W.md5_raw(M.__file__), "FX": W.md5_raw(__file__), "REC": WANT[P2 / "p2_g5_content_record.py"],
       "RECFX": WANT[TE / "test_p2_g5_content_record.py"], "G5": WANT[P2 / "p2_stats3g5d.py"], "G5FX": WANT[P2 / "test_p2_stats3g5d.py"]}
QK = [W.key_str(k) for k in W.QIKT_KEYS]
DK = [W.key_str(k) for k in M.DN_KEYS]


def check(name, ok, info=""):
    RES.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def _hook(event, args):
    if WATCH["on"] and event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, os.PathLike)):
        OPENED.append(os.fsdecode(args[0]))


def key_of(k):
    return tuple(int(x) if i >= 2 else x for i, x in enumerate(k.split("|")))


def jl(p):
    return json.load(open(p, encoding="utf-8"))


def wjson(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)


def erratum(path, rec=(("2026-12-13 08:10", None, None),), a5k=(("2026-12-13 12:00", None, None),), mrg=(), extra="", crlf=False):
    """A synthetic stamped copy: version-table text plus dated entries (None = the real digest of the file named)."""
    lines = ["# synthetic G5 erratum copy (fixture)", "", extra, ""]
    for st, s, f in rec:
        lines.append(f"G5-CONTENT-RECORD | {st} EST | script study/p2_g5_content_record.py {s or MD5['REC']} | fixture study/tests_1e/test_p2_g5_content_record.py {f or MD5['RECFX']}")
    for st, s, f in a5k:
        lines.append(f"G5-CONTENT-RECORD-A5000 | {st} EST | script study/p2_g5_content_record_a5000.py {s or MD5['W']} | fixture study/tests_1e/test_p2_g5_content_record_a5000.py {f or MD5['FX']}")
    for st, s, f, cp, cm in mrg:
        lines.append(f"G5-CONTENT-MERGE | {st} EST | script study/p2_g5_content_merge.py {s or MD5['M']} | fixture study/tests_1e/test_p2_g5_content_record_a5000.py "
                     f"{f or MD5['FX']} | cpu_record {cp} {cm}")
    lines.append(f"G5-ACTIVE-COMBINATION | 2026-12-13 08:10 EST | reader study/p2_stats3g5d.py {MD5['G5']} | fixture study/test_p2_stats3g5d.py {MD5['G5FX']}")
    data = "\n".join(lines) + "\n"
    Path(path).write_bytes((data.replace("\n", "\r\n") if crlf else data).encode("utf-8"))
    return Path(path)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as so:
        rc = fn(*a, **k)
    return rc, so.getvalue()


def run_merge(kit, err, a5k, out, cpu=""):
    args = ["--kit", str(kit), "--erratum", str(err), "--fixture", str(Path(__file__).resolve()), "--a5000", str(a5k), "--out", str(out),
            "--access_ledger", str(Path(out).parent / "ledger.tsv")]
    return quiet(M.main, args + (["--cpu", str(cpu)] if cpu else []))


# ------------------------------------------------------------------------------------------------------------ GPU part
def gpu_part(tmp):
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != W.GPU_NAME:
        check("G0 the GPU part runs on an NVIDIA RTX A5000", False, f"visible: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA'}")
        return
    print(f"GPU part on {torch.cuda.get_device_name(0)} ({os.uname().nodename}); torch {torch.__version__} cuDNN {torch.backends.cudnn.version()}", flush=True)
    kit = tmp / "kit"
    t0 = time.time()
    quiet(OLD.build_kit, kit, {"assist2009": (40, 8, 2, 12), "nips_task34": (30, 6, 2, 10), "ednet": (50, 9, 3, 11)}, S3.DN_CFG)
    rcs = OLD.produce(kit, S3.DN_CFG)
    n_npz = len(list((kit / D).glob("*.npz")))
    print(f"synthetic pyKT kit and 60 producer vectors on the GPU: {round(time.time() - t0, 1)} s; producer exit codes {sorted(set(rcs))}; vectors {n_npz}", flush=True)
    err = erratum(tmp / "erratum_gpu.md")
    import sklearn.metrics as SKM
    real = {"n": 0}
    orig = (SKM.roc_auc_score, SKM.accuracy_score)

    def counted(f):
        def g(*a, **k):
            real["n"] += 1
            return f(*a, **k)
        return g
    SKM.roc_auc_score, SKM.accuracy_score = counted(orig[0]), counted(orig[1])
    out = tmp / "a5000" / "content_record.json"
    led = tmp / "ledger_a5000.tsv"
    OPENED.clear(); WATCH["on"] = True
    t1 = time.time()
    rc, so = quiet(W.main, ["--kit", str(kit), "--out", str(out), "--erratum", str(err), "--fixture", str(Path(__file__).resolve()), "--access_ledger", str(led)])
    WATCH["on"] = False
    SKM.roc_auc_score, SKM.accuracy_score = orig
    print(f"wrapper on the synthetic kit: {round(time.time() - t1, 1)} s for 30 keys", flush=True)
    rec = jl(out)
    names = " ".join(list(rec) + [k for v in rec["keys"].values() for k in v]).lower()
    floats = [x for v in rec["keys"].values() for k, x in v.items() if isinstance(x, float) and k != "p_margin"]
    steps = [x.split("\t")[2] for x in led.read_text(encoding="utf-8").splitlines()]
    ts = rec.get("torch_state", {})
    check("G1 30 QIKT keys exactly, exit 0, no problem; entries hold only the record's fields, no metric-like name, no float but the margin; "
          "real sklearn metrics called 0 times (stubs > 0); device cuda on NVIDIA RTX A5000 with torch's default flags; pyKT device globals "
          "cuda and GPU memory used; ledger start / end",
          rc == 0 and sorted(rec["keys"]) == sorted(QK) and not rec["problems"] and all(set(v) == M.ENTRY_FIELDS for v in rec["keys"].values())
          and "auc" not in names and "acc" not in names and not floats and real["n"] == 0 and rec["metric_stub_calls"] > 0 and rec["device"] == "cuda"
          and rec["gpu"]["gpu_name"] == W.GPU_NAME and ts.get("flags") == W.DEFAULT_FLAGS and rec["pykt_device"]["pykt.models.evaluate_model.device"] == "cuda"
          and rec["pykt_device"]["pykt.models.init_model.device"] == "cuda" and rec["pykt_device"]["cuda_max_memory_allocated_bytes"] > 0
          and rec["wrapper_md5"] == MD5["W"] and rec["script_md5"] == MD5["REC"] and steps == ["content_record_a5000_start", "content_record_a5000_end"],
          f"rc {rc}, keys {len(rec['keys'])}, real metric calls {real['n']}, steps {steps}; fp32_precision {ts.get('fp32_precision')}")
    scan = str((kit / D).resolve())
    touched = [p for p in OPENED if str(Path(p).resolve()).startswith(scan)]
    blocked = []
    W.guard(kit, True)
    for fn in (lambda: open(kit / D / "assist2009_qikt_f0_s1.npz", "rb"), lambda: os.listdir(kit / D)):
        try:
            fn()
            blocked.append(False)
        except PermissionError:
            blocked.append(True)
    W.guard(kit, False)
    check("G2 the wrapper run opens and lists nothing under p2_results/rescore_r2/g5_que (audit hook; record says 0 blocked); its guard refuses an "
          "open and a listing there while active", not touched and OPENED and rec["g5_que_guard_blocked"] == 0 and blocked == [True, True],
          f"touched {touched[:3]}, guard {blocked}")
    rc3, _ = quiet(REC.main, ["--kit", str(kit), "--out", str(tmp / "inner_gpu.json"), "--keys", ",".join(QK)])
    inner = jl(tmp / "inner_gpu.json")
    check("G3 same device, same keys: every per-key entry of the wrapper equals p2_g5_content_record.py called directly with --keys (30 keys)",
          rc3 == 0 and json.dumps(inner["keys"], sort_keys=True) == json.dumps(rec["keys"], sort_keys=True))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-I", "-X", "utf8", str(P2 / "p2_g5_content_record.py"), "--kit", str(kit), "--out", str(tmp / "cpu" / "content_record.json")],
                       capture_output=True, text=True, env=env)
    cpu = jl(tmp / "cpu" / "content_record.json")
    indep = ("n", "struct_sha256", "rows_dropped", "checkpoint", "ckpt_model_md5", "record_file", "record_line")
    same = all(cpu["keys"][k][f] == rec["keys"][k][f] for k in QK for f in indep)
    q_same = sum(cpu["keys"][k]["q_sha256"] == rec["keys"][k]["q_sha256"] for k in QK)
    check("G4 CPU (no CUDA visible) and A5000 agree on every device-independent field of the 30 QIKT keys; the CPU record has all 60 keys",
          p.returncode == 0 and len(cpu["keys"]) == 60 and cpu["device"] == "cpu" and same,
          f"synthetic information only: q_sha256 equal on {q_same}/30 QIKT keys")
    ok = {k: G5.quantized_check(kit / D / G5.frozen_name(key_of(k), "npz"), rec["keys"][k]) for k in QK}
    z = OLD.load(kit / D / "ednet_qikt_f3_s2.npz")
    ev = rec["keys"]["ednet|qikt|3|2"]
    res = {}
    for nm, dp in (("1e-7", 1e-7), ("1e-3", 1e-3)):
        zz = dict(z); zz["p"] = np.clip(z["p"] + dp, 0.0, 1.0)
        np.savez_compressed(tmp / f"g5_shift_{nm}.npz", **zz)
        res[nm] = G5.quantized_check(tmp / f"g5_shift_{nm}.npz", ev)
    zy = dict(z); zy["y"] = z["y"].copy(); zy["y"][0] = 1 - zy["y"][0]
    np.savez_compressed(tmp / "g5_label.npz", **zy)
    swap = G5.quantized_check(kit / D / "ednet_denoisekt_f3_s2.npz", ev)
    G5.CONTENT_READ.clear()
    check("G5 the A5000 record accepts all 30 producer vectors written on the same card type; 1e-7 shift matches; 1e-3 shift, the DenoiseKT vector "
          "of the same fold and seed, and one changed label do not",
          all(ok.values()) and len(ok) == 30 and res["1e-7"] and not res["1e-3"] and not swap and not G5.quantized_check(tmp / "g5_label.npz", ev),
          f"{sum(ok.values())}/30, {res}, swap {swap}")
    import torch as T
    real_name = T.cuda.get_device_name
    T.cuda.get_device_name = lambda *a, **k: "NVIDIA RTX A6000"
    rc_a, _ = quiet(W.main, ["--kit", str(kit), "--out", str(tmp / "x1.json"), "--erratum", str(err), "--fixture", str(Path(__file__).resolve()), "--check_only"])
    T.cuda.get_device_name = real_name
    T.backends.cudnn.benchmark = True
    rc_b, _ = quiet(W.main, ["--kit", str(kit), "--out", str(tmp / "x2.json"), "--erratum", str(err), "--fixture", str(Path(__file__).resolve()), "--check_only"])
    T.backends.cudnn.benchmark = False
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    rc_c, _ = quiet(W.main, ["--kit", str(kit), "--out", str(tmp / "x3.json"), "--erratum", str(err), "--fixture", str(Path(__file__).resolve()), "--check_only"])
    del os.environ["NVIDIA_TF32_OVERRIDE"]
    rc_ok, _ = quiet(W.main, ["--kit", str(kit), "--out", str(tmp / "x4.json"), "--erratum", str(err), "--fixture", str(Path(__file__).resolve()), "--check_only"])
    before = W.md5_raw(out)
    nled = len(led.read_text(encoding="utf-8").splitlines())
    rc_d, _ = quiet(W.main, ["--kit", str(kit), "--out", str(out), "--erratum", str(err), "--fixture", str(Path(__file__).resolve()), "--access_ledger", str(led)])
    check("G6 on the GPU: card other than RTX A5000 -> 5; cudnn.benchmark changed -> 5; NVIDIA_TF32_OVERRIDE set -> 5; restored -> 0 (check only); "
          "output exists -> 2, file unchanged, no ledger line",
          (rc_a, rc_b, rc_c, rc_ok, rc_d) == (5, 5, 5, 0, 2) and W.md5_raw(out) == before and len(led.read_text(encoding="utf-8").splitlines()) == nled
          and not any((tmp / f"x{i}.json").exists() for i in range(1, 5)), f"{(rc_a, rc_b, rc_c, rc_ok, rc_d)}")
    cpu_rel = "cpu/content_record.json"
    err7 = erratum(tmp / "erratum_g7.md", mrg=(("2026-12-13 12:00", None, None, cpu_rel, W.md5_raw(tmp / cpu_rel)),))
    rc7, so7 = run_merge(tmp, err7, out, tmp / "merged" / "content_record_merged.json")
    mg = jl(tmp / "merged" / "content_record_merged.json") if rc7 == 0 else {"keys": {}}
    acc = {k: G5.quantized_check(kit / D / G5.frozen_name(key_of(k), "npz"), v) for k, v in mg["keys"].items()}
    G5.CONTENT_READ.clear()
    check("G7 merge of the CPU record and the A5000 record: exit 0, 60 entries; all 60 producer vectors accepted against the merged file "
          "(QIKT by the A5000 entries, DenoiseKT by the CPU entries)",
          rc7 == 0 and len(acc) == 60 and all(acc.values()) and all(mg["keys"][k] == rec["keys"][k] for k in QK)
          and all(mg["keys"][k] == cpu["keys"][k] for k in DK), f"rc {rc7}, accepted {sum(acc.values())}/60; {so7.strip()[-200:]}")


# ------------------------------------------------------------------------------------------------------------ CPU part
def mimic(base, tmp):
    """A CPU record (60 keys) and an A5000 record (30 QIKT keys) in the scripts' formats, from the stored vectors.  The CPU
    record's QIKT entries are made from vectors moved by 0.01 (at least two 1/256 cells), so a merge that used them would not fit."""
    cpu_k, a5k_k = {}, {}
    for i, key in enumerate(G5.KEYS):
        k = W.key_str(key)
        npz = base / D / G5.frozen_name(key, "npz")
        prov = {"rows_dropped": 0, "checkpoint": f"/synthetic/ckpts/{k.replace('|', '_')}", "ckpt_model_md5": hashlib.md5(k.encode()).hexdigest(),
                "record_file": "/synthetic/results_seed/results.jsonl", "record_line": i}
        e = dict(G5.quantized_record(npz), **prov)
        if key[1] == "qikt":
            a5k_k[k] = e
            z = T5D.load_npz(npz); z["p"] = np.clip(z["p"] + 1e-2, 0.0, 1.0)
            T5D.save_npz(tmp / "mimic_shift.npz", z)
            cpu_k[k] = dict(G5.quantized_record(tmp / "mimic_shift.npz"), **prov)
        else:
            cpu_k[k] = e
    cpu = {"source": "synthetic CPU record", "script": "p2_g5_content_record.py", "script_md5": MD5["REC"], "p2_stats3_md5": REC.S3_MD5,
           "p_grid": 256, "p_margin": 2e-5, "device": "cpu", "metric_stub_calls": 1, "keys": cpu_k, "problems": {}, "seconds": {}}
    a5k = dict(cpu, source="synthetic A5000 record", device="cuda", keys=a5k_k, wrapper="p2_g5_content_record_a5000.py", wrapper_md5=MD5["W"],
               inner_script_md5=MD5["REC"], gpu={"gpu_name": W.GPU_NAME})
    return cpu, a5k


def cpu_part(tmp):
    # E1 ------------------------------------------------------------------------------------------------------------
    fx = Path(__file__).resolve()
    me = Path(W.__file__).resolve()
    cases = {
        "lf": erratum(tmp / "e_lf.md"),
        "crlf": erratum(tmp / "e_crlf.md", crlf=True),
        "later_other": erratum(tmp / "e_later.md", a5k=(("2026-12-13 12:00", None, None), ("2026-12-13 12:05", "0" * 32, None))),
        "same_stamp": erratum(tmp / "e_same.md", a5k=(("2026-12-13 12:00", None, None), ("2026-12-13 12:00", None, None))),
        "none": erratum(tmp / "e_none.md", a5k=()),
        "table_only": erratum(tmp / "e_table.md", a5k=(), extra=f"| study/p2_g5_content_record_a5000.py | {MD5['W']} |\n| fixture | {MD5['FX']} |"),
        "wrong_fixture": erratum(tmp / "e_fx.md", a5k=(("2026-12-13 12:00", None, MD5["RECFX"]),)),
    }
    got = {n: W.check_entry(p, me, fx)[0] for n, p in cases.items()}
    cp = tmp / "p2copy"
    (cp / "tests_1e").mkdir(parents=True)
    shutil.copy2(W.__file__, cp / "p2_g5_content_record_a5000.py")
    shutil.copy2(fx, cp / "tests_1e" / fx.name)
    src = (P2 / "p2_g5_content_record.py").read_bytes()
    (cp / "p2_g5_content_record.py").write_bytes(src.replace(b"this study, G5 erratum", b"this study, G5 erratun", 1))
    pa = subprocess.run([sys.executable, "-I", "-X", "utf8", str(cp / "p2_g5_content_record_a5000.py"), "--out", str(tmp / "y1.json"), "--erratum", str(cases["lf"]),
                         "--fixture", str(cp / "tests_1e" / fx.name), "--check_only"], capture_output=True, text=True)
    pb = subprocess.run([sys.executable, "-I", "-X", "utf8", str(me), "--out", str(tmp / "y2.json"), "--erratum", str(cases["lf"]), "--fixture", str(fx), "--check_only"],
                        capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    check("E1 wrapper entry: LF and CRLF copies accepted; later entry with another digest, two entries at the latest stamp, no entry, digests only in a "
          "table, wrong fixture digest refused; changed inner script -> exit 4; no visible CUDA device -> exit 5; nothing written",
          got == {"lf": True, "crlf": True, "later_other": False, "same_stamp": False, "none": False, "table_only": False, "wrong_fixture": False}
          and pa.returncode == 4 and "p2_g5_content_record.py MD5" in pa.stdout and pb.returncode == 5 and "no CUDA device" in pb.stdout
          and not (tmp / "y1.json").exists() and not (tmp / "y2.json").exists(), f"{got}; rc {pa.returncode}/{pb.returncode}")
    # M1 ------------------------------------------------------------------------------------------------------------
    base = T5D.make_kit(tmp / "kit_s3")
    cpu, a5k = mimic(base, tmp)
    G5.CONTENT_READ.clear()
    rd = tmp / "rec"
    wjson(rd / "cpu.json", cpu)
    wjson(rd / "a5k.json", a5k)
    cpu_md5 = W.md5_raw(rd / "cpu.json")
    good = erratum(tmp / "e_merge.md", mrg=(("2026-12-13 12:00", None, None, "rec/cpu.json", cpu_md5),))
    rc1, so1 = run_merge(tmp, good, rd / "a5k.json", tmp / "m1" / "merged.json")
    rc1b, _ = run_merge(tmp, good, rd / "a5k.json", tmp / "m1b" / "merged.json")
    a5r = dict(a5k, keys=dict(reversed(list(a5k["keys"].items()))))
    wjson(rd / "a5k_rev.json", a5r)
    rc1c, _ = run_merge(tmp, good, rd / "a5k_rev.json", tmp / "m1c" / "merged.json")
    mg = jl(tmp / "m1" / "merged.json") if rc1 == 0 else {}
    raw = (tmp / "m1" / "merged.json").read_bytes() if rc1 == 0 else b""
    md = W.md5_raw(tmp / "m1" / "merged.json") if rc1 == 0 else ""
    ledl = (tmp / "m1" / "ledger.tsv").read_text(encoding="utf-8") if rc1 == 0 else ""
    check("M1 merge: exit 0; 60 keys; DenoiseKT entries = CPU record, QIKT entries = A5000 record (verbatim); key_source right; the CPU record's 30 QIKT "
          "entries left out; same inputs -> same bytes; A5000 key order reversed -> same key map; LF only; MD5 printed and in the ledger",
          rc1 == 0 and rc1b == 0 and rc1c == 0 and sorted(mg["keys"]) == sorted(QK + DK) and all(mg["keys"][k] == a5k["keys"][k] for k in QK)
          and all(mg["keys"][k] == cpu["keys"][k] for k in DK) and all(mg["key_source"][k] == ("a5000" if k in QK else "cpu") for k in mg["keys"])
          and mg["left_out"] == {"cpu_record_qikt_entries": 30} and W.md5_raw(tmp / "m1b" / "merged.json") == md
          and json.dumps(jl(tmp / "m1c" / "merged.json")["keys"], sort_keys=True) == json.dumps(mg["keys"], sort_keys=True)
          and b"\r" not in raw and f"md5 {md}" in so1 and f"merged md5 {md}" in ledl and "\tcontent_merge\t" in ledl, f"rc {rc1}/{rc1b}/{rc1c}")
    # M2 ------------------------------------------------------------------------------------------------------------
    import copy as C
    ref_bytes = (rd / "cpu.json").read_bytes()

    def variant(name, cpu_obj=None, a5k_obj=None, a5k_text=None, cpu_bytes=None, err=None):
        d = tmp / f"m2_{name}"
        d.mkdir()
        if cpu_bytes is not None:
            (d / "cpu.json").write_bytes(cpu_bytes)
        else:
            wjson(d / "cpu.json", cpu_obj if cpu_obj is not None else cpu)
        if a5k_text is not None:
            (d / "a5k.json").write_text(a5k_text, encoding="utf-8")
        else:
            wjson(d / "a5k.json", a5k_obj if a5k_obj is not None else a5k)
        pin = W.md5_raw(d / "cpu.json") if name != "cpu_unpinned" else cpu_md5
        e = err or erratum(d / "e.md", mrg=(("2026-12-13 12:00", None, None, f"m2_{name}/cpu.json", pin),))
        rc, so = run_merge(tmp, e, d / "a5k.json", d / "out" / "merged.json")
        return rc, so, (d / "out" / "merged.json").exists()

    a_dn = C.deepcopy(a5k); a_dn["keys"][DK[0]] = cpu["keys"][DK[0]]
    txt = json.dumps(a5k, indent=1)
    dup_txt = txt.replace(f'"{QK[0]}": {{', f'"{QK[0]}": {json.dumps(a5k["keys"][QK[0]])},\n  "{QK[0]}": {{', 1)
    a_miss = C.deepcopy(a5k); del a_miss["keys"][QK[3]]
    c_miss = C.deepcopy(cpu); del c_miss["keys"][DK[5]]
    a_unk = C.deepcopy(a5k); a_unk["keys"]["ednet|qikt|5|1"] = a5k["keys"][QK[0]]
    a_prob = C.deepcopy(a5k); a_prob["problems"] = {QK[1]: "no finished record"}
    a_dev = dict(a5k, device="cpu")
    a_gpu = dict(a5k, gpu={"gpu_name": "NVIDIA RTX A6000"})
    a_wmd5 = dict(a5k, wrapper_md5="0" * 32)
    a_marg = C.deepcopy(a5k); a_marg["keys"][QK[2]]["p_margin"] = 1e-4
    a_prov = C.deepcopy(a5k); a_prov["keys"][QK[4]]["checkpoint"] = "/synthetic/ckpts/other"
    c_dev = dict(cpu, device="cuda")
    e_later = erratum(tmp / "e_m_later.md", mrg=(("2026-12-13 12:00", None, None, "rec/cpu.json", cpu_md5), ("2026-12-13 12:10", "1" * 32, None, "rec/cpu.json", cpu_md5)))
    e_same = erratum(tmp / "e_m_same.md", mrg=(("2026-12-13 12:00", None, None, "rec/cpu.json", cpu_md5), ("2026-12-13 12:00", None, None, "rec/cpu.json", cpu_md5)))
    runs = {
        "two_sources": variant("two_sources", a5k_obj=a_dn), "dup_json_key": variant("dup_json_key", a5k_text=dup_txt),
        "a5k_missing": variant("a5k_missing", a5k_obj=a_miss), "cpu_missing": variant("cpu_missing", cpu_obj=c_miss),
        "unknown_key": variant("unknown_key", a5k_obj=a_unk), "problems": variant("problems", a5k_obj=a_prob),
        "cpu_unpinned": variant("cpu_unpinned", cpu_bytes=ref_bytes + b" "), "a5k_device": variant("a5k_device", a5k_obj=a_dev),
        "a5k_gpu": variant("a5k_gpu", a5k_obj=a_gpu), "wrapper_md5": variant("wrapper_md5", a5k_obj=a_wmd5),
        "margin": variant("margin", a5k_obj=a_marg), "provenance": variant("provenance", a5k_obj=a_prov), "cpu_device": variant("cpu_device", cpu_obj=c_dev),
        "merge_later_entry": variant("merge_later_entry", err=e_later), "merge_same_stamp": variant("merge_same_stamp", err=e_same),
    }
    want_msg = {"two_sources": "two sources", "dup_json_key": "repeats the key", "a5k_missing": "A5000 record lacks", "cpu_missing": "CPU record lacks",
                "unknown_key": "outside the 60", "problems": "lists problems", "cpu_unpinned": "CPU record MD5", "a5k_device": "A5000 record:",
                "a5k_gpu": "A5000 record:", "wrapper_md5": "A5000 record:", "margin": "p_margin", "provenance": "provenance",
                "cpu_device": "CPU record:", "merge_later_entry": "not the effective G5-CONTENT-MERGE", "merge_same_stamp": "share the latest stamp"}
    bad = {n: (rc, so.strip()[-160:]) for n, (rc, so, made) in runs.items() if rc != 4 or made or want_msg[n] not in so}
    before = W.md5_raw(tmp / "m1" / "merged.json")
    rc_ex, _ = run_merge(tmp, good, rd / "a5k.json", tmp / "m1" / "merged.json")
    check(f"M2 merge refusals ({len(runs)} cases: two sources, repeated JSON key, missing QIKT / DenoiseKT key, unknown key, problems, unpinned CPU "
          "record, device, card, wrapper digest, margin, provenance, CPU device, later and same-stamp merge entries) -> exit 4 with the reason, no "
          "file; output exists -> exit 2, file unchanged", not bad and rc_ex == 2 and W.md5_raw(tmp / "m1" / "merged.json") == before, f"{bad}")
    # M3 ------------------------------------------------------------------------------------------------------------
    merged = tmp / "m1" / "merged.json"
    rc0, ref, _, _, _ = T5D.run(base, tmp / "o_ref")
    rcm, rm, _, _, _ = T5D.run(base, tmp / "o_merged", "--content_evidence", str(merged))
    bm = jl(tmp / "o_merged" / "binding.json")
    cr = T5D.content_rows(rm) if rm else {}
    ent = erratum(tmp / "e_entry.md")
    pe = subprocess.run([sys.executable, "-I", "-X", "utf8", str(P2 / "p2_stats3g5d.py"), "--entry", "--reader", str(P2 / "p2_stats3g5d.py"), "--fixture",
                         str(P2 / "test_p2_stats3g5d.py"), "--erratum", str(ent), "--", "--group", "g5", "--kit", str(base), "--out", str(tmp / "o_entry"),
                         "--B", str(T5D.B_SMALL), "--seed", "2027", "--access_ledger", str(tmp / "o_entry_ledger.tsv"), "--content_evidence", str(merged)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    be = jl(tmp / "o_entry" / "binding.json") if (tmp / "o_entry" / "binding.json").exists() else {"keys": {}}
    check("M3 version 4 reader with the merged file: exit 0, 60 keys 预测字节已核, all nine comparisons 预测字节已核, table-D rows identical to the "
          "reading without evidence; through the registered --entry: exit 0, 60 keys 预测字节已核, binding records the merged file's MD5",
          rc0 == 0 and rcm == 0 and len(cr) == 9 and all(v["content_check"] == "预测字节已核" for v in cr.values())
          and all(str(v.get("content", "")).startswith("预测字节已核") for v in bm["keys"].values()) and len(bm["keys"]) == 60
          and json.dumps(rm["tables"]["tabD_gains"], sort_keys=True) == json.dumps(ref["tables"]["tabD_gains"], sort_keys=True)
          and pe.returncode == 0 and len(be["keys"]) == 60 and all(str(v.get("content", "")).startswith("预测字节已核") for v in be["keys"].values())
          and be.get("content_evidence_md5") == W.md5_raw(merged), f"rc {rc0}/{rcm}/entry {pe.returncode}")
    res7 = {}
    for nm, fname in (("qikt", "nips_task34_qikt_f2_s1.npz"), ("denoisekt", "ednet_denoisekt_f4_s2.npz")):
        kk = T5D.V1.copy_kit(base, tmp / f"kit_m3_{nm}")
        z = T5D.load_npz(kk / D / fname); z["p"] = np.clip(z["p"] + 1e-2, 0.0, 1.0)
        T5D.save_npz(kk / D / fname, z)
        rc7, _, _, _, _ = T5D.run(kk, tmp / f"o_m3_{nm}", "--content_evidence", str(merged))
        b7 = jl(tmp / f"o_m3_{nm}" / "binding.json")["keys"]
        res7[nm] = (rc7, sorted(k for k, v in b7.items() if v["state"] == "内容不符"))
    rcc, _, _, _, _ = T5D.run(base, tmp / "o_cpu_only", "--content_evidence", str(rd / "cpu.json"))
    bc = jl(tmp / "o_cpu_only" / "binding.json")["keys"]
    bad_c = sorted(k for k, v in bc.items() if v["state"] == "内容不符")
    check("M3 the merged entries are used: a QIKT vector moved by 0.01 -> exit 7 on that key only; a DenoiseKT vector moved by 0.01 -> exit 7 on that key "
          "only; the CPU-only record (QIKT entries that do not fit) -> exit 7 on exactly the 30 QIKT keys",
          res7["qikt"] == (7, ["nips_task34|qikt|2|1"]) and res7["denoisekt"] == (7, ["ednet|denoisekt|4|2"]) and rcc == 7 and bad_c == sorted(QK),
          f"{res7}, cpu-only rc {rcc} on {len(bad_c)} keys")
    # M4 ------------------------------------------------------------------------------------------------------------
    sb = (P2 / "P2STATS3G5d.sbatch").read_text(encoding="utf-8").splitlines()
    i0 = sb.index('FLAGS=""')
    i1 = next(i for i in range(i0, len(sb)) if sb[i] == "fi")
    snippet = "\n".join(["set -euo pipefail"] + sb[i0:i1 + 1] + ['echo "FLAGS=[$FLAGS]"'])
    wd = tmp / "m4"
    rel_m = "p2_results/g5_content_record_merged/content_record_merged.json"
    (wd / Path(rel_m).parent).mkdir(parents=True)
    shutil.copy2(merged, wd / rel_m)
    runb = lambda **e: subprocess.run(["bash", "-c", snippet], cwd=wd, capture_output=True, text=True, env=dict({k: v for k, v in os.environ.items()
                                                                                                                 if k not in ("CONTENT_EVIDENCE", "NAMES_ONLY")}, **e))
    q1 = runb(NAMES_ONLY="0", CONTENT_EVIDENCE=rel_m)
    q2 = runb(NAMES_ONLY="0")
    q3 = runb(NAMES_ONLY="1", CONTENT_EVIDENCE=rel_m)
    full_line = next((x for x in sb if "--group g5 --B 2000" in x), "") + next((x for x in sb if "--access_ledger $LEDGER $FLAGS" in x), "")
    check("M4 the frozen P2STATS3G5d.sbatch (0c475d6a..., its own lines run by bash): CONTENT_EVIDENCE=<merged> gives '--content_evidence <merged>' and "
          "logs the merged MD5; without it the default CPU record path is used (absent here -> REFUSED, exit 2); names step adds no flag; the full "
          "reading passes $FLAGS to the reader",
          q1.returncode == 0 and f"FLAGS=[ --content_evidence {rel_m}]" in q1.stdout and f"md5 {W.md5_raw(merged)}" in q1.stdout
          and q2.returncode == 2 and "p2_results/g5_content_record/content_record.json missing" in q2.stdout
          and q3.returncode == 0 and "FLAGS=[]" in q3.stdout and "$FLAGS" in full_line,
          f"rc {q1.returncode}/{q2.returncode}/{q3.returncode}")


def main():
    keep = "--keep" in sys.argv
    cpu_only = "--cpu_part" in sys.argv
    sys.addaudithook(_hook)
    tmp = Path(tempfile.mkdtemp(prefix="g5a5k_fixture_"))
    print(f"test_p2_g5_content_record_a5000: this file {MD5['FX']}; wrapper {MD5['W']}; merge {MD5['M']}; inner record {MD5['REC']}; "
          f"mode {'cpu_part' if cpu_only else 'gpu+cpu'}", flush=True)
    try:
        if not cpu_only:
            (tmp / "g").mkdir()
            gpu_part(tmp / "g")
        (tmp / "c").mkdir()
        cpu_part(tmp / "c")
    except Exception:
        traceback.print_exc()
        check("test run raised", False)
    finally:
        if keep:
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(ok for _, ok in RES)
    print(f"P2_G5_A5000_TESTS {n_ok}/{len(RES)} {'PASS' if n_ok == len(RES) else 'FAIL'} ({'cpu_part' if cpu_only else 'gpu+cpu'})", flush=True)
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
