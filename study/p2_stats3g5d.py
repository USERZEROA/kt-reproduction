"""This study, G5 erratum, version 4 (G5勘误 ERR-G5-1 to ERR-G5-10; plan_p2.md:106, :115 and :493, the last
numbered :469 when round 23 was merged into addendum 1e part 2): the reading code of
group g5 (table-D gains, DenoiseKT vs QIKT / AKT / simpleKT).  Replaces p2_stats3g5c.py (version 3, 47d8bc82...) and
p2_stats3g5b.py (version 2, 0ac0755e...), both kept unchanged and never used for a reading.  Version 3 is carried over
line for line except for one addition: the content evidence may be the quantized record written by
p2_g5_content_record.py from the checkpoints (ERR-G5-10; kind 'quantized', see quantized_check below), so a CPU
rescoring can vouch for the GPU-written vectors without storing any prediction.  Version 2's names step, status check,
view and frozen numeric reading are unchanged; versions 3 and 4 add:

1. The registered entry checks the reader / fixture combination (plan:115, round 26).  The erratum copy carries dated
   effective entries, one per line:
       G5-ACTIVE-COMBINATION | 2026-12-13 12:00 EST | reader study/p2_stats3g5d.py <md5> | fixture study/test_p2_stats3g5d.py <md5>
   The entry with the latest time stamp is the effective combination; older entries and every digest written anywhere
   else in the copy (version tables, history) are version records only and never admit a file.  Two entries sharing
   the latest stamp, or no entry, refuse.  `--entry` checks the MD5 of the reader and of the fixture that are actually
   invoked against the effective combination before anything else; on a mismatch it exits 4 before the reader runs,
   so no status file and no prediction file is opened and no output or ledger line is written.  The reader itself
   repeats the check when it is given --erratum.

2. Content evidence of the first-run re-scored vectors (plan:493, round 23; erratum ERR-G5-8).  In the full reading,
   after the status check and before any paired inference, each bound key's .npz is compared with its content
   evidence when one exists: a producer digest (status field npz_content_sha256; p2_rescore_pred.py 99ec20dc... does not
   write it) or an independent checkpoint-to-output record given with --content_evidence (per key a content_sha256,
   the path of an independently re-scored .npz compared array by array with p within p_tol, or a quantized record:
   struct_sha256 of row / pos / y (/ is_repeat) and q_sha256 of floor(p * p_grid) outside the listed ambiguous
   positions, which matches whenever every prediction is within p_margin of the recomputed one).  A key whose
   content does not match is '内容不符', blocked like the status-check blocks (exit 7 unless --allow_blocked; then the
   affected comparisons are '未完成').  Keys without evidence are not opened in this stage; every table-D comparison
   that uses such a key is marked '仅核元数据、事件与 AUC' (the registered statistics are computed as before).
   Content digest: SHA-256 over the arrays of the .npz in name order (name, dtype, shape, C-order bytes), so the digest
   does not depend on zip time stamps.  No metric and no prediction value is printed or stored by this stage.

python -I study/p2_stats3g5d.py --entry --reader study/p2_stats3g5d.py --fixture study/test_p2_stats3g5d.py --erratum FILE \
       [--check_only] -- <reader arguments>
python -I study/p2_stats3g5d.py --group g5 [--kit .] [--out DIR] [--names_only] [--map FILE] [--access_ledger FILE]
       [--erratum FILE --fixture FILE] [--content_evidence FILE] [--allow_blocked] [--allow_missing] [--B 2000] [--seed 2027]
Exit codes: 0 read / names done; 3 unrecognised name or map problem; 4 MD5 or combination refused; 5 missing key;
6 key blocked by the status check; 7 key blocked by the content check.
Outputs (default p2_results/p2_stats3/g5/): ledger_names.{json,md}, binding_names.json; full mode also binding.json,
ledger.{json,md}, result.json, result.md.
"""
import argparse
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
S3_MD5 = "48fadda58fb6adddc85c9c6b8557212b"          # p2_stats3.py (registered, addendum 1c)
S2_MD5 = "d65080d936eea43ba5b7811d4d2174fe"          # p2_stats2.py (registered)
RESCORE_MD5 = "99ec20dc0e84dcf02481b8f4a54eac88"     # p2_rescore_pred.py, the script that wrote g5_que
SCAN = "p2_results/rescore_r2/g5_que"
DN_DS = ("assist2009", "nips_task34", "ednet")
ARMS = ("qikt", "denoisekt")
DN_BASE = ("qikt", "akt", "simplekt")
KEYS = [(ds, m, f, s) for ds in DN_DS for m in ARMS for f in range(5) for s in (1, 2)]
RX = re.compile(r"(assist2009|nips_task34|ednet)_(qikt|denoisekt)_f([0-4])_s(\d+)\.(npz|status\.json)")
RX_TASK = re.compile(r"0045_p2r2_g5pred_(assist2009|nips_task34|ednet)_(qikt|denoisekt)_s(\d+)__(\d+)")
RX_ACTIVE = re.compile(r"^G5-ACTIVE-COMBINATION \| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) [A-Z]{3} \| reader (\S+) ([0-9a-f]{32}) "
                       r"\| fixture (\S+) ([0-9a-f]{32})\s*$")
ORDER = ("重复未决", "绑定冲突", "来源未核", "未完成")
NO_CONTENT = "仅核元数据、事件与 AUC"
STATUS_READ = []                                      # status files opened by this run (the names step must leave it empty)
CONTENT_READ = []                                     # .npz opened by the content stage (only keys with evidence)


def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


# ------------------------------------------------------------------------------------------------ plan:115 combination
def active_combination(text):
    """The effective reader / fixture combination of an erratum copy: (entry dict, problem or None)."""
    ent = []
    for line in text.splitlines():
        m = RX_ACTIVE.match(line.strip())
        if m:
            ent.append({"stamp": m.group(1), "reader_path": m.group(2), "reader_md5": m.group(3),
                        "fixture_path": m.group(4), "fixture_md5": m.group(5)})
    if not ent:
        return None, "the copy has no G5-ACTIVE-COMBINATION entry"
    last = max(e["stamp"] for e in ent)
    top = [e for e in ent if e["stamp"] == last]
    if len({(e["reader_md5"], e["fixture_md5"]) for e in top}) > 1 or len(top) > 1:
        return None, f"{len(top)} entries share the latest stamp {last}"
    return top[0], None


def check_combination(erratum, reader, fixture):
    """(ok, info): the files actually invoked against the effective combination of the copy."""
    info = {"erratum": str(erratum), "reader": str(reader), "fixture": str(fixture)}
    for nm, p in (("erratum", erratum), ("reader", reader), ("fixture", fixture)):
        if not p or not Path(p).is_file():
            info["problem"] = f"{nm} file absent: {p}"
            return False, info
    if Path(reader).resolve() == Path(fixture).resolve():
        info["problem"] = "reader and fixture are the same file"
        return False, info
    combo, prob = active_combination(Path(erratum).read_text(encoding="utf-8", errors="replace"))
    info["effective"] = combo
    if prob:
        info["problem"] = prob
        return False, info
    info["reader_md5"], info["fixture_md5"] = md5_raw(reader), md5_raw(fixture)
    bad = [r for r, got, want in (("reader", info["reader_md5"], combo["reader_md5"]), ("fixture", info["fixture_md5"], combo["fixture_md5"]))
           if got != want]
    if bad:
        info["problem"] = f"{' and '.join(bad)} not the effective combination of {combo['stamp']}"
        return False, info
    return True, info


def entry(argv):
    """--entry --reader R --fixture F --erratum E [--check_only] -- <reader args>: the registered entry (plan:115)."""
    if "--" in argv:
        i = argv.index("--")
        own, rest = argv[:i], argv[i + 1:]
    else:
        own, rest = argv, []
    ap = argparse.ArgumentParser(prog="p2_stats3g5d.py --entry")
    ap.add_argument("--entry", action="store_true"); ap.add_argument("--reader", required=True)
    ap.add_argument("--fixture", required=True); ap.add_argument("--erratum", required=True)
    ap.add_argument("--check_only", action="store_true")
    E = ap.parse_args(own)
    ok, info = check_combination(E.erratum, E.reader, E.fixture)
    print(f"[g5 entry] combination {'accepted' if ok else 'REFUSED'}: reader {info.get('reader_md5', '?')} fixture "
          f"{info.get('fixture_md5', '?')}; effective {(info.get('effective') or {}).get('stamp')}"
          + ("" if ok else f"; {info.get('problem')}") + "; nothing opened", flush=True)
    if not ok:
        return 4
    if E.check_only:
        return 0
    cmd = [sys.executable, "-I", "-X", "utf8", str(Path(E.reader).resolve())] + rest + ["--erratum", str(E.erratum), "--fixture", str(E.fixture)]
    return subprocess.run(cmd).returncode


# ------------------------------------------------------------------------------------------------ plan:493 content evidence
def content_digest(npz_path):
    """SHA-256 over the arrays of an .npz in name order (name, dtype, shape, C-order bytes); nothing is printed."""
    import numpy as np
    CONTENT_READ.append(str(npz_path))
    h = hashlib.sha256()
    with np.load(npz_path, allow_pickle=False) as z:
        for name in sorted(z.files):
            a = np.ascontiguousarray(z[name])
            h.update(name.encode() + b"\0" + a.dtype.str.encode() + b"\0" + repr(tuple(a.shape)).encode() + b"\0")
            h.update(a.tobytes())
    return h.hexdigest()


def same_content(npz_a, npz_b, p_tol):
    """Array-by-array comparison with an independent re-scoring: row, pos, y (and is_repeat) equal, |p - p'| <= p_tol."""
    import numpy as np
    CONTENT_READ.append(str(npz_a))
    with np.load(npz_a, allow_pickle=False) as za, np.load(npz_b, allow_pickle=False) as zb:
        if sorted(za.files) != sorted(zb.files):
            return False
        for name in za.files:
            a, b = za[name], zb[name]
            if a.shape != b.shape:
                return False
            if name == "p":
                if not np.all(np.abs(a.astype(float) - b.astype(float)) <= float(p_tol)):
                    return False
            elif not np.array_equal(a, b):
                return False
    return True


def struct_digest(arrs):
    """SHA-256 over every array except p, in name order (name, dtype, shape, bytes); as p2_g5_content_record.py."""
    import numpy as np
    h = hashlib.sha256()
    for name in sorted(k for k in arrs if k != "p"):
        a = np.ascontiguousarray(arrs[name])
        h.update(name.encode() + b"\0" + a.dtype.str.encode() + b"\0" + repr(tuple(a.shape)).encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


def quantized_record(npz_path, grid=256, margin=2e-5):
    """The quantized record of a stored vector (used by the fixtures; the real record comes from the checkpoints)."""
    import numpy as np
    with np.load(npz_path, allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    p = arrs["p"].astype(np.float64)
    x = p * grid
    q = np.floor(x)
    frac = x - q
    amb = (frac < margin * grid) | (frac > 1.0 - margin * grid)
    idx = np.flatnonzero(amb).astype("<i8")
    return {"kind": "quantized", "n": int(len(p)), "struct_sha256": struct_digest(arrs), "p_grid": grid, "p_margin": margin,
            "q_sha256": hashlib.sha256(b"q" + q[~amb].astype("<i8").tobytes() + b"|amb" + idx.tobytes()).hexdigest(),
            "ambiguous_idx": [int(i) for i in idx]}


def quantized_check(npz_path, ev):
    """True when the stored vector has the record's row / pos / y and every prediction outside the record's ambiguous
    positions lies in the same 1/p_grid cell as the recomputed one; no value is returned or printed."""
    import numpy as np
    CONTENT_READ.append(str(npz_path))
    with np.load(npz_path, allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    p = arrs["p"].astype(np.float64)
    if len(p) != ev.get("n") or struct_digest(arrs) != ev.get("struct_sha256") or not np.all(np.isfinite(p)):
        return False
    idx = np.asarray(ev.get("ambiguous_idx", []), dtype="<i8")
    if len(idx) and (idx.min() < 0 or idx.max() >= len(p)):
        return False
    keep = np.ones(len(p), bool)
    keep[idx] = False
    q = np.floor(p * float(ev["p_grid"]))
    return hashlib.sha256(b"q" + q[keep].astype("<i8").tobytes() + b"|amb" + idx.tobytes()).hexdigest() == ev.get("q_sha256")


def content_check(kit, binding, evidence, ev_base):
    """plan:493: compare each bound key that has evidence; returns per-key evidence notes (no values)."""
    for k, rec in binding.items():
        if rec["state"] != "绑定":
            continue
        npz = kit / rec["npz"][0]
        prod = (rec.get("status_fields") or {}).get("npz_content_sha256")
        ind = evidence.get(k)
        kinds = []
        if prod:
            kinds.append(("producer", {"content_sha256": prod}))
        if ind:
            kinds.append(("independent", ind))
        if not kinds:
            rec["content"] = "缺凭据"
            continue
        dig, ok_all, used = None, True, []
        for name, ev in kinds:
            if ev.get("kind") == "quantized":
                ok = quantized_check(npz, ev)
            elif ev.get("content_sha256"):
                dig = dig or content_digest(npz)
                ok = dig == ev["content_sha256"]
            elif ev.get("npz"):
                other = Path(ev["npz"]) if Path(ev["npz"]).is_absolute() else ev_base / ev["npz"]
                ok = other.is_file() and same_content(npz, other, ev.get("p_tol", 0.0))
            else:
                ok = False
            used.append(f"{name}:{'一致' if ok else '不符'}")
            ok_all &= ok
        rec["content"] = "预测字节已核（" + "；".join(used) + "）" if ok_all else "内容不符（" + "；".join(used) + "）"
        if not ok_all:
            rec["problems"].append(["内容不符", "；".join(used)])
            rec["state"] = "内容不符"
    return binding


def comparison_content(binding):
    """Per table-D comparison: how many of its re-scored keys carry verified content; '仅核元数据、事件与 AUC' otherwise."""
    rows = []
    for ds in DN_DS:
        for b in DN_BASE:
            ks = [k for k, rec in binding.items() if rec["key"][0] == ds and (rec["key"][1] == "denoisekt" or (b == "qikt" and rec["key"][1] == "qikt"))]
            ver = sum(1 for k in ks if str(binding[k].get("content", "")).startswith("预测字节已核"))
            rows.append({"dataset": ds, "baseline": b, "rescored_keys": len(ks), "content_verified": ver,
                         "content_check": ("预测字节已核" if ver == len(ks) else NO_CONTENT),
                         "scope": "plan:493 covers the 60 first-run re-scored QIKT / DenoiseKT keys; AKT, simpleKT and the "
                                  "default-seed / A runs are outside it"})
    return rows


# ------------------------------------------------------------------------------------------------ version 2, unchanged
def frozen_name(key, kind):
    ds, m, f, s = key
    return f"{ds}_{m}_f{f}_s{s}." + ("npz" if kind == "npz" else "status.json")


def want_src(key, dn_cfg):
    ds, m, f, s = key
    if m == "qikt":
        return f"seed{s}", f"results_seed/s{s}_pykt_default/results.jsonl"
    lr, do = dn_cfg[ds]
    return f"cfg:s{s}_lr{lr}_do{do}", f"results_seed/s{s}_lr{lr}_do{do}/results.jsonl"


def task_names(kit):
    """(dataset, model, seed) -> task files of the G5PRED tasks in wq/done/pair (names only)."""
    out = {}
    d = kit / "wq" / "done" / "pair"
    for t in (sorted(d.iterdir(), key=lambda p: p.name) if d.is_dir() else []):
        m = RX_TASK.fullmatch(t.name)
        if m:
            out.setdefault((m.group(1), m.group(2), int(m.group(3))), []).append(t)
    return out


def task_flags(t):
    cmd = ""
    for line in t.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("CMD="):
            cmd = line[4:]
    tok = cmd.split()
    flags = {k: (tok[tok.index(k) + 1] if k in tok and tok.index(k) + 1 < len(tok) else None) for k in ("--out", "--dataset", "--model", "--src")}
    flags["script"] = tok[0] if tok else ""
    return flags


def bind_names(kit, mapping):
    """Names-only step (plan:106).  Returns (per key record, unrecognised entries, map problems)."""
    D = kit / SCAN
    rel = lambda p: Path(os.path.relpath(p, kit)).as_posix()
    unrec, mprob, cands = [], [], {k: {"npz": [], "status": []} for k in KEYS}
    for p in (sorted(D.iterdir(), key=lambda q: q.name) if D.is_dir() else []):
        m = RX.fullmatch(p.name)
        if not m or not p.is_file():
            unrec.append(rel(p)); continue
        key, kind = (m.group(1), m.group(2), int(m.group(3)), int(m.group(4))), ("npz" if m.group(5) == "npz" else "status")
        if key not in cands:
            unrec.append(rel(p)); continue
        cands[key][kind].append(rel(p))
    seen = {}
    for ap, spec in sorted(mapping.items()):
        p = (kit / ap).resolve()
        try:
            inside = p.parent == D.resolve() or D.resolve() in p.parents
        except OSError:
            inside = False
        k = spec.get("key") or []
        key = (k[0], k[1], int(k[2]), int(k[3])) if len(k) == 4 else None
        kind = spec.get("kind")
        if inside:
            mprob.append(f"{ap}: an alias may not be in the scan folder {SCAN}"); continue
        if key not in cands or kind not in ("npz", "status"):
            mprob.append(f"{ap}: map entry names no registered key / kind ({k}, {kind})"); continue
        if (key, kind) in seen:
            mprob.append(f"{ap}: the map binds a second alias to {key} {kind} (first {seen[(key, kind)]}); not one to one"); continue
        seen[(key, kind)] = ap
        if not p.is_file():
            mprob.append(f"{ap}: mapped alias file absent"); continue
        cands[key][kind].append(Path(ap).as_posix())
    tasks = task_names(kit)
    out = {}
    for key in KEYS:
        ds, m, f, s = key
        c = cands[key]
        rec = {"key": list(key), "npz": c["npz"], "status_file": c["status"], "task": [t.name for t in tasks.get((ds, m, s), [])], "problems": []}
        if not c["npz"]:
            rec["state"] = "缺"; out["|".join(map(str, key))] = rec; continue
        if len(c["npz"]) > 1 or len(c["status"]) > 1:
            rec["problems"].append(["重复未决", f"{len(c['npz'])} .npz / {len(c['status'])} status candidates"])
        if not c["status"]:
            rec["problems"].append(["来源未核", "no status file"])
        if not rec["task"]:
            rec["problems"].append(["来源未核", "no producing task in wq/done/pair"])
        rec["state"] = next((lab for lab in ORDER if any(p[0] == lab for p in rec["problems"])), "名称绑定")
        out["|".join(map(str, key))] = rec
    return out, unrec, mprob


def bind_full(kit, names, dn_cfg, quelevel_file):
    """Full step, after the access is recorded: status files and producing tasks of the name-bound keys."""
    out = json.loads(json.dumps(names))
    for k, rec in out.items():
        if rec["state"] != "名称绑定":
            continue
        ds, m, f, s = rec["key"]
        src, recf = want_src((ds, m, f, s), dn_cfg)
        sp = kit / rec["status_file"][0]
        STATUS_READ.append(rec["status_file"][0])
        with open(sp, encoding="utf-8") as fh:
            st = json.load(fh)
        g = {kk: st.get(kk) for kk in ("dataset", "model", "fold", "seed", "src", "record_file", "level", "scored_file", "script_md5", "matched",
                                       "npz_content_sha256")}
        rec["status_fields"] = g
        if (g["dataset"], g["model"], g["fold"]) != (ds, m, f):
            rec["problems"].append(["绑定冲突", f"status names {g['dataset']} / {g['model']} / fold {g['fold']}"])
        if g["seed"] != s:
            rec["problems"].append(["绑定冲突", f"status seed {g['seed']}"])
        if g["src"] != src:
            rec["problems"].append(["绑定冲突", f"status src {g['src']} (want {src})"])
        if g["record_file"] != recf:
            rec["problems"].append(["绑定冲突", f"status record_file {g['record_file']} (want {recf})"])
        if g["matched"] is not True:
            rec["problems"].append(["未完成", "matched is not true"])
        if g["level"] != "question" or g["scored_file"] != quelevel_file[ds]:
            rec["problems"].append(["未完成", f"level {g['level']} / scored_file {g['scored_file']}"])
        if g["script_md5"] != RESCORE_MD5:
            rec["problems"].append(["未完成", f"script_md5 {g['script_md5']}"])
        for tn in rec["task"]:
            fl = task_flags(kit / "wq" / "done" / "pair" / tn)
            if (fl["--out"] != SCAN or fl["--dataset"] != ds or fl["--model"] != m or fl["--src"] != src
                    or not fl["script"].endswith("p2_rescore_pred.py")):
                rec["problems"].append(["绑定冲突", f"task {tn}: {fl}"])
        rec["state"] = next((lab for lab in ORDER if any(p[0] == lab for p in rec["problems"])), "绑定")
    return out


def make_view(kit, out, binding):
    """<out>/view: g5_que links under the frozen names for the bound keys; every other input of read_g5 links to kit."""
    view = out / "view"
    q = view / SCAN
    if q.exists():
        for p in q.iterdir():
            p.unlink()
    q.mkdir(parents=True, exist_ok=True)
    (view / "ours_results").mkdir(parents=True, exist_ok=True)
    for name in ("pykt-toolkit", "results_seed", "results_tune", "baselines_cluster.jsonl"):
        lk = view / name
        if not lk.is_symlink() and (kit / name).exists():
            os.symlink(kit / name, lk, target_is_directory=(kit / name).is_dir())
    lk = view / "ours_results" / "pykt_preds"
    if not lk.is_symlink() and (kit / "ours_results" / "pykt_preds").exists():
        os.symlink(kit / "ours_results" / "pykt_preds", lk, target_is_directory=True)
    for rec in binding.values():
        if rec["state"] != "绑定":
            continue
        key = tuple(rec["key"])
        os.symlink(kit / rec["npz"][0], q / frozen_name(key, "npz"))
        os.symlink(kit / rec["status_file"][0], q / frozen_name(key, "status"))
    return view


def append_ledger(path, step, me, extra=""):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\tg5\t{step}\tp2_stats3g5d.py {me}\tjob {os.environ.get('SLURM_JOB_ID', '')}\t{extra}\n")


def ledger_rows(L, binding, view, want_state):
    for rec in binding.values():
        if rec["state"] != want_state:
            continue
        ds, m, f, s = rec["key"]
        L.add(ds, m, "question_level_pred", "rescore_r2", f, s, "p2_rescore_pred", view / SCAN / frozen_name(tuple(rec["key"]), "npz"),
              role="main", bound_to=rec["npz"][0], status=rec["status_file"][0] if rec["status_file"] else None)


def counts(S2):
    return f"status files read {len(STATUS_READ)}; content-checked .npz {len(set(CONTENT_READ))}; result files opened {len(set(S2.OPENED))}"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if argv[:1] == ["--entry"]:
        return entry(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="g5", choices=["g5"])
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--names_only", action="store_true"); ap.add_argument("--map", default="")
    ap.add_argument("--access_ledger", default="", help="default <kit>/logs/p2_access_ledger.tsv")
    ap.add_argument("--erratum", default="", help="erratum copy with the effective G5-ACTIVE-COMBINATION (with --fixture)")
    ap.add_argument("--fixture", default="", help="the fixture file run by the entry (checked with --erratum)")
    ap.add_argument("--content_evidence", default="", help="independent checkpoint-to-output record (plan:493)")
    ap.add_argument("--allow_blocked", action="store_true", help="only after the coordinator's written decision")
    ap.add_argument("--allow_missing", action="store_true", help="only after the coordinator's written decision")
    A = ap.parse_args(argv)
    if A.erratum:
        ok, info = check_combination(A.erratum, Path(__file__).resolve(), A.fixture)
        if not ok:
            print(f"[g5] combination refused: {info.get('problem')}; nothing opened", flush=True)
            return 4
    for f, want in ((HERE / "p2_stats3.py", S3_MD5), (HERE / "p2_stats2.py", S2_MD5)):
        got = md5_raw(f) if f.exists() else "missing"
        if got != want:
            print(f"{f.name} MD5 {got} is not the registered {want}: refusing to run (no ledger written, nothing opened)", flush=True)
            return 4
    sys.path.insert(0, str(HERE))
    import p2_stats3 as S3
    S2 = S3.S2
    if Path(S3.__file__).resolve() != (HERE / "p2_stats3.py").resolve() or Path(S2.__file__).resolve() != (HERE / "p2_stats2.py").resolve():
        print("imported p2_stats3 / p2_stats2 are not the checked files: refusing to run", flush=True)
        return 4
    me = md5_raw(__file__)
    kit = Path(A.kit).resolve()
    out = Path(A.out).resolve() if A.out else kit / "p2_results" / "p2_stats3" / "g5"
    out.mkdir(parents=True, exist_ok=True)
    led = Path(A.access_ledger) if A.access_ledger else kit / "logs" / "p2_access_ledger.tsv"
    mapping = json.load(open(A.map, encoding="utf-8")) if A.map else {}
    S2.OPENED.clear()
    STATUS_READ.clear()
    CONTENT_READ.clear()
    names, unrec, mprob = bind_names(kit, mapping)
    view = out / "view"
    R = S3.Run(argparse.Namespace(kit=str(view), out=str(out), B=A.B, seed=A.seed, names_only=True, group="g5", allow_s2_md5=""), "g5")
    R.L.unrecognised.extend(unrec + mprob)
    ledger_rows(R.L, names, view, "名称绑定")
    for s in (1, 2):
        if (kit / "results_seed" / f"s{s}_pykt_default" / "results.jsonl").exists():
            R.L.containers.append({"path": f"results_seed/s{s}_pykt_default/results.jsonl", "what": f"G5 / G5b lines, seed {s} (keys read in full mode)"})
    R.L.expect("re-scored question-level predictions (QIKT, DenoiseKT seeds 1, 2)", [(ds, m, "question_level_pred", "rescore_r2", f, s) for ds, m, f, s in KEYS])
    for rec in names.values():
        if rec["state"] not in ("名称绑定", "缺"):
            R.L.notes.append(f"{'|'.join(map(str, rec['key']))}: {rec['state']} ({'; '.join(p[1] for p in rec['problems'])})")
    lnames = S3.write_ledger(R, "ledger_names")
    cn = {}
    for rec in names.values():
        cn[rec["state"]] = cn.get(rec["state"], 0) + 1
    with open(out / "binding_names.json", "w", encoding="utf-8") as fh:
        json.dump({"erratum": "G5勘误 ERR-G5-2 (names step, plan:106)", "keys": names, "states": cn, "unrecognised": unrec,
                   "map_problems": mprob, "status_files_read": len(STATUS_READ), "npz_opened": len(S2.OPENED) + len(CONTENT_READ)},
                  fh, indent=1, ensure_ascii=False, sort_keys=True)
    print(f"[g5] names-only step: {len(R.L.rows)} rows; unrecognised {len(unrec) + len(mprob)}; missing {cn.get('缺', 0)}; "
          f"name-blocked {sum(v for k, v in cn.items() if k not in ('名称绑定', '缺'))}; status files read {len(STATUS_READ)}; "
          f"result files opened {len(S2.OPENED) + len(CONTENT_READ)}", flush=True)
    append_ledger(led, "names_only", me, counts(S2))
    if unrec or mprob:
        print(f"[g5] STOP: {len(unrec) + len(mprob)} unrecognised name(s) or map problem(s); no status or result file opened (ERR-G5-2 rule 1)", flush=True)
        return 3
    if A.names_only:
        print("[g5] P2_STATS3G5D_NAMES_DONE", flush=True)
        return 0
    # ---------------------------------------------------------------- full: record the access first, then read the status files
    append_ledger(led, "full_start", me, counts(S2))
    dc = json.load(open(kit / "pykt-toolkit" / "configs" / "data_config.json", encoding="utf-8"))
    quelevel_file = {ds: dc.get(ds, {}).get("test_file_quelevel") for ds in DN_DS}
    binding = bind_full(kit, names, S3.DN_CFG, quelevel_file)
    cf = {}
    for rec in binding.values():
        cf[rec["state"]] = cf.get(rec["state"], 0) + 1
    blocked = sum(v for k, v in cf.items() if k not in ("绑定", "缺"))
    ev_md5 = md5_raw(A.content_evidence) if A.content_evidence else None

    def dump_binding():
        with open(out / "binding.json", "w", encoding="utf-8") as fh:
            json.dump({"erratum": "G5勘误 ERR-G5-2, ERR-G5-8, ERR-G5-10 (full step)", "p2_stats3g5d_md5": me, "keys": binding, "states": cf,
                       "content_evidence_file": A.content_evidence or None, "content_evidence_md5": ev_md5,
                       "status_files_read": len(STATUS_READ), "content_checked_npz": len(set(CONTENT_READ)), "npz_opened": len(S2.OPENED)},
                      fh, indent=1, ensure_ascii=False, sort_keys=True)
    dump_binding()
    if blocked and not A.allow_blocked:
        append_ledger(led, "full_stop", me, f"{counts(S2)}; blocked {blocked}")
        print(f"[g5] STOP: {blocked} blocked key(s) after the status check; no prediction file opened (exit 6)", flush=True)
        return 6
    if cf.get("缺") and not A.allow_missing:
        append_ledger(led, "full_stop", me, f"{counts(S2)}; missing {cf['缺']}")
        print(f"[g5] STOP: {cf['缺']} missing key(s); no prediction file opened (exit 5)", flush=True)
        return 5
    # ---------------------------------------------------------------- content stage (plan:493), before any paired inference
    append_ledger(led, "content_stage", me, counts(S2))
    evidence = json.load(open(A.content_evidence, encoding="utf-8")).get("keys", {}) if A.content_evidence else {}
    ev_base = Path(A.content_evidence).resolve().parent if A.content_evidence else kit
    content_check(kit, binding, evidence, ev_base)
    cf = {}
    for rec in binding.values():
        cf[rec["state"]] = cf.get(rec["state"], 0) + 1
    bad = cf.get("内容不符", 0)
    dump_binding()
    if bad and not A.allow_blocked:
        append_ledger(led, "full_stop", me, f"{counts(S2)}; content mismatch {bad}")
        print(f"[g5] STOP: {bad} key(s) whose predictions do not match their content evidence; no paired inference run (exit 7)", flush=True)
        return 7
    view = make_view(kit, out, binding)
    R = S3.Run(argparse.Namespace(kit=str(view), out=str(out), B=A.B, seed=A.seed, names_only=False, group="g5", allow_s2_md5=""), "g5")
    ledger_rows(R.L, binding, view, "绑定")
    R.L.expect("re-scored question-level predictions (QIKT, DenoiseKT seeds 1, 2)", [(ds, m, "question_level_pred", "rescore_r2", f, s) for ds, m, f, s in KEYS])
    for rec in binding.values():
        if rec["state"] not in ("绑定", "缺"):
            R.L.notes.append(f"{'|'.join(map(str, rec['key']))}: {rec['state']} ({'; '.join(p[1] for p in rec['problems'])})")
    S3.read_g5(R)
    cc = comparison_content(binding)
    R.res["tables"]["tabD_content_evidence (plan:493)"] = cc
    R.md += ["", "## Content evidence of the re-scored vectors (plan:493; G5 erratum ERR-G5-8)", ""] + \
            [f"- {x['dataset']} DenoiseKT - {x['baseline']}: {x['content_check']} ({x['content_verified']}/{x['rescored_keys']} re-scored keys verified)" for x in cc]
    R.res["p2_stats2_md5"] = S2_MD5; R.res["p2_stats3_md5"] = S3_MD5; R.res["p2_stats3g5d_md5"] = me
    R.res["binding_states"] = cf
    S3.finish(R)
    append_ledger(led, "full_end", me, counts(S2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
