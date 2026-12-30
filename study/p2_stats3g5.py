"""This study, G5 erratum (本研究_G5勘误, ERR-G5-1 to ERR-G5-4): the reading code of group g5 (table-D gains, DenoiseKT vs
QIKT / AKT / simpleKT) with the names-only ledger step replaced by a binding of the 60 re-scored prediction files.

Why: the frozen ledger_g5 (p2_stats3.py lines 1367-1381) registers the 60 files of p2_results/rescore_r2/g5_que with
role "pred", while Ledger.missing() / duplicates() of p2_stats2.py (lines 230-242) count only "main" / "selected" rows;
so all 60 expected keys are reported missing even when every file is present and correctly named.

What this file changes: only the names-only ledger.  ledger_g5_map lists the folder, binds every one of the 60 keys
(dataset, arm, fold, seed) to exactly one .npz and one .status.json, checks the binding against the non-numeric fields
of the status file and against the producing task in wq/done/pair, and stops before any .npz is opened on
  - an unknown name (or a legal name whose key is not one of the 60, or any other entry in the folder): exit 3;
  - an ambiguous alias (two candidates for one key): the key is '重复未决';
  - a wrong arm / configuration / seed between name, status file and producing task: '绑定冲突';
  - matched not true, level or scored_file or script MD5 wrong: '未完成';
  - no status file or no producing task: '来源未核'.
A blocked key gets no ledger row (it is missing) and no link in the view, so the frozen reading marks the comparisons
that need it '未完成' and never opens its .npz; the other comparisons are read as registered.
Every number is read by the frozen functions (read_g5, g5_arm_units, boot_fold, ci_label, holm_into, que_keys,
unit_from_rows, unit_from_gz), called unchanged on a view kit: <out>/view/p2_results/rescore_r2/g5_que/ holds one
link per bound key under the frozen file name; every other path the frozen reading uses links to the real kit.
p2_stats3.py and p2_stats2.py are checked against their registered MD5s before anything is imported, listed or opened.

python -I study/p2_stats3g5.py --group g5 [--kit .] [--out DIR] [--names_only] [--map FILE] [--B 2000] [--seed 2027]
  --map  JSON {file name: {"key": [dataset, model, fold, seed], "kind": "npz" | "status"}} for alias names (ERR-G5-4 T5)
Outputs (default p2_results/p2_stats3/g5/): ledger_names.{json,md}, binding.json (names, keys, statuses; no number of
any result), and in full mode ledger.{json,md}, result.json, result.md.
"""
import argparse
import hashlib
import json
import os
import re
import sys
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
DN_DS = ("assist2009", "nips_task34", "ednet")
ARMS = ("qikt", "denoisekt")
KEYS = [(ds, m, f, s) for ds in DN_DS for m in ARMS for f in range(5) for s in (1, 2)]
RX = re.compile(r"(assist2009|nips_task34|ednet)_(qikt|denoisekt)_f([0-4])_s(\d+)\.(npz|status\.json)")
RX_TASK = re.compile(r"0045_p2r2_g5pred_(assist2009|nips_task34|ednet)_(qikt|denoisekt)_s(\d+)__(\d+)")
ORDER = ("重复未决", "绑定冲突", "来源未核", "未完成")


def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


def frozen_name(key, kind):
    ds, m, f, s = key
    return f"{ds}_{m}_f{f}_s{s}." + ("npz" if kind == "npz" else "status.json")


def want_src(key, dn_cfg):
    ds, m, f, s = key
    if m == "qikt":
        return f"seed{s}", f"results_seed/s{s}_pykt_default/results.jsonl"
    lr, do = dn_cfg[ds]
    return f"cfg:s{s}_lr{lr}_do{do}", f"results_seed/s{s}_lr{lr}_do{do}/results.jsonl"


def task_cmds(kit):
    """(dataset, model, seed) -> list of (task file, parsed CMD flags) of the G5PRED tasks in wq/done/pair."""
    out = {}
    d = kit / "wq" / "done" / "pair"
    for t in (sorted(d.iterdir(), key=lambda p: p.name) if d.is_dir() else []):
        m = RX_TASK.fullmatch(t.name)
        if not m:
            continue
        cmd = ""
        for line in t.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("CMD="):
                cmd = line[4:]
        tok = cmd.split()
        flags = {k: (tok[tok.index(k) + 1] if k in tok and tok.index(k) + 1 < len(tok) else None) for k in ("--out", "--dataset", "--model", "--src")}
        flags["script"] = tok[0] if tok else ""
        out.setdefault((m.group(1), m.group(2), int(m.group(3))), []).append((t.name, flags))
    return out


def bind(kit, mapping, dn_cfg, quelevel_file):
    """ERR-G5-2. Returns (binding per key, unrecognised names, status files read)."""
    D = kit / "p2_results" / "rescore_r2" / "g5_que"
    rel = lambda p: os.path.relpath(p, kit)
    unrec, cands = [], {k: {"npz": [], "status": []} for k in KEYS}
    for p in (sorted(D.iterdir(), key=lambda q: q.name) if D.is_dir() else []):
        if p.name in mapping:
            k = tuple(mapping[p.name]["key"])
            key, kind = (k[0], k[1], int(k[2]), int(k[3])), mapping[p.name]["kind"]
        else:
            m = RX.fullmatch(p.name)
            if not m or not p.is_file():
                unrec.append(rel(p)); continue
            key, kind = (m.group(1), m.group(2), int(m.group(3)), int(m.group(4))), ("npz" if m.group(5) == "npz" else "status")
        if key not in cands or kind not in ("npz", "status") or not p.is_file():
            unrec.append(rel(p)); continue
        cands[key][kind].append(p)
    tasks = task_cmds(kit)
    out, read = {}, []
    for key in KEYS:
        ds, m, f, s = key
        c = cands[key]
        rec = {"key": list(key), "npz": [rel(p) for p in c["npz"]], "status_file": [rel(p) for p in c["status"]], "problems": []}
        src, recf = want_src(key, dn_cfg)
        if not c["npz"]:
            rec["state"] = "缺"; out["|".join(map(str, key))] = rec; continue
        if len(c["npz"]) > 1 or len(c["status"]) > 1:
            rec["problems"].append(("重复未决", f"{len(c['npz'])} .npz / {len(c['status'])} status candidates"))
        if not c["status"]:
            rec["problems"].append(("来源未核", "no status file"))
        for sp in c["status"][:1] if len(c["status"]) == 1 else []:
            read.append(rel(sp))
            with open(sp, encoding="utf-8") as fh:
                st = json.load(fh)
            g = {k: st.get(k) for k in ("dataset", "model", "fold", "seed", "src", "record_file", "level", "scored_file", "script_md5", "matched")}
            rec["status_fields"] = g
            if (g["dataset"], g["model"], g["fold"]) != (ds, m, f):
                rec["problems"].append(("绑定冲突", f"status names {g['dataset']} / {g['model']} / fold {g['fold']}"))
            if g["seed"] != s:
                rec["problems"].append(("绑定冲突", f"status seed {g['seed']}"))
            if g["src"] != src:
                rec["problems"].append(("绑定冲突", f"status src {g['src']} (want {src})"))
            if g["record_file"] != recf:
                rec["problems"].append(("绑定冲突", f"status record_file {g['record_file']} (want {recf})"))
            if g["matched"] is not True:
                rec["problems"].append(("未完成", "matched is not true"))
            if g["level"] != "question" or g["scored_file"] != quelevel_file[ds]:
                rec["problems"].append(("未完成", f"level {g['level']} / scored_file {g['scored_file']}"))
            if g["script_md5"] != RESCORE_MD5:
                rec["problems"].append(("未完成", f"script_md5 {g['script_md5']}"))
        tk = tasks.get((ds, m, s), [])
        rec["task"] = [t for t, _ in tk]
        if not tk:
            rec["problems"].append(("来源未核", "no producing task in wq/done/pair"))
        for t, fl in tk:
            if (fl["--out"] != "p2_results/rescore_r2/g5_que" or fl["--dataset"] != ds or fl["--model"] != m or fl["--src"] != src
                    or not fl["script"].endswith("p2_rescore_pred.py")):
                rec["problems"].append(("绑定冲突", f"task {t}: {fl}"))
        rec["state"] = next((lab for lab in ORDER if any(p[0] == lab for p in rec["problems"])), "绑定")
        out["|".join(map(str, key))] = rec
    return out, unrec, read


def make_view(kit, out, binding):
    """<out>/view: g5_que links under the frozen names for the bound keys; every other input of read_g5 links to kit."""
    view = out / "view"
    q = view / "p2_results" / "rescore_r2" / "g5_que"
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="g5", choices=["g5"])
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--names_only", action="store_true"); ap.add_argument("--map", default="")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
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
    kit = Path(A.kit).resolve()
    out = Path(A.out).resolve() if A.out else kit / "p2_results" / "p2_stats3" / "g5"
    out.mkdir(parents=True, exist_ok=True)
    mapping = json.load(open(A.map, encoding="utf-8")) if A.map else {}
    dc = json.load(open(kit / "pykt-toolkit" / "configs" / "data_config.json", encoding="utf-8"))
    quelevel_file = {ds: dc.get(ds, {}).get("test_file_quelevel") for ds in DN_DS}
    S2.OPENED.clear()
    binding, unrec, status_read = bind(kit, mapping, S3.DN_CFG, quelevel_file)
    view = make_view(kit, out, binding)
    R = S3.Run(argparse.Namespace(kit=str(view), out=str(out), B=A.B, seed=A.seed, names_only=A.names_only, group="g5", allow_s2_md5=""), "g5")
    L = R.L
    L.unrecognised.extend(unrec)
    for rec in binding.values():
        if rec["state"] != "绑定":
            continue
        ds, m, f, s = rec["key"]
        L.add(ds, m, "question_level_pred", "rescore_r2", f, s, "p2_rescore_pred",
              view / "p2_results" / "rescore_r2" / "g5_que" / frozen_name(tuple(rec["key"]), "npz"), role="main",
              bound_to=rec["npz"][0], status=rec["status_file"][0])
    for s in (1, 2):
        c = kit / "results_seed" / f"s{s}_pykt_default" / "results.jsonl"
        if c.exists():
            L.containers.append({"path": f"results_seed/s{s}_pykt_default/results.jsonl", "what": f"G5 / G5b lines, seed {s} (keys read in full mode)"})
    L.expect("re-scored question-level predictions (QIKT, DenoiseKT seeds 1, 2)",
             [(ds, m, "question_level_pred", "rescore_r2", f, s) for ds, m, f, s in KEYS])
    for rec in binding.values():
        if rec["state"] not in ("绑定", "缺"):
            L.notes.append(f"{'|'.join(map(str, rec['key']))}: {rec['state']} ({'; '.join(p[1] for p in rec['problems'])})")
    names = S3.write_ledger(R, "ledger_names")
    counts = {}
    for rec in binding.values():
        counts[rec["state"]] = counts.get(rec["state"], 0) + 1
    with open(out / "binding.json", "w", encoding="utf-8") as fh:
        json.dump({"erratum": "本研究_G5勘误 ERR-G5-2", "p2_stats3g5_md5": md5_raw(__file__), "keys": binding, "states": counts,
                   "unrecognised": unrec, "status_files_read": status_read, "npz_opened": 0}, fh, indent=1, ensure_ascii=False)
    blocked = sum(v for k, v in counts.items() if k not in ("绑定", "缺"))
    print(f"[g5] names-only ledger (erratum binding): {len(L.rows)} rows; unrecognised {len(L.unrecognised)}; missing groups "
          f"{len(names['missing'])}; duplicate keys by name {len(names['duplicates_by_name'])}; blocked keys {blocked}; "
          f"result files opened so far {len(S2.OPENED)}", flush=True)
    if A.names_only:
        return 0
    if L.unrecognised:
        print(f"[g5] STOP: {len(L.unrecognised)} unrecognised name(s); no result file opened (ERR-G5-2 rule 1)", flush=True)
        return 3
    S3.read_g5(R)
    R.res["p2_stats2_md5"] = S2_MD5; R.res["p2_stats3_md5"] = S3_MD5; R.res["p2_stats3g5_md5"] = md5_raw(__file__)
    R.res["binding_states"] = counts
    S3.finish(R)
    return 0


if __name__ == "__main__":
    sys.exit(main())
