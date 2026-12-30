"""Tests of study/p2_stats3g5d.py (G5 erratum, version 4; fixtures T1-T16) on synthetic kits only; no real result is read.
T1-T10 are version 2's fixtures (test_p2_stats3g5b.py), run against version 3 unchanged except for the module and the
access-ledger steps (a content_stage line now sits between full_start and full_end).
T11  plan:115: the registered entry and the four reader / fixture combinations (new-new, new-old, old-new, old-old) on
     an empty synthetic folder, with the old full digests present in the history of the erratum copy.
T12  plan:493 (round 23; :469 then): two same-label predictions of two learners swapped inside one re-scored vector
     (pooled AUC unchanged, learner scores changed): with an independent content record the swap is found before any
     paired inference; without evidence the comparisons are marked '仅核元数据、事件与 AUC'.
T13  plan:493's numbers with the frozen bootstrap (p2_stats3.boot_fold): two learners, five folds, three seeds; one
     same-AUC swap keeps the point gain +1/15 and moves the 2000-draw interval from [-1/15, 3/15] to [+1/15, +1/15];
     the content digests detect it.
T14  producer digest in the status file (npz_content_sha256): right digests pass, one wrong digest stops (exit 7).
T15  independent re-scored .npz as evidence: p within p_tol passes, a changed p fails.
T16  ERR-G5-10: the quantized record (struct_sha256, q_sha256 outside ambiguous positions; as p2_g5_content_record.py
     writes it from the checkpoints): matches the unchanged kit and a 1e-7 shift, fails a 1e-3 shift, an arm swap and a
     changed label.  Version 3's fixtures T1-T15 are carried over with the module and file names changed (T11: old = v3).
The kit is built by the frozen tests' own builders (test_p2_stats3.py make_data / make_g5, MD5 checked) and completed
with status files and G5PRED task files (helpers of test_p2_stats3g5.py, MD5 checked, reused as a dependency).
python -I study/test_p2_stats3g5d.py [--keep]
"""
import builtins
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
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

HERE = Path(__file__).resolve().parent
WANT = {"test_p2_stats3.py": "5aa923cefb6ea64710afc6726682e6b3", "test_p2_stats3g5.py": "2f3c1a9719faf3ab5289ef42d3300076"}
for f, w in WANT.items():
    if _reg_md5((HERE / f).read_bytes()) != w:
        print(f"{f} is not the registered file: refusing to build fixtures from it", flush=True)
        sys.exit(4)
sys.path.insert(0, str(HERE))
import test_p2_stats3 as T3  # noqa: E402
import test_p2_stats3g5 as V1  # noqa: E402   (its module code only defines helpers; its main() is not run)
import p2_stats3 as S3  # noqa: E402
import p2_stats3g5d as G5  # noqa: E402

S2 = S3.S2
RES = []
B_SMALL = 200
D = G5.SCAN


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


@contextlib.contextmanager
def open_log():
    """Every path opened through builtins.open while the block runs, in order (mode included)."""
    log, real = [], builtins.open

    def spy(file, mode="r", *a, **k):
        log.append((str(file), mode))
        return real(file, mode, *a, **k)
    builtins.open = spy
    try:
        yield log
    finally:
        builtins.open = real


def make_kit(root):
    kc, que = T3.make_data(root)
    T3.make_g5(root, que)
    V1.complete_kit(root)
    return root


def run(kit, out, *extra, B=B_SMALL):
    S2.OPENED.clear()
    led = Path(out) / "access_ledger.tsv"
    with open_log() as log, contextlib.redirect_stdout(io.StringIO()) as so:
        rc = G5.main(["--kit", str(kit), "--out", str(out), "--B", str(B), "--seed", "2027", "--access_ledger", str(led)] + list(extra))
    res = json.load(open(Path(out) / "result.json", encoding="utf-8")) if (Path(out) / "result.json").exists() and rc == 0 and "--names_only" not in extra else None
    return rc, res, log, so.getvalue(), led


def opened_under(log, kit, sub, suffix=None):
    base = str((Path(kit) / sub).resolve())
    return [p for p, m in log if str(Path(p).resolve()).startswith(base) and (suffix is None or p.endswith(suffix))]


def jl(p):
    return json.load(open(p, encoding="utf-8"))


def tables(res):
    return json.dumps(res["tables"], sort_keys=True, default=str)


def rows_by(res):
    return {(x["dataset"], x["baseline"]): x for x in res["tables"]["tabD_gains"]}


def content_rows(res):
    return {(x["dataset"], x["baseline"]): x for x in res["tables"]["tabD_content_evidence (plan:493)"]}


def patch_status(p, **kw):
    st = jl(p)
    st.update(kw)
    V1.wjson(p, st)


def save_npz(path, arrs):
    np.savez_compressed(path, **arrs)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def evidence_for(kit, keys=None):
    """A content record of every (or the listed) key, made from the kit as it is (the producer-time state)."""
    out = {}
    for key in G5.KEYS:
        k = "|".join(map(str, key))
        if keys is None or k in keys:
            out[k] = {"content_sha256": G5.content_digest(Path(kit) / D / G5.frozen_name(key, "npz"))}
    G5.CONTENT_READ.clear()
    return {"source": "synthetic producer-time record", "keys": out}


def swap_two_learners(kit, key):
    """Swap the scores of two same-label positions of two different learners in one vector; pooled AUC unchanged."""
    ds = key[0]
    p = Path(kit) / D / G5.frozen_name(key, "npz")
    z = load_npz(p)
    uidq = S3.que_keys(Path(kit), ds)[0]
    uid = uidq[z["row"].astype(np.int64)]
    y, pr = z["y"].astype(int), z["p"].astype(float)
    for lab in (1, 0):
        idx = np.flatnonzero(y == lab)
        for i in idx:
            j = next((j for j in idx if uid[j] != uid[i] and pr[j] != pr[i]), None)
            if j is not None:
                z["p"][i], z["p"][j] = z["p"][j], z["p"][i]
                save_npz(p, z)
                return int(i), int(j), S2.AUCPrep(y, pr).auc(), S2.AUCPrep(y, z["p"]).auc()
    raise RuntimeError("no swappable pair in the synthetic vector")


def stage_t11_history(tmp):
    """Stage inert, hash-pinned copies for T11. The entry reads their bytes only."""
    archive = HERE.parent / "tests" / "fixtures" / "g5_history"
    index = (archive / "index.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != "324c3aa227b79589431176f907c5e276831a80fe04364141613bf3fea698356f":
        raise ValueError("T11 history index changed")
    files = json.loads(index)["files"]
    target = tmp / "t11_history"
    target.mkdir()
    for name in ("p2_stats3g5b.py", "test_p2_stats3g5b.py", "p2_stats3g5c.py", "test_p2_stats3g5c.py"):
        data = (archive / (name + ".txt")).read_bytes()
        if hashlib.sha256(data).hexdigest() != files[name]["text_sha256"]:
            raise ValueError(f"T11 history text changed: {name}")
        if not data or not all(line.startswith(b"#|") for line in data.splitlines()):
            raise ValueError(f"T11 expected comment-only text: {name}")
        path = target / name
        with path.open("xb") as stream:
            stream.write(data)
        if path.read_bytes() != data or G5.md5_raw(path) != hashlib.md5(data).hexdigest():
            raise ValueError(f"T11 identity mismatch: {name}")
    return target


def erratum_text(active, history_full, extra_active=()):
    """A synthetic erratum copy: a version table with full digests (history) and dated G5-ACTIVE-COMBINATION entries."""
    lines = ["# synthetic G5 erratum copy", "", "| file | MD5 |", "|---|---|"] + [f"| {n} | {m} |" for n, m in history_full] + [""]
    for stamp, r, rm, fx, fm in list(extra_active) + ([active] if active else []):
        lines.append(f"G5-ACTIVE-COMBINATION | {stamp} EST | reader {r} {rm} | fixture {fx} {fm}")
    return "\n".join(lines) + "\n"


def entry_run(tmp, name, erratum, reader, fixture, kit):
    out, led = tmp / f"o_t11_{name}", tmp / f"o_t11_{name}_ledger.tsv"
    p = subprocess.run([sys.executable, "-I", "-X", "utf8", str(HERE / "p2_stats3g5d.py"), "--entry", "--reader", str(reader), "--fixture", str(fixture),
                        "--erratum", str(erratum), "--", "--group", "g5", "--kit", str(kit), "--out", str(out), "--names_only",
                        "--access_ledger", str(led)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    bn = jl(out / "binding_names.json") if (out / "binding_names.json").exists() else None
    return p.returncode, bn, out.exists(), led.exists(), p.stdout


def boot_units(spec):
    """plan:493 fixture: two learners (0, 1), each with one positive and one negative; spec = per run (A pos, A neg, B pos, B neg)."""
    li = np.array([0, 0, 1, 1])
    y = np.array([1, 0, 1, 0])
    return [dict(fold=f, prep=S3.prep(y, np.array(spec[(f, s)], float), li)) for f in range(5) for s in range(3)]


def main():
    keep = "--keep" in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="p2s3g5d_fixture_", dir=str(HERE / "tests_1e") if (HERE / "tests_1e").is_dir() else None))
    print(f"test_p2_stats3g5d: p2_stats3g5d {G5.md5_raw(HERE / 'p2_stats3g5d.py')}; this file {G5.md5_raw(Path(__file__))}", flush=True)
    try:
        base = make_kit(tmp / "kit")
        # T1 -------------------------------------------------------------------------------------------
        rc, _, log, so, led = run(base, tmp / "o_t1", "--names_only")
        L1, B1 = jl(tmp / "o_t1" / "ledger_names.json"), jl(tmp / "o_t1" / "binding_names.json")
        st_open = opened_under(log, base, D, ".status.json") + opened_under(log, base, D, ".npz")
        check("T1 names step: 60 rows role main, missing 0, duplicates 0, unrecognised 0; 60 keys name-bound one to one; "
              "status files and prediction files opened 0 (recorded and observed)",
              rc == 0 and L1["n_rows"] == 60 and L1["by_role"] == {"main": 60} and not L1["missing"] and not L1["duplicates_by_name"]
              and not L1["unrecognised"] and B1["states"] == {"名称绑定": 60} and B1["status_files_read"] == 0 and B1["npz_opened"] == 0
              and not st_open, f"rows {L1['n_rows']}, states {B1['states']}, opened in scan folder {len(st_open)}")
        rc, ref, log, so, led = run(base, tmp / "o_ref")
        Bf = jl(tmp / "o_ref" / "binding.json")
        check("T1 full step: 60 keys bound after the status check; the reading runs (exit 0)", rc == 0 and Bf["states"] == {"绑定": 60} and ref is not None,
              f"rc {rc}, states {Bf['states']}")
        # T10: access first, then the status files --------------------------------------------------------
        seq = [(p, m) for p, m in log if p == str(led) or p.endswith(".status.json")]
        first_status = next((i for i, (p, m) in enumerate(seq) if p.endswith(".status.json")), None)
        starts = [i for i, (p, m) in enumerate(seq) if p == str(led) and "a" in m]
        lines = [x.split("\t")[2] for x in led.read_text(encoding="utf-8").splitlines()]
        check("T10 the access ledger gets full_start before the first status file is opened; steps names_only, full_start, content_stage, full_end",
              first_status is not None and len(starts) >= 2 and starts[1] < first_status and lines == ["names_only", "full_start", "content_stage", "full_end"],
              f"ledger steps {lines}, access writes at {starts}, first status at {first_status}")
        REF = rows_by(ref)
        # T2 -------------------------------------------------------------------------------------------
        S2.OPENED.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            rc2 = S3.main(["--group", "g5", "--kit", str(base), "--out", str(tmp / "o_t2"), "--B", str(B_SMALL), "--seed", "2027", "--names_only"])
        led2 = jl(tmp / "o_t2" / "ledger_names.json")
        nmiss = sum(len(v) for v in led2["missing"].values())
        check("T2 frozen ledger reproduced: rows 60, by_role {pred: 60}, unrecognised 0, missing 60",
              rc2 == 0 and led2["n_rows"] == 60 and led2["by_role"] == {"pred": 60} and not led2["unrecognised"] and nmiss == 60,
              f"by_role {led2['by_role']}, missing {nmiss}")
        # T3 -------------------------------------------------------------------------------------------
        for nm, what in (("ednet_qikt_f5_s1.npz", "fold outside 0-4"), (".g5_tmp_14207976.part", "temporary residue"),
                         ("g5_assist2009_qikt_default_f1_s1.npz", "an alias placed directly in the scan folder")):
            k3 = V1.copy_kit(base, tmp / f"kit_t3_{abs(hash(what)) % 10000}")
            (k3 / D / nm).write_bytes(b"x")
            for mode in ("--names_only", None):
                o = tmp / f"o_t3_{abs(hash(what)) % 10000}_{'n' if mode else 'f'}"
                rc, res, log, so, _ = run(k3, o, *([mode] if mode else []))
                bn = jl(o / "binding_names.json")
                touched = opened_under(log, k3, D, ".status.json") + opened_under(log, k3, D, ".npz")
                check(f"T3 unknown name ({what}), {'names step' if mode else 'full reading'}: unrecognised 1, exit 3, status and result files opened 0",
                      rc == 3 and len(bn["unrecognised"]) == 1 and not S2.OPENED and not touched and res is None and not (o / "binding.json").exists(),
                      f"rc {rc}, opened {len(S2.OPENED)}, touched {len(touched)}")
        # T4 -------------------------------------------------------------------------------------------
        cases = {
            "alias _s01 in the scan folder (ambiguous)": (("assist2009", "qikt", 1, 1), "重复未决", [("assist2009", "qikt")], True,
                                                         lambda k: shutil.copy(k / D / "assist2009_qikt_f1_s1.npz", k / D / "assist2009_qikt_f1_s01.npz")),
            "qikt name, cfg status (wrong arm)": (("nips_task34", "qikt", 2, 1), "绑定冲突", [("nips_task34", "qikt")], False,
                                                  lambda k: patch_status(k / D / "nips_task34_qikt_f2_s1.status.json", src="cfg:s1_lr0.001_do0.05")),
            "DenoiseKT AS2009 lr1e-3_do0.05 (wrong configuration)": (("assist2009", "denoisekt", 3, 2), "绑定冲突", [("assist2009", b) for b in S3.DN_BASE], False,
                                                                     lambda k: patch_status(k / D / "assist2009_denoisekt_f3_s2.status.json", src="cfg:s2_lr0.001_do0.05",
                                                                                            record_file="results_seed/s2_lr0.001_do0.05/results.jsonl")),
            "name s1, status seed 2 (wrong seed)": (("ednet", "qikt", 4, 1), "绑定冲突", [("ednet", "qikt")], False,
                                                    lambda k: patch_status(k / D / "ednet_qikt_f4_s1.status.json", seed=2)),
        }
        for i, (nm, (key, state, hit, by_name, mk)) in enumerate(cases.items()):
            k4 = V1.copy_kit(base, tmp / f"kit_t4_{i}")
            mk(k4)
            kk = "|".join(map(str, key))
            rc_n, _, _, _, _ = run(k4, tmp / f"o_t4_{i}_n", "--names_only")
            st_n = jl(tmp / f"o_t4_{i}_n" / "binding_names.json")["keys"][kk]["state"]
            rc_s, _, log_s, _, _ = run(k4, tmp / f"o_t4_{i}_s")
            rc, res, log, _, _ = run(k4, tmp / f"o_t4_{i}", "--allow_blocked")
            bd = jl(tmp / f"o_t4_{i}" / "binding.json")
            st = bd["keys"][kk]["state"]
            R4 = rows_by(res) if res else {}
            cand = {str((k4 / p).resolve()) for p in bd["keys"][kk]["npz"]}
            opened = [o for o in (res or {}).get("opened_files", []) if str(Path(o).resolve()) in cand]
            opened_stop = opened_under(log_s, k4, D, ".npz")
            others_same = all(R4[k]["verdict"] == REF[k]["verdict"] for k in REF if k not in hit)
            check(f"T4 {nm}: names step {'blocks it (' + state + ')' if by_name else 'binds it by name'}; full reading exit 6 with no "
                  f"prediction opened; with --allow_blocked the key is {state}, affected comparisons 未完成, its .npz opened 0 times, others unchanged",
                  rc_n == 0 and st_n == (state if by_name else "名称绑定") and rc_s == 6 and not opened_stop and rc == 0 and st == state
                  and all(R4[k]["verdict"] == "未完成" for k in hit) and not opened and others_same,
                  f"names {st_n}, stop rc {rc_s}, state {st}, affected {[R4.get(k, {}).get('verdict') for k in hit]}, opened {len(opened)}")
        # T9: only matched changed --------------------------------------------------------------------------
        k9 = V1.copy_kit(base, tmp / "kit_t9")
        patch_status(k9 / D / "nips_task34_denoisekt_f0_s1.status.json", matched=False)
        rc_n, _, _, _, _ = run(k9, tmp / "o_t9_n", "--names_only")
        same_names = all((tmp / "o_t9_n" / f).read_bytes() == (tmp / "o_t1" / f).read_bytes() for f in ("ledger_names.json", "binding_names.json", "ledger_names.md"))
        rc_s, _, log_s, _, _ = run(k9, tmp / "o_t9_s")
        rc9, r9, log9, _, _ = run(k9, tmp / "o_t9", "--allow_blocked")
        b9 = jl(tmp / "o_t9" / "binding.json")["keys"]["nips_task34|denoisekt|0|1"]
        npz9 = str((k9 / D / "nips_task34_denoisekt_f0_s1.npz").resolve())
        opened9 = [o for o in (r9 or {}).get("opened_files", []) if str(Path(o).resolve()) == npz9] + \
                  [p for p, m in log9 if str(Path(p).resolve()) == npz9] + [p for p, m in log_s if p.endswith(".npz")]
        R9 = rows_by(r9) if r9 else {}
        check("T9 only matched changed (false): names-step ledger and binding byte-identical to the unchanged kit; the full reading "
              "stops (exit 6) before any prediction; with --allow_blocked the key is 未完成, its .npz never opened, NIPS34 comparisons 未完成",
              rc_n == 0 and same_names and rc_s == 6 and rc9 == 0 and b9["state"] == "未完成" and not opened9
              and all(R9[("nips_task34", b)]["verdict"] == "未完成" for b in S3.DN_BASE),
              f"same {same_names}, stop {rc_s}, state {b9['state']}, opened {len(opened9)}")
        # T5: two legal layouts ---------------------------------------------------------------------------
        rc1, n1, _, _, _ = run(base, tmp / "o_t5_n1", B=2000)
        k5 = V1.copy_kit(base, tmp / "kit_t5_n2")
        (k5 / "g5_alias").mkdir()
        mp = {}
        for key in G5.KEYS:
            ds, m, f, s = key
            tag = "default" if m == "qikt" else "cfg_" + "_".join(S2.DN_CFG[ds])
            for kind, ext in (("npz", "npz"), ("status", "status.json")):
                old = k5 / D / G5.frozen_name(key, kind)
                new = k5 / "g5_alias" / f"g5_{ds}_{m}_{tag}_f{f}_s{s}.{ext}"
                os.rename(old, new)
                mp[f"g5_alias/{new.name}"] = {"key": [ds, m, f, s], "kind": kind}
        V1.wjson(k5 / "alias_map.json", mp)
        rc2, n2, _, _, _ = run(k5, tmp / "o_t5_n2", "--map", str(k5 / "alias_map.json"), B=2000)
        check("T5 two legal layouts (frozen names in the scan folder; aliases outside it bound by the declared one-to-one map), "
              "B 2000 seed 2027: result tables identical", rc1 == 0 and rc2 == 0 and tables(n1) == tables(n2), f"rc {rc1}/{rc2}")
        k5b = V1.copy_kit(k5, tmp / "kit_t5_bad")
        mp2 = dict(mp)
        first = next(iter(mp))
        mp2["g5_alias/extra_copy.npz"] = dict(mp[first])
        shutil.copy(k5b / first, k5b / "g5_alias" / "extra_copy.npz")
        V1.wjson(k5b / "alias_map.json", mp2)
        rc3, _, log3, _, _ = run(k5b, tmp / "o_t5_bad", "--map", str(k5b / "alias_map.json"))
        check("T5 a map that is not one to one (two aliases for one key and kind): exit 3, nothing opened",
              rc3 == 3 and not S2.OPENED and not [p for p, m in log3 if p.endswith(".npz") or p.endswith(".status.json")], f"rc {rc3}")
        # T6 -------------------------------------------------------------------------------------------
        import p2_stats3d as S3D
        k6 = tmp / "kit_t6"
        k6.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            rc6 = S3D.main(["--kit", str(k6), "--out", str(tmp / "o_t6"), "--names_only"])
        check("T6 g2d unaffected: p2_stats3d.py accepts the unchanged p2_stats3.py / p2_stats2.py", rc6 == 0, f"rc {rc6}")
        # T7 -------------------------------------------------------------------------------------------
        for dep in ("p2_stats3.py", "p2_stats2.py"):
            t7 = tmp / f"tamper_{dep[:-3]}"
            t7.mkdir()
            for f in ("p2_stats2.py", "p2_stats3.py", "p2_stats3d.py", "p2_stats3g5d.py"):
                shutil.copy(HERE / f, t7 / f)
            b = (t7 / dep).read_bytes()
            i = b.index(b"This study: statistics")
            (t7 / dep).write_bytes(b[:i] + b"This study: Statistics" + b[i + len(b"This study: statistics"):])
            rcs = {}
            for script in ("p2_stats3g5d.py", "p2_stats3d.py"):
                o = tmp / f"o_t7_{dep[:-3]}_{script[:-3]}"
                p = subprocess.run([sys.executable, "-I", str(t7 / script), "--kit", str(base), "--out", str(o), "--names_only"],
                                   capture_output=True, text=True)
                rcs[script] = (p.returncode, (o / "ledger_names.json").exists())
            check(f"T7 tampered {dep}: p2_stats3g5d.py and p2_stats3d.py both refuse (exit 4) before any ledger",
                  all(v == (4, False) for v in rcs.values()), str(rcs))
        # T8 -------------------------------------------------------------------------------------------
        S2.OPENED.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            rc8 = S3.main(["--group", "g5", "--kit", str(base), "--out", str(tmp / "o_t8"), "--B", "2000", "--seed", "2027"])
        fz = jl(tmp / "o_t8" / "result.json") if rc8 == 0 else None
        check("T8 frozen p2_stats3 read as if ALLOW_MISSING (it reads by path): the nine rows equal p2_stats3g5d's",
              rc8 == 0 and json.dumps(fz["tables"]["tabD_gains"], sort_keys=True) == json.dumps(n1["tables"]["tabD_gains"], sort_keys=True), f"rc {rc8}")
        # T11: plan:115, the four combinations at the registered entry ---------------------------------------
        new_r, new_f = HERE / "p2_stats3g5d.py", HERE / "test_p2_stats3g5d.py"
        history = stage_t11_history(tmp)
        old_r, old_f = history / "p2_stats3g5c.py", history / "test_p2_stats3g5c.py"
        v2_r, v2_f = history / "p2_stats3g5b.py", history / "test_p2_stats3g5b.py"
        v1_r, v1_f = HERE / "p2_stats3g5.py", HERE / "test_p2_stats3g5.py"
        md = {p: G5.md5_raw(p) for p in (new_r, new_f, old_r, old_f, v2_r, v2_f, v1_r, v1_f)}
        hist = [(p.name, md[p]) for p in (v1_r, v1_f, v2_r, v2_f, old_r, old_f)]                       # full old digests in the version record
        old_active = ("2026-12-13 07:35", "study/p2_stats3g5c.py", md[old_r], "study/test_p2_stats3g5c.py", md[old_f])
        new_active = ("2026-12-13 12:00", "study/p2_stats3g5d.py", md[new_r], "study/test_p2_stats3g5d.py", md[new_f])
        empty = tmp / "kit_t11_empty"
        empty.mkdir()
        er = tmp / "erratum_t11.md"
        er.write_text(erratum_text(new_active, hist, extra_active=[old_active]), encoding="utf-8")
        combos = {"new-new": (new_r, new_f), "new-old": (new_r, old_f), "old-new": (old_r, new_f), "old-old": (old_r, old_f)}
        got = {n: entry_run(tmp, n, er, r, f, empty) for n, (r, f) in combos.items()}
        nn = got["new-new"]
        check("T11 new reader with new fixture: the entry admits it and the names stage runs (exit 0; status files read 0, prediction files opened 0)",
              nn[0] == 0 and nn[1] is not None and nn[1]["status_files_read"] == 0 and nn[1]["npz_opened"] == 0, f"rc {nn[0]}; {nn[4][-300:]}")
        for n in ("new-old", "old-new", "old-old"):
            g = got[n]
            check(f"T11 {n}: the entry refuses (exit 4) before the reader runs; no output folder, no access-ledger line, nothing opened",
                  g[0] == 4 and g[1] is None and not g[2] and not g[3], f"rc {g[0]}; {g[4][-200:]}")
        # the copy carries the full new digests only in its history (no effective entry for them): every combination refused
        er2 = tmp / "erratum_t11_hist_only.md"
        er2.write_text(erratum_text(None, hist + [(new_r.name, md[new_r]), (new_f.name, md[new_f])], extra_active=[old_active]), encoding="utf-8")
        g2 = {n: entry_run(tmp, "h_" + n, er2, r, f, empty)[0] for n, (r, f) in combos.items() if n != "old-old"}
        check("T11 full new digests written in the copy but no effective entry for them (the latest entry names version 3): "
              "new-new, new-old and old-new all refused (exit 4); a digest that merely appears in the copy admits nothing",
              all(v == 4 for v in g2.values()) and len(g2) == 3, str(g2))
        er3 = tmp / "erratum_t11_tie.md"
        tie = ("2026-12-13 12:00", "study/p2_stats3g5c.py", md[old_r], "study/test_p2_stats3g5c.py", md[old_f])
        er3.write_text(erratum_text(new_active, hist, extra_active=[tie]), encoding="utf-8")
        g3 = entry_run(tmp, "tie", er3, new_r, new_f, empty)[0]
        er4 = tmp / "erratum_t11_none.md"
        er4.write_text(erratum_text(None, hist + [(new_r.name, md[new_r]), (new_f.name, md[new_f])]), encoding="utf-8")
        g4 = entry_run(tmp, "none", er4, new_r, new_f, empty)[0]
        check("T11 two entries sharing the latest stamp, or no effective entry at all (digests only in tables): refused (exit 4)",
              g3 == 4 and g4 == 4, f"tie {g3}, none {g4}")
        S2.OPENED.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            rc_self = G5.main(["--kit", str(empty), "--out", str(tmp / "o_t11_self"), "--names_only", "--erratum", str(er), "--fixture", str(old_f),
                               "--access_ledger", str(tmp / "o_t11_self.tsv")])
        check("T11 the reader repeats the check when called with --erratum: new reader with the old fixture refused (exit 4), nothing written",
              rc_self == 4 and not (tmp / "o_t11_self").exists() and not (tmp / "o_t11_self.tsv").exists(), f"rc {rc_self}")
        # T12: plan:493, a same-AUC swap inside one re-scored vector ------------------------------------------
        ev = evidence_for(base)
        V1.wjson(tmp / "evidence_base.json", ev)
        rc_e, r_e, _, _, _ = run(base, tmp / "o_t12_ok", "--content_evidence", str(tmp / "evidence_base.json"))
        CE = content_rows(r_e) if r_e else {}
        check("T12 unchanged kit with a content record of all 60 keys: exit 0, every comparison 预测字节已核 (60/60 keys), table-D rows identical to the reading without evidence",
              rc_e == 0 and all(v["content_check"] == "预测字节已核" for v in CE.values()) and len(CE) == 9
              and json.dumps(r_e["tables"]["tabD_gains"], sort_keys=True) == json.dumps(ref["tables"]["tabD_gains"], sort_keys=True), f"rc {rc_e}")
        CR = content_rows(ref)
        check("T12 no evidence at all: each of the 9 comparisons is marked 仅核元数据、事件与 AUC; the registered statistics are computed as before (exit 0)",
              all(v["content_check"] == G5.NO_CONTENT and v["content_verified"] == 0 for v in CR.values()) and len(CR) == 9)
        k12 = V1.copy_kit(base, tmp / "kit_t12")
        key12 = ("assist2009", "denoisekt", 0, 1)
        i12, j12, auc0, auc1 = swap_two_learners(k12, key12)
        rc_s, r_s, log_s, so_s, _ = run(k12, tmp / "o_t12_swap", "--content_evidence", str(tmp / "evidence_base.json"))
        b12 = jl(tmp / "o_t12_swap" / "binding.json")
        check("T12 swapped vector, pooled AUC unchanged, with the content record: found before any paired inference (exit 7; key 内容不符; "
              "no result.json; read_g5 never ran)",
              auc0 == auc1 and rc_s == 7 and b12["keys"]["assist2009|denoisekt|0|1"]["state"] == "内容不符" and r_s is None
              and not (tmp / "o_t12_swap" / "result.json").exists() and not S2.OPENED and "Table D gains" not in so_s,
              f"auc equal {auc0 == auc1}, rc {rc_s}, frozen opened {len(S2.OPENED)}")
        rc_a, r_a, _, _, _ = run(k12, tmp / "o_t12_allow", "--content_evidence", str(tmp / "evidence_base.json"), "--allow_blocked")
        RA = rows_by(r_a) if r_a else {}
        check("T12 the same with --allow_blocked: the three AS2009 comparisons 未完成, the other six as without interference",
              rc_a == 0 and all(RA[("assist2009", b)]["verdict"] == "未完成" for b in S3.DN_BASE)
              and all(RA[k]["verdict"] == REF[k]["verdict"] for k in REF if k[0] != "assist2009"), f"rc {rc_a}")
        rc_n2, r_n2, _, _, _ = run(k12, tmp / "o_t12_noev")
        RN, CN = (rows_by(r_n2), content_rows(r_n2)) if r_n2 else ({}, {})
        check("T12 the swapped vector without evidence: the reading runs (exit 0), the AS2009 point gains equal the unswapped ones, and the "
              "comparisons are marked 仅核元数据、事件与 AUC",
              rc_n2 == 0 and all(abs(RN[("assist2009", b)]["boot_plain"]["d"] - REF[("assist2009", b)]["boot_plain"]["d"]) < 1e-12 for b in S3.DN_BASE)
              and all(CN[("assist2009", b)]["content_check"] == G5.NO_CONTENT for b in S3.DN_BASE), f"rc {rc_n2}")
        # T13: plan:493's numbers through the frozen bootstrap ----------------------------------------------
        same = (0.5, 0.5, 0.5, 0.5)
        tgt = {(f, s): same for f in range(5) for s in range(3)}
        bas = dict(tgt)
        u, w = (0.1, 0.9, 0.6, 0.4), (0.6, 0.4, 0.1, 0.9)            # AUC .25 both; learner A: 0 vs 1, learner B: 1 vs 0
        tgt[(0, 0)], bas[(0, 0)] = u, w
        tgt[(1, 0)], bas[(1, 0)] = (0.5, 0.5, 0.6, 0.4), (0.5, 0.5, 0.4, 0.6)   # gains: AA 0, AB +0.75, BB +1
        tgt[(2, 0)], bas[(2, 0)] = (1.0, 0.0, 0.6, 0.4), (1.0, 0.0, 0.4, 0.6)   # gains: AA 0, AB +0.25, BB +1
        bt0 = S3.boot_fold(boot_units(tgt), boot_units(bas), 2, 2000, S2.rng_for(2027, "tabD|plan493"))
        tgt2, bas2 = dict(tgt), dict(bas)
        tgt2[(0, 0)], bas2[(0, 0)] = w, u                              # the swap: same AUC, learner scores exchanged
        bt1 = S3.boot_fold(boot_units(tgt2), boot_units(bas2), 2, 2000, S2.rng_for(2027, "tabD|plan493"))
        f15 = 1 / 15
        ok0 = abs(bt0["d"] - f15) < 1e-12 and abs(bt0["ci"][0] + f15) < 1e-12 and abs(bt0["ci"][1] - 3 * f15) < 1e-12
        ok1 = abs(bt1["d"] - f15) < 1e-12 and abs(bt1["ci"][0] - f15) < 1e-12 and abs(bt1["ci"][1] - f15) < 1e-12
        same_auc = abs(S2.auc_plain([1, 0, 1, 0], u) - S2.auc_plain([1, 0, 1, 0], w)) < 1e-15
        dz = tmp / "t13"
        dz.mkdir()
        save_npz(dz / "prod.npz", {"row": np.array([0, 0, 1, 1], np.int32), "pos": np.array([1, 2, 1, 2], np.int32), "y": np.array([1, 0, 1, 0], np.int8), "p": np.array(u)})
        save_npz(dz / "swap.npz", {"row": np.array([0, 0, 1, 1], np.int32), "pos": np.array([1, 2, 1, 2], np.int32), "y": np.array([1, 0, 1, 0], np.int8), "p": np.array(w)})
        det = G5.content_digest(dz / "prod.npz") != G5.content_digest(dz / "swap.npz")
        G5.CONTENT_READ.clear()
        check("T13 plan:493 fixture through the frozen boot_fold (two learners, 5 folds x 3 seeds, B 2000, seed 2027): before the swap "
              "+1/15 [-1/15, 3/15]; after a same-AUC swap +1/15 [+1/15, +1/15]; the content digests differ, so the swap is detectable",
              ok0 and ok1 and same_auc and det, f"before {bt0['d']:.6f} {bt0['ci']}, after {bt1['d']:.6f} {bt1['ci']}")
        # T14: producer digest in the status file ----------------------------------------------------------
        k14 = V1.copy_kit(base, tmp / "kit_t14")
        for key in G5.KEYS:
            k = "|".join(map(str, key))
            patch_status(k14 / D / G5.frozen_name(key, "status"), npz_content_sha256=ev["keys"][k]["content_sha256"])
        rc14, r14, _, _, _ = run(k14, tmp / "o_t14")
        C14 = content_rows(r14) if r14 else {}
        k14b = V1.copy_kit(k14, tmp / "kit_t14b")
        patch_status(k14b / D / "ednet_qikt_f2_s2.status.json", npz_content_sha256="0" * 64)
        rc14b, _, _, so14b, _ = run(k14b, tmp / "o_t14b")
        st14b = jl(tmp / "o_t14b" / "binding.json")["keys"]["ednet|qikt|2|2"]["state"]
        check("T14 producer digests in the status files: all right -> exit 0, every comparison 预测字节已核; one wrong -> exit 7, key 内容不符, no paired inference",
              rc14 == 0 and all(v["content_check"] == "预测字节已核" for v in C14.values()) and rc14b == 7 and st14b == "内容不符"
              and not (tmp / "o_t14b" / "result.json").exists(), f"rc {rc14}/{rc14b}, state {st14b}")
        # T15: an independent re-scored vector as evidence ---------------------------------------------------
        ind = tmp / "independent"
        ind.mkdir()
        key15 = ("nips_task34", "qikt", 3, 2)
        z = load_npz(base / D / G5.frozen_name(key15, "npz"))
        z["p"] = z["p"] + 1e-9
        save_npz(ind / "rescored.npz", z)
        V1.wjson(tmp / "evidence_ind.json", {"source": "synthetic independent re-scoring", "keys": {"nips_task34|qikt|3|2": {"npz": "independent/rescored.npz", "p_tol": 1e-6}}})
        rc15, r15, _, _, _ = run(base, tmp / "o_t15", "--content_evidence", str(tmp / "evidence_ind.json"))
        b15 = jl(tmp / "o_t15" / "binding.json")["keys"]
        z["p"][0] = z["p"][0] + 0.25
        save_npz(ind / "rescored.npz", z)
        rc15b, _, _, _, _ = run(base, tmp / "o_t15b", "--content_evidence", str(tmp / "evidence_ind.json"))
        check("T15 independent re-scored .npz: p within 1e-6 -> 预测字节已核 for that key and exit 0 (other keys 缺凭据); one p changed -> exit 7",
              rc15 == 0 and b15["nips_task34|qikt|3|2"]["content"].startswith("预测字节已核") and b15["nips_task34|qikt|0|1"]["content"] == "缺凭据"
              and rc15b == 7, f"rc {rc15}/{rc15b}")
        # T16: ERR-G5-10, the quantized record written from the checkpoints ----------------------------------
        import p2_g5_content_record as REC
        qev = {"source": "synthetic quantized record", "keys": {}}
        cross = True
        for key in G5.KEYS:
            k = "|".join(map(str, key))
            npz = base / D / G5.frozen_name(key, "npz")
            qr = G5.quantized_record(npz)
            z = load_npz(npz)
            qd, amb = REC.quantized_digest(z["p"], 256, 2e-5)
            cross &= qd == qr["q_sha256"] and REC.struct_digest(z) == qr["struct_sha256"] and [int(i) for i in amb] == qr["ambiguous_idx"]
            qev["keys"][k] = qr
        G5.CONTENT_READ.clear()
        V1.wjson(tmp / "evidence_q.json", qev)
        check("T16 the reader's quantized record equals the one p2_g5_content_record.py computes from the same arrays (60 keys; independent code)", cross)
        rc16, r16, _, _, _ = run(base, tmp / "o_t16", "--content_evidence", str(tmp / "evidence_q.json"))
        C16 = content_rows(r16) if r16 else {}
        check("T16 unchanged kit with the quantized record: exit 0, all nine comparisons 预测字节已核, table-D rows identical to the reading without evidence",
              rc16 == 0 and all(v["content_check"] == "预测字节已核" for v in C16.values()) and len(C16) == 9
              and json.dumps(r16["tables"]["tabD_gains"], sort_keys=True) == json.dumps(ref["tables"]["tabD_gains"], sort_keys=True), f"rc {rc16}")
        k16 = V1.copy_kit(base, tmp / "kit_t16_tol")
        p16 = k16 / D / "ednet_denoisekt_f2_s1.npz"
        z = load_npz(p16)
        z["p"] = np.clip(z["p"] + 1e-7, 0.0, 1.0)
        save_npz(p16, z)
        rc16b, _, _, _, _ = run(k16, tmp / "o_t16_tol", "--content_evidence", str(tmp / "evidence_q.json"))
        z["p"] = np.clip(z["p"] + 1e-3, 0.0, 1.0)
        save_npz(p16, z)
        rc16c, _, _, _, _ = run(k16, tmp / "o_t16_far", "--content_evidence", str(tmp / "evidence_q.json"))
        check("T16 tolerance: every prediction of one vector moved by 1e-7 (a CPU / GPU difference) still matches (exit 0); moved by 1e-3 -> exit 7",
              rc16b == 0 and rc16c == 7, f"rc {rc16b}/{rc16c}")
        k16s = V1.copy_kit(base, tmp / "kit_t16_swap")
        a_, b_ = k16s / D / "assist2009_qikt_f0_s1.npz", k16s / D / "assist2009_denoisekt_f0_s1.npz"
        os.rename(a_, k16s / "tmp_swap.npz"); os.rename(b_, a_); os.rename(k16s / "tmp_swap.npz", b_)
        rc16d, _, _, _, _ = run(k16s, tmp / "o_t16_swap", "--content_evidence", str(tmp / "evidence_q.json"))
        bd16 = jl(tmp / "o_t16_swap" / "binding.json")["keys"]
        k16y = V1.copy_kit(base, tmp / "kit_t16_y")
        py_ = k16y / D / "nips_task34_qikt_f1_s2.npz"
        z = load_npz(py_)
        z["y"][0] = 1 - z["y"][0]
        save_npz(py_, z)
        rc16e, _, _, _, _ = run(k16y, tmp / "o_t16_y", "--content_evidence", str(tmp / "evidence_q.json"))
        check("T16 the QIKT and DenoiseKT vectors of one fold and seed swapped -> both keys 内容不符, exit 7; one label changed -> exit 7",
              rc16d == 7 and bd16["assist2009|qikt|0|1"]["state"] == "内容不符" and bd16["assist2009|denoisekt|0|1"]["state"] == "内容不符" and rc16e == 7,
              f"rc {rc16d}/{rc16e}")
    except Exception:
        traceback.print_exc()
        check("test run raised", False)
    finally:
        if keep:
            print("fixtures kept in", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    n_fail = sum(not ok for _, ok in RES)
    print(f"\nP2_STATS3G5D_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
