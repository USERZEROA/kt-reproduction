"""Tests of study/p2_stats3g5.py (G5 erratum, ERR-G5-4 fixtures T1-T8) on synthetic kits only; no real result is read.
The synthetic kit is built by the frozen tests' own builders (test_p2_stats3.py make_data / make_g5, MD5 checked), and
its status files and G5PRED task files are then written in the form p2_rescore_pred.py / stage_r2_p2.sh write them.
python -I study/test_p2_stats3g5.py [--keep]
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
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
TEST_S3_MD5 = "5aa923cefb6ea64710afc6726682e6b3"          # study/test_p2_stats3.py (frozen with p2_stats3.py, 12-11 00:44)
if _reg_md5((HERE / "test_p2_stats3.py").read_bytes()) != TEST_S3_MD5:
    print("test_p2_stats3.py is not the frozen file: refusing to build fixtures from it", flush=True)
    sys.exit(4)
sys.path.insert(0, str(HERE))
import test_p2_stats3 as T3  # noqa: E402
import p2_stats3 as S3  # noqa: E402
import p2_stats3g5 as G5  # noqa: E402

S2 = S3.S2
RES = []
B_SMALL = 200


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def wjson(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def complete_kit(root):
    """Status files with every field p2_rescore_pred.py writes, and the 12 producing tasks in wq/done/pair."""
    D = root / "p2_results" / "rescore_r2" / "g5_que"
    for key in G5.KEYS:
        ds, m, f, s = key
        src, recf = G5.want_src(key, S2.DN_CFG)
        wjson(D / f"{ds}_{m}_f{f}_s{s}.status.json",
              {"dataset": ds, "model": m, "fold": f, "seed": s, "src": src, "record_file": recf, "record_line": 0, "ckpt": "ckpts/x",
               "device": "cuda", "script": "p2_rescore_pred.py", "script_md5": G5.RESCORE_MD5, "level": "question",
               "scored_file": "test_sequences_quelevel.csv", "n_rows": 1, "bad_rows": 0, "n_positions": 1, "tol": 2e-4,
               "abs_diff_saved_vs_recorded": 0.0, "abs_diff_evaluate_vs_recorded": 0.0, "matched": True, "npz": f"{ds}_{m}_f{f}_s{s}.npz"})
    W = root / "wq" / "done" / "pair"
    W.mkdir(parents=True, exist_ok=True)
    job = 14205240
    for ds in G5.DN_DS:
        for m in G5.ARMS:
            for s in (1, 2):
                job += 1
                src, _ = G5.want_src((ds, m, 0, s), S2.DN_CFG)
                (W / f"0045_p2r2_g5pred_{ds}_{m}_s{s}__{job}").write_text(
                    f"NAME=p2r2_g5pred_{ds}_{m}_s{s}\nENV=\nCMD=../study/p2_rescore_pred.py --out p2_results/rescore_r2/g5_que --dataset {ds} "
                    f"--model {m} --folds 0,1,2,3,4 --src {src}\nEST=40\nMEM=16\nRAM=12\nGPUS=a5000\nSRC_JOB=-\n", encoding="utf-8")


def make_kit(root):
    kc, que = T3.make_data(root)
    T3.make_g5(root, que)
    complete_kit(root)
    return root


def copy_kit(src, dst):
    shutil.copytree(src, dst, symlinks=True)
    return dst


def run_g5(kit, out, *extra, B=B_SMALL):
    S2.OPENED.clear()
    rc = G5.main(["--kit", str(kit), "--out", str(out), "--B", str(B), "--seed", "2027"] + list(extra))
    res = json.load(open(out / "result.json", encoding="utf-8")) if (out / "result.json").exists() and rc == 0 else None
    return rc, res


def run_frozen(kit, out, *extra, B=B_SMALL):
    S2.OPENED.clear()
    rc = S3.main(["--group", "g5", "--kit", str(kit), "--out", str(out), "--B", str(B), "--seed", "2027"] + list(extra))
    res = json.load(open(out / "result.json", encoding="utf-8")) if (out / "result.json").exists() and rc == 0 else None
    return rc, res


def tables(res):
    return json.dumps(res["tables"], sort_keys=True, default=str)


def rows_by(res):
    return {(x["dataset"], x["baseline"]): x for x in res["tables"]["tabD_gains"]}


def main():
    keep = "--keep" in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="p2s3g5_fixture_", dir=str(HERE / "tests_1e") if (HERE / "tests_1e").is_dir() else None))
    try:
        base = make_kit(tmp / "kit")
        # T1 ------------------------------------------------------------------------------------------------
        rc, _ = run_g5(base, tmp / "o_t1", "--names_only")
        led = json.load(open(tmp / "o_t1" / "ledger_names.json", encoding="utf-8"))
        bd = json.load(open(tmp / "o_t1" / "binding.json", encoding="utf-8"))
        check("T1 60 keys restored: 60 rows role main, missing 0, duplicates 0, unrecognised 0; binding 60 keys one to one",
              rc == 0 and led["n_rows"] == 60 and led["by_role"] == {"main": 60} and not led["missing"] and not led["duplicates_by_name"]
              and not led["unrecognised"] and bd["states"] == {"绑定": 60} and bd["npz_opened"] == 0,
              f"rows {led['n_rows']}, by_role {led['by_role']}, states {bd['states']}")
        # T2 ------------------------------------------------------------------------------------------------
        rc, _ = run_frozen(base, tmp / "o_t2", "--names_only")
        led2 = json.load(open(tmp / "o_t2" / "ledger_names.json", encoding="utf-8"))
        nmiss = sum(len(v) for v in led2["missing"].values())
        check("T2 frozen ledger reproduced: rows 60, by_role {pred: 60}, unrecognised 0, missing 60",
              rc == 0 and led2["n_rows"] == 60 and led2["by_role"] == {"pred": 60} and not led2["unrecognised"] and nmiss == 60,
              f"by_role {led2['by_role']}, missing {nmiss}")
        # T3 ------------------------------------------------------------------------------------------------
        for nm, what in (("ednet_qikt_f5_s1.npz", "fold outside 0-4"), (".g5_tmp_14207976.part", "temporary residue")):
            k3 = copy_kit(base, tmp / f"kit_t3_{what[:4]}")
            (k3 / "p2_results" / "rescore_r2" / "g5_que" / nm).write_bytes(b"x")
            rc, res = run_g5(k3, tmp / f"o_t3_{what[:4]}")
            bd3 = json.load(open(tmp / f"o_t3_{what[:4]}" / "binding.json", encoding="utf-8"))
            check(f"T3 unknown name ({what}): unrecognised 1, exit 3, result files opened 0",
                  rc == 3 and len(bd3["unrecognised"]) == 1 and not S2.OPENED and res is None, f"rc {rc}, opened {len(S2.OPENED)}")
        # T4 ------------------------------------------------------------------------------------------------
        rc, ref = run_g5(base, tmp / "o_ref")
        REF = rows_by(ref)
        D = "p2_results/rescore_r2/g5_que"
        cases = {
            "alias _s01 (ambiguous)": (("assist2009", "qikt", 1, 1), "重复未决", [("assist2009", "qikt")],
                                       lambda k: shutil.copy(k / D / "assist2009_qikt_f1_s1.npz", k / D / "assist2009_qikt_f1_s01.npz")),
            "qikt name, cfg status (wrong arm)": (("nips_task34", "qikt", 2, 1), "绑定冲突", [("nips_task34", "qikt")],
                                                  lambda k: patch_status(k / D / "nips_task34_qikt_f2_s1.status.json", src="cfg:s1_lr0.001_do0.05")),
            "DenoiseKT AS2009 lr1e-3_do0.05 (wrong configuration)": (("assist2009", "denoisekt", 3, 2), "绑定冲突",
                                                                     [("assist2009", b) for b in S3.DN_BASE],
                                                                     lambda k: patch_status(k / D / "assist2009_denoisekt_f3_s2.status.json",
                                                                                            src="cfg:s2_lr0.001_do0.05",
                                                                                            record_file="results_seed/s2_lr0.001_do0.05/results.jsonl")),
            "name s1, status seed 2 (wrong seed)": (("ednet", "qikt", 4, 1), "绑定冲突", [("ednet", "qikt")],
                                                    lambda k: patch_status(k / D / "ednet_qikt_f4_s1.status.json", seed=2)),
        }
        for i, (nm, (key, state, hit, mk)) in enumerate(cases.items()):
            k4 = copy_kit(base, tmp / f"kit_t4_{i}")
            mk(k4)
            rc, res = run_g5(k4, tmp / f"o_t4_{i}")
            bd4 = json.load(open(tmp / f"o_t4_{i}" / "binding.json", encoding="utf-8"))
            st = bd4["keys"]["|".join(map(str, key))]["state"]
            R4 = rows_by(res) if res else {}
            cand = {str((k4 / p).resolve()) for p in bd4["keys"]["|".join(map(str, key))]["npz"]}
            opened = [o for o in (res or {}).get("opened_files", []) if str(Path(o).resolve()) in cand]
            others_same = all(R4[k]["verdict"] == REF[k]["verdict"] for k in REF if k not in hit)
            check(f"T4 {nm}: key {state}; affected comparisons 未完成; its .npz opened 0 times; other comparisons unchanged",
                  rc == 0 and st == state and all(R4[k]["verdict"] == "未完成" for k in hit) and not opened and others_same,
                  f"state {st}, affected {[R4[k]['verdict'] for k in hit]}, opened {len(opened)}")
        # T5 ------------------------------------------------------------------------------------------------
        rc1, n1 = run_g5(base, tmp / "o_t5_n1", B=2000)
        k5 = copy_kit(base, tmp / "kit_t5_n2")
        mp = {}
        for key in G5.KEYS:
            ds, m, f, s = key
            tag = "default" if m == "qikt" else "cfg_" + "_".join(S2.DN_CFG[ds])
            for kind, ext in (("npz", "npz"), ("status", "status.json")):
                old = k5 / D / G5.frozen_name(key, kind)
                new = old.with_name(f"g5_{ds}_{m}_{tag}_f{f}_s{s}.{ext}")
                os.rename(old, new)
                mp[new.name] = {"key": [ds, m, f, s], "kind": kind}
        wjson(k5 / "alias_map.json", mp)
        rc2, n2 = run_g5(k5, tmp / "o_t5_n2", "--map", str(k5 / "alias_map.json"), B=2000)
        check("T5 two namings (frozen names vs explicit aliases bound by the map), B 2000 seed 2027: result tables identical",
              rc1 == 0 and rc2 == 0 and tables(n1) == tables(n2), f"rc {rc1}/{rc2}")
        # T6 ------------------------------------------------------------------------------------------------
        import p2_stats3d as S3D
        k6 = tmp / "kit_t6"
        k6.mkdir()
        rc6 = S3D.main(["--kit", str(k6), "--out", str(tmp / "o_t6"), "--names_only"])
        check("T6 g2d unaffected: p2_stats3d.py accepts the unchanged p2_stats3.py / p2_stats2.py", rc6 == 0, f"rc {rc6}")
        # T7 ------------------------------------------------------------------------------------------------
        for dep in ("p2_stats3.py", "p2_stats2.py"):
            t7 = tmp / f"tamper_{dep[:-3]}"
            t7.mkdir()
            for f in ("p2_stats2.py", "p2_stats3.py", "p2_stats3d.py", "p2_stats3g5.py"):
                shutil.copy(HERE / f, t7 / f)
            b = (t7 / dep).read_bytes()
            i = b.index(b"This study: statistics")                       # one byte inside the module docstring
            (t7 / dep).write_bytes(b[:i] + b"This study: Statistics" + b[i + len(b"This study: statistics"):])
            rcs = {}
            for script in ("p2_stats3g5.py", "p2_stats3d.py"):
                o = tmp / f"o_t7_{dep[:-3]}_{script[:-3]}"
                p = subprocess.run([sys.executable, "-I", str(t7 / script), "--kit", str(base), "--out", str(o), "--names_only"],
                                   capture_output=True, text=True)
                rcs[script] = (p.returncode, (o / "ledger_names.json").exists())
            check(f"T7 tampered {dep}: p2_stats3g5.py and p2_stats3d.py both refuse (exit 4) before any ledger",
                  all(v == (4, False) for v in rcs.values()), str(rcs))
        # T8 ------------------------------------------------------------------------------------------------
        rc8, fz = run_frozen(base, tmp / "o_t8", B=2000)
        check("T8 frozen p2_stats3 read as if ALLOW_MISSING (it reads by path): the nine rows equal p2_stats3g5's",
              rc8 == 0 and json.dumps(fz["tables"]["tabD_gains"], sort_keys=True) == json.dumps(n1["tables"]["tabD_gains"], sort_keys=True),
              f"rc {rc8}")
    except Exception:
        traceback.print_exc()
        check("test run raised", False)
    finally:
        if keep:
            print("fixtures kept in", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    n_fail = sum(not ok for _, ok in RES)
    print(f"\nP2_STATS3G5_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed", flush=True)
    return 1 if n_fail else 0


def patch_status(p, **kw):
    st = json.load(open(p, encoding="utf-8"))
    st.update(kw)
    wjson(p, st)


if __name__ == "__main__":
    sys.exit(main())
