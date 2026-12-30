"""Tests of study/p2_stats2_err1.py, the R1-ERR-1 copy of study/p2_stats2.py, on synthetic fixtures only (no real result is read).
1. The frozen fixture suite study/test_p2_stats2.py (MD5 c1759eac409cf74e4f617515ae840379) runs unchanged on the copy.
2. The copy differs from the frozen p2_stats2.py (MD5 d65080d936eea43ba5b7811d4d2174fe) only inside the seed-A window
   lookup of table D (frozen lines 865-869).
3. On a fixture kit where seed A's window_testauc exists only in results_tune/lr<lr>_do<dropout>/<ds>_denoisekt_f<k>/
   results.jsonl, the copy finds 15 window values per dataset (the frozen file finds 10), takes the matching line and not
   the decoys, and every other table is identical between the two files.
python -I study/test_p2_stats2_err1.py [--keep]
"""
import difflib
import hashlib
import json
import shutil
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
sys.path.insert(0, str(HERE))
import p2_stats2 as S0  # noqa: E402
import p2_stats2_err1 as S1  # noqa: E402
import test_p2_stats2 as T  # noqa: E402

FROZEN = {"p2_stats2.py": "d65080d936eea43ba5b7811d4d2174fe", "test_p2_stats2.py": "c1759eac409cf74e4f617515ae840379"}
RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def lf_lines(p):
    return Path(p).read_bytes().replace(b"\r\n", b"\n").decode("utf-8").split("\n")


def test_frozen_files():
    for f, want in FROZEN.items():
        got = _reg_md5((HERE / f).read_bytes().replace(b"\r\n", b"\n"))
        check(f"{f} is the frozen file", got == want, got)


def test_one_hunk():
    a, b = lf_lines(HERE / "p2_stats2.py"), lf_lines(HERE / "p2_stats2_err1.py")
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    inside = all(864 <= op[1] and op[2] <= 869 for op in ops)          # 0-based [864, 869) = frozen lines 865-869
    check("the copy differs only inside the seed-A window lookup (frozen lines 865-869)", ops and inside,
          f"{[(o[0], o[1] + 1, o[2]) for o in ops]}")
    check("the line before the change is the seed-A branch", a[862].strip().startswith("v, st = resolve(rs, lambda r: auc_from_npy"), a[862].strip())


def test_suite_on_copy():
    T.S = S1; T.RES.clear()
    rc = T.main()
    n = len(T.RES); nf = sum(not ok for _, ok in T.RES)
    check("frozen p2_stats2 fixture suite passes unchanged on the copy", rc == 0 and nf == 0 and n >= 51, f"{n - nf}/{n}")


def test_window_lookup(root):
    T.S = S0
    T.make_kit(root)
    expect = {}
    for ds, (lr, do) in S1.DN_CFG.items():
        for f in S1.FOLDS:
            d = root / "results_tune" / f"lr{lr}_do{do}" / f"{ds}_denoisekt_f{f}"; d.mkdir(parents=True, exist_ok=True)
            w = 0.79 + 0.001 * f
            lines = [{"dataset": ds, "model": "denoisekt", "fold": f, "rc": 0, "testauc": 0.5, "window_testauc": 0.111,
                      "train_args": "--learning_rate 0.123 --dropout 0.3"},                                    # decoy: other lr / dropout
                     {"dataset": ds, "model": "denoisekt", "fold": f, "error": "train rc 1", "window_testauc": 0.222,
                      "train_args": f"--learning_rate {lr} --dropout {do}"},                                  # failed line
                     {"dataset": ds, "model": "denoisekt", "fold": f, "rc": 0, "testauc": 0.78, "window_testauc": w,
                      "train_args": f"--learning_rate {lr}  --dropout {do}"}]                                 # the run (extra space)
            with open(d / "results.jsonl", "w") as fh:
                fh.write("\n".join(json.dumps(x) for x in lines) + "\n")
            expect.setdefault(ds, []).append(w)
    o0, o1 = root / "out_frozen", root / "out_err1"
    S0.main(["--kit", str(root), "--B", "60", "--out", str(o0), "--denoise_primary", "window"])
    S1.main(["--kit", str(root), "--B", "60", "--out", str(o1), "--denoise_primary", "window"])
    r0 = json.load(open(o0 / "p2_stats2.json", encoding="utf-8")); r1 = json.load(open(o1 / "p2_stats2.json", encoding="utf-8"))
    d0 = {r["dataset"]: r for r in r0["tables"]["denoisekt"]}; d1 = {r["dataset"]: r for r in r1["tables"]["denoisekt"]}
    for ds in S1.DN_CFG:
        want = (sum(expect[ds]) + 10 * 0.785) / 15
        check(f"{ds}: frozen file finds 10 window values (seeds 1, 2 only)", d0[ds]["window"]["n"] == 10, str(d0[ds]["window"]["n"]))
        check(f"{ds}: copy finds 15 window values, seed A from results_tune (decoys ignored)",
              d1[ds]["window"]["n"] == 15 and abs(d1[ds]["window"]["mean"] - want) < 1e-12, f"{d1[ds]['window']['mean']} vs {want}")
        check(f"{ds}: plain AUC identical in both files", d0[ds]["plain"] == d1[ds]["plain"])
        check(f"{ds}: window verdict pending in the frozen file, decided in the copy",
              d0[ds]["window"]["verdict"].startswith("pending") and not d1[ds]["window"]["verdict"].startswith("pending"),
              f"{d0[ds]['window']['verdict']} / {d1[ds]['window']['verdict']}")
    same = all(json.dumps(r0["tables"][k], sort_keys=True) == json.dumps(r1["tables"][k], sort_keys=True) for k in r0["tables"]
               if k not in ("denoisekt", "repro_gap"))
    check("every table other than D and N2.3 identical between the frozen file and the copy", same and set(r0["tables"]) == set(r1["tables"]))

    def strip_window(rows):                     # N2.3 carries table D's window mean for DenoiseKT; everything else must agree
        out = []
        for r in rows:
            r = json.loads(json.dumps(r))
            for k in ("ours_method", "ours_gain"):
                if isinstance(r.get(k), dict):
                    r[k].pop("window", None)
            out.append(r)
        return json.dumps(out, sort_keys=True)
    check("N2.3: only DenoiseKT's window entries change", strip_window(r0["tables"]["repro_gap"]) == strip_window(r1["tables"]["repro_gap"]))
    wch = [r for r0_, r in zip(r0["tables"]["repro_gap"], r1["tables"]["repro_gap"]) if r0_ != r]
    check("N2.3: the changed rows are DenoiseKT rows", wch and all("DenoiseKT" in r["paper"] for r in wch), str(len(wch)))
    extra = sorted(set(r1["opened_files"]) - set(r0["opened_files"]))
    check("the copy opens only the 15 results_tune files in addition", len(extra) == 15 and all("results_tune" in x for x in extra), str(extra[:3]))


def main():
    keep = "--keep" in sys.argv
    for t in (test_frozen_files, test_one_hunk, test_suite_on_copy):
        try:
            t()
        except Exception:
            traceback.print_exc(); check(t.__name__ + " raised", False)
    root = Path(tempfile.mkdtemp(prefix="p2s2err1_fixture_"))
    try:
        test_window_lookup(root)
    except Exception:
        traceback.print_exc(); check("window lookup test raised", False)
    finally:
        if keep:
            print("fixture kept in", root)
        else:
            shutil.rmtree(root, ignore_errors=True)
    n_fail = sum(not ok for _, ok in RES)
    print(f"\nP2_STATS2_ERR1_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
