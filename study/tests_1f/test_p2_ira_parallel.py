"""Fixtures of study/p2_ira_parallel.py (addendum 1f part 6, 1F-PR-IRA-7), synthetic data only, CPU. A full synthetic IRA kit
(all five gain cells: AS2015 KC level; NIPS34, AL2005, BD2006 question level; four learners, labels (1, 1, 0, 0), each
(arm, seed) with a designed AUC of 1, 0.75, 0.5, 0.25 or 0) is read by the registered reader (p2_stats3ir2 over
p2_stats3ir, B = 2000, seed 2027), then p2_ira_parallel.py runs on the same kit and the reading's result.json:
  P1 the two NIPS34 comparisons draw from the one substream IRA|shared|nips_task34: identical learner weights in all 2000
     draws (replayed); the other three gains are the registered values; Holm over the five raw p of this version;
  P2 the worked example of 9.8.4: raw p 0.009 -> 0.013 with 0.011, 0.400, 0.600, 0.800 moves the 0.011 row from 0.045 to
     0.055, labels unchanged;
  P3 seed-combination ranges: 9 combinations for AT-DKT, 27 for sparseKT; designed minima / maxima; "跨 0" only for
     min < 0 < max (a range with min = 0 and one with max = 0 are not marked); mean of the combinations = the registered
     point estimate (1e-12);
  P4 counts-only stdout; a not-registered reader file is refused (exit 4).
make_full_kit(root) is also used by study/tests_1f/test_p2_new_entries.py.
python -I study/tests_1f/test_p2_ira_parallel.py
"""
import contextlib
import copy
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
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
P2 = HERE.parent
sys.path.insert(0, str(P2)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(P2.parent / "pykt-toolkit"))
import test_p2_ira_preread as PR  # noqa: E402  (kit helpers; imports p2_stats3ir2, which swaps the published values)
import p2_stats2 as S2  # noqa: E402
import p2_stats3ir as IR  # noqa: E402
import p2_ira_parallel as PP  # noqa: E402

RES = []
Y = (1, 1, 0, 0)
P = {1.0: (0.9, 0.9, 0.2, 0.2), 0.75: (0.8, 0.5, 0.5, 0.5), 0.5: (0.5, 0.5, 0.5, 0.5), 0.25: (0.5, 0.5, 0.8, 0.5), 0.0: (0.2, 0.2, 0.9, 0.9)}
# designed AUC per (dataset, arm) for the arm's seeds (default seed, 1, 2)
DESIGN = {("assist2015", "sparsekt_soft"): (1.0, 1.0, 1.0), ("assist2015", "sparsekt_topk"): (0.0, 0.25, 0.5),
          ("assist2015", "sakt"): (0.75, 0.75, 0.75),
          ("nips_task34", "sparsekt_soft"): (1.0, 0.75, 0.5), ("nips_task34", "sparsekt_topk"): (1.0, 1.0, 1.0),
          ("nips_task34", "sakt"): (0.75, 0.75, 1.0),
          ("nips_task34", "atdkt"): (1.0, 1.0, 1.0), ("nips_task34", "dkt"): (0.75, 0.75, 0.75),
          ("algebra2005", "atdkt"): (1.0, 0.75, 0.5), ("algebra2005", "dkt"): (0.75, 0.75, 0.75),
          ("bridge2algebra2006", "atdkt"): (1.0, 0.75, 1.0), ("bridge2algebra2006", "dkt"): (0.75, 0.75, 0.75)}
WANT = {("sparsekt", "assist2015"): (27, -0.25, 0.0, False), ("sparsekt", "nips_task34"): (27, -0.25, 0.25, True),
        ("atdkt", "algebra2005"): (9, -0.25, 0.25, True), ("atdkt", "bridge2algebra2006"): (9, 0.0, 0.25, False),
        ("atdkt", "nips_task34"): (9, 0.25, 0.25, False)}


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def make_full_kit(root):
    """Every IRA cell present (5 arms where registered, 5 folds x 3 seeds) with the designed AUC per (dataset, arm, seed)."""
    PR.kc_test_file(root, "assist2015", [(u, Y) for u in (1, 2, 3, 4)])
    starts = {ds: PR.que_test_files(root, ds, [(u, [11, 12, 13, 14]) for u in (1, 2, 3, 4)]) for ds in ("nips_task34", "algebra2005", "bridge2algebra2006")}
    for ds, arms in IR.CELLS.items():
        for arm in arms:
            for k, s in enumerate((IR.ARMS[arm][2], 1, 2)):
                p = P[DESIGN[(ds, arm)][k]]
                for f in range(5):
                    if ds == "assist2015":
                        PR.write_run(root, ds, arm, f, s, "kc", [(Y, p)] * 4)
                    else:
                        PR.write_run(root, ds, arm, f, s, "que", [(i, int(starts[ds][i]) + j, str(11 + j), Y[j], p[j]) for i in range(4) for j in range(4)])


CAP = []


def main():
    print(f"md5 p2_ira_parallel.py {_reg_md5((P2 / 'p2_ira_parallel.py').read_bytes())}  this fixture "
          f"{_reg_md5(Path(__file__).read_bytes())}", flush=True)
    a = [0.009, 0.011, 0.400, 0.600, 0.800]; b = [0.013, 0.011, 0.400, 0.600, 0.800]
    check("P2 worked example of 9.8.4: raw p 0.009 -> 0.013 moves the 0.011 row's Holm value from 0.045 to 0.055",
          abs(PP.holm(a)[1] - 0.045) < 1e-12 and abs(PP.holm(b)[1] - 0.055) < 1e-12 and PP.holm(a) == S2.holm(a))
    root = Path(tempfile.mkdtemp(prefix="ira_par_"))
    try:
        make_full_kit(root)
        out = root / "o"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = IR.main(["--kit", str(root), "--out", str(out), "--B", "2000", "--seed", "2027"])
        reg = json.load(open(out / "result.json", encoding="utf-8"))
        G = {(g["family"], g["dataset"]): g for g in reg["tables"][PR.GAIN_KEY]}
        check("the registered reader judges all five synthetic gains (identity fixtures pass, all 15 runs per arm)",
              rc == 0 and all(g.get("boot") for g in G.values()), json.dumps({str(k): g["verdict"] for k, g in G.items()}, ensure_ascii=False))
        bc = IR.boot_combo

        def cap(arms, w, nL, B, rng):
            CAP.append({"arms": arms, "w": dict(w), "nL": nL, "B": B, "rng0": copy.deepcopy(rng)})
            return bc(arms, w, nL, B, rng)
        IR.boot_combo = cap
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc2 = PP.main(["--kit", str(root), "--out", str(out), "--result", str(out / "result.json")])
        finally:
            IR.boot_combo = bc
        r = json.load(open(out / "parallel_shared_ranges.json", encoding="utf-8"))
        rows = {(x["family"], x["dataset"]): x for x in r["rows"]}
        draws = []
        for c in CAP:
            g = copy.deepcopy(c["rng0"]); draws.append([tuple(g.integers(0, c["nL"], c["nL"])) for _ in range(c["B"])])
        check("P1 the two NIPS34 comparisons are re-drawn with the shared substream: two calls, the same 2000 learner-weight draws",
              rc2 == 0 and len(CAP) == 2 and draws[0] == draws[1] and all(rows[(f, "nips_task34")]["version"].startswith("共用子流") for f in ("sparsekt", "atdkt")),
              f"calls {len(CAP)}")
        ref = PR._rng_for(2027, "IRA|shared|nips_task34")
        check("P1 the shared draws are those of IRA|shared|nips_task34 with seed 2027", draws and draws[0][:50] == [tuple(ref.integers(0, CAP[0]["nL"], CAP[0]["nL"])) for _ in range(50)])
        same3 = all(rows[k]["p_raw"] == G[k]["boot"]["p"] for k in (("sparsekt", "assist2015"), ("atdkt", "algebra2005"), ("atdkt", "bridge2algebra2006")))
        ps = [rows[k]["p_raw"] for k in [(f, d) for f, d in IR.GAINS]]
        check("P1 the other three gains carry the registered raw p; Holm over the five raw p of this version, on its own",
              same3 and [rows[k]["p_holm_parallel"] for k in [(f, d) for f, d in IR.GAINS]] == S2.holm(ps))
        ok3 = []
        for k, (n, lo, hi, sp) in WANT.items():
            sr = rows[k]["seed_ranges"]
            ok3.append(sr["n_combinations"] == n == sr["n_complete"] and abs(sr["min"] - lo) < 1e-12 and abs(sr["max"] - hi) < 1e-12
                       and sr["spans_0"] is sp and abs(sr["mean_minus_registered_point"]) < 1e-12)
        check("P3 seed-combination ranges: 27 (sparseKT) and 9 (AT-DKT) combinations with the designed min / max; 跨 0 only for "
              "min < 0 < max (min = 0 on BD2006 and max = 0 on AS2015 are not marked); mean = registered point (1e-12)", all(ok3),
              json.dumps({str(k): [rows[k]["seed_ranges"][x] for x in ("min", "max", "spans_0")] for k in WANT}))
        check("P4 stdout: counts only", all(l.startswith("P2_IRA_PARALLEL_DONE") for l in buf.getvalue().strip().splitlines()))
        t = Path(tempfile.mkdtemp(prefix="ira_par_md5_"))
        try:
            (t / "p2").mkdir()
            for f in ("p2_ira_parallel.py", "p2_stats3ir2.py", "p2_stats3ir.py", "p2_stats3.py", "p2_stats2.py"):
                shutil.copy(P2 / f, t / "p2" / f)
            with open(t / "p2" / "p2_stats3ir.py", "a", encoding="utf-8") as fh:
                fh.write("# changed\n")
            p = subprocess.run([sys.executable, "-I", str(t / "p2" / "p2_ira_parallel.py"), "--out", str(t), "--result", "x"], capture_output=True, text=True)
            check("P4 a reader file that is not the registered one: refused (exit 4)", p.returncode == 4 and "refused" in p.stdout, p.stdout[-200:])
        finally:
            shutil.rmtree(t, ignore_errors=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    n_fail = sum(not x for x in RES)
    print(f"P2_IRA_PARALLEL_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
