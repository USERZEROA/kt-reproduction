"""Fixtures of study/p2_stats3ir_err1.py (addendum 1f part 7, 1F-P7-IRA-2..5), synthetic data only, CPU. A full synthetic IRA kit
(study/tests_1f/test_p2_ira_parallel.make_full_kit: designed AUCs, all five gain cells) with the AS2015 checkpoint folders moved to
the kt20 layout <kit>/pykt-toolkit/examples/ckpt_kt20/results_p2ir_<arm>_s<seed>/assist2015_<model>_f<fold>/.../<ckpt>/ (records
point there, as the real ones do). Three readings by the registered reader (p2_stats3ir2 over p2_stats3ir, B = 2000, seed 2027):
the reference (every file present), the "first reading" with the 45 AS2015 KC-level files absent (the situation of job
14227839), and p2_ira_parallel.py on both; then the erratum reader after the files are back:
  E1 the first reading on the kit without the AS2015 files: AS2015 sparseKT 未完成, the other four judged (the defect reproduced);
  E2 erratum reader, files absent: the names step lists the 45 files as missing, exit 5, no result file opened; --names_only
     exit 0 with the same counts;
  E3 erratum reader, files present: the cell's point, interval, raw p, label and the two described single-variant contrasts
     equal the reference reading's (same substream "IRA|sparsekt|assist2015"); the files read are exactly the 45 of the names
     step;
  E4 erratum Holm over five (the cell's new p and the first reading's other four raw p) equals the reference reading's Holm p
     row by row; the first reading's labels and Holm p are listed next to it unchanged;
  E5 the shared-substream version's erratum Holm equals the reference parallel version's; the plan:371 side-by-side on the
     erratum table equals p2_ira_holm371.parallel on the reference gains;
  E6 the cell's 27 seed combinations: designed min -0.25, max 0, no "跨 0" mark, mean = point (1e-12);
  E7 the first reading's sparseKT identity fixture not ok -> 未判定 (1F-IRA-9);
  E8 two checkpoint folders in one fold folder: that cell is missing by name, exit 5, nothing opened;
  E9 the first reading's result.json absent: exit 5, nothing opened; an unrecognised name in results_p2ir: exit 3;
  E10 stdout carries counts only; a reader file that is not the registered one is refused (exit 4).
make_err1_kit(root) is also used by study/tests_1f/test_p2_part7_entries.py.
python -I study/tests_1f/test_p2_stats3ir_err1.py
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
import test_p2_ira_parallel as PX  # noqa: E402  (make_full_kit; imports p2_stats3ir2, which swaps the published values)
import p2_stats2 as S2  # noqa: E402
import p2_stats3ir as IR  # noqa: E402
import p2_ira_parallel as PP  # noqa: E402
import p2_ira_holm371 as H  # noqa: E402
import p2_stats3ir_err1 as E  # noqa: E402

RES = []
GK = "gains (decision cells; Holm family = the gains judged here)"
ARMS3 = ("sparsekt_soft", "sparsekt_topk", "sakt")


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def md5(p):
    return _reg_md5(Path(p).read_bytes())


def ckroot(root):
    return root / "pykt-toolkit" / "examples" / "ckpt_kt20"


def make_err1_kit(root):
    """make_full_kit, then the AS2015 checkpoint folders moved to the kt20 layout (records rewritten to point there)."""
    PX.make_full_kit(root)
    for arm in ARMS3:
        model, emb, s0 = IR.ARMS[arm]
        for s in (s0, 1, 2):
            fj = root / "results_p2ir" / f"{arm}_s{s}" / "results.jsonl"
            recs = [json.loads(l) for l in open(fj, encoding="utf-8") if l.strip()]
            for r in recs:
                if r["dataset"] == "assist2015":
                    f = r["fold"]
                    new = (ckroot(root) / f"results_p2ir_{arm}_s{s}" / f"assist2015_{model}_f{f}" / f"assist2015_{model}_{emb}_ckpt_kt20"
                           / f"results_p2ir_{arm}_s{s}" / f"assist2015_{model}_f{f}_1_0_0.2")
                    new.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(r["ckpt"], str(new)); r["ckpt"] = str(new)
            with open(fj, "w", encoding="utf-8") as fh:
                fh.write("".join(json.dumps(r) + "\n" for r in recs))


def as2015_gz(root):
    return sorted(ckroot(root).rglob("*_test_predictions.txt.gz"))


def stash(root, hold):
    hold.mkdir(exist_ok=True); moved = []
    for i, g in enumerate(as2015_gz(root)):
        shutil.move(str(g), str(hold / f"{i}.gz")); moved.append((g, hold / f"{i}.gz"))
    return moved


def unstash(moved):
    for g, h in moved:
        shutil.move(str(h), str(g))


def run_ir(root, out):
    with contextlib.redirect_stdout(io.StringIO()):
        rc = IR.main(["--kit", str(root), "--out", str(out), "--B", "2000", "--seed", "2027"])
        rp = PP.main(["--kit", str(root), "--out", str(out), "--result", str(out / "result.json")]) if rc == 0 else None
    return rc, rp


def run_e(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = E.main(args)
    return rc, buf.getvalue(), list(S2.OPENED)


def main():
    print(f"md5 p2_stats3ir_err1.py {md5(P2 / 'p2_stats3ir_err1.py')}  this fixture {md5(Path(__file__))}", flush=True)
    root = Path(tempfile.mkdtemp(prefix="ira_err1_"))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            make_err1_kit(root)
        n_gz = len(as2015_gz(root))
        ref, first = root / "o_ref", root / "o_first"
        rc_ref, rp_ref = run_ir(root, ref)
        moved = stash(root, root / "hold")
        rc_f, rp_f = run_ir(root, first)
        G0 = {(g["family"], g["dataset"]): g for g in json.load(open(ref / "result.json", encoding="utf-8"))["tables"][GK]}
        G1 = {(g["family"], g["dataset"]): g for g in json.load(open(first / "result.json", encoding="utf-8"))["tables"][GK]}
        cell = ("sparsekt", "assist2015")
        check("E1 the first reading without the 45 AS2015 KC-level files: AS2015 sparseKT 未完成 ('no KC-level prediction file'), "
              "the other four gains judged as in the reference",
              n_gz == 45 and rc_ref == 0 and rp_ref == 0 and rc_f == 0 and rp_f == 0 and G1[cell]["boot"] is None and G1[cell]["verdict"] == "未完成"
              and any("no KC-level prediction file" in p for p in G1[cell]["problems"])
              and all(G1[k]["boot"] == G0[k]["boot"] for k in G0 if k != cell), f"gz {n_gz}")
        o = root / "e_missing"
        rc, out, opened = run_e(["--kit", str(root), "--out", str(o), "--first", str(first / "result.json")])
        ln = json.load(open(o / "ledger_names.json", encoding="utf-8"))
        miss = [v for k, v in ln["missing"].items() if "KC-level" in k]
        check("E2 files absent: names step lists the 45 KC-level files as missing cells, exit 5, no result file opened, no result written",
              rc == 5 and miss and len(miss[0]) == 45 and not opened and not (o / "result.json").exists(), out[-300:])
        rc_n, out_n, opened_n = run_e(["--kit", str(root), "--out", str(root / "e_names"), "--first", str(first / "result.json"), "--names_only"])
        check("E2b --names_only: exit 0, KC-level files found 0 of 45, nothing opened", rc_n == 0 and "found 0 of 45" in out_n and not opened_n, out_n)
        unstash(moved)
        o = root / "e_full"
        rc, out, opened = run_e(["--kit", str(root), "--out", str(o), "--first", str(first / "result.json")])
        r = json.load(open(o / "result.json", encoding="utf-8")) if rc == 0 else {"tables": {}}
        T = r["tables"]
        row = T.get("cell (erratum reread, 1E-0-3)", {})
        b, b0 = row.get("boot") or {}, G0[cell]["boot"]
        same = all(b.get(k) == b0.get(k) for k in ("d", "d_per_fold", "ci", "p", "n_learners", "B", "n_nan_replicates")) and row.get("verdict") == G0[cell]["verdict"]
        same_desc = all(row.get(f"described_{a}_minus_sakt") == G0[cell].get(f"described_{a}_minus_sakt") for a in ("sparsekt_soft", "sparsekt_topk"))
        gz_open = {x for x in opened if x.endswith("_test_predictions.txt.gz")}
        check("E3 files present: exit 0; point, interval, raw p, label and the two described contrasts equal the reference reading's; "
              "the files read are the 45 of the names step",
              rc == 0 and same and same_desc and len(gz_open) == 45 and row.get("kc_files_read_equal_names_step") is True,
              json.dumps({"rc": rc, "same": same, "desc": same_desc, "gz": len(gz_open)}))
        five = T.get("gains_erratum_version (Holm over five; four from the first reading)", [])
        ok4 = len(five) == 5 and all(abs(g["p_holm_erratum"] - G0[(g["family"], g["dataset"])]["p_holm"]) < 1e-15 for g in five)
        ok4b = all(g.get("first_reading_p_holm") == G1[(g["family"], g["dataset"])]["p_holm"] for g in five) and \
            all(g["verdict"] == G1[(g["family"], g["dataset"])]["verdict"] for g in five if (g["family"], g["dataset"]) != cell) and \
            [g for g in five if (g["family"], g["dataset"]) == cell][0]["first_reading_verdict"] == "未完成"
        check("E4 erratum Holm over five equals the reference reading's Holm p row by row; the first reading's labels and Holm p "
              "listed unchanged next to it", ok4 and ok4b)
        Pref = {(x["family"], x["dataset"]): x for x in json.load(open(ref / "parallel_shared_ranges.json", encoding="utf-8"))["rows"]}
        sh = T.get("shared-substream version (erratum Holm)", [])
        ok5 = isinstance(sh, list) and len(sh) == 5 and all(abs(x["p_holm_erratum"] - Pref[(x["family"], x["dataset"])]["p_holm_parallel"]) < 1e-15 for x in sh)
        p371 = T.get("plan:371 side-by-side (erratum version)", [])
        r371 = H.parallel([G0[(f, d)] for f, d in IR.GAINS])
        ok5b = len(p371) == 5 and all(a["p_holm_parallel"] == c["p_holm_parallel"] and a["direction"] == c["direction"] for a, c in zip(p371, r371))
        check("E5 shared-substream version: erratum Holm equals the reference parallel version's; plan:371 side-by-side equals "
              "p2_ira_holm371.parallel on the reference gains", ok5 and ok5b)
        sr = row.get("seed_ranges (27 combinations)") or {}
        check("E6 the cell's 27 seed combinations: min -0.25, max 0, no 跨 0 mark (max = 0), mean = point (1e-12)",
              sr.get("n_combinations") == 27 and sr.get("n_complete") == 27 and abs(sr["min"] + 0.25) < 1e-12 and abs(sr["max"]) < 1e-12
              and sr["spans_0"] is False and abs(sr["mean_minus_point"]) < 1e-12, json.dumps({k: sr.get(k) for k in ("min", "max", "spans_0")}))
        bad = json.load(open(first / "result.json", encoding="utf-8")); bad["tables"]["identity_fixtures"]["sparsekt (1F-IRA-9)"]["ok"] = False
        fb = root / "first_badid.json"; json.dump(bad, open(fb, "w", encoding="utf-8"))
        rc7, out7, _ = run_e(["--kit", str(root), "--out", str(root / "e_badid"), "--first", str(fb)])
        r7 = json.load(open(root / "e_badid" / "result.json", encoding="utf-8"))["tables"]["cell (erratum reread, 1E-0-3)"] if rc7 == 0 else {}
        check("E7 the first reading's sparseKT identity fixture not ok: 未判定（变体身份夹具未通过）, no interval",
              rc7 == 0 and r7.get("verdict") == "未判定（变体身份夹具未通过）" and r7.get("boot") is None)
        g = as2015_gz(root)[0]; extra = g.parent.parent / "second_ckpt"; extra.mkdir(); (extra / "config.json").write_text("{}")
        rc8, out8, op8 = run_e(["--kit", str(root), "--out", str(root / "e_two"), "--first", str(first / "result.json")])
        shutil.rmtree(extra)
        check("E8 two checkpoint folders in one fold folder: that cell is missing by name, exit 5, nothing opened",
              rc8 == 5 and "found 44 of 45" in out8 and not op8, out8[-200:])
        rc9, out9, op9 = run_e(["--kit", str(root), "--out", str(root / "e_nofirst"), "--first", str(root / "none.json")])
        (root / "results_p2ir" / "stray.txt").write_text("x")
        rc9b, out9b, op9b = run_e(["--kit", str(root), "--out", str(root / "e_stray"), "--first", str(first / "result.json")])
        (root / "results_p2ir" / "stray.txt").unlink()
        check("E9 the first reading's result absent: exit 5, nothing opened; an unrecognised name: exit 3, nothing opened",
              rc9 == 5 and not op9 and rc9b == 3 and not op9b, f"{rc9} {rc9b}")
        lines = [l for l in out.strip().splitlines()]
        check("E10 stdout: counts only", lines and all(l.startswith("[ira_err1]") or l.startswith("P2_STATS3IR_ERR1_DONE") for l in lines)
              and all("0." not in l for l in lines), out[-300:])
        t = Path(tempfile.mkdtemp(prefix="ira_err1_md5_"))
        try:
            (t / "p2").mkdir()
            for f in ("p2_stats3ir_err1.py", "p2_stats3ir2.py", "p2_stats3ir.py", "p2_stats3.py", "p2_stats2.py", "p2_ira_parallel.py", "p2_ira_holm371.py"):
                shutil.copy(P2 / f, t / "p2" / f)
            with open(t / "p2" / "p2_ira_holm371.py", "a", encoding="utf-8") as fh:
                fh.write("# changed\n")
            p = subprocess.run([sys.executable, "-I", str(t / "p2" / "p2_stats3ir_err1.py"), "--kit", str(t), "--out", str(t / "o")], capture_output=True, text=True)
            check("E10b a reader file that is not the registered one: refused (exit 4)", p.returncode == 4 and "refused" in p.stdout, p.stdout[-200:])
        finally:
            shutil.rmtree(t, ignore_errors=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    n_fail = sum(not x for x in RES)
    print(f"P2_STATS3IR_ERR1_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
