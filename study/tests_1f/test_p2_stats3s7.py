"""Fixtures of study/p2_stats3s7.py (S7 reading code; addendum 1f part 6, 1F-PR-S7), synthetic JSON files only, CPU, no real
result is read: a temporary kit holds eight files in the adapter's output layout (study/kt19f_finer_audit.py), built to give
known statuses.
  * expectations met: precomputed cells and AS2009 recompute cells pass; official AS2017 recompute reads b -> 不通过 (b),
    符合预期; shortcut-free AS2017 recompute passes;
  * a stored verdict "pass" with raw b = 0.2 -> 不通过 (stored verdict fields ignored);
  * c silent -> c 无响应; d unmeasured -> 未完测; an error record -> 无法运行; readout max |dp| 2e-3 -> 读出不一致（不判）;
    any 不通过 among six conditions makes the cell 不通过 with the union of the checks read (R2-G4-2);
  * a file with another adapter MD5 is not used (缺（内容与登记不符）, 未判（缺）);
  * exposure: n = 4, h = 1 -> 0.578125 per seed, 1 - (3/4)^9 over three seeds; zero exposure and below-threshold
    exposure written apart; detection rate = hits / exposed drawn cuts;
  * names-only opens nothing; a stray file stops the full reading before any file is opened (exit 3); repeat dp flags
    不确定性 without changing the status; f reported apart.
python -I study/tests_1f/test_p2_stats3s7.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2))
import p2_stats3s7 as S7  # noqa: E402

RES = []


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def summ(mx, n=100):
    return {"n": n, "max": mx, "mean": (mx or 0) / 3, "share_gt_tol": 0.5 if (mx or 0) >= 1e-6 else 0.0}


def cond(a=0.0, b=0.0, c=0.05, d=0.0, e=0.0, rep=0.0, readout=0.0, err=None, d_n=100, verdict="IGNORED", exp=(5, 2)):
    if err:
        return {"error": err, "trace": "x"}
    return {"a": summ(a), "b": summ(b), "c": summ(c), "d": summ(d, d_n) if d_n else {"n": 0, "max": None, "mean": None, "share_gt_tol": None},
            "e": summ(e), "rows_with_cut": 300, "batches": 20, "cuts_per_row": 3, "repeat_same_input_max_dp": rep,
            "loader_vs_rebuilt_input_max_dp": 0.0, "f1_reverse": 0.0, "f2_oddflip": 0.0, "f3_pair": 0.0, "f_verdict": "batch-invariant",
            "verdict": verdict, "fails": [], "control_c_responds": True, "rerandomized_params": [],
            "readout_check": {"max_abs_dp": readout, "positions": 1540, "ok": readout <= 1e-6},
            "exposure": {"exposed_draws": exp[0], "exposed_draws_b_ge_tol": exp[1], "detection_rate_given_exposure": None,
                         "exposure_probability_mean_per_row": 0.0, "rows_with_zero_h": 1}}


def doc(ds, v, t, conds, md5=S7.KT19F_MD5, rows=None):
    rows = rows or [{"batch": 0, "row": 0, "len": 8, "n": 4, "h": 1, "triggered": 0}, {"batch": 0, "row": 1, "len": 5, "n": 0, "h": 0, "triggered": 0}]
    return {"script": "kt19f_finer_audit.py", "script_md5": md5, "kt18b_md5": S7.KT18B_MD5, "kt19c_md5": S7.KT19C_MD5,
            "segments_sha256": {"kt18b:predict": "aa"}, "dataset": ds, "version": v, "trend": t, "n_question": 100,
            "trie_training_rows": 300, "trie_rows_cap (smoke)": None, "batches": 20, "batch": 16, "n_cuts": 3, "tol": 1e-6,
            "rows": {"audited": 1, "with_h": 1, "h_total": 1, "n_total": 4, "triggered_total": 0}, "conditions": conds, "rows_detail": rows}


def six(**kw):
    return {c: cond(**kw) for c in S7.CONDS}


def write(root, ds, v, t, obj):
    p = root / "p2_results" / "kt19f_finer" / ds / f"kt19f_{v}_{t}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(p, "w", encoding="utf-8"))
    return p


def base_kit(root):
    for ds in S7.DS:
        for v in S7.VERSIONS:
            for t in S7.TRENDS:
                conds = six(b=0.3) if (ds, v, t) == ("assist2017", "official", "recompute") else six()
                write(root, ds, v, t, doc(ds, v, t, conds))


def run(root, *extra):
    out = root / "out"
    rc = S7.main(["--kit", str(root), "--out", str(out)] + list(extra))
    r = json.load(open(out / "result.json", encoding="utf-8")) if (out / "result.json").exists() else None
    return rc, r, out


def cells(r):
    return {(c["dataset"], c["version"], c["trend"]): c for c in r["cells"]}


def units():
    check("pass needs c > 1e-6 and a, b, d, e measured below 1e-6", S7.cond_status(cond())["status"] == "通过")
    s = S7.cond_status(cond(b=0.2, verdict="pass: prefix-invariant (a,b,d,e) and control c responds"))
    check("stored verdict 'pass' with raw b = 0.2 -> 不通过 reading b (stored verdict ignored)", s["status"] == "不通过" and s["reads"] == ["b"])
    check("c silent (max 0) -> c 无响应", S7.cond_status(cond(c=0.0))["status"] == "c 无响应")
    check("c exactly 1e-6 is not a response (R2-G4-1: max > 1e-6)", S7.cond_status(cond(c=1e-6))["status"] == "c 无响应")
    check("d unmeasured -> 未完测", S7.cond_status(cond(d_n=0))["status"] == "未完测")
    check("error record -> 无法运行", S7.cond_status(cond(err="RuntimeError: x"))["status"] == "无法运行")
    check("readout max |dp| 2e-3 -> 读出不一致（不判） even when b reads", S7.cond_status(cond(readout=2e-3, b=0.3))["status"] == "读出不一致（不判）")
    check("b exactly 1e-6 reads (>= threshold)", S7.cond_status(cond(b=1e-6))["status"] == "不通过")
    s = S7.cond_status(cond(rep=3e-6))
    check("repeat dp 3e-6 flags 不确定性, status unchanged", s["status"] == "通过" and s["nondeterministic"])
    sts = [S7.cond_status(cond())] * 4 + [S7.cond_status(cond(a=0.1)), S7.cond_status(cond(c=0.0))]
    check("R2-G4-2: one 不通过 among six -> 不通过 with the union", S7.aggregate(sts) == ("不通过", ["a"]))
    sts = [S7.cond_status(cond())] * 4 + [S7.cond_status(cond(err="x")), S7.cond_status(cond(c=0.0))]
    check("R2-G4-2: no 不通过 -> 无法运行 before c 无响应", S7.aggregate(sts)[0] == "无法运行")
    check("R2-G4-2: five conditions only -> not 通过", S7.aggregate([S7.cond_status(cond())] * 5)[0] != "通过")
    e = S7.exposure(doc("assist2009", "official", "recompute", six()))
    check("exposure n = 4, h = 1: one seed 0.578125, three seeds 1 - (3/4)^9 (rows with n = 0 left out)",
          abs(e["exposure_probability_one_seed_mean_per_row"] - 0.578125) < 1e-15
          and abs(e["exposure_probability_all_seeds_mean_per_row"] - (1 - 0.75 ** 9)) < 1e-15, json.dumps(e)[:200])
    check("detection per mode summed over the three seeds: 15 exposed, 6 detected, rate 0.4",
          e["detection"]["as_built"]["exposed_drawn_cuts"] == 15 and e["detection"]["as_built"]["exposed_b_ge_tol"] == 6
          and abs(e["detection"]["rerandomised"]["detection_rate_given_exposure"] - 0.4) < 1e-15)
    e0 = S7.exposure(doc("assist2009", "official", "recompute", six(exp=(0, 0))))
    e1 = S7.exposure(doc("assist2009", "official", "recompute", six(exp=(4, 0))))
    check("zero exposure and exposure below threshold written apart", e0["detection"]["as_built"]["text"].startswith("0 次暴露")
          and e1["detection"]["as_built"]["text"] == "暴露 12 次，响应都低于阈值" and e0["detection"]["as_built"]["detection_rate_given_exposure"] is None)


def end_to_end():
    root = Path(tempfile.mkdtemp(prefix="p2s7_fixture_"))
    try:
        base_kit(root)
        S7.OPENED.clear()
        rc, r, out = run(root, "--names_only")
        led = json.load(open(out / "ledger_names.json", encoding="utf-8"))
        check("names-only: 8 of 8 files listed, nothing opened, no result written", rc == 0 and len(led["files"]) == 8 and not led["missing"]
              and not led["unrecognised"] and not S7.OPENED and r is None)
        stray = root / "p2_results" / "kt19f_finer" / "assist2009" / "kt19f_official_recompute_smoke.json"; stray.write_text("{}")
        rc, r, out = run(root)
        check("a smoke / stray file is unrecognised: full reading stops before opening (exit 3)", rc == 3 and not S7.OPENED and r is None)
        stray.unlink()
        rc, r, out = run(root)
        C = cells(r)
        check("expected cells: precomputed and AS2009 recompute pass, 符合预期 (6 cells)",
              all(C[(d, v, t)]["status"] == "通过" and C[(d, v, t)]["match"] == "符合预期" for d in S7.DS for v in S7.VERSIONS for t in S7.TRENDS
                  if not (d == "assist2017" and t == "recompute")))
        c = C[("assist2017", "official", "recompute")]
        check("official AS2017 recompute: 不通过 (b), 符合预期", c["status"] == "不通过" and c["reads"] == ["b"] and c["match"] == "符合预期")
        check("shortcut-free AS2017 recompute passes, 符合预期", C[("assist2017", "shortcut_free", "recompute")]["match"] == "符合预期")
        check("all eight files opened once, listed in the output", rc == 0 and len(r["opened_files"]) == 8 and len(set(r["opened_files"])) == 8)
        txt = (out / "result.md").read_text(encoding="utf-8")
        check("result.md carries exposure lines, the f report and the 1F-S7-6 placement note", "Exposure and detection" in txt
              and "batch-invariant" in txt and "1F-S7-6" in txt)
        # second kit: deviations from the expectations, content checks
        root2 = Path(tempfile.mkdtemp(prefix="p2s7_fixture2_"))
        try:
            base_kit(root2)
            write(root2, "assist2009", "official", "precomputed", doc("assist2009", "official", "precomputed", six(), md5="0" * 32))
            cs = six(); cs["init1_rerand"] = cond(b=0.2, verdict="pass: prefix-invariant (a,b,d,e) and control c responds")
            write(root2, "assist2009", "shortcut_free", "precomputed", doc("assist2009", "shortcut_free", "precomputed", cs))
            cs = six(); cs["init0"] = cond(c=0.0)
            write(root2, "assist2009", "official", "recompute", doc("assist2009", "official", "recompute", cs))
            cs = six(); cs["init2"] = cond(d_n=0)
            write(root2, "assist2009", "shortcut_free", "recompute", doc("assist2009", "shortcut_free", "recompute", cs))
            cs = six(); cs["init2_rerand"] = cond(err="RuntimeError: CUDA error")
            write(root2, "assist2017", "official", "precomputed", doc("assist2017", "official", "precomputed", cs))
            cs = six(); cs["init0"] = cond(readout=2e-3)
            write(root2, "assist2017", "shortcut_free", "precomputed", doc("assist2017", "shortcut_free", "precomputed", cs))
            write(root2, "assist2017", "official", "recompute", doc("assist2017", "official", "recompute", six(a=0.1)))
            cs = six(); del cs["init2_rerand"]
            write(root2, "assist2017", "shortcut_free", "recompute", doc("assist2017", "shortcut_free", "recompute", cs))
            rc, r, out = run(root2)
            C = cells(r)
            c = C[("assist2009", "official", "precomputed")]
            check("another adapter MD5: file not used (缺（内容与登记不符）, 未判（缺）)", c["status"] == "缺（内容与登记不符）" and c["match"] == "未判（缺）"
                  and "conditions" not in c)
            c = C[("assist2009", "shortcut_free", "precomputed")]
            check("stored pass with raw b = 0.2 -> cell 不通过 (b), 不符（照实写）", c["status"] == "不通过" and c["reads"] == ["b"] and c["match"] == "不符（照实写）")
            check("c silent in one condition -> cell c 无响应", C[("assist2009", "official", "recompute")]["status"] == "c 无响应")
            check("d unmeasured in one condition -> cell 未完测", C[("assist2009", "shortcut_free", "recompute")]["status"] == "未完测")
            check("an error record -> cell 无法运行", C[("assist2017", "official", "precomputed")]["status"] == "无法运行")
            c = C[("assist2017", "shortcut_free", "precomputed")]
            check("readout failure -> cell 读出不一致（不判）, condition listed", c["status"] == "读出不一致（不判）" and c["readout_failed_conditions"] == ["init0"])
            c = C[("assist2017", "official", "recompute")]
            check("official AS2017 recompute reading a but not b -> 不通过 (a), 不符（照实写）", c["status"] == "不通过" and c["reads"] == ["a"] and c["match"] == "不符（照实写）")
            check("a file with five conditions is not used", C[("assist2017", "shortcut_free", "recompute")]["status"] == "缺（内容与登记不符）")
            check("files failing the content check are still listed as opened (6 used + 2 refused = 8 opened)", len(r["opened_files"]) == 8)
        finally:
            shutil.rmtree(root2, ignore_errors=True)
        root3 = Path(tempfile.mkdtemp(prefix="p2s7_fixture3_"))
        try:
            base_kit(root3)
            (root3 / "p2_results" / "kt19f_finer" / "assist2017" / "kt19f_official_recompute.json").unlink()
            rc, r, out = run(root3)
            C = cells(r)
            check("a missing file -> 缺, 未判（缺）; the others are read", C[("assist2017", "official", "recompute")]["status"] == "缺"
                  and C[("assist2017", "official", "recompute")]["match"] == "未判（缺）" and len(r["opened_files"]) == 7)
        finally:
            shutil.rmtree(root3, ignore_errors=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


units()
end_to_end()
n_fail = sum(not x for x in RES)
print(f"P2_STATS3S7_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
sys.exit(1 if n_fail else 0)
