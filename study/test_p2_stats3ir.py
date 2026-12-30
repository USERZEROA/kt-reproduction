"""Fixtures of study/p2_stats3ir.py (addendum 1f part 2, IR anchors as amended by C3), synthetic data only, CPU:
  * 1F-IRA-9: pyKT's sparseKT attention: qid_sparseattn keeps the k_index largest scores from row k_index + 1 on;
    qid_accumulative_attn keeps the shortest sorted prefix reaching sparse_ratio;
  * 1F-IRA-8: pyKT's AT-DKT (qiddelxembhistranscembpredcurc, script defaults): l1 = l2 = l3 = 0.5, start 50, both
    auxiliary losses > 0, and switching each off lowers pyKT's training loss by exactly its weighted contribution;
  * the gain estimator: with two arms it is p2_stats3.boot_fold (same draws); topK = 1 - soft and a constant SAKT with
    both classes for every learner give a zero difference in every replicate, CI [0, 0], p = 1 (1F-IRA-7);
  * end to end on a fake kit (frozen test_p2_stats3 data helpers): names-only ledger opens nothing; AS2015 sparseKT gain
    > 0 -> 增益方向复现; NIPS34 sparseKT with identical arms -> 未区分 (CI [0, 0]); NIPS34 AT-DKT below DKT -> 方向相反;
    AL2005 / BD2006 without runs -> 未完成 and their Holm slots kept with p = 1 (5 tests); every gain row carries
    发表口径未核实 and counts 0; absolute values carry no verdict; a stray file stops the full reading before anything opens.
python -I study/test_p2_stats3ir.py
"""
import gzip
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

P2 = Path(__file__).resolve().parent
sys.path.insert(0, str(P2)); sys.path.insert(0, str(P2.parent / "pykt-toolkit"))
sys.argv = [sys.argv[0], "--B", "40"]
import p2_stats2 as S2  # noqa: E402
import p2_stats3 as S3  # noqa: E402
import test_p2_stats3 as T3  # noqa: E402
import p2_stats3ir as IR  # noqa: E402

RES = []


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def units():
    fs = IR.fixture_sparsekt()
    check("1F-IRA-9 sparseKT: top-k and soft-threshold supports as specified", fs["ok"], json.dumps(fs))
    fa = IR.fixture_atdkt()
    check("1F-IRA-8 AT-DKT: l1 = l2 = l3 = 0.5, start 50; both auxiliary losses > 0; each switched off lowers the loss by its weighted term",
          fa["ok"] and fa["l1"] == fa["l2"] == fa["l3"] == 0.5 and fa["start"] == 50, json.dumps(fa))
    rng = np.random.default_rng(3); nL = 40
    uid = np.repeat(np.arange(nL), 10); y = np.tile([0, 1], 200); s = (2 * y - 1) + rng.normal(0, 1, len(y))
    pa = T3.sig(s); pb = T3.sig(s + rng.normal(0, 1, len(y)))
    a = [{"fold": 0, "prep": S2.AUCPrep(y, pa, uid)}]; b = [{"fold": 0, "prep": S2.AUCPrep(y, pb, uid)}]
    r1 = IR.boot_combo({"x": a, "y": b}, {"x": 1.0, "y": -1.0}, nL, 60, np.random.default_rng(7))
    r2 = S3.boot_fold(a, b, nL, 60, np.random.default_rng(7))
    check("two-arm gain estimator = p2_stats3.boot_fold (same draws)", abs(r1["d"] - r2["d"]) < 1e-14 and np.allclose(r1["ci"], r2["ci"]) and r1["p"] == r2["p"])
    soft = [{"fold": 0, "prep": S2.AUCPrep(y, pa, uid)}]; topk = [{"fold": 0, "prep": S2.AUCPrep(y, 1 - pa, uid)}]
    sakt = [{"fold": 0, "prep": S2.AUCPrep(y, np.full(len(y), 0.5), uid)}]
    r3 = IR.boot_combo({"sparsekt_soft": soft, "sparsekt_topk": topk, "sakt": sakt}, {"sparsekt_soft": 0.5, "sparsekt_topk": 0.5, "sakt": -1.0},
                       nL, 200, np.random.default_rng(9))
    check("topK = 1 - soft, constant SAKT, both classes per learner: every replicate 0, CI [0, 0], p = 1",
          abs(r3["d"]) < 1e-12 and r3["ci"] == [0.0, 0.0] and r3["p"] == 1.0, str(r3["ci"]))


def write_run(root, ds, arm, f, s, unit_kind, data, seed):
    model, emb, _ = IR.ARMS[arm]
    targs = " ".join(f"--seed {s} {'' if emb in ('qid', 'qid_sparseattn') else '--emb_type ' + emb}".split())
    run = root / "results_p2ir" / f"{arm}_s{s}"; run.mkdir(parents=True, exist_ok=True)
    ck = root / "ckpts" / f"{ds}_{arm}_f{f}_s{s}"; ck.mkdir(parents=True, exist_ok=True)
    T3.wjson(ck / "config.json", {"params": {"emb_type": emb, "seed": s, "model_name": model, "dataset_name": ds, "fold": f}})
    rec = {"dataset": ds, "model": model, "fold": f, "rc": 0, "ckpt": str(ck), "train_args": targs}
    if unit_kind == "kc":
        uids, lens, Y, REP, strength = data
        r = np.random.default_rng(seed); ys, ps = [], []
        with gzip.open(ck / f"{emb}_test_predictions.txt.gz", "wt", encoding="utf8") as fh:
            for i, L in enumerate(lens):
                t = [int(v) for v in Y[i][1:]]
                p = [float(T3.sig((2 * v - 1) * strength + r.normal(0, 1))) for v in t] if strength != "flip" else None
                fh.write(str([[1] * L, [0] * L, [0] * (L - 1), t, p, [0] * (L - 1), 0.5, 0.5]) + "\n")
                ys += t; ps += p
        rec.update(testauc=T3.auc(ys, ps))
    else:
        qd, strength = data
        gz = T3.gz_unit(qd, strength, seed)
        with gzip.open(ck / f"{emb}_test_question_predictions.txt.gz", "wt") as fh:
            gz.to_csv(fh, sep="\t", index=False)
        rec.update(testauc=0.9, oriauclate_mean=T3.auc(gz["late_trues"], gz["late_mean"]))
    T3.wjsonl(run / "results.jsonl", [rec], mode="a")
    T3.wjson(run / f"p2ir_{ds}_{arm}_f{f}_s{s}.rc.json", {"dataset": ds, "arm": arm, "fold": f, "seed": s, "train_args": targs, "rc": 0})
    (run / f"p2ir_{ds}_f{f}.stdout").write_text("x"); (run / f"{ds}_{model}_f{f}.log").write_text("x")


def end_to_end():
    root = Path(tempfile.mkdtemp(prefix="p2ir_fixture_"))
    try:
        kc, que = T3.make_data(root)
        ST15 = {"sparsekt_topk": 1.4, "sparsekt_soft": 1.4, "sakt": 0.6}
        for arm, st in ST15.items():
            for f in range(5):
                for s in (IR.ARMS[arm][2], 1, 2):
                    write_run(root, "assist2015", arm, f, s, "kc", kc["assist2015"] + (st,), 100 * f + s + 7 * len(arm))
        for arm in ("sparsekt_topk", "sparsekt_soft", "sakt", "atdkt", "dkt"):
            st = {"atdkt": 0.6, "dkt": 1.6}.get(arm, 1.0)
            for f in range(5):
                for s in (IR.ARMS[arm][2], 1, 2):
                    seed = 300 * f + (s % 97) + (0 if arm.startswith("sparsekt") or arm == "sakt" else 7 * len(arm))   # sparseKT arms = SAKT
                    write_run(root, "nips_task34", arm, f, s, "que", (que["nips_task34"], st), seed)
        out = root / "p2_results" / "p2_stats3ir" / "ira"
        S2.OPENED.clear()
        rc = IR.main(["--kit", str(root), "--out", str(out), "--names_only", "--B", "40"])
        led = json.load(open(out / "ledger_names.json", encoding="utf-8"))
        check("names-only ledger: 45 + 75 cells listed, AL2005 / BD2006 grids missing, nothing opened", rc == 0 and led["n_rows"] == 120
              and len(S2.OPENED) == 0 and any("algebra2005" in k for k in led["missing"]) and not led["unrecognised"], f"{led['n_rows']}")
        stray = root / "results_p2ir" / "sakt_s1" / "unexpected.txt"; stray.write_text("x")
        S2.OPENED.clear()
        rc = IR.main(["--kit", str(root), "--out", str(out), "--B", "40"])
        check("a stray file stops the full reading before any result file is opened", rc == 3 and len(S2.OPENED) == 0)
        stray.unlink()
        rc = IR.main(["--kit", str(root), "--out", str(out), "--B", "40"])
        r = json.load(open(out / "result.json", encoding="utf-8"))
        G = {(g["family"], g["dataset"]): g for g in r["tables"]["gains (decision cells; Holm family = the gains judged here)"]}
        check("AS2015 sparseKT (soft + topK)/2 - SAKT > 0 -> 增益方向复现", G[("sparsekt", "assist2015")]["verdict"] == "增益方向复现",
              G[("sparsekt", "assist2015")]["verdict"])
        check("NIPS34 sparseKT arms identical to SAKT -> CI [0, 0] -> 未区分", G[("sparsekt", "nips_task34")]["verdict"] == "未区分"
              and G[("sparsekt", "nips_task34")]["boot"]["ci"] == [0.0, 0.0], str(G[("sparsekt", "nips_task34")].get("boot", {}).get("ci")))
        check("NIPS34 AT-DKT weaker than DKT -> 方向相反", G[("atdkt", "nips_task34")]["verdict"] == "方向相反", G[("atdkt", "nips_task34")]["verdict"])
        check("AL2005 / BD2006 without runs -> 未完成", G[("atdkt", "algebra2005")]["verdict"] == G[("atdkt", "bridge2algebra2006")]["verdict"] == "未完成")
        ps = [g["boot"]["p"] if g.get("boot") else 1.0 for g in G.values()]
        check("Holm over the 5 gain tests, unjudged slots at p = 1", all(g["p_holm"] is not None for g in G.values())
              and [g["p_holm"] for g in G.values()] == S2.holm(ps))
        check("every gain row: 发表口径未核实, not counted", all(g["scorer_note"] == "发表口径未核实" and not g["counted_in_settled_results"] for g in G.values()))
        absv = r["tables"]["absolute values (described only; C3)"]
        check("absolute values: described only (no verdict key), band and shift listed", all("verdict" not in x for x in absv)
              and any(x["band (described)"] for x in absv) and len(absv) == 12 and sum(x["n"] > 0 for x in absv) == 8)
        check("identity fixtures recorded in the output", r["tables"]["identity_fixtures"]["sparsekt (1F-IRA-9)"]["ok"]
              and r["tables"]["identity_fixtures"]["atdkt (1F-IRA-8)"]["ok"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


units()
end_to_end()
n_fail = sum(not x for x in RES)
print(f"P2_STATS3IR_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
sys.exit(1 if n_fail else 0)
