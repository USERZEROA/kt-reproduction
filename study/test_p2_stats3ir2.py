"""Fixtures of study/p2_stats3ir2.py (addendum 1f part 4), synthetic data only, CPU:
  * the wrapper refuses a p2_stats3ir.py whose MD5 is not the registered one;
  * its tables: versions of record for the four sparseKT variant cells, every other value unchanged; the arXiv table
    equals the registered p2_stats3ir.PUB;
  * end to end on the fake kit of test_p2_stats3ir.py: the registered p2_stats3ir.py and the wrapper give identical
    verdicts, estimates, intervals, p and Holm p for all five gain rows and identical means / SDs / n for all twelve
    absolute rows; only the published values (and what is computed from them) differ, and the wrapper's arXiv
    columns reproduce the registered reading's published columns exactly.
python -I study/test_p2_stats3ir2.py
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
import test_p2_stats3 as T3  # noqa: E402
import p2_stats3ir as IR  # noqa: E402

RES = []
PUB_REGISTERED = dict(IR.PUB)
GK, AK = "gains (decision cells; Holm family = the gains judged here)", "absolute values (described only; C3)"


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def write_run(root, ds, arm, f, s, unit_kind, data, seed):          # verbatim from test_p2_stats3ir.py (MD5 a8d01f80...)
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


def make_kit(root):                                                  # the kit of test_p2_stats3ir.end_to_end
    kc, que = T3.make_data(root)
    for arm, st in {"sparsekt_topk": 1.4, "sparsekt_soft": 1.4, "sakt": 0.6}.items():
        for f in range(5):
            for s in (IR.ARMS[arm][2], 1, 2):
                write_run(root, "assist2015", arm, f, s, "kc", kc["assist2015"] + (st,), 100 * f + s + 7 * len(arm))
    for arm in ("sparsekt_topk", "sparsekt_soft", "sakt", "atdkt", "dkt"):
        st = {"atdkt": 0.6, "dkt": 1.6}.get(arm, 1.0)
        for f in range(5):
            for s in (IR.ARMS[arm][2], 1, 2):
                seed = 300 * f + (s % 97) + (0 if arm.startswith("sparsekt") or arm == "sakt" else 7 * len(arm))
                write_run(root, "nips_task34", arm, f, s, "que", (que["nips_task34"], st), seed)


def main():
    root = Path(tempfile.mkdtemp(prefix="p2ir2_fixture_"))
    try:
        make_kit(root)
        out1, out2 = root / "out_registered", root / "out_wrapper"
        S2.OPENED.clear()
        rc1 = IR.main(["--kit", str(root), "--out", str(out1), "--B", "40"])
        r1 = json.load(open(out1 / "result.json", encoding="utf-8"))

        import p2_stats3ir2 as W                                     # patches IR.PUB, IR.PUB_SRC and IR.read_ira
        bad = root / "p2_stats3ir_changed.py"; bad.write_bytes(W.BASE.read_bytes() + b"\n")
        check("refuses a p2_stats3ir.py that is not the registered file", W.base_ok() and not W.base_ok(bad))
        changed = {k for k in W.PUB if W.PUB[k] != PUB_REGISTERED[k]}
        check("PUB: versions of record for exactly the four sparseKT variant cells",
              changed == set(W.RECORD) and all(W.PUB[k] == v for k, v in W.RECORD.items()) and set(W.PUB) == set(PUB_REGISTERED), str(sorted(changed)))
        check("PUB_ARXIV equals the registered table", W.PUB_ARXIV == PUB_REGISTERED)
        check("wrapper is active inside p2_stats3ir", IR.PUB is W.PUB and IR.read_ira is W.read_ira2)

        S2.OPENED.clear()
        rc2 = IR.main(["--kit", str(root), "--out", str(out2), "--B", "40"])
        r2 = json.load(open(out2 / "result.json", encoding="utf-8"))
        check("both readings ran", rc1 == 0 and rc2 == 0, f"{rc1} {rc2}")

        G1 = {(g["family"], g["dataset"]): g for g in r1["tables"][GK]}
        G2 = {(g["family"], g["dataset"]): g for g in r2["tables"][GK]}
        same = all(G1[k].get(f) == G2[k].get(f) for k in G1 for f in ("verdict", "boot", "p_holm", "scorer_note", "counted_in_settled_results", "n_models"))
        check("5 gain rows: verdict, estimate, interval, p, Holm p identical", set(G1) == set(G2) and len(G1) == 5 and same,
              str({k: G2[k]["verdict"] for k in G2}))
        exp = {("sparsekt", "assist2015"): (0.7379 + 0.7501) / 2 - 0.7114, ("sparsekt", "nips_task34"): (0.8033 + 0.8043) / 2 - 0.7517}
        check("published gains: versions of record for sparseKT (+0.0326, +0.0521), AT-DKT unchanged",
              all(abs(G2[k]["published_gain"] - v) < 1e-12 for k, v in exp.items())
              and all(G2[k]["published_gain"] == G1[k]["published_gain"] for k in G1 if k[0] == "atdkt"))
        check("published_gain_arxiv reproduces the registered reading's published gain",
              all(G2[k]["published_gain_arxiv"] == G1[k]["published_gain"] for k in G1))

        A1 = {(x["dataset"], x["arm"]): x for x in r1["tables"][AK]}
        A2 = {(x["dataset"], x["arm"]): x for x in r2["tables"][AK]}
        check("12 absolute rows: mean, seed SD, n and metric identical", set(A1) == set(A2) and len(A1) == 12
              and all(A1[k][f] == A2[k][f] for k in A1 for f in ("mean", "seed_sd", "n", "metric")))
        rec = {(ds, arm): v for (arm, ds), v in W.RECORD.items()}
        check("absolute rows: published = version of record for the four sparseKT variant cells, unchanged elsewhere",
              all(A2[k]["published"] == rec.get(k, A1[k]["published"]) for k in A1))
        check("arXiv columns reproduce the registered reading (value, band, shift)",
              all(A2[k]["published_arxiv"] == A1[k]["published"] and A2[k]["band_arxiv (described)"] == A1[k]["band (described)"]
                  and A2[k]["env_shift_arxiv (ours - published arXiv, described)"] == A1[k]["env_shift (ours - published, described)"] for k in A1))
        check("no verdict key in the absolute rows", all("verdict" not in x for x in A2.values()))
        check("sources recorded: versions of record primary, arXiv alongside, wrapper MD5",
              "versions of record" in r2["tables"]["published_source"] and r2["tables"]["published_source_arxiv"] == r1["tables"]["published_source"]
              and len(r2.get("p2_stats3ir2_md5", "")) == 32 and r2["p2_stats3ir_md5"] == r1["p2_stats3ir_md5"])
        md = (out2 / "result.md").read_text(encoding="utf-8")
        check("markdown lists the arXiv revision values next to the versions of record", "arXiv revision values" in md and "p2_stats3ir2.py" in md)
    finally:
        shutil.rmtree(root, ignore_errors=True)


main()
n_fail = sum(not x for x in RES)
print(f"P2_STATS3IR2_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
sys.exit(1 if n_fail else 0)
