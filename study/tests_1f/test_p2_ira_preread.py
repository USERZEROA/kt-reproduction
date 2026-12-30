"""IRA pre-read acceptance (addendum 1e part 2, 9.8.4 "IRA 读前的核验"; plan:367, plan:368, plan:371; addendum 1f part 6,
1F-PR-IRA), synthetic data only, CPU. Run by the IRA entry study/P2STATS3IR3.sbatch before the reading; must pass in full.
The registered reading path is used as it stands: study/p2_stats3ir2.py (8ca9e435...) over study/p2_stats3ir.py (4e12b710...),
main() on a synthetic kit (markers, records, config.json, per-position files, test files), with B = 2000 and seed 2027.
A pass-through wrapper records the arguments and the generator state of each call of the frozen boot_combo, so that every
replicate can be replayed with the same learner weights (the wrapper does not change any value).
  plan:367  sparseKT gain direction, AS2015 (KC level) and NIPS34 (question level): four learners, four common scored events
            each with labels (1, 1, 0, 0); soft, topK, SAKT probabilities (0.90, 0.90, 0.20, 0.20), (0.40, 0.40, 0.50, 0.50),
            (0.80, 0.50, 0.50, 0.50); five folds x three seeds score the same learners. Arm AUC 1, 0, 0.75; the registered
            gain is -0.25 AUC at the point and in every one of the 2000 replicates, CI [-0.25, -0.25], label 方向相反;
            averaging the two variants' probabilities first gives +0.25 AUC and fails the acceptance.
  plan:368  learner roster: A and B with 1000 positive and 1000 negative events each, C with one of each; in one sparseKT arm
            the question ids of C's two events changed (mismatch 2 / 4002, below the stop threshold); the variants give A's
            and B's positives 0.75 and 0.25, every other score 0.5; AT-DKT and DKT 0.5 everywhere. Roster 3 for both
            comparisons, contributors 2 and 3; the 27 ordered outcomes of three draws give AAB +1/6, ABB -1/6, CCC undefined
            for sparseKT and 0 for AT-DKT; the 2000 draws of seed 2027 replayed against this enumeration; undefined draws
            counted first, then the frozen interval and raw p checked against the finite replicates.
  plan:371  study/p2_ira_holm371.py on the stated case: one cell with 8 draws -0.01, 1988 draws +0.01 and 4 undefined, the other
            four raw p 0.012, 1, 1, 1 -> 1996/2000, Holm p 0.060 for the 0.012 row; the four undefined replaced by +0.01 ->
            raw p 0.008, neighbouring Holm p 0.048, the neighbour's direction unchanged; a record without the replicate count
            -> 有效抽数未核.
python -I study/tests_1f/test_p2_ira_preread.py
"""
import contextlib
import copy
import gzip
import hashlib
import io
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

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

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2)); sys.path.insert(0, str(P2.parent / "pykt-toolkit"))
sys.argv = [sys.argv[0], "--B", "40"]
import p2_stats2 as S2  # noqa: E402
import p2_stats3 as S3  # noqa: E402
import p2_stats3ir2 as IR2  # noqa: E402,F401  (swaps the published-value table of p2_stats3ir, as the entry does)
import p2_stats3ir as IR  # noqa: E402
import p2_ira_holm371 as H  # noqa: E402

RES = []
GAIN_KEY = IR2.GAIN_KEY
CAP = []
_boot = IR.boot_combo
_rng_for = S2.rng_for
NAMES = []


def md5(p):
    return _reg_md5(Path(p).read_bytes())


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def rec_rng(seed, name):
    NAMES.append(name)
    return _rng_for(seed, name)


def cap_boot(arms, w, nL, B, rng):
    r0 = copy.deepcopy(rng)
    res = _boot(arms, w, nL, B, rng)
    CAP.append({"name": NAMES[-1] if NAMES else None, "arms": arms, "w": dict(w), "nL": nL, "B": B, "rng0": r0, "res": res})
    return res


def replay(c):
    """Every replicate of a captured boot_combo call, with its ordered draws (same generator state, same arithmetic)."""
    rng = copy.deepcopy(c["rng0"]); arms, w, nL = c["arms"], c["w"], c["nL"]
    folds = sorted(set.intersection(*[{u["fold"] for u in us} for us in arms.values()]))
    D, draws = [], []
    for _ in range(c["B"]):
        idx = rng.integers(0, nL, nL); draws.append(tuple(int(i) for i in idx))
        wl = np.bincount(idx, minlength=nL); d = []
        for f in folds:
            s = 0.0
            for a, us in arms.items():
                s += w[a] * float(np.mean([u["prep"].auc_learner_weights(wl) for u in us if u["fold"] == f]))
            d.append(s)
        D.append(float(np.mean(d)))
    return np.array(D), draws


def boot_from_D(D, d0, B):
    """The frozen boot_combo's interval and p from its replicates (finite replicates only)."""
    D = np.asarray(D, float); ok = np.isfinite(D); Df = D[ok]
    lo, hi = (np.percentile(Df, [2.5, 97.5]) if len(Df) else (float("nan"), float("nan")))
    pv = float(min(1.0, 2 * min((Df <= 0).mean(), (Df >= 0).mean()))) if len(Df) else None
    return {"d": d0, "ci": [float(lo), float(hi)], "p": pv, "B": int(B), "n_nan_replicates": int((~ok).sum())}


# ------------------------------------------------------------------------------------------------ synthetic kit
def targs(arm, s):
    emb = IR.ARMS[arm][1]
    return " ".join(f"--seed {s} {'' if emb in ('qid', 'qid_sparseattn') else '--emb_type ' + emb}".split())


def write_run(root, ds, arm, f, s, kind, payload):
    model, emb, _ = IR.ARMS[arm]
    run = root / "results_p2ir" / f"{arm}_s{s}"; run.mkdir(parents=True, exist_ok=True)
    ck = root / "ckpts" / f"{ds}_{arm}_f{f}_s{s}"; ck.mkdir(parents=True, exist_ok=True)
    with open(ck / "config.json", "w", encoding="utf-8") as fh:
        json.dump({"params": {"emb_type": emb, "seed": s, "model_name": model, "dataset_name": ds, "fold": f}}, fh)
    rec = {"dataset": ds, "model": model, "fold": f, "rc": 0, "ckpt": str(ck), "train_args": targs(arm, s)}
    if kind == "kc":
        ys, ps = [], []
        with gzip.open(ck / f"{emb}_test_predictions.txt.gz", "wt", encoding="utf8") as fh:
            for t, p in payload:
                L = len(t) + 1
                fh.write(str([[1] * L, [0] * L, [0] * (L - 1), list(t), list(p), [0] * (L - 1), 0.5, 0.5]) + "\n")
                ys += list(t); ps += list(p)
        rec["testauc"] = S2.AUCPrep(np.array(ys), np.array(ps, float)).auc()
    else:
        df = pd.DataFrame(payload, columns=["orirow", "qidx", "questions", "late_trues", "late_mean"])
        with gzip.open(ck / f"{emb}_test_question_predictions.txt.gz", "wt") as fh:
            df.to_csv(fh, sep="\t", index=False)
        rec.update(testauc=0.5, oriauclate_mean=S2.AUCPrep(df["late_trues"].to_numpy(), df["late_mean"].to_numpy(float)).auc())
    with open(run / "results.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    with open(run / f"p2ir_{ds}_{arm}_f{f}_s{s}.rc.json", "w", encoding="utf-8") as fh:
        json.dump({"dataset": ds, "arm": arm, "fold": f, "seed": s, "train_args": targs(arm, s), "rc": 0}, fh)


def kc_test_file(root, ds, rows):
    repo = root / "pykt-toolkit"; (repo / "configs").mkdir(parents=True, exist_ok=True); (repo / "examples").mkdir(parents=True, exist_ok=True)
    cfg = repo / "configs" / "data_config.json"
    c = json.load(open(cfg, encoding="utf-8")) if cfg.exists() else {}
    c[ds] = {"dpath": f"../data/{ds}", "test_file": "test_sequences.csv"}
    with open(cfg, "w", encoding="utf-8") as fh:
        json.dump(c, fh)
    d = repo / "data" / ds; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"fold": -1, "uid": u, "responses": ",".join(map(str, [1] + list(t))), "selectmasks": ",".join(["1"] * (len(t) + 1))}
                  for u, t in rows]).to_csv(d / "test_sequences.csv", index=False)


def que_test_files(root, ds, learners):
    """learners: list of (uid, question ids). Writes test.csv, test_quelevel.csv, test_sequences_quelevel.csv; returns starts."""
    d = root / "pykt-toolkit" / "data" / ds; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"uid": [u for u, _ in learners]}).to_csv(d / "test.csv", index=False)
    tq = pd.DataFrame({"uid": [u for u, _ in learners], "questions": [",".join(map(str, q)) for _, q in learners]})
    tq.to_csv(d / "test_quelevel.csv", index=False); tq.to_csv(d / "test_sequences_quelevel.csv", index=False)
    return np.r_[0, np.cumsum([len(q) for _, q in learners])[:-1]]


def run_reader(root):
    CAP.clear(); NAMES.clear(); S2.OPENED.clear()
    out = root / "o"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = IR.main(["--kit", str(root), "--out", str(out), "--B", "2000", "--seed", "2027"])
    r = json.load(open(out / "result.json", encoding="utf-8")) if rc == 0 else None
    return rc, r


# ------------------------------------------------------------------------------------------------ plan:367
P367 = {"sparsekt_soft": (0.90, 0.90, 0.20, 0.20), "sparsekt_topk": (0.40, 0.40, 0.50, 0.50), "sakt": (0.80, 0.50, 0.50, 0.50)}
Y367 = (1, 1, 0, 0)


def accept_367(gain_row, D=None):
    """The acceptance of plan:367 on one registered gain: point and every replicate -0.25, CI [-0.25, -0.25], 方向相反."""
    b = gain_row.get("boot") or {}
    ok = (b.get("d") is not None and abs(b["d"] + 0.25) < 1e-12 and b.get("ci") is not None
          and all(abs(x + 0.25) < 1e-12 for x in b["ci"]) and gain_row.get("verdict") == "方向相反")
    if D is not None:
        ok = ok and bool(np.all(np.abs(np.asarray(D) + 0.25) < 1e-12))
    return bool(ok)


def test_367():
    root = Path(tempfile.mkdtemp(prefix="ira367_"))
    try:
        kc_test_file(root, "assist2015", [(u, Y367) for u in (1, 2, 3, 4)])
        starts = que_test_files(root, "nips_task34", [(u, [11, 12, 13, 14]) for u in (1, 2, 3, 4)])
        for arm, p in P367.items():
            for f in range(5):
                for s in (IR.ARMS[arm][2], 1, 2):
                    write_run(root, "assist2015", arm, f, s, "kc", [(Y367, p)] * 4)
                    write_run(root, "nips_task34", arm, f, s, "que",
                              [(i, int(starts[i]) + j, str(11 + j), Y367[j], p[j]) for i in range(4) for j in range(4)])
        rc, r = run_reader(root)
        check("367 the registered IRA reader (p2_stats3ir2 over p2_stats3ir) runs on the synthetic kit, B = 2000, seed 2027",
              rc == 0 and r["args"]["B"] == 2000 and r["args"]["seed"] == 2027, f"rc {rc}")
        if rc != 0:
            return
        G = {(g["family"], g["dataset"]): g for g in r["tables"][GAIN_KEY]}
        absv = {(x["dataset"], x["arm"]): x for x in r["tables"]["absolute values (described only; C3)"]}
        for ds in ("assist2015", "nips_task34"):
            c = [x for x in CAP if x["name"] == f"IRA|sparsekt|{ds}"]
            check(f"367 {ds}: the registered gain uses the registered substream IRA|sparsekt|{ds} with weights soft 0.5, topK 0.5, SAKT -1",
                  len(c) == 1 and c[0]["w"] == {"sparsekt_soft": 0.5, "sparsekt_topk": 0.5, "sakt": -1.0}, str([x["name"] for x in CAP]))
            if len(c) != 1:
                continue
            c = c[0]
            aucs = {a: sorted({round(u["prep"].auc(), 12) for u in us}) for a, us in c["arms"].items()}
            check(f"367 {ds}: arm AUC soft 1, topK 0, SAKT 0.75 in all 15 models of each arm (and the described absolute means)",
                  aucs == {"sparsekt_soft": [1.0], "sparsekt_topk": [0.0], "sakt": [0.75]} and all(len(us) == 15 for us in c["arms"].values())
                  and [absv[(ds, a)]["mean"] for a in ("sparsekt_soft", "sparsekt_topk", "sakt")] == [1.0, 0.0, 0.75], str(aucs))
            D, _ = replay(c)
            check(f"367 {ds}: shared learner weights; the point and all 2000 replicates are -0.25 AUC, CI [-0.25, -0.25], label 方向相反",
                  accept_367(G[("sparsekt", ds)], D) and c["res"]["n_nan_replicates"] == 0 and len(D) == 2000,
                  json.dumps(G[("sparsekt", ds)].get("boot", {}).get("ci")))
            # deliberate error: average the two variants' probabilities first
            avg = []
            for us_s, us_t in zip(sorted(c["arms"]["sparsekt_soft"], key=lambda u: (u["fold"], u["seed"])),
                                  sorted(c["arms"]["sparsekt_topk"], key=lambda u: (u["fold"], u["seed"]))):
                lid = us_s["prep"].lidx_sorted[np.argsort(us_s["prep"].order)]          # learner index in the original order
                pav = (np.asarray(us_s["p_c"], float) + np.asarray(us_t["p_c"], float)) / 2
                avg.append({"fold": us_s["fold"], "prep": S3.prep(us_s["y_c"], pav, lid)})
            bad = _boot({"avg": avg, "sakt": c["arms"]["sakt"]}, {"avg": 1.0, "sakt": -1.0}, c["nL"], 2000, _rng_for(2027, f"IRA|sparsekt|{ds}"))
            mut = {"boot": bad, "verdict": S3.ci_label(bad["ci"], +1)}
            check(f"367 {ds}: averaging the two variants' probabilities first gives +0.25 AUC and fails the acceptance",
                  abs(bad["d"] - 0.25) < 1e-12 and not accept_367(mut), f"{bad['d']}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ plan:368
def test_368():
    root = Path(tempfile.mkdtemp(prefix="ira368_"))
    try:
        # learners A (uid 1), B (uid 2): 1000 positives and 1000 negatives each; C (uid 3): one of each
        evA = [(1 if j % 2 == 0 else 0, 100 + j % 50) for j in range(2000)]
        evB = [(1 if j % 2 == 0 else 0, 100 + j % 50) for j in range(2000)]
        evC = [(1, 7), (0, 8)]
        L = [(1, [q for _, q in evA]), (2, [q for _, q in evB]), (3, [q for _, q in evC])]
        starts = que_test_files(root, "nips_task34", L)

        def score(arm, who, y):
            if arm in ("sparsekt_soft", "sparsekt_topk") and y == 1 and who in ("A", "B"):
                return 0.75 if who == "A" else 0.25
            return 0.5
        for arm in ("sparsekt_soft", "sparsekt_topk", "sakt", "atdkt", "dkt"):
            rows = []
            for i, (who, ev) in enumerate((("A", evA), ("B", evB), ("C", evC))):
                for j, (y, q) in enumerate(ev):
                    qq = q + 2 if (arm == "sparsekt_topk" and who == "C") else q      # C's two question ids changed in one arm
                    rows.append((i, int(starts[i]) + j, str(qq), y, score(arm, who, y)))
            for f in range(5):
                for s in (IR.ARMS[arm][2], 1, 2):
                    write_run(root, "nips_task34", arm, f, s, "que", rows)
        rc, r = run_reader(root)
        check("368 the registered IRA reader runs on the synthetic roster kit (B = 2000, seed 2027)", rc == 0, f"rc {rc}")
        if rc != 0:
            return
        G = {(g["family"], g["dataset"]): g for g in r["tables"][GAIN_KEY]}
        cs = {x["name"]: x for x in CAP}
        sk, at = cs.get("IRA|sparsekt|nips_task34"), cs.get("IRA|atdkt|nips_task34")
        check("368 model-specific substreams for the registered table: IRA|sparsekt|nips_task34 and IRA|atdkt|nips_task34",
              sk is not None and at is not None, str(list(cs)))
        if sk is None or at is None:
            return
        contrib = lambda c: sorted({int(i) for us in c["arms"].values() for u in us for i in u["prep"].lidx_sorted})
        check("368 roster 3 learners for both comparisons (every uid of the test file); contributors 2 (sparseKT) and 3 (AT-DKT)",
              sk["nL"] == at["nL"] == 3 and contrib(sk) == [0, 1] and contrib(at) == [0, 1, 2], f"{sk['nL']} {contrib(sk)} {contrib(at)}")
        check("368 question-id mismatch 2 / 4002 in one sparseKT arm: below the stop threshold, the two events leave the sparseKT "
              "comparison only (common 4000, dropped 2; AT-DKT common 4002, dropped 0)",
              G[("sparsekt", "nips_task34")]["positions"] == {"common": 4000, "dropped_question_or_label": 2}
              and G[("atdkt", "nips_task34")]["positions"] == {"common": 4002, "dropped_question_or_label": 0})
        enum = {}
        for o in itertools.product("ABC", repeat=3):
            wA, wB = o.count("A"), o.count("B")
            enum["".join(o)] = (wA / (wA + wB) - 0.5) if (wA + wB) else float("nan")
        check("368 enumeration of the 27 ordered outcomes: sparseKT AAB +1/6, ABB -1/6, CCC undefined; AT-DKT 0 for every outcome",
              len(enum) == 27 and abs(enum["AAB"] - 1 / 6) < 1e-15 and abs(enum["ABB"] + 1 / 6) < 1e-15 and np.isnan(enum["CCC"]))
        D, draws = replay(sk)
        exp = np.array([enum["".join("ABC"[i] for i in d)] for d in draws])
        undefined = int(np.isnan(exp).sum())
        print(f"368 undefined draws in the 2000 of seed 2027 (sparseKT, recorded first): {undefined}; frozen n_nan_replicates "
              f"{sk['res']['n_nan_replicates']}", flush=True)
        same = bool(np.all((np.isnan(D) & np.isnan(exp)) | (np.abs(D - exp) < 1e-12)))
        hit = {k: sum(1 for d in draws if "".join("ABC"[i] for i in d) == k) for k in ("AAB", "ABB", "CCC")}
        check("368 the 2000 replayed sparseKT replicates equal the enumeration draw by draw (AAB +1/6, ABB -1/6, CCC undefined); the "
              "frozen count of undefined replicates equals the CCC draws", same and undefined == sk["res"]["n_nan_replicates"]
              and hit["AAB"] > 0 and hit["ABB"] > 0, f"{hit} undefined {undefined}")
        ref = boot_from_D(exp, sk["res"]["d"], 2000)
        check("368 frozen interval and raw p are those of the finite replicates (undefined draws dropped)",
              np.allclose(ref["ci"], sk["res"]["ci"], atol=1e-12) and abs(ref["p"] - sk["res"]["p"]) < 1e-12, f"{ref} vs {sk['res']['ci']}")
        Da, _ = replay(at)
        check("368 AT-DKT - DKT: 0 in every replicate (CCC included), no undefined replicate, CI [0, 0], p = 1, 未区分",
              bool(np.all(np.abs(Da) < 1e-12)) and at["res"]["n_nan_replicates"] == 0 and at["res"]["ci"] == [0.0, 0.0]
              and at["res"]["p"] == 1.0 and G[("atdkt", "nips_task34")]["verdict"] == "未区分")
        _, draws_at = replay(at)
        g1, g2 = _rng_for(2027, "IRA|shared|nips_task34"), _rng_for(2027, "IRA|shared|nips_task34")
        shared = all(np.array_equal(g1.integers(0, 3, 3), g2.integers(0, 3, 3)) for _ in range(2000))
        check("368 registered table: the two comparisons draw from their own substreams (weights differ in some draw); a shared "
              "NIPS34 substream (the dated side-by-side analysis) gives both the same weights draw by draw",
              any(a != b for a, b in zip(draws, draws_at)) and shared)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ plan:371
def test_371():
    D1 = np.r_[np.full(8, -0.01), np.full(1988, 0.01), np.full(4, np.nan)]
    first = boot_from_D(D1, 0.01, 2000)
    others = [{"d": 0.01, "ci": [0.001, 0.02], "p": 0.012, "B": 2000, "n_nan_replicates": 0}] + \
             [{"d": 0.0, "ci": [-0.01, 0.01], "p": 1.0, "B": 2000, "n_nan_replicates": 0} for _ in range(3)]
    fam = [("sparsekt", "assist2015"), ("sparsekt", "nips_task34"), ("atdkt", "algebra2005"), ("atdkt", "bridge2algebra2006"), ("atdkt", "nips_task34")]
    gains = [{"family": a, "dataset": b, "boot": x, "verdict": "x", "p_holm": None} for (a, b), x in zip(fam, [first] + others)]
    rows = H.parallel(gains)
    check("371 a cell with 4 undefined draws: point estimate kept, 1996/2000, interval / raw p / direction 不可判, family place kept "
          "with internal p 1; Holm p of the 0.012 row 0.060",
          rows[0]["effective_draws"] == "1996/2000" and rows[0]["ci"] == rows[0]["p_raw"] == rows[0]["direction"] == "不可判"
          and rows[0]["p_internal"] == 1.0 and rows[0]["d"] == 0.01 and abs(rows[1]["p_holm_parallel"] - 0.060) < 1e-12,
          json.dumps(rows[:2], ensure_ascii=False)[:300])
    D2 = np.where(np.isnan(D1), 0.01, D1)
    first2 = boot_from_D(D2, 0.01, 2000)
    rows2 = H.parallel([dict(g, boot=b) for g, b in zip(gains, [first2] + others)])
    check("371 the four undefined replaced by +0.01: raw p 0.008, neighbouring Holm p 0.048, the neighbour's direction (own "
          "uncorrected interval) unchanged", abs(rows2[0]["p_raw"] - 0.008) < 1e-12 and abs(rows2[1]["p_holm_parallel"] - 0.048) < 1e-12
          and rows2[1]["direction"] == rows[1]["direction"] == "增益方向复现", json.dumps(rows2[:2], ensure_ascii=False)[:300])
    rows3 = H.parallel([dict(gains[0], boot={k: v for k, v in first.items() if k != "n_nan_replicates"})] + gains[1:])
    check("371 a frozen record without the replicate count: 有效抽数未核, internal p 1", rows3[0]["status"] == "有效抽数未核"
          and rows3[0]["p_internal"] == 1.0)
    rows4 = H.parallel([dict(gains[0], boot=None, verdict="未完成")] + gains[1:])
    check("371 a cell the frozen reader did not judge keeps its place with internal p 1", rows4[0]["p_internal"] == 1.0 and len(rows4) == 5)
    # the replicate arithmetic used here is the frozen one: on a real capture it reproduces boot_combo's interval and p
    nL = 6; rng = np.random.default_rng(4); y = np.tile([0, 1], 30); lid = np.repeat(np.arange(nL), 10)
    a = [{"fold": f, "prep": S3.prep(y, rng.random(60), lid)} for f in range(2)]; b = [{"fold": f, "prep": S3.prep(y, rng.random(60), lid)} for f in range(2)]
    CAP.clear(); NAMES.clear(); NAMES.append("t")
    res = cap_boot({"x": a, "y": b}, {"x": 1.0, "y": -1.0}, nL, 500, _rng_for(2027, "t"))
    D, _ = replay(CAP[-1]); ref = boot_from_D(D, res["d"], 500)
    check("371 the replicate replay and the interval / p arithmetic reproduce the frozen boot_combo exactly",
          np.allclose(ref["ci"], res["ci"], atol=1e-15) and ref["p"] == res["p"] and ref["n_nan_replicates"] == res["n_nan_replicates"])


def main():
    print(f"md5 test_p2_ira_preread.py {md5(Path(__file__))}  p2_ira_holm371.py {md5(P2 / 'p2_ira_holm371.py')}  "
          f"p2_stats3ir2.py {md5(P2 / 'p2_stats3ir2.py')}  p2_stats3ir.py {md5(P2 / 'p2_stats3ir.py')}", flush=True)
    IR.boot_combo = cap_boot; S2.rng_for = rec_rng
    try:
        test_367()
        test_368()
    finally:
        IR.boot_combo = _boot; S2.rng_for = _rng_for
    test_371()
    n_fail = sum(not x for x in RES)
    print(f"P2_IRA_PREREAD_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
