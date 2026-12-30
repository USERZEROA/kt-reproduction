"""This study, addendum 1f part 2, IR conference anchors (group IRA; 1F-IRA-5..12 as amended by the 12-12 cross-check C3):
the reading code. Decision cells are the published GAIN DIRECTIONS only:
  sparseKT (SIGIR'23): (sparseKT-soft + sparseKT-topK) / 2 - SAKT on AS2015 and NIPS34 (published +0.97, +4.79);
  AT-DKT (WWW'23): AT-DKT - DKT on AL2005, BD2006 and NIPS34 (published +0.97, +0.90, +1.27);
one Holm family of the 5 gain tests (a gain that cannot be judged keeps its place with p = 1), apart from every other
table. Absolute values are described only (no label in any
count): our 3 x 5 mean, seed SD, the published value, inside / outside +-2 seed SD and the environment shift
(ours - published), for every arm with a published value, side by side with SAKT and DKT (as S10).
It imports the frozen p2_stats2 (d65080d936eea43ba5b7811d4d2174fe) and p2_stats3 (48fadda58fb6adddc85c9c6b8557212b)
and refuses to run when either is another file. Reused: weighted AUC and learner bootstrap (boot_fold), seed SD, Holm,
ledger, gain labels of 4.7 (ci_label), the KC-level uid mapping (test_uids) and the question-level keys (que_keys,
unit_from_gz, the (uid, question index) alignment of R2-0-5 with read_g5's thresholds).
  python -I study/p2_stats3ir.py --names_only          ledger from file names only (opens no result file)
  python -I study/p2_stats3ir.py [--B 2000] [--seed 2027]  full reading, once, when every cell is there
Cells: (dataset, arm, fold, seed); arms and default seeds as study/p2ir_run.py; run folders results_p2ir/<arm>_s<seed>/ with
the wrapper's marker p2ir_<ds>_<arm>_f<fold>_s<seed>.rc.json; default-seed runs reused under coordinator decision 1f-4
are listed in results_p2ir/reused_default_seed.json (each entry: dataset, arm, fold, seed, record_file, record_line,
viewed = false; anything else is not accepted).
A cell is used when: its record is the only finished record of its key; config.json has the arm's emb_type and seed;
the per-position file exists and the AUC over all its positions equals the record (KC level testauc, AS2015;
question-level late-fusion mean oriauclate_mean otherwise) within 2e-4 (1F-IRA-6). A gain is judged only when all
15 runs of every arm in it are used and the arm identities are confirmed (1F-IRA-8 / 9 fixtures of this file pass and
the emb_type of every run is the arm's); otherwise "未判定" or "未完成". Gain estimator (1F-IRA-7): per fold the mean over
an arm's seeds of the weighted AUC, then the contrast, then the mean over folds; one learner weight per replicate shared
by every model of every arm; B = 2000, seed 2027, substreams "IRA|sparsekt|<ds>", "IRA|atdkt|<ds>"; percentile 95% CI,
two-sided p; labels of 4.7 for a positive published direction. The published scorers are not verified from public
material (1F-IRA-5): every gain row carries "发表口径未核实" and adds 0 to the count of settled results.
Output: p2_results/p2_stats3ir/ira/{ledger_names.*, ledger.json, result.json, result.md}.
"""
import argparse
import ast
import gzip
import hashlib
import json
import re
import sys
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
sys.path.insert(0, str(HERE))
import p2_stats2 as S2  # noqa: E402
import p2_stats3 as S3  # noqa: E402

S2_MD5 = "d65080d936eea43ba5b7811d4d2174fe"
S3_MD5 = "48fadda58fb6adddc85c9c6b8557212b"
FOLDS = (0, 1, 2, 3, 4)
ARMS = {"sparsekt_topk": ("sparsekt", "qid_sparseattn", 42), "sparsekt_soft": ("sparsekt", "qid_accumulative_attn", 42),
        "sakt": ("sakt", "qid", 42), "atdkt": ("atdkt", "qiddelxembhistranscembpredcurc", 3407), "dkt": ("dkt", "qid", 42)}
CELLS = {"assist2015": ("sparsekt_topk", "sparsekt_soft", "sakt"), "nips_task34": ("sparsekt_topk", "sparsekt_soft", "sakt", "atdkt", "dkt"),
         "algebra2005": ("atdkt", "dkt"), "bridge2algebra2006": ("atdkt", "dkt")}
PUB = {("sparsekt_topk", "assist2015"): 0.7203, ("sparsekt_soft", "assist2015"): 0.7219, ("sakt", "assist2015"): 0.7114,
       ("sparsekt_topk", "nips_task34"): 0.7997, ("sparsekt_soft", "nips_task34"): 0.7994, ("sakt", "nips_task34"): 0.7517,
       ("dkt", "algebra2005"): 0.8149, ("atdkt", "algebra2005"): 0.8246, ("dkt", "bridge2algebra2006"): 0.8015,
       ("atdkt", "bridge2algebra2006"): 0.8105, ("dkt", "nips_task34"): 0.7689, ("atdkt", "nips_task34"): 0.7816}
PUB_SRC = "sparseKT arXiv 2407.17097 Table 1 / AT-DKT arXiv 2302.07942 Table 2 (re-checked against the version of record before reading)"
GAINS = [("sparsekt", "assist2015"), ("sparsekt", "nips_task34"), ("atdkt", "algebra2005"), ("atdkt", "bridge2algebra2006"),
         ("atdkt", "nips_task34")]
PUB_SCORER_VERIFIED = False                    # 1F-IRA-5: not verified from public material -> "发表口径未核实", counts 0
RX_MARK = re.compile(r"p2ir_(assist2015|nips_task34|algebra2005|bridge2algebra2006)_(sparsekt_topk|sparsekt_soft|sakt|atdkt|dkt)_f([0-4])_s(\d+)\.rc\.json")
KNOWN = re.compile(r"(results\.jsonl|TRAIN_DONE|.*_f[0-4]\.log|p2ir_.*_f[0-4]\.stdout|warm_.*\.log)")


def md5_lf(p):
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


# ------------------------------------------------------------------------------------------------ identity fixtures
def fixture_sparsekt():
    """1F-IRA-9: pyKT's sparseKT attention on synthetic scores. qid_sparseattn keeps, from row k_index + 1 on, exactly
    the k_index largest scores of each row; qid_accumulative_attn keeps the shortest prefix of the sorted scores whose
    cumulative sum reaches sparse_ratio. CPU; returns {"ok": bool, ...}."""
    import importlib
    import torch
    SK = importlib.import_module("pykt.models.sparsekt")
    rng = np.random.default_rng(5); L, k, sr = 12, 5, 0.8
    logits = torch.tensor(rng.normal(0, 2.0, (1, 1, L, L)), dtype=torch.float32)
    q = torch.eye(L)[None, None]                                   # q k^T / sqrt(1) = chosen logits row by row
    kk = logits[0, 0].T.contiguous()[None, None]
    v = torch.eye(L)[None, None]
    mask = torch.tril(torch.ones(L, L))[None, None].bool()
    drop = torch.nn.Dropout(0.0)
    res, ok = {}, True
    _, a_top = SK.attention(q, kk, v, 1, mask, drop, False, emb_type="qid_sparseattn", sparse_ratio=sr, k_index=k)
    _, a_acc = SK.attention(q, kk, v, 1, mask, drop, False, emb_type="qid_accumulative_attn", sparse_ratio=sr, k_index=k)
    base = torch.softmax(logits.masked_fill(~mask, -1e32), -1)[0, 0]
    top_bad = acc_bad = 0
    for i in range(L):
        allowed = np.flatnonzero(mask[0, 0, i].numpy())
        p = base[i].numpy()
        nz_top = set(np.flatnonzero(a_top[0, 0, i].detach().numpy() > 1e-12))
        if i >= k + 1:
            want = set(allowed[np.argsort(-p[allowed])[:k]])
            top_bad += int(nz_top != want)
        else:
            top_bad += int(nz_top != set(allowed))
        order = allowed[np.argsort(-p[allowed])]; cs = np.cumsum(p[order])
        n = int(np.argmax(cs >= sr)) + 1
        nz_acc = set(np.flatnonzero(a_acc[0, 0, i].detach().numpy() > 1e-12))
        acc_bad += int(nz_acc != set(order[:n]))
    res["topk_rows_wrong"], res["soft_rows_wrong"] = top_bad, acc_bad
    res["ok"] = bool(top_bad == 0 and acc_bad == 0)
    return res


def fixture_atdkt():
    """1F-IRA-8: pyKT's AT-DKT with emb_type qiddelxembhistranscembpredcurc and the training script's defaults on a
    synthetic batch longer than start (eval mode: no dropout, so repeated forwards are equal). Records l1, l2, l3, start;
    checks that both auxiliary losses are > 0 and that switching each off (l2 = 0, then l3 = 0) lowers pyKT's own
    training loss (train_model.model_forward) by exactly its weighted contribution (1e-9)."""
    import importlib
    import torch
    from pykt.models.atdkt import ATDKT
    TM = importlib.import_module("pykt.models.train_model")      # the package attribute of that name is the function
    torch.manual_seed(0); rng = np.random.default_rng(1)
    nq, nc, L, Bn = 30, 8, 80, 6
    m = ATDKT(nq, nc, seq_len=L, emb_size=300, dropout=0.05, emb_type="qiddelxembhistranscembpredcurc", num_layers=2,
              num_attn_heads=5, l1=0.5, l2=0.5, l3=0.5, start=50)
    m.eval()
    q = torch.tensor(rng.integers(0, nq, (Bn, L))); c = torch.tensor(rng.integers(0, nc, (Bn, L))); r = torch.tensor(rng.integers(0, 2, (Bn, L)))
    t = torch.zeros(Bn, L, dtype=torch.long)
    hist = torch.tensor(rng.random((Bn, L - 1)), dtype=torch.float32)
    d = {"qseqs": q[:, :-1], "shft_qseqs": q[:, 1:], "cseqs": c[:, :-1], "shft_cseqs": c[:, 1:], "rseqs": r[:, :-1],
         "shft_rseqs": r[:, 1:], "tseqs": t[:, :-1], "shft_tseqs": t[:, 1:], "masks": torch.ones(Bn, L - 1, dtype=torch.bool),
         "smasks": torch.ones(Bn, L - 1, dtype=torch.bool), "historycorrs": hist}
    with torch.no_grad():
        y, y2, y3 = m(d, train=True)
        full = float(TM.model_forward(m, d))
        l2, l3 = m.l2, m.l3
        m.l2 = 0.0; no2 = float(TM.model_forward(m, d)); m.l2 = l2
        m.l3 = 0.0; no3 = float(TM.model_forward(m, d)); m.l3 = l3
    res = {"l1": m.l1, "l2": l2, "l3": l3, "start": m.start, "y2_positive": float(y2) > 0, "y3_positive": float(y3) > 0,
           "drop_l2_minus_weighted_y2": abs((full - no2) - l2 * float(y2)), "drop_l3_minus_weighted_y3": abs((full - no3) - l3 * float(y3))}
    res["ok"] = bool(res["y2_positive"] and res["y3_positive"] and res["drop_l2_minus_weighted_y2"] < 1e-9 and res["drop_l3_minus_weighted_y3"] < 1e-9)
    return res


# ------------------------------------------------------------------------------------------------ estimator
def boot_combo(arms, w, nL, B, rng):
    """Gain = sum_a w[a] * (per-fold mean over arm a's seeds of the weighted AUC), averaged over the folds present in
    every arm; one learner weight per replicate shared by every model (R2-0-4, 1F-IRA-7). arms: name -> units."""
    folds = sorted(set.intersection(*[{u["fold"] for u in us} for us in arms.values()]))
    if not folds:
        return None

    def est(wl):
        d = []
        for f in folds:
            s = 0.0
            for a, us in arms.items():
                s += w[a] * float(np.mean([u["prep"].auc() if wl is None else u["prep"].auc_learner_weights(wl) for u in us if u["fold"] == f]))
            d.append(s)
        return float(np.mean(d)), d

    d0, dper = est(None)
    D = np.empty(B)
    for b in range(B):
        D[b] = est(np.bincount(rng.integers(0, nL, nL), minlength=nL))[0]
    ok = np.isfinite(D); Df = D[ok]
    lo, hi = (np.percentile(Df, [2.5, 97.5]) if len(Df) else (float("nan"), float("nan")))
    pv = float(min(1.0, 2 * min((Df <= 0).mean(), (Df >= 0).mean()))) if len(Df) else None
    return {"d": d0, "d_per_fold": dper, "folds": folds, "ci": [float(lo), float(hi)], "p": pv,
            "n_models": {a: len(us) for a, us in arms.items()}, "n_learners": int(nL), "B": int(B), "n_nan_replicates": int((~ok).sum())}


# ------------------------------------------------------------------------------------------------ ledger and cells
def ledger(R):
    L = R.L; root = R.kit / "results_p2ir"
    for arm, (model, emb, ds0) in ARMS.items():
        for s in (ds0, 1, 2):
            D = root / f"{arm}_s{s}"
            for p in S2._iter(D):
                m = RX_MARK.fullmatch(p.name)
                if m:
                    if m.group(2) != arm or int(m.group(4)) != s:
                        L.unrecognised.append(L.rel(p) + "  (marker in another arm's folder)"); continue
                    L.add(m.group(1), arm, "kt20", "pykt_default", int(m.group(3)), s, "p2ir_run", p)
                elif KNOWN.fullmatch(p.name):
                    L.containers.append({"path": L.rel(p), "what": "kt20 / wrapper file of the run folder (records read in full mode)"})
                else:
                    L.unrecognised.append(L.rel(p))
    for p in S2._iter(root):
        if p.is_dir() and (re.fullmatch(r"(sparsekt_topk|sparsekt_soft|sakt|atdkt|dkt)_s\d+", p.name) or p.name in ("smoke", ".p2ir_locks")):
            continue
        if p.name == "reused_default_seed.json":
            L.containers.append({"path": L.rel(p), "what": "coordinator's list of reused default-seed runs (decision 1f-4)"}); continue
        L.unrecognised.append(L.rel(p))
    reuse = root / "reused_default_seed.json"
    R.reused = {}
    if reuse.exists():
        for e in (json.load(open(reuse, encoding="utf-8")).get("cells") or []):
            try:
                key = (e["dataset"], e["arm"], int(e["fold"]), int(e["seed"]))
                ok = e["arm"] in ARMS and int(e["seed"]) == ARMS[e["arm"]][2] and e.get("viewed") is False and e.get("record_file")
            except (KeyError, TypeError, ValueError):
                ok = False
            if not ok:
                L.notes.append(f"reused_default_seed.json entry not accepted: {json.dumps(e, ensure_ascii=False)[:200]}"); continue
            R.reused[key] = e
            L.add(key[0], key[1], "kt20", "pykt_default", key[2], key[3], "reused default-seed run", R.kit / e["record_file"], line=e.get("record_line"))
    for ds, arms in CELLS.items():
        L.expect(f"IR anchors {ds}", [(ds, a, "kt20", "pykt_default", f, s) for a in arms for f in FOLDS for s in (ARMS[a][2], 1, 2)])


def kc_unit(gz, kit, ds):
    """KC-level per-position file of pyKT's evaluate (p2_rescore_pred's parsing): rows of the test file, positions t >= 1
    with selectmask 1 and response >= 0; same labels in the same order or the row is dropped (<= 0.1% of rows)."""
    import pandas as pd
    S2.OPENED.append(str(gz))
    repo = kit / "pykt-toolkit"
    dc = json.load(open(repo / "configs" / "data_config.json", encoding="utf-8"))[ds]
    dp = Path(dc["dpath"]); dp = dp if dp.is_absolute() else repo / "examples" / dp
    df = pd.read_csv(dp / dc["test_file"])
    df = df[df["fold"].isin([-1])] if "fold" in df.columns else df
    with gzip.open(gz, "rt", encoding="utf8") as fh:
        lines = [ast.literal_eval(x.replace("nan", "None")) for x in fh if x.strip()]
    if len(lines) != len(df):
        return None, f"row count {len(lines)} vs {len(df)}"
    rows, poss, ys, ps, bad = [], [], [], [], 0
    for i, ln in enumerate(lines):
        r = np.array(str(df["responses"].iloc[i]).split(","), dtype=int); s = np.array(str(df["selectmasks"].iloc[i]).split(","), dtype=int)
        pp = [t for t in range(1, len(r)) if s[t] == 1 and r[t] >= 0]
        if len(ln[3]) != len(pp) or any(int(a) != int(r[t]) for a, t in zip(ln[3], pp)):
            bad += 1; continue
        rows += [i] * len(pp); poss += pp; ys += list(ln[3]); ps += list(ln[4])
    if bad > 0.001 * len(lines):
        return None, f"alignment failed on {bad} rows"
    return {"row": np.array(rows, np.int64), "pos": np.array(poss, np.int64), "y": np.array(ys, int), "p": np.array(ps, float)}, "ok"


def read_cells(R, ds):
    L = R.L; kit = R.kit; out, probs = {}, []
    K = None
    for arm in CELLS[ds]:
        model, emb, s0 = ARMS[arm]; out[arm] = []
        for f in FOLDS:
            for s in (s0, 1, 2):
                rs = L.find(dataset=ds, model=arm, fold=f, seed=s)
                if len(rs) != 1:
                    probs.append(f"{arm} f{f} s{s}: {'missing' if not rs else 'duplicate'}"); continue
                key = (ds, arm, f, s)
                if key in R.reused:
                    e = R.reused[key]; lines = S2.jlines(kit / e["record_file"])
                    recs = [x for i, x in lines if (e.get("record_line") is None or i == int(e["record_line"])) and x.get("dataset") == ds
                            and x.get("model") == model and x.get("fold") == f]
                    mk = {"emb_type_ok": None}
                else:
                    mk = S2.jload(kit / rs[0]["path"])
                    recs = [x for _, x in S2.jlines(kit / "results_p2ir" / f"{arm}_s{s}" / "results.jsonl")
                            if x.get("dataset") == ds and x.get("model") == model and x.get("fold") == f
                            and " ".join(str(x.get("train_args") or "").split()) == " ".join(str(mk.get("train_args") or "").split())]
                good = [x for x in recs if S3.good_rec(x)]
                if len(good) != 1:
                    probs.append(f"{arm} f{f} s{s}: {len(good)} finished records"); continue
                rec = good[0]; ck = Path(rec.get("ckpt", "/nonexistent"))
                try:
                    cfg = json.load(open(ck / "config.json", encoding="utf-8"))["params"]
                except (OSError, ValueError, KeyError):
                    cfg = {}
                if cfg.get("emb_type") != emb or int(cfg.get("seed", -1)) != s:
                    probs.append(f"{arm} f{f} s{s}: config emb_type / seed {cfg.get('emb_type')} / {cfg.get('seed')}"); continue
                if ds == "assist2015":
                    gz = sorted(ck.glob("*_test_predictions.txt.gz"))
                    if not gz:
                        probs.append(f"{arm} f{f} s{s}: no KC-level prediction file"); continue
                    u, st = kc_unit(gz[0], kit, ds); rkey = "testauc"
                    if u is None:
                        probs.append(f"{arm} f{f} s{s}: {st}"); continue
                else:
                    gz = sorted(ck.glob("*_test_question_predictions.txt.gz"))
                    if not gz:
                        probs.append(f"{arm} f{f} s{s}: no question-level prediction file"); continue
                    K = K if K is not None else S3.que_keys(kit, ds)
                    u = S3.unit_from_gz(gz[0], K); rkey = "oriauclate_mean"
                want = S2.num(rec.get(rkey)); got = S2.AUCPrep(u["y"], u["p"]).auc()
                if want is None or abs(got - want) > 2e-4:
                    probs.append(f"{arm} f{f} s{s}: per-position AUC differs from the recorded {rkey} beyond 2e-4"); continue
                out[arm].append({"fold": f, "seed": s, "unit": u, "recorded": want})
    return out, probs


def align(R, ds, arms):
    """Common positions of every model of the given arms; labels (and question ids) must agree (R2-0-5, read_g5)."""
    units = [u for a in arms for u in R.cells[ds][a]]
    if ds == "assist2015":
        uid_rows = S2.test_uids(R.kit, ds); uni = np.unique(uid_rows)
        key = lambda u: u["unit"]["row"] * 100000 + u["unit"]["pos"]
    else:
        K = S3.que_keys(R.kit, ds); uni = np.unique(np.concatenate([K[0], K[3]]))
        key = lambda u: S3.lidx_of(uni, u["unit"]["uid"]).astype(np.int64) * 10_000_000 + u["unit"]["g"].astype(np.int64)
    common = key(units[0])
    for u in units[1:]:
        common = np.intersect1d(common, key(u))
    ref = None; qbad = ybad = 0
    for u in units:
        k = key(u); o = np.argsort(k)
        if len(np.unique(k)) != len(k):
            raise ValueError(f"{ds}: duplicate position key inside one model")
        idx = o[np.searchsorted(k, common, sorter=o)]
        u["y_c"], u["p_c"] = u["unit"]["y"][idx], u["unit"]["p"][idx]
        u["q_c"] = u["unit"]["q"][idx] if "q" in u["unit"] else np.zeros(len(idx), int)
        u["uid_c"] = (uid_rows[u["unit"]["row"][idx]] if ds == "assist2015" else u["unit"]["uid"][idx])
        if ref is None:
            ref = u
        else:
            qbad = max(qbad, int((u["q_c"] != ref["q_c"]).sum())); ybad = max(ybad, int((u["y_c"] != ref["y_c"]).sum()))
    if qbad > 0.001 * len(common) or ybad > 0.005 * len(common):
        raise ValueError(f"{ds}: alignment stops: {qbad} positions with another question, {ybad} with another label, of {len(common)}")
    keep = np.ones(len(common), bool)
    for u in units:
        keep &= (u["q_c"] == ref["q_c"]) & (u["y_c"] == ref["y_c"])
    li = S3.lidx_of(uni, ref["uid_c"][keep])
    for u in units:
        u["prep"] = S3.prep(u["y_c"][keep], u["p_c"][keep], li)
    return len(uni), int(keep.sum()), int((~keep).sum())


def read_ira(R):
    A = R.A
    fx_s, fx_a = fixture_sparsekt(), fixture_atdkt()
    R.res["tables"]["identity_fixtures"] = {"sparsekt (1F-IRA-9)": fx_s, "atdkt (1F-IRA-8)": fx_a}
    R.cells, probs = {}, {}
    for ds in CELLS:
        R.cells[ds], probs[ds] = read_cells(R, ds)
    gains = []
    for fam, ds in GAINS:
        if fam == "sparsekt":
            arms, w, pub = ("sparsekt_soft", "sparsekt_topk", "sakt"), {"sparsekt_soft": 0.5, "sparsekt_topk": 0.5, "sakt": -1.0}, None
            pub = (PUB[("sparsekt_soft", ds)] + PUB[("sparsekt_topk", ds)]) / 2 - PUB[("sakt", ds)]
            ident = fx_s["ok"]
        else:
            arms, w = ("atdkt", "dkt"), {"atdkt": 1.0, "dkt": -1.0}
            pub = PUB[("atdkt", ds)] - PUB[("dkt", ds)]
            ident = fx_a["ok"]
        row = {"family": fam, "dataset": ds, "published_gain": pub, "n_models": {a: len(R.cells[ds][a]) for a in arms},
               "problems": [p for p in probs[ds] if p.split(" ")[0] in arms], "scorer_note": None if PUB_SCORER_VERIFIED else "发表口径未核实"}
        complete = all(len(R.cells[ds][a]) == 15 for a in arms)
        if not complete:
            row.update(verdict=S3.LAB["incomplete"], boot=None); gains.append(row); continue
        if not ident:
            row.update(verdict="未判定（变体身份夹具未通过）" if fam == "sparsekt" else "未判定（AT-DKT 完整模型身份未核）", boot=None); gains.append(row); continue
        nL, ncom, ndrop = align(R, ds, arms)
        bt = boot_combo({a: R.cells[ds][a] for a in arms}, w, nL, A.B, R.rng(f"IRA|{fam}|{ds}"))
        row.update(boot=bt, positions={"common": ncom, "dropped_question_or_label": ndrop}, verdict=S3.ci_label(bt["ci"], +1))
        if fam == "sparsekt":                           # single-variant contrasts: described only
            for a in ("sparsekt_soft", "sparsekt_topk"):
                row[f"described_{a}_minus_sakt"] = boot_combo({a: R.cells[ds][a], "sakt": R.cells[ds]["sakt"]}, {a: 1.0, "sakt": -1.0},
                                                              nL, A.B, R.rng(f"IRA|{a}-sakt|{ds}"))
        gains.append(row)
    # Holm over the 5 released gain tests; a gain that cannot be judged keeps its place with p = 1 (as G1X, 1F-G1X-10)
    for g, a in zip(gains, S2.holm([g["boot"]["p"] if g.get("boot") and g["boot"].get("p") is not None else 1.0 for g in gains])):
        g["p_holm"] = a
        g["counted_in_settled_results"] = bool(PUB_SCORER_VERIFIED and g.get("boot"))
    R.res["tables"]["gains (decision cells; Holm family = the gains judged here)"] = gains
    absv = []
    for ds, arms in CELLS.items():
        for a in arms:
            tab = {}
            for u in R.cells[ds][a]:
                tab.setdefault(u["fold"], []).append(u["recorded"])
            n_, mu, sd = S3.tab_stats(tab); p = PUB.get((a, ds))
            ok = S3.band(p, mu, sd, n_) if p is not None else None
            absv.append({"dataset": ds, "arm": a, "n": n_, "mean": mu, "seed_sd": sd, "published": p,
                         "band (described)": None if ok is None else S3.LAB["within" if ok else "outside"],
                         "env_shift (ours - published, described)": (mu - p) if (mu is not None and p is not None) else None,
                         "metric": "KC-level testauc" if ds == "assist2015" else "question-level late-fusion mean"})
    R.res["tables"]["absolute values (described only; C3)"] = absv
    R.res["tables"]["published_source"] = PUB_SRC
    R.md += ["", "## IR anchors: published gain directions (decision cells; 1F-IRA-7 as amended by C3)", ""]
    for g in gains:
        b = g.get("boot")
        R.md.append(f"- {g['family']} {g['dataset']}: published {S3.fmt(g['published_gain'])}; "
                    + (f"ours {S3.fmt(b['d'])} [{S3.fmt(b['ci'][0])}, {S3.fmt(b['ci'][1])}], Holm p {g['p_holm']:.4g} -> {g['verdict']}"
                       if b else g["verdict"]) + (f" ({g['scorer_note']}; counts 0)" if g.get("scorer_note") else ""))
    R.md += ["", "## Absolute values (described only, no label in any count)", ""]
    for x in absv:
        R.md.append(f"- {x['dataset']} {x['arm']}: ours {S3.fmt(x['mean'])} ({x['n']} runs, seed SD {S3.fmt(x['seed_sd'], nd=3)}); published "
                    f"{S3.fmt(x['published'])}; {x['band (described)']}; shift {S3.fmt(x['env_shift (ours - published, described)'])}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--names_only", action="store_true")
    ap.add_argument("--allow_md5", default="", help="tests only: accept other p2_stats2 / p2_stats3 MD5s (comma-separated)")
    A = ap.parse_args(argv)
    ok_md5 = set(A.allow_md5.split(",")) if A.allow_md5 else set()
    if (md5_lf(S2.__file__) not in {S2_MD5} | ok_md5) or (md5_lf(S3.__file__) not in {S3_MD5} | ok_md5):
        print("p2_stats2.py / p2_stats3.py are not the frozen files: refusing to run", flush=True)
        return 4
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    S2.OPENED.clear()
    A.group = "ira"
    if not A.out:
        A.out = str(Path(A.kit) / "p2_results" / "p2_stats3ir" / "ira")
    R = S3.Run(A, "ira")
    R.md[0] = "# This study, IR conference anchors (study/p2_stats3ir.py; AUC x 100 unless noted)"
    ledger(R)
    names = S3.write_ledger(R, "ledger_names")
    print(f"[ira] names-only ledger: {len(R.L.rows)} rows; unrecognised {len(R.L.unrecognised)}; missing groups {len(names['missing'])}; "
          f"duplicate keys by name {len(names['duplicates_by_name'])}; result files opened so far {len(S2.OPENED)}", flush=True)
    if A.names_only:
        return 0
    if R.L.unrecognised:
        print(f"[ira] STOP: {len(R.L.unrecognised)} unrecognised name(s); no result file opened", flush=True)
        return 3
    read_ira(R)
    R.res["p2_stats2_md5"], R.res["p2_stats3_md5"], R.res["p2_stats3ir_md5"] = md5_lf(S2.__file__), md5_lf(S3.__file__), md5_lf(Path(__file__))
    S3.finish(R)
    return 0


if __name__ == "__main__":
    sys.exit(main())
