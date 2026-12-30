"""Fixtures of study/p2_stats3x.py (addendum 1f, 1F-G1X-7/8/10/11), synthetic data only, CPU:
  * identity with the frozen reader: on the same synthetic AS2009 / AS2015 kit (frozen test_p2_stats3 helpers),
    p2_stats3x --group g1r_compat gives the same tables as p2_stats3 --group g1r, item for item;
  * G1X on a synthetic AL2005 / BD2006 / NIPS34 kit: the opening gate opens a dataset with its 30 distinct selected keys
    and keeps a dataset with one missing key closed (none of its files opened; rows "未完成（打开门未满足）"); runs at an
    unselected lr are never opened; Holm over the three datasets with the closed one at p = 1; the substreams are
    g1x_AB|<ds>, g1x_OC|<ds>, S1x|algebra2005; released-configuration labels; the K4 identity holds within 1e-8; the
    position bins and the AL2005 sibling split are produced; the closed dataset is listed in the gate table.
python -I study/test_p2_stats3x.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

P2 = Path(__file__).resolve().parent
sys.path.insert(0, str(P2))
sys.argv = [sys.argv[0], "--B", "60"]
import p2_stats2 as S2  # noqa: E402
import p2_stats3 as S3  # noqa: E402
import test_p2_stats3 as T3  # noqa: E402
import p2_stats3x as X  # noqa: E402

RES = []


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def clean(t):
    t = json.loads(json.dumps(t, default=str))
    return t


def identity():
    root = Path(tempfile.mkdtemp(prefix="p2x_id_"))
    try:
        kc, que = T3.make_data(root); T3.make_keen(root, kc, skip={("assist2015", "original", 4, 2)})
        T3.wjson(root / "p2_results" / "keenkt_g1r" / "diverged.json", T3.diverged([("assist2015", "original", "0.001", 4, 2, 2)]))
        S2.OPENED.clear(); S3.main(["--group", "g1r", "--kit", str(root), "--out", str(root / "o_frozen"), "--B", "60"])
        S2.OPENED.clear(); X.main(["--group", "g1r_compat", "--kit", str(root), "--out", str(root / "o_x"), "--B", "60"])
        a = json.load(open(root / "o_frozen" / "result.json", encoding="utf-8"))["tables"]
        b = json.load(open(root / "o_x" / "result.json", encoding="utf-8"))["tables"]
        bad = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
        check("g1r_compat through the p2_stats3x machinery = frozen p2_stats3 --group g1r (every table)", not bad and len(a) >= 8, str(bad[:4]))
        la = json.load(open(root / "o_frozen" / "ledger.json", encoding="utf-8")); lb = json.load(open(root / "o_x" / "ledger.json", encoding="utf-8"))
        check("same ledger rows, missing cells and registered divergences", la["rows"] == lb["rows"] and la["missing"] == lb["missing"]
              and la["diverged_registered"] == lb["diverged_registered"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def make_g1x_kit(root, skip=()):
    repo = root / "pykt-toolkit"
    cfg = {ds: {"dpath": f"../data/{ds}", "test_file": "test_sequences.csv"} for ds in X.G1X_DS}
    T3.wjson(repo / "configs" / "data_config.json", cfg); (repo / "examples").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(21); kc = {}
    for ds in X.G1X_DS:
        d = repo / "data" / ds; d.mkdir(parents=True, exist_ok=True)
        uids = np.repeat(np.arange(800, 840), 2); lens = rng.integers(10, 70, len(uids)); rows, Y, REP = [], [], []
        for u, L in zip(uids, lens):
            y = rng.integers(0, 2, L); rep = (rng.random(L) < 0.3).astype(int); rep[0] = 0
            Y.append(y); REP.append(rep)
            rows.append({"fold": -1, "uid": u, "responses": ",".join(map(str, y)), "selectmasks": ",".join(["1"] * L),
                         "is_repeat": ",".join(map(str, rep))})
        pd.DataFrame(rows).to_csv(d / "test_sequences.csv", index=False)
        kc[ds] = (uids, lens, Y, REP)
    D = root / "p2_results" / "keenkt_g1x"
    for ds in X.G1X_DS:
        for v in ("original", "causal"):
            for f in range(5):
                for s in (42, 1, 2):
                    for lr in (("0.01", "0.001", "0.0001") if (f == 0 and s == 42) else ("0.001",)):
                        if (ds, v, f, s) in skip:
                            continue
                        A_o = X.PAPER_G1X[ds] - 0.01 + 0.001 * f + T3.E_S[s]
                        nof = A_o - 0.02
                        A = A_o if v == "original" else A_o - 0.01
                        stem = f"keenkt16d_{ds}_f{f}_s{s}_released_inclusive_zp_lr{lr}_{v}_r1x"
                        T3.wjson(D / f"{stem}.json", T3.k16d_json(ds, f, s, lr, v, "released", 0.8 + (0.01 if lr == "0.001" else 0.0),
                                                                  A, nof, 0.6 if v == "original" else 0.0, ("a", "b") if v == "original" else ()))
                        base = T3.keen_arm(kc[ds], 1.2, 1000 * f + s)
                        if v == "original":
                            T3.npz(D / f"{stem}_pred.npz", {"A_original": base, "B_original": T3.keen_arm(kc[ds], 0.6, 2000 * f + s)})
                        else:
                            Ac = T3.keen_arm(kc[ds], 1.0, 4000 * f + s)
                            T3.npz(D / f"{stem}_pred.npz", {"A_causal": Ac, "B_causal": dict(Ac)})
    (D / "g1x_selection.txt").write_text("".join(f"{ds} {v} 0.001\n" for ds in X.G1X_DS for v in ("original", "causal")))
    T3.wjson(D / "g1x_selection.json", {f"{ds}|{v}": {"lr": "0.001"} for ds in X.G1X_DS for v in ("original", "causal")})
    return kc


def g1x():
    root = Path(tempfile.mkdtemp(prefix="p2x_g1x_"))
    names = []
    orig_rng = S2.rng_for
    try:
        make_g1x_kit(root, skip={("nips_task34", "original", 3, 2)})
        S2.rng_for = lambda seed, name: (names.append(name), orig_rng(seed, name))[1]
        S2.OPENED.clear()
        rc = X.main(["--group", "g1x", "--kit", str(root), "--out", str(root / "o"), "--names_only"])
        check("names-only: exits 0, opens nothing", rc == 0 and len(S2.OPENED) == 0)
        S2.OPENED.clear()
        rc = X.main(["--group", "g1x", "--kit", str(root), "--out", str(root / "o"), "--B", "60"])
        r = json.load(open(root / "o" / "result.json", encoding="utf-8")); T = r["tables"]; op = r["opened_files"]
        gate = T["gate (1F-G1X-8)"]
        check("gate: AL2005 and BD2006 opened once (30 distinct selected keys); NIPS34 closed (one key missing)",
              gate["algebra2005"] == "opened once" and gate["bridge2algebra2006"] == "opened once" and isinstance(gate["nips_task34"], dict), json.dumps(gate)[:200])
        check("no file of the closed dataset was opened", not any("nips_task34" in o and "keenkt_g1x" in o for o in op))
        check("no run at an unselected lr was opened", not any(("_lr0.01_" in o or "_lr0.0001_" in o) for o in op))
        V = {x["dataset"]: x for x in T["V_reproduction"]}
        check("closed dataset rows: 未完成（打开门未满足）; open ones carry the released-configuration labels",
              V["nips_task34"]["verdict"] == "未完成（打开门未满足）" and all(V[d]["verdict"] in ("按发布配置复现", "按发布配置未复现", "未完成") for d in ("algebra2005", "bridge2algebra2006")),
              str({d: V[d]["verdict"] for d in V}))
        AB = T["AB_reads_future"]
        ps = [x["boot"]["p"] if x.get("boot") else 1.0 for x in AB]
        check("Holm A - B over the three datasets, the closed one at p = 1", [x["dataset"] for x in AB] == list(X.G1X_DS)
              and [x["p_holm"] for x in AB] == S2.holm(ps) and T["holm_family_AB"] == list(X.G1X_DS))
        check("bootstrap substreams g1x_AB|<ds>, g1x_OC|<ds>, S1x|algebra2005 (no g1r_ substream)",
              "g1x_AB|algebra2005" in names and "g1x_OC|bridge2algebra2006" in names and "S1x|algebra2005" in names
              and not any(n.startswith("g1r_") for n in names), str(sorted(set(names))[:8]))
        k4 = T["described (1F-G1X-11)"]["K4"]
        check("K4 decomposition: identity within 1e-8 on every (fold, seed) pair", all(x["identity_within_1e-8"] and x["pairs"] == 15 for x in k4))
        bins = T["described (1F-G1X-11)"]["bins"]
        check("position bins 0, 1-9, 10-49, >=50 for each opened dataset, with effective draws", len(bins) == 8
              and all(("effective_draws_OC" in b) or b.get("runs") == 0 for b in bins))
        sib = T["described (1F-G1X-11)"]["AL2005_sibling_split"]
        check("AL2005 sibling split: three scopes x two versions and the non-sibling O - C interval",
              sib and len(sib["summary"]) == 6 and sib["non_sibling O-C"] is not None and 0.1 < sib["share_sibling"] < 0.5)
        check("stage-1 recomputation replaced by the note (unselected runs not opened)", isinstance(T["selection"]["stage1_check"], str))
    finally:
        S2.rng_for = orig_rng
        shutil.rmtree(root, ignore_errors=True)


identity()
g1x()
n_fail = sum(not x for x in RES)
print(f"P2_STATS3X_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
sys.exit(1 if n_fail else 0)
