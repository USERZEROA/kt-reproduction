"""This study, addendum 1f, G1X (1F-G1X-7..12, clarified in part 2): the reading code of KeenKT's released configuration on
AL2005, BD2006 and NIPS34. It imports the frozen p2_stats3 (48fadda58fb6adddc85c9c6b8557212b) and p2_stats2
(d65080d936eea43ba5b7811d4d2174fe), refuses to run when either is another file, and runs the frozen ledger_keen /
read_keen of G1R with only the G1X parts swapped in (dataset list and file-name pattern, folder keenkt_g1x, tag _r1x,
selection file g1x_selection.*, published values of KeenKT Table 2) and the bootstrap substreams renamed
"g1x_AB|<ds>" / "g1x_OC|<ds>"; labels are G1R's (released configuration).
  python -I study/p2_stats3x.py --group g1x --names_only      ledger from file names only (opens no result file)
  python -I study/p2_stats3x.py --group g1x                   the one reading (B = 2000, seed 2027)
  python -I study/p2_stats3x.py --group g1r_compat ...        the frozen G1R set-up through the same machinery (fixture:
                                                           its tables equal those of p2_stats3 --group g1r)
G1X only (1F-G1X-8): the opening gate. A dataset is read when its 30 selected keys (2 versions x 5 folds x 3 seeds at the
selected lr of g1x_selection.txt) are each present exactly once or registered as diverged (R2-G1-9,
p2_results/keenkt_g1x/diverged.json); otherwise none of its files is opened and its rows say "未完成（打开门未满足）". Runs
at an lr that was not selected are never opened here (the selection script read their valid_auc only): their ledger
rows get the role "unselected", and the stage-1 recomputation of read_keen therefore sees the selected run only (its
table is replaced by a note). Holm (1F-G1X-10): A - B over the three datasets is one family, O - C another; a dataset
that was not read keeps its place with p = 1.
Descriptive items (1F-G1X-11; no label enters any count): (a) K4 on the same events of each (fold, seed) pair:
O_B - F_B and (O_A - O_B) - (F_A - F_B), whose sum differs from O_A - F_A by <= 1e-8; (b) position bins 0, 1-9, 10-49,
>= 50 by the number of valid positions left in the row after the position: mean A of each version, O - C and A - B with
learner intervals and the number of finite replicates / B; (c) AL2005 sibling split (is_repeat of the test file): all
KC positions, non-sibling (is_repeat = 0, "按该臂实际输入计分的首 KC 槽 AUC") and sibling-only, 3 x 5 mean +- seed SD
per version, non-sibling O - C with its interval (substream "S1x|algebra2005").
Part-2 clarification (cross-check C3): G1X computes the same statistics as G1R, but its labels are descriptive only and
enter no count of the abstract.
Output: p2_results/p2_stats3x/<group>/{ledger_names.*, ledger.json, result.json, result.md}.
"""
import argparse
import contextlib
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

S2_MD5, S3_MD5 = "d65080d936eea43ba5b7811d4d2174fe", "48fadda58fb6adddc85c9c6b8557212b"
G1X_DS = ("algebra2005", "bridge2algebra2006", "nips_task34")
PAPER_G1X = {"algebra2005": 0.9346, "bridge2algebra2006": 0.8265, "nips_task34": 0.8162}   # KeenKT arXiv v1 Table 2
RX_G1X = re.compile(r"keenkt16d_(algebra2005|bridge2algebra2006|nips_task34)_f([0-4])_s(\d+)_(released|paper_fig4)(_ovr[0-9a-f]{6})?_inclusive_zp_"
                    r"lr([0-9.e-]+)_(original|causal)(_r1x)(\.json|_pred\.npz)")
CFG = {"g1x": dict(ds=G1X_DS, rx=RX_G1X, paper=PAPER_G1X, grp=dict(sub="keenkt_g1x", preset="released", ovr=False, tag="_r1x", sel="g1x_selection"),
                   sub_ab="g1x_AB|", sub_oc="g1x_OC|", gate=True),
       "g1r_compat": dict(ds=S3.KEEN_DS, rx=S3.RX_K16D, paper=S3.PAPER_KEEN, grp=dict(S3.KEEN_GRP["g1r"]), sub_ab="g1r_AB|", sub_oc="g1r_OC|",
                          gate=False)}
BINS = ((0, 0, "0"), (1, 9, "1-9"), (10, 49, "10-49"), (50, 10 ** 9, ">=50"))


def md5_lf(p):
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


@contextlib.contextmanager
def swapped(c):
    """Swap the G1R parts of the frozen p2_stats3 module for the group's, restore afterwards."""
    old = (S3.KEEN_DS, S3.RX_K16D, dict(S3.KEEN_GRP["g1r"]), S3.PAPER_KEEN)
    S3.KEEN_DS, S3.RX_K16D, S3.PAPER_KEEN = c["ds"], c["rx"], c["paper"]
    S3.KEEN_GRP["g1r"].clear(); S3.KEEN_GRP["g1r"].update(c["grp"])
    try:
        yield
    finally:
        S3.KEEN_DS, S3.RX_K16D, S3.PAPER_KEEN = old[0], old[1], old[3]
        S3.KEEN_GRP["g1r"].clear(); S3.KEEN_GRP["g1r"].update(old[2])


class RunX(S3.Run):
    def __init__(self, A, group, c):
        super().__init__(A, group); self.c = c

    def rng(self, name):
        for a, b in (("g1r_AB|", self.c["sub_ab"]), ("g1r_OC|", self.c["sub_oc"])):
            if name.startswith(a):
                name = b + name[len(a):]
        return S2.rng_for(self.A.seed, name)


def ledger(R):
    c = R.c
    with swapped(c):
        S3.ledger_keen(R, "g1r")
    if not c["gate"]:
        return
    L = R.L; sel = L.sel or {}
    for r in L.rows:                                          # runs at an lr that was not selected: never opened here
        lr = r["budget"].split("_lr", 1)[1]
        if sel.get((r["dataset"], r["version"])) != lr:
            r["role"] = "unselected"
    for lab in [k for k in L.expected if "stage 1" in k]:
        del L.expected[lab]
    R.gate = {}
    div = getattr(L, "diverged", {})
    for ds in c["ds"]:
        why = []
        for v in S3.VERS:
            lr = sel.get((ds, v))
            if lr is None:
                why.append(f"{v}: no selected lr"); continue
            for f in S3.FOLDS:
                for s in S3.KEEN_SEEDS:
                    n = len(L.find(dataset=ds, model="keenkt", version=v, budget=f"g1r_lr{lr}", fold=f, seed=s))
                    if (ds, v, f, s) in div:
                        if n:
                            why.append(f"{v} f{f} s{s}: registered as diverged but a file exists")
                    elif n != 1:
                        why.append(f"{v} f{f} s{s}: {'missing' if n == 0 else 'duplicate'}")
        R.gate[ds] = why
    L.notes.append("opening gate (1F-G1X-8): " + json.dumps({ds: ("open" if not w else f"closed: {w[:4]}") for ds, w in R.gate.items()}, ensure_ascii=False))


def holm3(rows):
    for r, a in zip(rows, S2.holm([r["boot"]["p"] if r.get("boot") and r["boot"].get("p") is not None else 1.0 for r in rows])):
        r["p_holm"] = a


def described(R, open_ds):
    """1F-G1X-11 (a)-(c) on the read datasets; descriptive only."""
    L = R.L; A = R.A; sel = L.sel; out = {"K4": [], "bins": [], "AL2005_sibling_split": None}
    for ds in open_ds:
        cells_o = {}; cells_c = {}
        for v, store, key in (("original", cells_o, ("A_original", "B_original")), ("causal_zp", cells_c, ("A_causal", "B_causal"))):
            for f in S3.FOLDS:
                for s in S3.KEEN_SEEDS:
                    rs = L.find(dataset=ds, model="keenkt", version=v, budget=f"g1r_lr{sel[(ds, v)]}", fold=f, seed=s)
                    if len(rs) == 1 and rs[0].get("pred"):
                        z = S2.nload(L.kit / rs[0]["pred"])
                        if all(f"{k}__p" in z.files for k in key):
                            store[(f, s)] = {k: {x: z[f"{k}__{x}"] for x in ("row", "pos", "y", "p")} for k in key}
        uid_rows, uni = S3.learners(R.kit, ds)
        dpath = None
        k4 = []
        for fs in sorted(set(cells_o) & set(cells_c)):
            arrs = [cells_o[fs]["A_original"], cells_o[fs]["B_original"], cells_c[fs]["A_causal"], cells_c[fs]["B_causal"]]
            keys = [a["row"].astype(np.int64) * 100000 + a["pos"].astype(np.int64) for a in arrs]
            com = keys[0]
            for k in keys[1:]:
                com = np.intersect1d(com, k)
            al = []
            for a, k in zip(arrs, keys):
                o = np.argsort(k); idx = o[np.searchsorted(k, com, sorter=o)]
                al.append((a["y"][idx].astype(int), a["p"][idx].astype(float)))
            if any(not np.array_equal(al[0][0], x[0]) for x in al[1:]):
                raise ValueError(f"{ds} {fs}: labels differ on common events (K4 stops)")
            OA, OB, FA, FB = (S2.AUCPrep(y, p).auc() for y, p in al)
            t1, t2 = OB - FB, (OA - OB) - (FA - FB)
            k4.append({"fold": fs[0], "seed": fs[1], "events": int(len(com)), "O_B-F_B": t1, "(O_A-O_B)-(F_A-F_B)": t2,
                       "O_A-F_A": OA - FA, "identity_abs_error": abs(t1 + t2 - (OA - FA))})
        out["K4"].append({"dataset": ds, "pairs": len(k4), "mean_O_B-F_B": float(np.mean([x["O_B-F_B"] for x in k4])) if k4 else None,
                          "mean_(O_A-O_B)-(F_A-F_B)": float(np.mean([x["(O_A-O_B)-(F_A-F_B)"] for x in k4])) if k4 else None,
                          "max_identity_abs_error": max([x["identity_abs_error"] for x in k4], default=None),
                          "identity_within_1e-8": all(x["identity_abs_error"] <= 1e-8 for x in k4), "per_pair": k4})
        # (b) bins by valid positions left in the row (test file)
        import pandas as pd
        repo = R.kit / "pykt-toolkit"; dc = json.load(open(repo / "configs" / "data_config.json", encoding="utf-8"))[ds]
        dpath = Path(dc["dpath"]); dpath = dpath if dpath.is_absolute() else repo / "examples" / dpath
        df = pd.read_csv(dpath / dc["test_file"]); df = df[df["fold"].isin([-1])] if "fold" in df.columns else df
        nvalid = np.array([int((np.array(str(x).split(","), dtype=int) >= 0).sum()) for x in df["responses"]])

        def bin_of(a):
            left = nvalid[a["row"].astype(int)] - 1 - a["pos"].astype(int)
            return left
        for lo, hi, name in BINS:
            u_oa, u_ca, u_ob = [], [], []
            for fs in sorted(set(cells_o) & set(cells_c)):
                A_o, B_o, A_c = cells_o[fs]["A_original"], cells_o[fs]["B_original"], cells_c[fs]["A_causal"]
                m_o = (bin_of(A_o) >= lo) & (bin_of(A_o) <= hi)
                sub = lambda a, m: {"A__row": a["row"][m], "A__pos": a["pos"][m], "A__y": a["y"][m], "A__p": a["p"][m]}
                mb = (bin_of(B_o) >= lo) & (bin_of(B_o) <= hi); mc = (bin_of(A_c) >= lo) & (bin_of(A_c) <= hi)
                if not m_o.any():
                    continue
                za, zb, zc = sub(A_o, m_o), sub(B_o, mb), sub(A_c, mc)
                uo = S2.align_unit(za, "A", zc, "A", uid_rows); ub = S2.align_unit(za, "A", zb, "A", uid_rows)
                lio, lib = S3.lidx_of(uni, uo["uid"]), S3.lidx_of(uni, ub["uid"])
                u_oa.append({"fold": fs[0], "prep": S3.prep(uo["y"], uo["p1"], lio)}); u_ca.append({"fold": fs[0], "prep": S3.prep(uo["y"], uo["p2"], lio)})
                u_ob.append(({"fold": fs[0], "prep": S3.prep(ub["y"], ub["p1"], lib)}, {"fold": fs[0], "prep": S3.prep(ub["y"], ub["p2"], lib)}))
            if not u_oa:
                out["bins"].append({"dataset": ds, "bin": name, "runs": 0}); continue
            boc = S3.boot_fold(u_oa, u_ca, len(uni), A.B, R.rng(f"g1x_bin_OC|{ds}|{name}"))
            bab = S3.boot_fold([x for x, _ in u_ob], [y for _, y in u_ob], len(uni), A.B, R.rng(f"g1x_bin_AB|{ds}|{name}"))
            out["bins"].append({"dataset": ds, "bin": name, "runs": len(u_oa),
                                "mean_A_original": float(np.mean([u["prep"].auc() for u in u_oa])), "mean_A_causal": float(np.mean([u["prep"].auc() for u in u_ca])),
                                "O-C": boc, "A-B": bab, "effective_draws_OC": A.B - boc["n_nan_replicates"], "effective_draws_AB": A.B - bab["n_nan_replicates"], "B": A.B})
        if ds == "algebra2005":
            rep = S3.is_repeat_lookup(R.kit, ds)
            if rep is None:
                out["AL2005_sibling_split"] = {"status": "no is_repeat column"}; continue
            res = {"share_sibling": None, "summary": {}}
            for scope, want in (("all", None), ("non_sibling (first KC slot)", 0), ("sibling_only", 1)):
                for v, cells, key in (("original", cells_o, "A_original"), ("causal_zp", cells_c, "A_causal")):
                    tab = {}
                    for (f, s), a in cells.items():
                        isr = np.array([rep[r][t] for r, t in zip(a[key]["row"].astype(int), a[key]["pos"].astype(int))], int)
                        m = np.ones(len(isr), bool) if want is None else isr == want
                        if scope == "all" and v == "original" and res["share_sibling"] is None:
                            res["share_sibling"] = float(isr.mean())
                        tab.setdefault(f, []).append(S2.AUCPrep(a[key]["y"][m], a[key]["p"][m]).auc())
                    n_, mu, sd = S3.tab_stats(tab)
                    res["summary"][f"{v}|{scope}"] = {"n": n_, "mean": mu, "seed_sd": sd}
            u1, u2 = [], []
            for fs in sorted(set(cells_o) & set(cells_c)):
                ao, ac = cells_o[fs]["A_original"], cells_c[fs]["A_causal"]
                isr = np.array([rep[r][t] for r, t in zip(ao["row"].astype(int), ao["pos"].astype(int))], int) == 0
                za = {f"A__{x}": ao[x][isr] for x in ("row", "pos", "y", "p")}
                isc = np.array([rep[r][t] for r, t in zip(ac["row"].astype(int), ac["pos"].astype(int))], int) == 0
                zc = {f"A__{x}": ac[x][isc] for x in ("row", "pos", "y", "p")}
                u = S2.align_unit(za, "A", zc, "A", uid_rows); li = S3.lidx_of(uni, u["uid"])
                u1.append({"fold": fs[0], "prep": S3.prep(u["y"], u["p1"], li)}); u2.append({"fold": fs[0], "prep": S3.prep(u["y"], u["p2"], li)})
            res["non_sibling O-C"] = S3.boot_fold(u1, u2, len(uni), A.B, R.rng("S1x|algebra2005")) if u1 else None
            out["AL2005_sibling_split"] = res
    return out


def read(R):
    c = R.c
    if not c["gate"]:
        with swapped(c):
            S3.read_keen(R, "g1r")
        return
    open_ds = tuple(ds for ds in c["ds"] if not R.gate.get(ds))
    shut = [ds for ds in c["ds"] if R.gate.get(ds)]
    c2 = dict(c, ds=open_ds)
    if open_ds:
        with swapped(c2):
            S3.read_keen(R, "g1r")
    T = R.res["tables"]
    for name in ("V_reproduction", "AB_reads_future", "OC_original_minus_causal"):
        T.setdefault(name, [])
        for ds in shut:
            T[name].append({"dataset": ds, "verdict": "未完成（打开门未满足）", "direction": "未完成（打开门未满足）", "boot": None,
                            "gate": R.gate[ds][:10]})
        T[name].sort(key=lambda r: c["ds"].index(r["dataset"]))
    holm3(T["AB_reads_future"]); holm3(T["OC_original_minus_causal"])
    T["holm_family_AB"] = list(c["ds"]); T["holm_family_OC"] = list(c["ds"])
    if "selection" in T:
        T["selection"]["stage1_check"] = "not recomputed here: runs at an lr that was not selected are opened only by the selection script (1F-G1X-8)"
    T["gate (1F-G1X-8)"] = {ds: ("opened once" if not R.gate[ds] else {"closed": R.gate[ds][:20]}) for ds in c["ds"]}
    if open_ds:
        T["described (1F-G1X-11)"] = described(R, open_ds)
    T["placement (part-2 clarification of 1F-G1X-13, C3)"] = "same statistics as G1R; labels descriptive only, not counted in the abstract"
    R.md = [ln.replace("paper 86.06 / 82.14", "paper " + " / ".join(f"{100 * c['paper'][d]:.2f}" for d in c["ds"]))
            .replace("Holm family = the two datasets", "Holm family = the three datasets").replace("G1R", "G1X") for ln in R.md]
    R.md += ["", "## Opening gate (1F-G1X-8)", ""] + [f"- {ds}: {T['gate (1F-G1X-8)'][ds]}" for ds in c["ds"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(CFG)); ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027); ap.add_argument("--names_only", action="store_true")
    ap.add_argument("--allow_md5", default="", help="tests only")
    A = ap.parse_args(argv)
    ok = set(A.allow_md5.split(",")) if A.allow_md5 else set()
    if md5_lf(S2.__file__) not in {S2_MD5} | ok or md5_lf(S3.__file__) not in {S3_MD5} | ok:
        print("p2_stats2.py / p2_stats3.py are not the frozen files: refusing to run", flush=True); return 4
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if not A.out:
        A.out = str(Path(A.kit) / "p2_results" / "p2_stats3x" / A.group)
    S2.OPENED.clear()
    R = RunX(A, A.group, CFG[A.group])
    R.md[0] = f"# This study: statistics, group {A.group} (study/p2_stats3x.py over the frozen p2_stats3; AUC x 100 unless noted)"
    ledger(R)
    names = S3.write_ledger(R, "ledger_names")
    print(f"[{A.group}] names-only ledger: {len(R.L.rows)} rows; unrecognised {len(R.L.unrecognised)}; missing groups {len(names['missing'])}; "
          f"result files opened so far {len(S2.OPENED)}", flush=True)
    if A.names_only:
        return 0
    if R.L.unrecognised:
        print(f"[{A.group}] STOP: {len(R.L.unrecognised)} unrecognised name(s); no result file opened", flush=True); return 3
    read(R)
    R.res["p2_stats2_md5"], R.res["p2_stats3_md5"], R.res["p2_stats3x_md5"] = md5_lf(S2.__file__), md5_lf(S3.__file__), md5_lf(Path(__file__))
    S3.finish(R)
    return 0


if __name__ == "__main__":
    sys.exit(main())
