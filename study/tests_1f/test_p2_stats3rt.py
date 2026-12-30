"""Fixtures of study/p2_stats3rt.py (addendum 1f part 5, 1F-RT-7..12), synthetic data only, CPU. A fake kit is built with the
frozen helpers of test_p2_stats3 (registered G1R and default-AKT files), the frozen p2_stats3 reads g1r and keen_akt on
it, then synthetic retune files are added and p2_stats3rt reads them. Checks: names-only mode opens nothing; the
registered row is copied unchanged and the recomputation with substream KAKT|<ds> equals it; RT labels and the
pre-specified sentences for the three outcomes (below / not distinguishable / above) and the headline built from both
rows; Holm over the two RT tests only; one substream RT|<ds> for the three RT-table tests; unselected KeenKT runs never opened; the opening
gate (a missing re-scored AKT file closes that dataset, none of its retune files opened, p = 1 in Holm); a registered
divergence (two attempts) is not a gap; a re-scored file from another lr is refused; refusal without the registered
reading, with an unrecognised name, and with another p2_stats3 MD5.
python -I study/tests_1f/test_p2_stats3rt.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2))
sys.argv = [sys.argv[0], "--B", "60"]
import p2_stats2 as S2  # noqa: E402
import p2_stats3 as S3  # noqa: E402
import test_p2_stats3 as T3  # noqa: E402
import p2_stats3rt as X  # noqa: E402

RES = []
SEL = {"assist2009": ("rel", "0.001", "0.0003"), "assist2015": ("reg", "0.0001", "0.001")}


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def base_kit():
    root = Path(tempfile.mkdtemp(prefix="p2rt_"))
    kc, _ = T3.make_data(root); T3.make_keen(root, kc); T3.make_akt(root, kc)
    for g in ("g1r", "keen_akt"):
        S2.OPENED.clear()
        S3.main(["--group", g, "--kit", str(root), "--out", str(root / "p2_results" / "p2_stats3" / g), "--B", "60"])
    return root, kc


def make_rt(root, kc, strength, skip=(), src_lr=None, div=(), sel=None, reuse=None):
    """strength: ds -> (RK strength, RA strength, same); same=True gives RK the RA predictions (difference exactly 0).
    reuse: ds -> set of (fold, seed) marked reuse = true in akt_reuse_<ds>.json (no retune AKT file for them)."""
    sel = sel or SEL; reuse = reuse or {}
    D = root / "p2_results" / "keenkt_retune"
    if D.exists():
        shutil.rmtree(D)
    for ds, (c, lr, alr) in sel.items():
        rk, ra, same = strength[ds]
        tag = "_ovr486a5c" if c == "reg" else ""
        for f in range(5):
            for k, (s, sa) in enumerate(zip((42, 1, 2), (3407, 1, 2))):
                a_ra = T3.keen_arm(kc[ds], ra, 7000 + 10 * f + k)
                a_rk = dict(a_ra) if same else T3.keen_arm(kc[ds], rk, 5000 + 10 * f + k)
                if ("keen", ds, f, s) not in skip:
                    stem = f"keenkt16d_{ds}_f{f}_s{s}_released{tag}_inclusive_zp_lr{lr}_causal_rt"
                    T3.wjson(D / "keen" / f"{stem}.json", T3.k16d_json(ds, f, s, lr, "causal", "released", 0.8, 0.8, 0.79, 0.0, (),
                                                                     ovr=X.KCFG[c]))
                    T3.npz(D / "keen" / f"{stem}_pred.npz", {"A_causal": a_rk, "B_causal": a_rk})
                if ("akt", ds, f, sa) not in skip and (f, sa) not in reuse.get(ds, set()):
                    (D / "akt_kc").mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(D / "akt_kc" / f"{ds}_akt_f{f}_s{sa}.npz", row=a_ra["row"].astype(np.int32), pos=a_ra["pos"].astype(np.int32),
                                        y=a_ra["y"].astype(np.int8), p=a_ra["p"])
                    T3.wjson(D / "akt_kc" / f"{ds}_akt_f{f}_s{sa}.status.json",
                             {"dataset": ds, "model": "akt", "fold": f, "seed": sa, "level": "kc", "matched": True,
                              "src": f"rt:rtakt_{ds}_s{sa}_lr{src_lr or alr}"})
        for c2, lr2 in (("rel", "0.01"), ("reg", "0.001")):           # unselected stage-1 runs: never opened
            tag2 = "_ovr486a5c" if c2 == "reg" else ""
            T3.wjson(D / "keen" / f"keenkt16d_{ds}_f0_s42_released{tag2}_inclusive_zp_lr{lr2}_causal_rt.json", {"unselected": True})
        if ds in reuse:
            T3.wjson(D / f"akt_reuse_{ds}.json", {"dataset": ds, "selected_lr": "0.0001", "cells": [
                {"fold": f, "seed": sa, "reuse": (f, sa) in reuse[ds], "failed": [] if (f, sa) in reuse[ds] else ["2: config differs"]}
                for f in range(5) for sa in (3407, 1, 2)]})
    (D / "rt_selection.txt").write_text("".join(f"{ds} keen {c} {lr}\n{ds} akt - {alr}\n" for ds, (c, lr, alr) in sel.items()))
    T3.wjson(D / "rt_selection.json", {"note": "fixture"})
    (D / "akt").mkdir(parents=True, exist_ok=True)
    if div:
        T3.wjson(D / "diverged.json", {"cells": [{"arm": a, "dataset": ds, "fold": f, "seed": s,
                                                  "attempts": [{"task": "t", "signature": "BCE input assertion"}] * n} for a, ds, f, s, n in div]})


def run(root, *extra):
    S2.OPENED.clear()
    out = root / "o_rt"
    if out.exists():
        shutil.rmtree(out)
    rc = X.main(["--kit", str(root), "--out", str(out), "--B", "60"] + list(extra))
    r = json.load(open(out / "result.json", encoding="utf-8")) if (out / "result.json").exists() else None
    return rc, r, list(S2.OPENED)


def main():
    root, kc = base_kit()
    names = []
    orig = S2.rng_for
    try:
        regs = {r["dataset"]: r for r in json.load(open(root / "p2_results" / "p2_stats3" / "keen_akt" / "result.json", encoding="utf-8"))["tables"]["keen_vs_akt"]}
        # ---- run 1: AS2009 retuned KeenKT below retuned AKT, AS2015 above
        make_rt(root, kc, {"assist2009": (0.6, 1.8, False), "assist2015": (2.2, 0.5, False)})
        rc, r, op = run(root, "--names_only")
        check("names-only: exit 0, no result file opened", rc == 0 and not op, str(op[:3]))
        S2.rng_for = lambda seed, name: (names.append(name), orig(seed, name))[1]
        rc, r, op = run(root)
        T = r["tables"]["keen_akt_rt"]; V = {x["dataset"]: x for x in T}
        check("both datasets read (15 + 15 + 15 + 15 models)", all(V[d].get("n_models") == {"RK": 15, "RA": 15, "GK": 15, "DA": 15} for d in X.DS),
              str({d: V[d].get("n_models") for d in X.DS}))
        check("registered row copied unchanged from the frozen keen_akt result",
              all(V[d]["registered"]["d"] == regs[d]["boot_causal_minus_akt"]["d"] and V[d]["registered"]["ci"] == regs[d]["boot_causal_minus_akt"]["ci"]
                  and V[d]["registered"]["verdict_causal"] == regs[d]["verdict_causal"] for d in X.DS))
        check("recomputation of the registered estimate (KAKT|<ds>, common positions) equals the registered value",
              all(V[d]["registered_recomputed"]["equal_to_registered"] for d in X.DS))
        check("RT labels: AS2009 below (CI upper < 0), AS2015 above (CI lower > 0)",
              V["assist2009"]["rt_key"] == "below" and V["assist2009"]["RT"]["ci"][1] < 0 and V["assist2015"]["rt_key"] == "above"
              and V["assist2015"]["RT"]["ci"][0] > 0, f"{V['assist2009']['RT']['ci']} {V['assist2015']['RT']['ci']}")
        ok = True
        for d in X.DS:
            b, rg = V[d]["RT"], V[d]["registered"]
            vals = dict(ds=X.DSN[d], d=X.fmt(b["d"]), lo=X.fmt(b["ci"][0]), hi=X.fmt(b["ci"][1]), rd=X.fmt(rg["d"]), rlo=X.fmt(rg["ci"][0]),
                        rhi=X.fmt(rg["ci"][1]), reg_label=rg["verdict_causal"], rt_label=X.LAB_RT[V[d]["rt_key"]])
            ok &= V[d]["sentence_rt"] == X.SENT_RT[V[d]["rt_key"]].format(**vals)
            hk = V[d]["rt_key"] if rg["verdict_causal"] == S3.LAB["fix_below"] else "other"
            ok &= V[d]["sentence_headline"] == X.SENT_HEAD[hk].format(**vals)
        check("pre-specified sentence per RT label and the headline from both rows (registered 'below' -> outcome template, else 'other')", ok,
              f"{[V[d]['registered']['verdict_causal'] for d in X.DS]}")
        check("no banned wording in any generated sentence", not any(w in (V[d]["sentence_rt"] + V[d]["sentence_headline"]).lower()
                                                                      for d in X.DS for w in X.BANNED))
        ps = [V[d]["RT"]["p"] for d in X.DS]
        check("Holm over the two RT tests only", [V[d]["p_holm_RT"] for d in X.DS] == S2.holm(ps) and r["tables"]["holm_family_RT"] == list(X.DS))
        new = sorted({n for n in names if not n.startswith(("g1r_", "S1|"))})
        check("bootstrap substreams: RT|<ds> (shared by RT, RT_KD, RT_GA: 3 calls per dataset) and the registered KAKT|<ds> only",
              set(new) == {f"{p}|{d}" for p in ("RT", "KAKT") for d in X.DS} and all(names.count(f"RT|{d}") == 3 for d in X.DS), str(new))
        check("unselected KeenKT stage-1 runs never opened", not any("_lr0.01_causal_rt" in o or ("_ovr486a5c" in o and "_lr0.001_" in o) for o in op))
        check("seed combinations (1E-AC-6, described): 9 per dataset, min <= RT estimate <= max",
              all(V[d]["RT_seed_combinations (described)"]["n_combinations"] == 9 and V[d]["RT_seed_combinations (described)"]["min"] - 1e-12
                  <= V[d]["RT"]["d"] <= V[d]["RT_seed_combinations (described)"]["max"] + 1e-12 for d in X.DS))
        check("RT_KD and RT_GA reported as described rows with intervals", all(V[d]["RT_KD (described)"]["ci"] and V[d]["RT_GA (described)"]["ci"] for d in X.DS))
        # ---- run 2: not distinguishable (identical predictions)
        names.clear()
        make_rt(root, kc, {"assist2009": (1.0, 1.0, True), "assist2015": (1.0, 1.0, True)})
        rc, r, op = run(root)
        V = {x["dataset"]: x for x in r["tables"]["keen_akt_rt"]}
        check("identical arms: difference 0, label 'not distinguishable', Holm p 1", all(V[d]["rt_key"] == "ns" and V[d]["RT"]["d"] == 0.0
                                                                                        and V[d]["p_holm_RT"] == 1.0 for d in X.DS))
        check("ns sentence", V["assist2015"]["sentence_rt"].startswith("After a symmetric, validation-only retune of both arms, the repaired KeenKT and AKT are not distinguishable"))
        # ---- run 3: gate closed on AS2015 (one re-scored AKT file missing); a registered KeenKT divergence on AS2009
        make_rt(root, kc, {"assist2009": (0.6, 1.8, False), "assist2015": (2.2, 0.5, False)},
                skip={("akt", "assist2015", 3, 1), ("keen", "assist2009", 2, 1)}, div=[("keen", "assist2009", 2, 1, 2)])
        rc, r, op = run(root)
        V = {x["dataset"]: x for x in r["tables"]["keen_akt_rt"]}
        check("AS2015 gate closed: 未完成, no AS2015 retune file opened; AS2009 read with 14 retuned KeenKT models (one registered divergence)",
              V["assist2015"]["rt_key"] == "incomplete" and V["assist2015"]["gate"] and not any("keenkt_retune" in o and "assist2015" in o for o in op)
              and V["assist2009"].get("n_models", {}).get("RK") == 14 and V["assist2009"]["rt_key"] == "below", str(V["assist2015"].get("gate"))[:120])
        check("seed combinations with a registered divergence: the 3 combinations of the diverged seed left out (6)",
              V["assist2009"]["RT_seed_combinations (described)"]["n_combinations"] == 6)
        check("closed dataset keeps its place in Holm with p = 1", V["assist2015"]["p_holm_RT"] == S2.holm([V["assist2009"]["RT"]["p"], 1.0])[1]
              and V["assist2009"]["p_holm_RT"] == S2.holm([V["assist2009"]["RT"]["p"], 1.0])[0])
        check("incomplete sentence for the closed dataset", V["assist2015"]["sentence_rt"].startswith("The symmetric retune on ASSIST2015 is incomplete"))
        # ---- run 4: a divergence entry with one attempt is not accepted -> gap
        make_rt(root, kc, {"assist2009": (0.6, 1.8, False), "assist2015": (2.2, 0.5, False)}, skip={("keen", "assist2009", 2, 1)},
                div=[("keen", "assist2009", 2, 1, 1)])
        rc, r, op = run(root)
        V = {x["dataset"]: x for x in r["tables"]["keen_akt_rt"]}
        check("divergence entry with one attempt not accepted: AS2009 closed (missing key)", V["assist2009"]["rt_key"] == "incomplete"
              and any("missing" in w for w in V["assist2009"]["gate"]))
        # ---- run 5: re-scored files from another lr than the selected one are refused
        make_rt(root, kc, {"assist2009": (0.6, 1.8, False), "assist2015": (2.2, 0.5, False)}, src_lr="0.01")
        rc, r, op = run(root)
        V = {x["dataset"]: x for x in r["tables"]["keen_akt_rt"]}
        check("re-scored AKT of an unselected lr refused (problem listed, 未完成)", all(V[d]["rt_key"] == "incomplete" and any("source is not" in p for p in V[d]["problems"])
                                                                                     for d in X.DS))
        # ---- run 6: AKT lr 1e-4 selected on AS2009 -> reuse branch (14 registered cells reused, f1 s2 run anew); AS2015 all 15 reused
        all15 = {(f, s) for f in range(5) for s in (3407, 1, 2)}
        sel6 = {"assist2009": ("rel", "0.001", "0.0001"), "assist2015": ("reg", "0.0001", "0.0001")}
        make_rt(root, kc, {"assist2009": (0.6, 1.8, False), "assist2015": (2.2, 0.5, False)}, sel=sel6,
                reuse={"assist2009": all15 - {(1, 2)}, "assist2015": all15})
        rc, r, op = run(root)
        V = {x["dataset"]: x for x in r["tables"]["keen_akt_rt"]}
        check("reuse branch: AS2009 RA = 14 reused registered cells + 1 new; AS2015 RA = 15 reused",
              V["assist2009"].get("akt_cells_reused_from_registered") == 14 and V["assist2015"].get("akt_cells_reused_from_registered") == 15
              and all(V[d]["n_models"]["RA"] == 15 for d in X.DS), str({d: V[d].get("akt_cells_reused_from_registered") for d in X.DS}))
        check("reuse branch: the one new AS2009 AKT cell is the retune file, every other AKT cell the registered file",
              sum(1 for o in op if "keenkt_retune/akt_kc" in Path(o).as_posix() and o.endswith(".npz")) == 1
              and any("keenkt_retune/akt_kc/assist2009_akt_f1_s2.npz" in Path(o).as_posix() for o in op))
        check("all 15 reused: RA = registered AKT, so RK - RA equals RK - DA (same substream, same weights)",
              V["assist2015"]["RT"]["d"] == V["assist2015"]["RT_KD (described)"]["d"] and V["assist2015"]["RT"]["ci"] == V["assist2015"]["RT_KD (described)"]["ci"])
        (root / "p2_results" / "keenkt_retune" / "akt_reuse_assist2015.json").unlink()
        rc, r, op = run(root)
        V = {x["dataset"]: x for x in r["tables"]["keen_akt_rt"]}
        check("lr 1e-4 selected but no reuse check file: that dataset closed", V["assist2015"]["rt_key"] == "incomplete"
              and any("no reuse check file" in w for w in V["assist2015"]["gate"]) and V["assist2009"]["rt_key"] != "incomplete")
        make_rt(root, kc, {"assist2009": (0.6, 1.8, False), "assist2015": (2.2, 0.5, False)}, sel=sel6,
                reuse={"assist2009": all15 - {(1, 2)}, "assist2015": all15})
        np.savez_compressed(root / "p2_results" / "keenkt_retune" / "akt_kc" / "assist2015_akt_f0_s3407.npz", row=np.zeros(1, np.int32),
                            pos=np.zeros(1, np.int32), y=np.zeros(1, np.int8), p=np.zeros(1))
        rc, r, op = run(root)
        V = {x["dataset"]: x for x in r["tables"]["keen_akt_rt"]}
        check("a cell marked reused that also has a retune file: dataset closed (conflict)", V["assist2015"]["rt_key"] == "incomplete"
              and any("marked as reused but a retune file exists" in w for w in V["assist2015"]["gate"]))
        # ---- refusals
        make_rt(root, kc, {"assist2009": (0.6, 1.8, False), "assist2015": (2.2, 0.5, False)})
        (root / "p2_results" / "keenkt_retune" / "stray.json").write_text("{}")
        rc, r, op = run(root)
        check("unrecognised name in keenkt_retune: exit 3, no result file opened", rc == 3 and r is None and not op)
        (root / "p2_results" / "keenkt_retune" / "stray.json").unlink()
        regp = root / "p2_results" / "p2_stats3" / "keen_akt" / "result.json"
        regp.rename(regp.with_name("result.json.away"))
        rc, r, op = run(root)
        check("without the registered keen_akt reading: STOP note, no retune file opened", rc == 0 and any("STOP" in n for n in r["notes"])
              and not any("keenkt_retune" in o for o in op))
        regp.with_name("result.json.away").rename(regp)
        keep = X.S3_MD5; X.S3_MD5 = "0" * 32
        rc, r, op = run(root)
        X.S3_MD5 = keep
        check("another p2_stats3 MD5: refused (exit 4)", rc == 4)
    finally:
        S2.rng_for = orig
        shutil.rmtree(root, ignore_errors=True)
    n_fail = sum(not x for x in RES)
    print(f"P2_STATS3RT_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
