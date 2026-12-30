"""Fixtures of study/p2_abstract_rows.py (reader outputs -> row table of p2_abstract_counts.py), on synthetic reader outputs
shaped like those of p2_stats3.py (g1r, g1p, g2, keen_akt), p2_stats2_err1.py (V5-V7), p2_stats3g5d.py (g5) and
p2_stats3d.py (S8), plus the IRA interface file and a comparability file.  Every synthetic output also carries decoy
values (means, AUC fields) that the mapping must not copy.
  A1  24 registered rows with the fixed ids; labels mapped to the frozen label keys; bands only on absolute cells; d and
      ci only on gain cells; the g5 content note carried
  A2  the other registered cells are listed (kind registered_other) and do not enter the counts
  A3  the generator on the mapped rows: tier 1 n = 24 with label k/n; tier 2 m = the cells verified in the
      comparability file and not replaced (plan:136)
  A4  a group output not given -> its cells 'incomplete' with a note
  A5  an unknown verdict string stops the mapping
  A6  no comparability file -> every row dagger, tier 2 m = 0 (the all-dagger dry run through the mapping)
  A7  no decoy value reaches the row table; only label, band, d, ci and bookkeeping fields
  A8  the audit record is passed through only with every field present
python -I study/tests_1e/test_p2_abstract_rows.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2))
import p2_abstract_counts as AC  # noqa: E402
import p2_abstract_rows as AR  # noqa: E402

RES = []
L = AR.LAB


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


DECOY = 0.987654321


def outputs():
    keen = lambda labs: {"tables": {"V_reproduction": [{"dataset": "assist2009", "verdict": labs[0], "mean_A_original": DECOY},
                                                       {"dataset": "assist2015", "verdict": labs[1], "mean_A_original": DECOY}],
                                    "AB_reads_future": [{"dataset": "assist2009", "verdict": L["reads"], "gap_3x5": DECOY},
                                                        {"dataset": "assist2015", "verdict": L["not_met"], "gap_3x5": DECOY}],
                                    "OC_original_minus_causal": [{"dataset": "assist2009", "direction": "> 0（区间不含 0）", "gap": DECOY},
                                                                 {"dataset": "assist2015", "direction": "区间含 0", "gap": DECOY}]}}
    g1r = keen((L["g1r_repro"], L["g1r_not"]))
    g1p = keen((L["g1p_not"], L["incomplete"]))
    g2 = {"tables": {"finer_own": {"V4_83.23 (addendum 1c 7.4)": {"paper": 83.23, "mean": DECOY, "verdict": L["not_repro"]},
                                   "carekt_fix_incomplete (R1-G2-6)": {"claim": "不成立", "fixed_minus_fixed_oof_in_sd": DECOY}}}}
    err1 = {"tables": {"denoisekt": [{"dataset": "assist2009", "window": {"mean": DECOY, "verdict": "reproduced (paper within mean ± 2 seed SD)"}},
                                     {"dataset": "nips_task34", "window": {"mean": DECOY, "verdict": "not reproduced (under the stated protocol)"}},
                                     {"dataset": "ednet", "window": {"mean": DECOY, "verdict": "pending (incomplete)"}}]}}
    ka = {"tables": {"keen_vs_akt": [{"dataset": "assist2009", "verdict_original": L["gain_dir"], "verdict_causal": L["fix_ns"],
                                      "boot_original_minus_akt": {"d": 0.004, "ci": [0.001, 0.007], "p": 0.01}, "mean_auc": {"akt": DECOY}},
                                     {"dataset": "assist2015", "verdict_original": L["gain_ns"], "verdict_causal": L["fix_below"],
                                      "boot_original_minus_akt": {"d": 0.002, "ci": [-0.001, 0.005], "p": 0.2}, "mean_auc": {"akt": DECOY}}]}}
    rows, cc = [], []
    for i, (ds, b) in enumerate((d, b) for d in AR.DN_DS for b in AR.DN_BASE):
        if (ds, b) == ("ednet", "simplekt"):
            rows.append({"dataset": ds, "baseline": b, "verdict": L["incomplete"], "problems": ["f0 s1: missing"]})
        else:
            lab = (L["gain_dir"], L["gain_ns"], L["gain_opp"])[i % 3]
            d = (0.003, 0.0005, -0.002)[i % 3]
            ci = ([0.001, 0.005], [-0.001, 0.002], [-0.004, -0.0005])[i % 3]
            rows.append({"dataset": ds, "baseline": b, "verdict": lab, "boot_plain": {"d": d, "ci": ci, "p": 0.1}, "window_gain_point": DECOY})
        cc.append({"dataset": ds, "baseline": b, "content_check": "预测字节已核" if ds != "nips_task34" else "仅核元数据、事件与 AUC"})
    g5 = {"tables": {"tabD_gains": rows, "tabD_content_evidence (plan:493)": cc}}
    ira = [{"cell": f"IR{i}", "verdict": (L["gain_dir"], "gain_ns", L["gain_opp"], "gain_dir", L["incomplete"])[i - 1],
            "d": (0.01, 0.0, -0.01, 0.02, None)[i - 1], "ci": ([0.005, 0.02], [-0.01, 0.01], [-0.02, -0.002], [0.01, 0.03], None)[i - 1]} for i in range(1, 6)]
    g2d = {"tables": {"S8_dkt_baseline": {"verdict": "去掉捷径后仍有增益", "dkt": {"mean": DECOY}}}}
    return {"g1r": g1r, "g1p": g1p, "g2": g2, "err1": err1, "keen_akt": ka, "g5": g5, "ira": ira, "g2d": g2d}


COMP = {"V1": {"dagger": False, "comparable": True}, "V4": {"dagger": False, "comparable": True},
        "GN1": {"dagger": False, "comparable": True, "replaced_comparator": True},
        "D-assist2009-qikt": {"dagger": False, "comparable": True}, "D-assist2009-akt": {"dagger": False, "comparable": False},
        "IR1": {"dagger": True, "comparable": True}}
AUDIT = {"N_nat": None, "N_G4": 20, "N_val": 18, "N_up": 16, "M": 32, "effective_coverage": None, "own_b": {}, "early_intersection": None,
         "cross_run_pass": None, "scope": "random initialisation", "reasons": {"N_nat": "not run"}}

tmp = Path(tempfile.mkdtemp(prefix="p2absrows_"))
try:
    src = outputs()
    files = {}
    for g, obj in list(src.items()) + [("comparability", COMP), ("audit", AUDIT)]:
        files[g] = tmp / f"{g}.json"
        files[g].write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    args = sum(([f"--{g}", str(p)] for g, p in files.items()), [])
    AR.main(args + ["--out", str(tmp / "rows.json")])
    R = json.load(open(tmp / "rows.json", encoding="utf-8"))
    rows = {r["id"]: r for r in R["rows"]}
    reg = [r for r in R["rows"] if r["kind"] == "registered"]
    want = ["V1", "V2", "P1", "P2", "V4", "V5", "V6", "V7", "GN1", "GN2"] + [f"D-{d}-{b}" for d in AR.DN_DS for b in AR.DN_BASE] + list(AR.IR_CELLS)
    check("A1 24 registered rows with the fixed ids; labels as frozen keys; bands only on absolute cells; d / ci only on gains; content note on table D",
          sorted(r["id"] for r in reg) == sorted(want)
          and [rows[c]["label"] for c in ("V1", "V2", "P1", "P2", "V4", "V5", "V6", "V7")] ==
              ["g1r_repro", "g1r_not", "g1p_not", "incomplete", "not_repro", "repro", "not_repro", "incomplete"]
          and [rows[c]["band"] for c in ("V1", "V2", "P1", "P2", "V4", "V5", "V6", "V7")] == ["in", "out", "out", None, "out", "in", "out", None]
          and rows["GN1"]["label"] == "gain_dir" and rows["GN1"]["d"] == 0.004 and rows["GN1"]["ci"] == [0.001, 0.007] and rows["GN1"]["band"] is None
          and rows["D-ednet-simplekt"]["label"] == "incomplete" and rows["D-ednet-simplekt"]["d"] is None
          and rows["D-nips_task34-akt"]["content_check"] == "仅核元数据、事件与 AUC" and rows["D-assist2009-qikt"]["content_check"] == "预测字节已核"
          and rows["IR2"]["label"] == "gain_ns" and rows["IR5"]["label"] == "incomplete" and all(rows[c]["d"] is None for c in ("V1", "V4", "V5")))
    other = sorted(r["id"] for r in R["rows"] if r["kind"] == "registered_other")
    check("A2 other registered cells listed, not counted: G1R A-B (2), K4 (2), fixed - AKT (2), CaRe-KT, S8",
          other == sorted(["G1R-AB-assist2009", "G1R-AB-assist2015", "K4-assist2009", "K4-assist2015", "FA1", "FA2", "CaRe-KT", "S8"])
          and rows["FA2"]["label"] == "fix_below" and rows["S8"]["label"] == "去掉捷径后仍有增益")
    t1, t2 = AC.tiers(R["rows"])
    check("A3 generator on the mapped rows: tier 1 n 24 (label counts sum to 24); tier 2 from the comparability file (V1, V4, D-assist2009-qikt verified and comparable; "
          "GN1 replaced comparator +0; D-assist2009-akt not comparable +0; IR1 dagger +0) -> m 3 with V1, V4, D-assist2009-qikt",
          t1["n"] == 24 and sum(v["k"] for v in t1["labels"].values()) == 24 and t2["m"] == 3
          and sorted(t2["ids"]) == ["D-assist2009-qikt", "V1", "V4"] and t2["excluded"]["replaced_comparator"] == 1,
          json.dumps(t2, ensure_ascii=False)[:300])
    AR.main(["--g1r", str(files["g1r"]), "--out", str(tmp / "rows_partial.json")])
    Rp = {r["id"]: r for r in json.load(open(tmp / "rows_partial.json", encoding="utf-8"))["rows"]}
    check("A4 only g1r given: V1, V2 mapped; every other registered cell 'incomplete' with the not-read note",
          Rp["V1"]["label"] == "g1r_repro" and all(Rp[c]["label"] == "incomplete" and "not read" in Rp[c].get("note", "") for c in want if c not in ("V1", "V2")))
    bad = outputs(); bad["g5"]["tables"]["tabD_gains"][0]["verdict"] = "大概复现"
    (tmp / "g5_bad.json").write_text(json.dumps(bad["g5"], ensure_ascii=False), encoding="utf-8")
    try:
        AR.main(["--g5", str(tmp / "g5_bad.json"), "--out", str(tmp / "rows_bad.json")]); stopped = False
    except ValueError:
        stopped = True
    check("A5 an unknown verdict string stops the mapping", stopped)
    AR.main(args[:-4] + ["--out", str(tmp / "rows_nocomp.json")])          # drop --comparability and --audit
    Rn = json.load(open(tmp / "rows_nocomp.json", encoding="utf-8"))
    n1, n2 = AC.tiers(Rn["rows"])
    check("A6 no comparability file: every registered row dagger; tier 1 n 24 non-empty, tier 2 m 0 (the all-dagger dry run through the mapping)",
          n1["n"] == 24 and n1["dagger_rows"] == 24 and n2["m"] == 0 and Rn["audit"] is None)
    txt = json.dumps(R["rows"])
    keys = set().union(*[set(r) for r in R["rows"]])
    check("A7 no decoy value reaches the row table; row fields limited to label, band, d, ci and bookkeeping",
          str(DECOY) not in txt and keys <= {"id", "group", "kind", "label", "band", "d", "ci", "note", "content_check", "dagger", "comparable",
                                             "replaced_comparator", "comparability"}, sorted(keys))
    (tmp / "audit_bad.json").write_text(json.dumps({"N_nat": 1}), encoding="utf-8")
    try:
        AR.main(["--audit", str(tmp / "audit_bad.json"), "--out", str(tmp / "rows_a.json")]); stopped = False
    except ValueError:
        stopped = True
    check("A8 the audit record passes only with every field (N_nat ... reasons); a partial record stops", stopped and R["audit"]["N_G4"] == 20)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
n_ok = sum(RES)
print(f"P2_ABSTRACT_ROWS_TESTS {n_ok}/{len(RES)} {'PASS' if n_ok == len(RES) else 'FAIL'}", flush=True)
sys.exit(0 if n_ok == len(RES) else 1)
