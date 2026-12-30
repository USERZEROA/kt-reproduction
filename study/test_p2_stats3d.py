"""Tests of study/p2_stats3d.py (addendum 1d: S8 DKT baseline and S12 official + OOF in FINER's own pipeline) on synthetic
fixtures only; no real result is read.
python -I study/test_p2_stats3d.py [--keep]
"""
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_stats3d as D  # noqa: E402

S2 = D.S2
RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def wjson(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


ES = {1: 0.0, 2: 0.002, 3: -0.002}


def make_kit(root, dkt_base=0.76):
    for v, base in (("official", 0.83), ("fixed", 0.80), ("fixed_oof", 0.78)):
        for d in range(1, 6):
            for s in (1, 2, 3):
                vv, oo = (v[:-4], "_oof") if v.endswith("_oof") else (v, "")
                wjson(root / "p2_results" / "finer_own" / f"finer_own_assist2009_{vv}{oo}_d{d}_s{s}_readme.json",
                      {"dataset": "assist2009", "data_fold": d, "train_seed": s, "variant": vv + ("+oof" if oo else ""), "config": "readme",
                       "smoke": False, "test_auc_finer": base + 0.001 * d + ES[s]})
                if s == 1:
                    wjson(root / "p2_results" / "finer_own" / f"finer_own_assist2009_{vv}{oo}_d{d}_s1_code.json",
                          {"dataset": "assist2009", "data_fold": d, "train_seed": 1, "variant": vv, "config": "code", "test_auc_finer": 0.1})
    for d in range(1, 6):
        for s in (1, 2, 3):
            wjson(root / "p2_results" / "finer_own_dkt" / f"finer_own_dkt_assist2009_d{d}_s{s}_readme.json",
                  {"script": "finer_own_dkt.py", "model_type": "DKT", "dataset": "assist2009", "data_fold": d, "train_seed": s, "config": "readme",
                   "smoke": False, "test_auc_finer": dkt_base + 0.001 * d + ES[s]})
            stem = f"finer_own_assist2009_official_oof_d{d}_s{s}_readme"
            wjson(root / "p2_results" / "finer_own_s12" / f"{stem}.json",
                  {"dataset": "assist2009", "data_fold": d, "train_seed": s, "variant": "official+oof", "config": "readme", "smoke": False,
                   "test_auc_finer": 0.78 + 0.001 * d + ES[s] + 0.03})
            np.savez_compressed(root / "p2_results" / "finer_own_s12" / f"{stem}_pred.npz", row=np.arange(2), pos=np.arange(2),
                                y=np.array([0, 1], np.int8), p=np.array([0.2, 0.9]))


def run(root, out, *extra):
    S2.OPENED.clear()
    rc = D.main(["--kit", str(root), "--out", str(out)] + list(extra))
    r = json.load(open(out / "result.json", encoding="utf-8")) if (out / "result.json").exists() else None
    return rc, r


def test_all(root):
    make_kit(root)
    rc, r = run(root, root / "o_guard")
    check("before G2 is read: STOP, no S8 / S12 / G2 file opened", rc == 0 and any("STOP" in n for n in r["notes"]) and not r["opened_files"],
          str(r["notes"][:1]))
    wjson(root / "p2_results" / "p2_stats3" / "g2" / "result.json", {"tables": {}})
    rc, r = run(root, root / "o_names", "--names_only")
    led = json.load(open(root / "o_names" / "ledger_names.json", encoding="utf-8"))
    check("names-only: 15 + 15 expected cells present, G2 code-config files ignored, nothing unrecognised, nothing opened",
          rc == 0 and not led["missing"] and not led["unrecognised"] and len(S2.OPENED) == 0)
    rc, r = run(root, root / "o_full")
    T = r["tables"]; s8 = T["S8_dkt_baseline"]; s12 = T["S12_official_oof"]
    check("S8: shortcut-free - DKT = 0.04 > 3 x 0.002 -> 去掉捷径后仍有增益", s8["verdict"] == "去掉捷径后仍有增益"
          and abs(s8["pairs"]["fixed - DKT"]["mean"] - 0.04) < 1e-12 and abs(s8["dkt"]["seed_sd"] - 0.002) < 1e-9, json.dumps(s8["pairs"])[:200])
    check("S8: all three pairs over 15 (data fold, seed) pairs, in DKT seed SD", all(x["n_pairs"] == 15 for x in s8["pairs"].values())
          and abs(s8["pairs"]["official - DKT"]["in_seed_sd_of_dkt"] - 0.07 / 0.002) < 1e-6)
    check("S12: cost = official+OOF - shortcut-free+OOF = 0.03 = 15 seed SD of shortcut-free+OOF, 15 pairs",
          abs(s12["cost_official_oof_minus_fixed_oof"] - 0.03) < 1e-12 and abs(s12["cost_in_seed_sd_of_fixed_oof"] - 15.0) < 1e-6 and s12["n_pairs"] == 15)
    check("G2 code-config (G2b) files never opened", not any("_code" in o for o in r["opened_files"]))
    # DKT close to shortcut-free: gain within 3 SD
    root2 = root / "kit2"; make_kit(root2, dkt_base=0.799)
    wjson(root2 / "p2_results" / "p2_stats3" / "g2" / "result.json", {"tables": {}})
    rc, r = run(root2, root2 / "o")
    check("S8: gain 0.001 <= 3 x 0.002 -> 去掉捷径后的增益不超过 3 个种子 SD", r["tables"]["S8_dkt_baseline"]["verdict"] == "去掉捷径后的增益不超过 3 个种子 SD")
    # a smoke DKT file (content does not match) and a missing cell -> 未完成
    wjson(root2 / "p2_results" / "finer_own_dkt" / "finer_own_dkt_assist2009_d2_s3_readme.json",
          {"script": "finer_own_dkt.py", "model_type": "DKT", "dataset": "assist2009", "data_fold": 2, "train_seed": 3, "config": "readme",
           "smoke": True, "test_auc_finer": 0.8})
    (root2 / "p2_results" / "finer_own_s12" / "finer_own_assist2009_official_oof_d5_s2_readme.json").unlink()
    rc, r = run(root2, root2 / "o2")
    check("S8 with a smoke file in the grid -> 未完成; S12 with a missing cell -> 未完成",
          r["tables"]["S8_dkt_baseline"]["verdict"] == "未完成" and r["tables"]["S12_official_oof"]["status"] == "未完成")
    # unrecognised name -> stop before anything is opened
    wjson(root2 / "p2_results" / "finer_own_dkt" / "finer_own_dkt_assist2009_d1_s1_code.json", {"x": 1})
    rc, r = run(root2, root2 / "o3")
    check("unrecognised name in finer_own_dkt -> exit 3, nothing opened", rc == 3 and len(S2.OPENED) == 0)


def main():
    keep = "--keep" in sys.argv
    root = Path(tempfile.mkdtemp(prefix="p2s3d_fixture_"))
    try:
        test_all(root)
    except Exception:
        traceback.print_exc(); check("test raised", False)
    finally:
        if keep:
            print("fixture kept in", root)
        else:
            shutil.rmtree(root, ignore_errors=True)
    n_fail = sum(not ok for _, ok in RES)
    print(f"\nP2_STATS3D_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
