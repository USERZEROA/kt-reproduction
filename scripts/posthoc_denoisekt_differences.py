"""POST HOC (added after 15 December 2026; not registered, enters no count or Holm family).

DenoiseKT minus each baseline as a difference of arm means (15 runs each), for the three DenoiseKT configurations:
the registered one, the authors' released per-fold configurations (D) and the paper grid reselected (B). The
baselines are the registered pyKT-default runs in every case. These are unpaired differences of means over all test
positions, without intervals: the registered gains of Table 3 are paired learner-bootstrap contrasts on common
positions for the registered configuration only (addendum 1b, R1-P2M7-R4 keeps D and B to absolute comparisons).

python -I scripts/posthoc_denoisekt_differences.py     # writes results/denoisekt/arm_mean_differences_posthoc.csv
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "denoisekt"
A = {(r["config"], r["dataset"], r["metric"]): float(r["mean_auc"]) for r in csv.DictReader((D / "absolute.csv").open(encoding="utf-8"))}
B = {(r["dataset"], r["baseline"], r["metric"]): float(r["mean_auc"]) for r in csv.DictReader((D / "baseline_bands.csv").open(encoding="utf-8"))}
PUB = {(r["dataset"], r["baseline"]): float(r["published_gain"]) for r in csv.DictReader((D / "gains.csv").open(encoding="utf-8"))}
rows = []
for cfg in ("registered", "D", "B"):
    for ds in ("assist2009", "nips_task34", "ednet"):
        for bl in ("qikt", "akt", "simplekt"):
            w = A[(cfg, ds, "window")] - B[(ds, bl, "window")]
            p = A[(cfg, ds, "plain")] - B[(ds, bl, "plain")]
            rows.append([cfg, ds, bl, round(PUB[(ds, bl)] * 100, 2), round(w * 100, 3), round(p * 100, 3),
                         "same sign as published" if w > 0 and p > 0 else ("opposite sign" if w < 0 and p < 0 else "mixed")])
out = D / "arm_mean_differences_posthoc.csv"
with out.open("w", encoding="utf-8", newline="") as fh:
    wr = csv.writer(fh, lineterminator="\n")
    wr.writerow(["denoisekt_config", "dataset", "baseline", "published_gain_points", "window_difference_points",
                 "plain_difference_points", "sign"])
    wr.writerows(rows)
print(f"wrote {out.relative_to(ROOT)} ({len(rows)} rows)")
