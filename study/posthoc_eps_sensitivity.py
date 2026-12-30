"""POST HOC, added after 15 December 2026; not part of the registration and enters no count.

Question: the injected-fault controls of the paper (kt19b_audit.py --inject) are run at logit strengths 1, 1e-2, 1e-4
and 1e-6. The off-by-one fault does not use the strength (inject() returns the shifted predictions before eps is
applied), so its detection at 1e-6 says nothing about sensitivity. This script measures, on synthetic data and a
synthetic history-only predictor (no dataset, no pyKT, CPU, seconds), how detection depends on the strength:
  * the five additive faults exactly as inject() builds them (the function is taken from kt19b_audit.py unchanged);
  * a graded off-by-one fault, logit(p') = logit(p) + eps * (logit(p_shifted) - logit(p)), which equals the registered
    off-by-one fault at eps = 1 and the clean predictor at eps = 0;
over a finer grid of strengths. The checks are the audit's own code (perturbations, audit_batch and run_audit taken
from kt19c_audit.py unchanged), tolerance 1e-6; "detected" = check (a) or (b) moves by >= 1e-6, as in kt19b.
Predictions are cast to float32 before the checks, as the audit does for pyKT models.

python -I study/posthoc_eps_sensitivity.py --out results/audit/posthoc_eps_sensitivity.csv
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def take(path, start, end):
    """Source of kt19c / kt19b between two markers, executed as is."""
    src = (HERE / path).read_text(encoding="utf-8")
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j]


NS = {"torch": torch, "np": np, "json": json}
exec(take("kt19c_audit.py", "def flip(dcur, mask_full):", "# =============================================================================== CPU fixtures"), NS)
exec(take("kt19b_audit.py", "def inject(y, dd, kind, eps, table):", "def flip(dcur, mask_full):"), NS)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(HERE.parent / "results" / "audit" / "posthoc_eps_sensitivity.csv"))
ap.add_argument("--batches", type=int, default=4)
ap.add_argument("--cuts", type=int, default=3)
A = ap.parse_args()

EPS = [1.0, 1e-2, 1e-3, 1e-4, 3e-5, 1e-5, 5e-6, 3e-6, 2e-6, 1e-6, 5e-7, 1e-7]
KINDS = ["label_in_input", "one_step_ahead", "future_mean", "sequence_mean", "table_side", "off_by_one_registered",
         "off_by_one_graded"]
TOL = 1e-6

torch.manual_seed(0)
rng = np.random.default_rng(0)
B, L, NQ = 16, 200, 50
W = torch.randn(NQ + 2, dtype=torch.float64)


def make_batch(r):
    lens = torch.tensor(r.integers(20, L + 1, B))
    valid = torch.arange(L)[None, :] < lens[:, None]
    q = torch.tensor(r.integers(1, NQ + 1, (B, L))) * valid
    a = torch.tensor(r.integers(0, 2, (B, L))) * valid
    return {"qseqs": q[:, :-1], "shft_qseqs": q[:, 1:], "cseqs": q[:, :-1].clone(), "shft_cseqs": q[:, 1:].clone(),
            "rseqs": a[:, :-1], "shft_rseqs": a[:, 1:], "masks": valid[:, 1:].clone(), "smasks": valid[:, 1:].clone()}


BATCHES = [make_batch(rng) for _ in range(A.batches)]
full = lambda d, k: torch.cat((d[k][:, 0:1], d["shft_" + k]), 1)


def clean(d):
    """History-only predictor: item effect plus the mean of earlier answers (float64 internally)."""
    qf = full(d, "qseqs").long(); rf = full(d, "rseqs").double()
    mf = torch.cat((torch.ones_like(d["masks"][:, :1]), d["masks"]), 1).double()
    s = (2 * rf - 1) * mf
    past = torch.cumsum(s, 1) - s; npast = (torch.cumsum(mf, 1) - mf).clamp(min=1)
    return torch.sigmoid(W[qf] + past / npast)[:, 1:]


def table_of(d):
    qs = full(d, "qseqs").long(); rs = full(d, "rseqs").float()
    okm = (qs >= 0) & (rs >= 0)
    tab = torch.zeros(NQ + 2); cnt = torch.zeros(NQ + 2)
    tab.index_add_(0, qs[okm], (2 * rs[okm] - 1)); cnt.index_add_(0, qs[okm], torch.ones(int(okm.sum())))
    return tab / cnt.clamp(min=1)


def faulted(kind, eps, tab):
    def P(d):
        y = clean(d)
        if kind == "off_by_one_registered":
            out = NS["inject"](y, d, "off_by_one", eps, tab)
        elif kind == "off_by_one_graded":
            lg = torch.logit(y.clamp(1e-6, 1 - 1e-6))
            ys = torch.cat((y[:, 1:], y[:, -1:]), 1)
            out = torch.sigmoid(lg + eps * (torch.logit(ys.clamp(1e-6, 1 - 1e-6)) - lg))
        else:
            out = NS["inject"](y, d, kind, eps, tab.double())
        return out.float()
    return P


rows = []
base = NS["run_audit"](lambda d: clean(d).float(), BATCHES, np.random.default_rng(1), A.cuts, TOL)
print("clean predictor:", base["verdict"], flush=True)
tab = table_of(BATCHES[0])
for kind in KINDS:
    for eps in EPS:
        S = NS["run_audit"](faulted(kind, eps, tab), BATCHES, np.random.default_rng(1), A.cuts, TOL)
        a, b = S["a"]["max"] or 0.0, S["b"]["max"] or 0.0
        det = a >= TOL or b >= TOL
        rows.append([kind, repr(eps), int(det), a, b, base["verdict"].startswith("pass")])
        print(f"{kind:22s} eps {eps:<8g} detected {int(det)}  max|dp| a {a:.3e}  b {b:.3e}", flush=True)
out = Path(A.out)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["fault", "eps", "detected", "a_max_abs_dp", "b_max_abs_dp", "clean_predictor_passes"])
    w.writerows(rows)
lim = {}
for kind in KINDS:
    det = [float(r[1]) for r in rows if r[0] == kind and r[2]]
    lim[kind] = min(det) if det else None
print("smallest detected strength per fault:", json.dumps(lim), flush=True)
