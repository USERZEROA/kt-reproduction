"""This study, P2M7 / B, stage 2: re-select DenoiseKT's (learning rate, dropout) inside the paper's grid, then write the
stage-2 task files.

Rule (the registered selection rule of tune_run_dkt.py, applied to the paper's grid):
  grid      lr {1e-3, 2e-3, 1e-4} x dropout {0.1, 0.2, 0.3, 0.4, 0.5} (15 configurations, in this order);
            every other setting at the wandb_denoisekt_train.py defaults, batch 256 (pyKT kt_config.json)
  stage 1   fold 0, seed 3407, one run per configuration and dataset
  select    per dataset, the configuration with the highest fold-0 validation AUC (pyKT's validauc of the best epoch,
            as kt20 records it); a tie goes to the earlier configuration in the order above
  stage 2   the selected configuration: folds 1-4 with seed 3407, folds 0-4 with seeds 1 and 2

Reuse: a run of the same configuration, seed, dataset and fold that already finished (rc 0, a testauc key, no error,
not a smoke run, train_args consistent) is used instead of a new run:
  seed 3407: results/<ds>_denoisekt_f<k> (pyKT default lr 1e-3, dropout 0.1 only), results_tune/<cfg>/<ds>_denoisekt_f<k>
  seeds 1, 2: results_seed/s<seed>_<cfg>/results.jsonl, results_seed/s<seed>_pykt_default/results.jsonl (default only)
  new runs:   results_p2m7/B_s<seed>_<cfg>/<ds>_denoisekt_f<k>
Registered locations are looked up first. <cfg> = lr<lr:g>_do<dropout:g>, the naming of results_tune/.

What it reads: for the 45 fold-0 runs only the key 'validauc' (for a row without it, the validauc column of pyKT's
closing table in that run's log, as tune_run_dkt.val_auc does); for every other run only rc / error / testauc-key
presence / train_args / max_epochs. It never reads a test metric and prints no validation AUC: stdout has only
configuration names, counts and run names. The validation AUCs it used go to p2_results/p2m7/B_selection_validauc.json
(sealed: audit only); p2_results/p2m7/B_selection.{json,txt} hold the choice and every run location.

Stage 2 is written only when all 15 x 3 fold-0 runs have a validation AUC (else: nothing written, exit 1). The
selection is made once: if p2_results/p2m7/B_selection.txt exists and a re-run would select differently, nothing is
written. A task is not written if its run already finished or a task of the same name is in
wq/{todo,running,done,failed}. Task files go to --dst (default wq/staging_r1/p2m7/B_stage2/); this script never writes
into wq/todo unless --dst says so.

  python -I study/p2m7_b_select.py --status           # stage-1 progress (counts and missing run names only)
  python -I study/p2m7_b_select.py [--dst DIR]         # select and write the stage-2 task files
  (cwd: kit root; --kit DIR for a test kit)
"""
import argparse
import json
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--kit", default="<ROOT>")
ap.add_argument("--dst", default="")
ap.add_argument("--status", action="store_true")
A = ap.parse_args()
KIT = Path(A.kit)
DST = Path(A.dst) if A.dst else KIT / "wq" / "staging_r1" / "p2m7" / "B_stage2"
OUTD = KIT / "p2_results" / "p2m7"
DATASETS = ("assist2009", "nips_task34", "ednet")
GRID = [(lr, do) for lr in (1e-3, 2e-3, 1e-4) for do in (0.1, 0.2, 0.3, 0.4, 0.5)]
DEFAULT = (1e-3, 0.1)                       # wandb_denoisekt_train.py defaults
REGISTERED = {"assist2009": (1e-4, 0.05), "nips_task34": (1e-3, 0.05), "ednet": (1e-4, 0.1)}   # selection_denoisekt.json
GPUS = "rtx_pro_6000,a6000,a5000"
# per-task settings (minutes / GB on card / GB host RAM). EST: the registered runs' longest epoch count (lr 1e-4: 51 / 39 /
# 62) at about 5x their solo seconds per epoch (3.4 / 8.2 / 6.6 s; a shared A5000 can be that much slower), plus scoring.
# MEM / RAM: smoke 0000_smoke_p2m7_B_ednet_lr0.002_do0.5 peaked at 3.7 GB on the card and 3.0 GB RSS (EdNet, the largest).
EST = {"assist2009": 20, "nips_task34": 30, "ednet": 40}
MEM = {"assist2009": 6, "nips_task34": 6, "ednet": 6}
RAM = {"assist2009": 6, "nips_task34": 6, "ednet": 8}
PREFIX = "0043"


def cname(c):
    return f"lr{c[0]:g}_do{c[1]:g}"


def good(r):
    return bool(r) and "error" not in r and r.get("rc") == 0 and "testauc" in r and not r.get("max_epochs")


def targs_cfg(ta):
    """(seed, lr, dropout) a kt20 train_args string stands for (missing flags = the train script's defaults)."""
    t = (ta or "").split()
    get = lambda k, d: float(t[t.index(k) + 1]) if k in t else d
    return int(get("--seed", 3407)), get("--learning_rate", DEFAULT[0]), get("--dropout", DEFAULT[1])


def rows_of(f):
    return [json.loads(x) for x in open(f, encoding="utf8") if x.strip()] if f.exists() else []


def run_dir_ok(d, ds, fold, seed, cfg):
    """the good, consistent result row of a one-run folder <d>/results.jsonl, or None"""
    g = [r for r in rows_of(d / "results.jsonl") if good(r) and r.get("dataset") == ds and r.get("model") == "denoisekt"
         and r.get("fold") == fold]
    if not g:
        return None
    r = g[-1]
    s, lr, do = targs_cfg(r.get("train_args"))
    if (s, lr, do) != (seed, cfg[0], cfg[1]) or r.get("set_param"):
        sys.exit(f"inconsistent run record (not reused, stopping): {d} has train_args {r.get('train_args')!r}")
    return r


def container_ok(f, ds, fold, seed, cfg):
    g = [r for r in rows_of(f) if good(r) and r.get("dataset") == ds and r.get("model") == "denoisekt" and r.get("fold") == fold]
    if not g:
        return None
    s, lr, do = targs_cfg(g[-1].get("train_args"))
    if (s, lr, do) != (seed, cfg[0], cfg[1]):
        sys.exit(f"inconsistent run record (not reused, stopping): {f} {ds} fold {fold} train_args {g[-1].get('train_args')!r}")
    return g[-1]


def new_dir(ds, fold, seed, cfg):
    return KIT / "results_p2m7" / f"B_s{seed}_{cname(cfg)}" / f"{ds}_denoisekt_f{fold}"


def locate(ds, fold, seed, cfg):
    """(where, row) of a finished run, registered locations first; (None, None) if there is none"""
    cands = []
    if seed == 3407:
        if cfg == DEFAULT:
            cands.append(("dir", KIT / "results" / f"{ds}_denoisekt_f{fold}"))
        cands.append(("dir", KIT / "results_tune" / cname(cfg) / f"{ds}_denoisekt_f{fold}"))
    else:
        cands.append(("container", KIT / "results_seed" / f"s{seed}_{cname(cfg)}" / "results.jsonl"))
        if cfg == DEFAULT:
            cands.append(("container", KIT / "results_seed" / f"s{seed}_pykt_default" / "results.jsonl"))
    cands.append(("dir", new_dir(ds, fold, seed, cfg)))
    for kind, p in cands:
        r = run_dir_ok(p, ds, fold, seed, cfg) if kind == "dir" else container_ok(p, ds, fold, seed, cfg)
        if r is not None:
            return p, r
    return None, None


def val_auc(where, row):
    if row.get("validauc") is not None:
        return float(row["validauc"])
    logs = sorted(Path(where).glob("*.log")) if Path(where).is_dir() else []
    vm = re.findall(r"^\d+\t\S+\t\S+\t\S+\t\S+\t\S+\t\S+\t([0-9.]+)\t", logs[0].read_text(encoding="utf8", errors="replace"), re.M) if logs else []
    return float(vm[-1]) if vm else None


def rel(p):
    try:
        return Path(p).relative_to(KIT).as_posix()  # portability: "/" on every platform (same string as on the cluster)
    except ValueError:
        return str(p)


# ---------------------------------------------------------------- stage 1
fold0, missing = {}, []
for ds in DATASETS:
    for c in GRID:
        where, r = locate(ds, 0, 3407, c)
        fold0[(ds, c)] = (where, r)
        if r is None:
            missing.append(f"{ds} {cname(c)} fold 0 seed 3407 (expected in {rel(new_dir(ds, 0, 3407, c))})")
n_done = sum(r is not None for _, r in fold0.values())
print(f"stage 1: {n_done} of {len(fold0)} fold-0 runs finished "
      f"({sum(r is not None and 'results_p2m7' not in str(w) for w, r in fold0.values())} of them reused registered runs)")
if A.status or missing:
    for m in missing:
        print("  missing:", m)
    if missing and not A.status:
        print("stage 1 not finished: no selection, no stage-2 task written")
    sys.exit(0 if A.status else 1)

# ---------------------------------------------------------------- selection (validation AUC only)
sel, vals = {}, {}
for ds in DATASETS:
    v = {c: val_auc(*fold0[(ds, c)]) for c in GRID}
    if any(x is None for x in v.values()):
        sys.exit(f"{ds}: no validation AUC for {[cname(c) for c in GRID if v[c] is None]}: nothing written")
    best = max(GRID, key=lambda c: v[c])                  # first maximum in GRID order
    sel[ds] = best
    vals[ds] = {cname(c): v[c] for c in GRID}
prev = OUTD / "B_selection.txt"                           # the selection is made once; a re-run must agree with it
if prev.exists():
    old = dict(line.split() for line in prev.read_text(encoding="utf8").splitlines() if line.strip())
    if old != {ds: cname(sel[ds]) for ds in DATASETS}:
        sys.exit(f"{rel(prev)} already holds a different selection {old}; nothing written (the coordinator decides)")

# ---------------------------------------------------------------- stage 2 runs: reuse or new task
wq = KIT / "wq"
known = set()
for st in ("todo", "running", "done", "failed"):
    for p in (wq / st).glob("*/*"):
        known.add(p.name.split("__")[0])
DST.mkdir(parents=True, exist_ok=True)
out, written, reused, skipped = {}, [], [], []
for ds in DATASETS:
    c = sel[ds]
    runs = {"s3407": {}, "s1": {}, "s2": {}}
    runs["s3407"]["0"] = rel(fold0[(ds, c)][0])
    for seed, folds in ((3407, (1, 2, 3, 4)), (1, (0, 1, 2, 3, 4)), (2, (0, 1, 2, 3, 4))):
        for f in folds:
            where, r = locate(ds, f, seed, c)
            if r is not None:
                runs[f"s{seed}"][str(f)] = rel(where)
                (reused if "results_p2m7" not in str(where) else skipped).append(f"{ds} {cname(c)} s{seed} f{f}: {rel(where)}")
                continue
            nm = f"{PREFIX}_p2m7_B2_{ds}_{cname(c)}_s{seed}_f{f}"
            runs[f"s{seed}"][str(f)] = rel(new_dir(ds, f, seed, c))
            if nm in known:
                skipped.append(f"{ds} {cname(c)} s{seed} f{f}: task {nm} already in wq")
                continue
            cmd = (f"../study/p2m7_dn.py grid {ds} {f} {seed} {c[0]:g} {c[1]:g} "
                   f"../results_p2m7/B_s{seed}_{cname(c)}/{ds}_denoisekt_f{f}")
            body = (f"NAME={nm[len(PREFIX) + 1:]}\nENV=\nCMD={cmd}\nEST={EST[ds]}\nMEM={MEM[ds]}\nRAM={RAM[ds]}\n"
                    f"GPUS={GPUS}\nSRC_JOB=-\n")
            tmp = DST / f".{nm}.tmp"
            tmp.write_text(body, encoding="utf8")
            tmp.replace(DST / nm)
            written.append(nm)
    out[ds] = {"selected": cname(c), "lr": c[0], "dropout": c[1], "is_default": c == DEFAULT,
               "same_as_registered_selection": c == REGISTERED[ds], "runs": runs,
               "fold0_runs_of_grid": {cname(g): rel(fold0[(ds, g)][0]) for g in GRID}}
OUTD.mkdir(parents=True, exist_ok=True)
doc = {"rule": "per dataset: argmax of fold-0 validation AUC (seed 3407) over lr {1e-3, 2e-3, 1e-4} x dropout "
               "{0.1, 0.2, 0.3, 0.4, 0.5}, ties to the earlier configuration in that order; stage 2 = selected "
               "configuration, folds 1-4 seed 3407 and folds 0-4 seeds 1, 2",
       "grid_order": [cname(c) for c in GRID], "datasets": out, "stage2_tasks_written": written,
       "stage2_dst": rel(DST), "reused_registered_runs": reused}
json.dump(doc, open(OUTD / "B_selection.json", "w", encoding="utf8"), indent=1)
open(OUTD / "B_selection.txt", "w", encoding="utf8").write("".join(f"{ds} {out[ds]['selected']}\n" for ds in DATASETS))
json.dump({"note": "validation AUCs used by p2m7_b_select.py (sealed: audit only; no test metric)", "validauc": vals},
          open(OUTD / "B_selection_validauc.json", "w", encoding="utf8"), indent=1)
for ds in DATASETS:
    print(f"selected {ds}: {out[ds]['selected']}" + ("  (= pyKT default)" if out[ds]["is_default"] else "")
          + ("  (= registered selection)" if out[ds]["same_as_registered_selection"] else ""))
print(f"stage 2: {len(written)} task files written into {rel(DST)}; {len(reused)} runs reused from registered "
      f"locations; {len(skipped)} already present")
for x in reused:
    print("  reused:", x)
for x in skipped:
    print("  present:", x)
