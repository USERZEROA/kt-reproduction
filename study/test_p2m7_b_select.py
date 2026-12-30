"""Synthetic-fixture test of study/p2m7_b_select.py (CPU, a temporary fake kit; no real result is read).
python -I study/test_p2m7_b_select.py        (cwd: kit root)"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "p2m7_b_select.py"
DS = ("assist2009", "nips_task34", "ednet")
GRID = [(lr, do) for lr in (1e-3, 2e-3, 1e-4) for do in (0.1, 0.2, 0.3, 0.4, 0.5)]
cn = lambda c: f"lr{c[0]:g}_do{c[1]:g}"


def row(ds, f, ta, va, **kw):
    r = {"dataset": ds, "model": "denoisekt", "fold": f, "rc": 0, "ckpt": "x", "minutes": 1.0, "validauc": va,
         "train_args": ta, "max_epochs": None, "testauc": 0.5}
    r.update(kw)
    return r


def put(d, rows):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "results.jsonl", "a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def run(kit, *a):
    p = subprocess.run([sys.executable, "-I", str(SCRIPT), "--kit", str(kit), *a], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)


with tempfile.TemporaryDirectory() as t:
    K = Path(t)
    # validation AUCs: assist2009 -> lr0.002_do0.4 (new grid point); nips_task34 -> tie between the default and
    # lr0.0001_do0.5, the default comes first in grid order; ednet -> lr0.0001_do0.1 (= registered selection)
    va = {ds: {c: 0.600001 + 0.000001 * i for i, c in enumerate(GRID)} for ds in DS}
    va["assist2009"][(2e-3, 0.4)] = 0.712345
    va["nips_task34"][(1e-3, 0.1)] = 0.723456
    va["nips_task34"][(1e-4, 0.5)] = 0.723456
    va["ednet"][(1e-4, 0.1)] = 0.734567
    for ds in DS:
        for f in range(5):          # registered default runs, seed 3407, older rows failed
            put(K / "results" / f"{ds}_denoisekt_f{f}", [{"dataset": ds, "model": "denoisekt", "fold": f, "error": "train rc 1"},
                                                        row(ds, f, "", va[ds][(1e-3, 0.1)] if f == 0 else None)])
        for c in [(1e-3, 0.2), (1e-3, 0.3), (1e-4, 0.1), (1e-4, 0.2), (1e-4, 0.3)]:   # registered tuning fold 0
            put(K / "results_tune" / cn(c) / f"{ds}_denoisekt_f0", [row(ds, 0, f"--learning_rate {c[0]:g} --dropout {c[1]:g}", va[ds][c])])
    put(K / "results_tune" / "lr0.0001_do0.05" / "assist2009_denoisekt_f0", [row("assist2009", 0, "--learning_rate 0.0001 --dropout 0.05", 0.99)])
    for f in (1, 2, 3, 4):
        put(K / "results_tune" / "lr0.0001_do0.1" / f"ednet_denoisekt_f{f}", [row("ednet", f, "--learning_rate 0.0001 --dropout 0.1", None)])
    for s in (1, 2):
        put(K / "results_seed" / f"s{s}_lr0.0001_do0.1", [row("ednet", f, f"--seed {s} --learning_rate 0.0001 --dropout 0.1", None) for f in range(5)])
        put(K / "results_seed" / f"s{s}_pykt_default", [dict(row("assist2009", f, f"--seed {s}", None), model="akt") for f in range(5)])
    # one of the 27 new fold-0 runs is a smoke row only at first: stage 1 must count it as missing
    new = [c for c in GRID if c not in [(1e-3, 0.1), (1e-3, 0.2), (1e-3, 0.3), (1e-4, 0.1), (1e-4, 0.2), (1e-4, 0.3)]]
    check(len(new) == 9, "9 new grid points")
    for ds in DS:
        for c in new:
            d = K / "results_p2m7" / f"B_s3407_{cn(c)}" / f"{ds}_denoisekt_f0"
            if (ds, c) == ("ednet", (2e-3, 0.5)):
                put(d, [row(ds, 0, f"--seed 3407 --learning_rate {c[0]:g} --dropout {c[1]:g}", 0.9, max_epochs=2)])
            else:
                put(d, [row(ds, 0, f"--seed 3407 --learning_rate {c[0]:g} --dropout {c[1]:g}", va[ds][c])])
    (K / "wq" / "done" / "pair").mkdir(parents=True)
    (K / "wq" / "done" / "pair" / "0043_p2m7_B2_assist2009_lr0.002_do0.4_s2_f4__123").write_text("x")
    dst = K / "wq" / "staging_r1" / "p2m7" / "B_stage2"

    rc, out = run(K, "--status")
    check(rc == 0 and "44 of 45" in out and "18 of them reused" in out and "ednet lr0.002_do0.5" in out, "status: 44/45, smoke row not counted")
    rc, out = run(K)
    check(rc == 1 and not dst.exists(), "incomplete stage 1: nothing written")
    put(K / "results_p2m7" / "B_s3407_lr0.002_do0.5" / "ednet_denoisekt_f0",
        [row("ednet", 0, "--seed 3407 --learning_rate 0.002 --dropout 0.5", va["ednet"][(2e-3, 0.5)])])
    rc, out = run(K)
    print(out)
    check(rc == 0, "complete stage 1: rc 0")
    check(all(x not in out for x in ("0.712345", "0.723456", "0.734567", "0.6000")), "no validation AUC printed")
    sel = json.load(open(K / "p2_results" / "p2m7" / "B_selection.json"))
    check(sel["datasets"]["assist2009"]["selected"] == "lr0.002_do0.4", "assist2009 -> lr0.002_do0.4")
    check(sel["datasets"]["nips_task34"]["selected"] == "lr0.001_do0.1", "nips_task34 tie -> default (earlier in grid order)")
    check(sel["datasets"]["ednet"]["selected"] == "lr0.0001_do0.1" and sel["datasets"]["ednet"]["same_as_registered_selection"],
          "ednet -> lr0.0001_do0.1 = registered")
    names = sorted(p.name for p in dst.iterdir())
    check(len([n for n in names if "assist2009" in n]) == 13, "assist2009: 14 runs, one already done in wq -> 13 task files")
    check(len([n for n in names if "nips_task34" in n]) == 10 and not any("nips_task34" in n and "_s3407_" in n for n in names),
          "nips_task34: seed 3407 folds 1-4 reused from results/, 10 task files (seeds 1, 2)")
    check(not any("ednet" in n for n in names), "ednet: all 14 stage-2 runs reused, no task file")
    body = (dst / "0043_p2m7_B2_assist2009_lr0.002_do0.4_s1_f0").read_text()
    check("CMD=../study/p2m7_dn.py grid assist2009 0 1 0.002 0.4 ../results_p2m7/B_s1_lr0.002_do0.4/assist2009_denoisekt_f0" in body
          and "GPUS=rtx_pro_6000,a6000,a5000" in body and body.startswith("NAME=p2m7_B2_assist2009_lr0.002_do0.4_s1_f0\n"), "task file content")
    check(sel["datasets"]["ednet"]["runs"]["s1"]["3"] == "results_seed/s1_lr0.0001_do0.1/results.jsonl", "ednet seed 1 from results_seed")
    check(sel["datasets"]["nips_task34"]["runs"]["s3407"]["2"] == "results/nips_task34_denoisekt_f2", "nips seed 3407 fold 2 from results/")
    sealed = json.load(open(K / "p2_results" / "p2m7" / "B_selection_validauc.json"))
    check(abs(sealed["validauc"]["assist2009"]["lr0.002_do0.4"] - 0.712345) < 1e-12, "sealed validation file written")
    rc, out = run(K)
    check(rc == 0, "re-run with the same selection: rc 0")
    # a changed fold-0 result must not silently change the selection
    put(K / "results_tune" / "lr0.001_do0.2" / "assist2009_denoisekt_f0", [row("assist2009", 0, "--learning_rate 0.001 --dropout 0.2", 0.95)])
    rc, out = run(K)
    check(rc == 1 and "different selection" in out, "changed selection refused")
    # an inconsistent record stops the script
    put(K / "results_tune" / "lr0.001_do0.3" / "nips_task34_denoisekt_f0", [row("nips_task34", 0, "--learning_rate 0.002 --dropout 0.3", 0.5)])
    rc, out = run(K, "--status")
    check(rc != 0 and "inconsistent run record" in out, "inconsistent train_args stops")
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
