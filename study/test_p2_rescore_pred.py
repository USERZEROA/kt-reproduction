"""Tests of study/p2_rescore_pred.py on a synthetic kit with a stub pyKT package (no real checkpoint, record or test result
is read). The stub's evaluate() writes pyKT's per-row prediction lines for the plain test file (KC-type models) or the
question-level file (question-type models) from a fixed predictor, so the expected AUC of every run is known.
Checked: record lookup per source (baselines / seed<s> / cfg:<dir>), duplicate and missing records, rows that do not
align, the 2e-4 check against the recorded testauc, the output layout (row, pos, y, p, is_repeat), the status file
(no metric level in it), and that finished runs are skipped on a second call.
python -I study/test_p2_rescore_pred.py [--keep]
"""
import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_stats2 as S2  # noqa: E402

RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def wjson(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


STUB_MODELS = '''
import json, math
from pathlib import Path
from pykt.config import que_type_models


def load_model(model_name, model_config, data_config, emb_type, ckpt_path):
    return {"strength": float(model_config.get("strength", 1.0)), "drop_row": int(model_config.get("drop_row", -1))}


def pred(strength, r, i, t):
    return 1.0 / (1.0 + math.exp(-(strength * (2 * r - 1) + math.sin(37.0 * i + 11.0 * t))))


def evaluate(model, test_loader, model_name, rel=None, save_path=""):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    dc = test_loader["data_config"]
    f = Path(dc["dpath"]) / (dc["test_file_quelevel"] if model_name in que_type_models else dc["test_file"])
    df = pd.read_csv(f)
    Y, P, lines = [], [], []
    for i in range(len(df)):
        r = [int(x) for x in str(df["responses"].iloc[i]).split(",")]
        s = [int(x) for x in str(df["selectmasks"].iloc[i]).split(",")]
        pos = [t for t in range(1, len(r)) if s[t] == 1 and r[t] >= 0]
        if i == model["drop_row"] and pos:
            pos = pos[:-1]
        ts = [r[t] for t in pos]; ps = [pred(model["strength"], r[t], i, t) for t in pos]
        Y += ts; P += ps
        lines.append(str([[], [], [], ts, ps, [int(p >= 0.5) for p in ps], -1, 0.5]))
    if save_path:
        open(save_path, "w", encoding="utf8").write("\\n".join(lines) + "\\n")
    return roc_auc_score(Y, P), 0.5
'''


def expected(df, strength):
    """per-position (row, pos, y, p) the stub produces, and its AUC"""
    import math
    rows, poss, ys, ps = [], [], [], []
    for i in range(len(df)):
        r = [int(x) for x in str(df["responses"].iloc[i]).split(",")]
        s = [int(x) for x in str(df["selectmasks"].iloc[i]).split(",")]
        for t in range(1, len(r)):
            if s[t] == 1 and r[t] >= 0:
                rows.append(i); poss.append(t); ys.append(r[t])
                ps.append(1.0 / (1.0 + math.exp(-(strength * (2 * r[t] - 1) + math.sin(37.0 * i + 11.0 * t)))))
    y, p = np.array(ys), np.array(ps)
    return np.array(rows), np.array(poss), y, p, S2.AUCPrep(y, p).auc()


def make_kit(root):
    repo = root / "pykt-toolkit"; (repo / "examples").mkdir(parents=True)
    pk = repo / "pykt"
    for sub in ("", "datasets", "models"):
        (pk / sub).mkdir(parents=True, exist_ok=True)
    (pk / "__init__.py").write_text("")
    (pk / "config.py").write_text("que_type_models = ['qikt', 'denoisekt', 'iekt']\n")
    (pk / "datasets" / "__init__.py").write_text("def init_test_datasets(data_config, model_name, bs):\n"
                                                 "    return [{'data_config': data_config, 'model_name': model_name}, None, None, None]\n")
    (pk / "models" / "__init__.py").write_text(STUB_MODELS)
    wjson(repo / "configs" / "data_config.json", {"assist2009": {"dpath": "../data/assist2009", "test_file": "test_sequences.csv",
                                                                 "test_file_quelevel": "test_sequences_quelevel.csv"}})
    d = repo / "data" / "assist2009"; d.mkdir(parents=True)
    rng = np.random.default_rng(5)
    kc, qu = [], []
    for i in range(80):
        L = int(rng.integers(6, 12)); r = rng.integers(0, 2, L)
        rep = (rng.random(L) < 0.25).astype(int); rep[0] = 0
        pad = 3
        kc.append({"fold": -1, "uid": 900 + i // 2, "responses": ",".join(map(str, list(r) + [-1] * pad)),
                   "selectmasks": ",".join(["1"] * L + ["-1"] * pad), "is_repeat": ",".join(map(str, list(rep) + [-1] * pad))})
    for i in range(40):
        L = int(rng.integers(6, 12)); r = rng.integers(0, 2, L)
        qu.append({"fold": -1, "uid": 900 + i, "questions": ",".join(str(x) for x in rng.integers(1, 30, L)),
                   "responses": ",".join(map(str, r)), "selectmasks": ",".join(["1"] * L)})
    pd.DataFrame(kc).to_csv(d / "test_sequences.csv", index=False)
    pd.DataFrame(qu).to_csv(d / "test_sequences_quelevel.csv", index=False)
    dfk, dfq = pd.read_csv(d / "test_sequences.csv"), pd.read_csv(d / "test_sequences_quelevel.csv")

    def ckpt(name, model, fold, seed, strength, drop_row=-1):
        c = root / "ckpts" / name; c.mkdir(parents=True)
        wjson(c / "config.json", {"params": {"model_name": model, "dataset_name": "assist2009", "emb_type": "qid", "fold": fold, "seed": seed},
                                  "model_config": {"strength": strength, "drop_row": drop_row, "learning_rate": 1e-3}})
        (c / "qid_model.ckpt").write_bytes(b"stub")
        return str(c)

    truth = {}
    lines = []
    for f in range(5):
        _, _, _, _, auc = expected(dfk, 1.0 + 0.1 * f)
        rec = {"dataset": "assist2009", "model": "akt", "fold": f, "rc": 0, "testauc": auc + (0.01 if f == 3 else 0.0),
               "train_args": "", "ckpt": ckpt(f"akt_default_f{f}", "akt", f, 3407, 1.0 + 0.1 * f)}
        lines.append(rec); truth[("baselines", f)] = auc
        if f == 4:
            lines.append(dict(rec))                                    # second finished record for the same key
    lines.append({"dataset": "assist2009", "model": "akt", "fold": 1, "rc": 0, "testauc": 0.5, "train_args": "--learning_rate 1e-4",
                  "ckpt": "/nonexistent"})                             # a tuned run: not the default configuration
    lines.append({"dataset": "assist2009", "model": "qikt", "fold": 0, "rc": 0, "testauc": 0.5, "train_args": "", "ckpt": "/nonexistent"})
    with open(root / "baselines_cluster.jsonl", "w") as fh:
        fh.write("\n".join(json.dumps(x) for x in lines) + "\n")
    sd = root / "results_seed" / "s1_pykt_default"; sd.mkdir(parents=True)
    with open(sd / "results.jsonl", "w") as fh:
        for f in (0, 1):
            _, _, _, _, auc = expected(dfk, 0.7 + 0.1 * f)
            fh.write(json.dumps({"dataset": "assist2009", "model": "akt", "fold": f, "rc": 0, "testauc": auc, "train_args": "--seed 1",
                                 "ckpt": ckpt(f"akt_s1_f{f}", "akt", f, 1, 0.7 + 0.1 * f, drop_row=(5 if f == 1 else -1))}) + "\n")
        fh.write(json.dumps({"dataset": "assist2009", "model": "akt", "fold": 0, "error": "train rc 1", "train_args": "--seed 1"}) + "\n")
    cd = root / "results_seed" / "s1_lr0.0001_do0.05"; cd.mkdir(parents=True)
    _, _, _, _, aucq = expected(dfq, 1.3)
    with open(cd / "results.jsonl", "w") as fh:
        fh.write(json.dumps({"dataset": "assist2009", "model": "denoisekt", "fold": 0, "rc": 0, "testauc": aucq,
                             "train_args": "--seed 1 --learning_rate 0.0001 --dropout 0.05", "ckpt": ckpt("dn_s1_f0", "denoisekt", 0, 1, 1.3)}) + "\n")
        fh.write(json.dumps({"dataset": "assist2009", "model": "denoisekt", "fold": 0, "rc": 0, "testauc": 0.5,
                             "train_args": "--seed 1 --learning_rate 0.001 --dropout 0.05", "ckpt": "/nonexistent"}) + "\n")
    return dfk, dfq


def run(root, *args):
    cmd = [sys.executable, "-I", str(HERE / "p2_rescore_pred.py"), "--kit", str(root)] + list(args)
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def test_all(root):
    dfk, dfq = make_kit(root)
    out = root / "p2_results" / "rescore_r2" / "akt_kc"
    rc, log = run(root, "--out", str(out), "--dataset", "assist2009", "--model", "akt", "--src", "baselines")
    print(log)
    check("baselines: exit 1 because two runs are not written", rc == 1)
    st = {f: json.load(open(out / f"assist2009_akt_f{f}_s3407.status.json")) for f in range(4)}
    check("baselines f0-f2: matched, npz written", all(st[f]["matched"] and (out / f"assist2009_akt_f{f}_s3407.npz").exists() for f in range(3)))
    check("baselines f3: recorded testauc off by 0.01 -> not matched, no npz",
          not st[3]["matched"] and not (out / "assist2009_akt_f3_s3407.npz").exists() and abs(st[3]["abs_diff_saved_vs_recorded"] - 0.01) < 1e-9)
    check("baselines f4: two finished records -> not scored (no status, no npz)",
          not (out / "assist2009_akt_f4_s3407.status.json").exists() and "duplicate records" in log)
    z = np.load(out / "assist2009_akt_f0_s3407.npz")
    rows, poss, ys, ps, auc = expected(dfk, 1.0)
    rep = np.array([int(str(dfk["is_repeat"].iloc[r]).split(",")[t]) for r, t in zip(rows, poss)])
    check("npz layout: row, pos, y, p, is_repeat equal to the stub's positions (t >= 1, selectmask 1)",
          sorted(z.files) == ["is_repeat", "p", "pos", "row", "y"] and np.array_equal(z["row"], rows) and np.array_equal(z["pos"], poss)
          and np.array_equal(z["y"], ys) and np.allclose(z["p"], ps) and np.array_equal(z["is_repeat"], rep))
    check("status: level kc, positions counted, no AUC level stored",
          st[0]["level"] == "kc" and st[0]["n_positions"] == len(ys) and not any(k in st[0] for k in ("auc", "testauc", "auc_saved"))
          and st[0]["abs_diff_saved_vs_recorded"] < 1e-12, str(sorted(st[0])))
    check("stdout carries no AUC level", "0." + str(round(auc, 4))[2:] not in log.replace(f"{st[0]['abs_diff_saved_vs_recorded']:.1e}", ""))
    rc2, log2 = run(root, "--out", str(out), "--dataset", "assist2009", "--model", "akt", "--src", "baselines", "--folds", "0,1")
    check("second call skips matched runs", rc2 == 0 and log2.count("already done") == 2, log2[-300:])
    rc3, log3 = run(root, "--out", str(out), "--dataset", "assist2009", "--model", "akt", "--src", "seed1", "--folds", "0,1,2")
    s1 = json.load(open(out / "assist2009_akt_f0_s1.status.json")); s1b = json.load(open(out / "assist2009_akt_f1_s1.status.json"))
    check("seed1: '--seed 1' record found (failed line ignored), seed taken from config.json", s1["matched"] and s1["seed"] == 1)
    check("seed1 f1: one row does not align (1 of 80 > 0.1%) -> nothing written", not s1b["matched"] and "alignment failed" in s1b["problem"]
          and not (out / "assist2009_akt_f1_s1.npz").exists())
    check("seed1 f2: no record -> reported, nothing written", "no finished record" in log3 and rc3 == 1)
    outq = root / "p2_results" / "rescore_r2" / "g5_que"
    rc4, log4 = run(root, "--out", str(outq), "--dataset", "assist2009", "--model", "denoisekt", "--src", "cfg:s1_lr0.0001_do0.05", "--folds", "0")
    sq = json.load(open(outq / "assist2009_denoisekt_f0_s1.status.json"))
    zq = np.load(outq / "assist2009_denoisekt_f0_s1.npz")
    rq, pq, yq, _, _ = expected(dfq, 1.3)
    check("cfg source: seed / lr / dropout from train_args must match the folder name; question-type model scored on the quelevel file",
          rc4 == 0 and sq["matched"] and sq["level"] == "question" and np.array_equal(zq["row"], rq) and np.array_equal(zq["pos"], pq)
          and "is_repeat" not in zq.files, log4[-300:])
    rc5, log5 = run(root, "--out", str(outq), "--dataset", "assist2009", "--model", "denoisekt", "--src", "cfg:weird", "--folds", "0")
    check("malformed cfg source refused", rc5 == 1 and "must name" in log5)


def main():
    keep = "--keep" in sys.argv
    root = Path(tempfile.mkdtemp(prefix="p2rescore_fixture_"))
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
    print(f"\nP2_RESCORE_PRED_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
