"""Fixtures of study/p2_g5_content_record.py (G5 erratum ERR-G5-10) on synthetic checkpoints only; no real checkpoint, data
file or result is opened.  A synthetic kit is built with pyKT's own code: three datasets named as the real ones (small
synthetic question-level test files, a synthetic DenoiseKT question adjacency), 60 randomly initialised QIKT /
DenoiseKT checkpoints in the layout of the training runs (config.json + <emb_type>_model.ckpt) and their training
records in results_seed/ (the synthetic records carry the AUC pyKT's evaluate() gives on the synthetic test file,
because the registered p2_rescore_pred.py writes a vector only when that AUC matches).  The registered
p2_rescore_pred.py (99ec20dc..., unchanged) then writes the 60 'producer' vectors; the record script runs on the same kit.
  R1  60 keys recorded, no problem; the real sklearn roc_auc_score / accuracy_score are never called during the record
      run (pyKT's evaluate() gets stubs); the record holds only digests, indices and bookkeeping fields
  R2  the record run opens nothing under p2_results/rescore_r2/g5_que (audit hook on every open)
  R3  p2_stats3g5d.quantized_check accepts every producer vector against the record (CPU rescoring vouches for them)
  R4  a vector moved by 1e-7 still matches; moved by 1e-3, swapped between arms, or with one label changed it does not
  R5  a missing training record and a duplicated one are reported per key (exit 1), never guessed
python -I study/tests_1e/test_p2_g5_content_record.py [--keep]
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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

P2 = Path(__file__).resolve().parent.parent
KIT0 = P2.parent
sys.path.insert(0, str(P2))
RESCORE_MD5 = "99ec20dc0e84dcf02481b8f4a54eac88"
RES = []
OPENED = []
WATCH = {"on": False}


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def _hook(event, args):
    if WATCH["on"] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        OPENED.append(os.fsdecode(args[0]))


QIKT_CFG = {"dropout": 0.4, "emb_size": 32, "mlp_layer_num": 2, "loss_q_all_lambda": 0, "loss_c_all_lambda": 0, "loss_q_next_lambda": 0,
            "loss_c_next_lambda": 0, "output_q_all_lambda": 1, "output_c_all_lambda": 1, "output_q_next_lambda": 0, "output_c_next_lambda": 1,
            "output_mode": "an", "learning_rate": 1e-3, "use_wandb": 0, "add_uuid": 0}
DN_CFG_MODEL = {"d_model": 32, "n_blocks": 1, "dropout1": 0.1, "bf": 0.9, "final_fc_dim": 32, "final_fc_dim2": 32, "d_ff": 16,
                "num_attn_heads": 4, "use_wandb": 0, "add_uuid": 0}


def build_data(kit, sizes, seed=0, full_rows=False):
    """Synthetic pyKT question-level test files and DenoiseKT adjacency; sizes: ds -> (num_q, num_c, max_concepts, rows)."""
    import torch
    rng = np.random.default_rng(seed)
    dc = {}
    for ds, (nq, nc, mc, nrows) in sizes.items():
        d = kit / "pykt-toolkit" / "data" / ds
        d.mkdir(parents=True, exist_ok=True)
        qc = {q: sorted(rng.choice(nc, size=int(rng.integers(1, mc + 1)), replace=False).tolist()) for q in range(nq)}
        lines = ["fold,uid,questions,concepts,responses,selectmasks"]
        for i in range(nrows):
            L = 200 if full_rows else int(rng.integers(5, 60))
            qs = rng.integers(0, nq, L)
            rs = rng.integers(0, 2, L)
            pad = 200 - L
            Q = [str(int(q)) for q in qs] + ["-1"] * pad
            C = ["_".join(str(c) for c in qc[int(q)]) for q in qs] + ["-1"] * pad
            R = [str(int(r)) for r in rs] + ["-1"] * pad
            S = ["1"] * L + ["-1"] * pad
            lines.append(f"-1,u{i},\"{','.join(Q)}\",\"{','.join(C)}\",\"{','.join(R)}\",\"{','.join(S)}\"")
        (d / "test_sequences_quelevel.csv").write_text("\n".join(lines) + "\n")
        (d / "test_window_sequences_quelevel.csv").write_text("\n".join(lines) + "\n")        # pyKT builds the window loader too
        idx = torch.arange(nq)
        torch.save(torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(nq), (nq, nq)).coalesce(), d / "questions_concepts.pt")
        dc[ds] = {"dpath": f"../data/{ds}", "num_q": nq, "num_c": nc, "input_type": ["questions", "concepts"], "max_concepts": mc,
                  "min_seq_len": 3, "maxlen": 200, "emb_path": "", "folds": [0, 1, 2, 3, 4], "test_file": "test_sequences.csv",
                  "test_file_quelevel": "test_sequences_quelevel.csv", "test_window_file_quelevel": "test_window_sequences_quelevel.csv"}
    (kit / "pykt-toolkit" / "configs").mkdir(parents=True, exist_ok=True)
    (kit / "pykt-toolkit" / "configs" / "data_config.json").write_text(json.dumps(dc))
    (kit / "pykt-toolkit" / "examples").mkdir(parents=True, exist_ok=True)
    if not (kit / "pykt-toolkit" / "pykt").exists():
        os.symlink(KIT0 / "pykt-toolkit" / "pykt", kit / "pykt-toolkit" / "pykt", target_is_directory=True)
    return dc


def make_model(name, mcfg, data_config, emb_type, seed):
    import torch
    from pykt.models.init_model import init_model
    torch.manual_seed(seed)
    cfg = {k: v for k, v in mcfg.items() if k not in ("use_wandb", "learning_rate", "add_uuid", "l2")}
    return init_model(name, cfg, data_config, emb_type)


def build_kit(kit, sizes, dn_cfg):
    """60 synthetic checkpoints with their training records (records carry the synthetic AUC so the producer writes)."""
    import torch
    dc = build_data(kit, sizes)
    cwd = os.getcwd(); os.chdir(kit / "pykt-toolkit" / "examples")
    sys.path[:0] = [str(kit / "pykt-toolkit"), str(kit / "pykt-toolkit" / "examples")]
    from pykt.datasets import init_test_datasets
    from pykt.models import evaluate
    recs = {}
    try:
        for ds in sizes:
            data_config = dict(dc[ds], dataset_name=ds)
            for m in ("qikt", "denoisekt"):
                loader = init_test_datasets(data_config, m, 64)[0]
                for f in range(5):
                    for s in (1, 2):
                        emb = "iekt" if m == "qikt" else "qid"
                        if m == "qikt":
                            mcfg, src = dict(QIKT_CFG), f"s{s}_pykt_default"; ta = f"--seed {s}"
                        else:
                            lr, do = dn_cfg[ds]
                            mcfg = dict(DN_CFG_MODEL, dropout=float(do), learning_rate=float(lr)); src = f"s{s}_lr{lr}_do{do}"
                            ta = f"--seed {s} --learning_rate {lr} --dropout {do}"
                        net = make_model(m, mcfg, data_config, emb, 1000 * s + f)
                        ck = kit / "ckpts" / f"{ds}_{m}_f{f}_s{s}"
                        ck.mkdir(parents=True, exist_ok=True)
                        torch.save(net.state_dict(), ck / f"{emb}_model.ckpt")
                        json.dump({"model_config": mcfg, "params": {"model_name": m, "dataset_name": ds, "fold": f, "seed": s, "emb_type": emb},
                                   "train_config": {}, "data_config": dc[ds]}, open(ck / "config.json", "w"))
                        auc, _ = evaluate(net, loader, m)
                        recs.setdefault(src, []).append({"dataset": ds, "model": m, "fold": f, "rc": 0, "testauc": float(auc),
                                                         "ckpt": str(ck), "train_args": ta})
    finally:
        os.chdir(cwd)
    for src, rs in recs.items():
        p = kit / "results_seed" / src / "results.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rs))
    return recs


def produce(kit, dn_cfg):
    """The registered producer, unchanged, writes the 60 vectors and status files."""
    rc = []
    for ds in ("assist2009", "nips_task34", "ednet"):
        for m in ("qikt", "denoisekt"):
            for s in (1, 2):
                src = f"seed{s}" if m == "qikt" else f"cfg:s{s}_lr{dn_cfg[ds][0]}_do{dn_cfg[ds][1]}"
                p = subprocess.run([sys.executable, "-I", str(P2 / "p2_rescore_pred.py"), "--kit", str(kit), "--out", "p2_results/rescore_r2/g5_que",
                                    "--dataset", ds, "--model", m, "--folds", "0,1,2,3,4", "--src", src], capture_output=True, text=True)
                rc.append(p.returncode)
    return rc


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def main():
    keep = "--keep" in sys.argv
    if _reg_md5((P2 / "p2_rescore_pred.py").read_bytes()) != RESCORE_MD5:
        print("p2_rescore_pred.py is not the registered file", flush=True); return 4
    sys.addaudithook(_hook)
    import p2_stats3 as S3
    import p2_stats3g5d as G5
    import p2_g5_content_record as REC
    tmp = Path(tempfile.mkdtemp(prefix="g5rec_fixture_"))
    try:
        kit = tmp / "kit"
        t0 = time.time()
        build_kit(kit, {"assist2009": (40, 8, 2, 12), "nips_task34": (30, 6, 2, 10), "ednet": (50, 9, 3, 11)}, S3.DN_CFG)
        rcs = produce(kit, S3.DN_CFG)
        D = kit / REC.SCAN
        n_npz = len(list(D.glob("*.npz")))
        print(f"synthetic kit and producer vectors: {round(time.time() - t0, 1)} s; producer exit codes {sorted(set(rcs))}; vectors {n_npz}", flush=True)
        import sklearn.metrics as SKM
        real = {"n": 0}
        orig_auc, orig_acc = SKM.roc_auc_score, SKM.accuracy_score

        def counted(f):
            def g(*a, **k):
                real["n"] += 1
                return f(*a, **k)
            return g
        SKM.roc_auc_score, SKM.accuracy_score = counted(orig_auc), counted(orig_acc)
        out = tmp / "record.json"
        OPENED.clear(); WATCH["on"] = True
        t1 = time.time()
        rc = REC.main(["--kit", str(kit), "--out", str(out), "--access_ledger", str(tmp / "ledger.tsv")])
        WATCH["on"] = False
        rec = json.load(open(out, encoding="utf-8"))
        allowed = {"kind", "n", "struct_sha256", "q_sha256", "ambiguous_idx", "p_grid", "p_margin", "rows_dropped", "checkpoint",
                   "ckpt_model_md5", "record_file", "record_line"}
        names = " ".join(list(rec) + [k for v in rec["keys"].values() for k in v]).lower()       # field names only (hex digests may spell 'acc')
        floats = [x for v in rec["keys"].values() for k, x in v.items() if isinstance(x, float) and k != "p_margin"]
        check("R1 60 keys recorded, no problem (exit 0); the real sklearn metrics never called during the record run (evaluate() got stubs); "
              "each entry holds only digests, indices and bookkeeping fields; no field named like a metric and no float value except the margin",
              rc == 0 and n_npz == 60 and len(rec["keys"]) == 60 and not rec["problems"] and real["n"] == 0 and rec["metric_stub_calls"] > 0
              and all(set(v) == allowed for v in rec["keys"].values()) and "auc" not in names and "acc" not in names and not floats,
              f"rc {rc}, keys {len(rec['keys'])}, real metric calls {real['n']}, problems {rec['problems']}")
        scan = str(D.resolve())
        touched = [p for p in OPENED if str(Path(p).resolve()).startswith(scan)]
        check("R2 the record run opens nothing under p2_results/rescore_r2/g5_que", not touched and OPENED, f"{touched[:3]}")
        ok = {k: G5.quantized_check(D / G5.frozen_name(tuple(int(x) if i >= 2 else x for i, x in enumerate(k.split("|"))), "npz"), v)
              for k, v in rec["keys"].items()}
        check("R3 p2_stats3g5d.quantized_check accepts all 60 producer vectors against the checkpoint record", all(ok.values()) and len(ok) == 60,
              f"{sum(ok.values())}/60")
        key, ev = "ednet|denoisekt|3|2", rec["keys"]["ednet|denoisekt|3|2"]
        z = load(D / "ednet_denoisekt_f3_s2.npz")
        res = {}
        for name, dp in (("1e-7", 1e-7), ("1e-3", 1e-3)):
            zz = dict(z); zz["p"] = np.clip(z["p"] + dp, 0.0, 1.0)
            np.savez_compressed(tmp / f"shift_{name}.npz", **zz)
            res[name] = G5.quantized_check(tmp / f"shift_{name}.npz", ev)
        zy = dict(z); zy["y"] = z["y"].copy(); zy["y"][0] = 1 - zy["y"][0]
        np.savez_compressed(tmp / "label.npz", **zy)
        swap = G5.quantized_check(D / "ednet_qikt_f3_s2.npz", ev)
        check("R4 a 1e-7 shift of every prediction still matches; a 1e-3 shift, the QIKT vector of the same fold and seed, and one changed label do not",
              res["1e-7"] and not res["1e-3"] and not swap and not G5.quantized_check(tmp / "label.npz", ev), f"{res}, swap {swap}")
        k5 = tmp / "kit5"
        shutil.copytree(kit, k5, symlinks=True)
        q1 = k5 / "results_seed" / "s2_pykt_default" / "results.jsonl"
        lines = q1.read_text().splitlines()
        drop = [x for x in lines if json.loads(x)["dataset"] == "ednet" and json.loads(x)["fold"] == 3]
        q1.write_text("\n".join(x for x in lines if x not in drop) + "\n")
        lr, do = S3.DN_CFG["assist2009"]
        q2 = k5 / "results_seed" / f"s1_lr{lr}_do{do}" / "results.jsonl"
        l2 = q2.read_text().splitlines()
        q2.write_text("\n".join(l2 + [x for x in l2 if json.loads(x)["dataset"] == "assist2009" and json.loads(x)["fold"] == 0]) + "\n")
        rc5 = REC.main(["--kit", str(k5), "--out", str(tmp / "record5.json"), "--keys", "ednet|qikt|3|2,assist2009|denoisekt|0|1,nips_task34|qikt|0|1"])
        r5 = json.load(open(tmp / "record5.json", encoding="utf-8"))
        check("R5 a missing training record and a duplicated one are reported per key (exit 1); the third key is recorded",
              rc5 == 1 and r5["problems"].get("ednet|qikt|3|2", "").startswith("no finished record")
              and r5["problems"].get("assist2009|denoisekt|0|1", "").startswith("duplicate records") and list(r5["keys"]) == ["nips_task34|qikt|0|1"],
              json.dumps(r5["problems"]))
        print(f"record run on the synthetic kit: {round(time.time() - t1, 1)} s for 60 keys (synthetic sizes; see time_g5_content_record.py)", flush=True)
    finally:
        if keep:
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(RES)
    print(f"P2_G5_CONTENT_RECORD_TESTS {n_ok}/{len(RES)} {'PASS' if n_ok == len(RES) else 'FAIL'}", flush=True)
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
