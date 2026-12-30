"""Fixture of the seq_len correction of study/p2_rescore_pred_ir.py (addendum 1f part 8, 1F-P8-1..3), synthetic data only, CPU,
with pyKT's own code (pykt.models: SAKT, SAINT, ATDKT, load_model, evaluate).
  Q1 model_config_of equals pyKT's examples/wandb_predict.py lines 27-37: the four keys removed; seq_len from train_config for
     saint, sakt, atdkt only; for sparsekt (and dkt) it equals part 7's construction (copy minus the four keys), with or without a
     train_config: the path of the 6 sparseKT tasks is unchanged;
  Q2 a synthetic SAKT checkpoint (pyKT SAKT, qid_model.ckpt, config.json with model_config without seq_len and train_config with
     it, as kt20 writes them): part 7's construction fails in pyKT's load_model with "missing 1 required positional argument:
     'seq_len'" (the failure of three jobs reproduced); model_config_of loads it, weights equal;
  Q3 the loaded SAKT is scored end to end: pyKT's evaluate() with save_path by keyword on a synthetic test loader, score_one with
     the matching test file: matched, npz, <emb>_test_predictions.txt.gz in the checkpoint folder, and the registered IRA
     reader's kc_unit reads it back with the recorded AUC (2e-4);
  Q4 SAINT and AT-DKT checkpoints (the other two models of the rule): part 7's construction fails, model_config_of loads them;
  Q5 a sparseKT checkpoint loads with both constructions alike (same model_config, same weights);
  Historical Q6 (omitted in public suite) `stage_ir_rescore.sh sakt` with a part-8 copy carrying both MD5s stages exactly the 3 SAKT tasks 0061_* (seeds 42, 1, 2) in
     wq/staging_r1/p2_1f/ir_rescore_sakt/, with --require_registration on the part-8 prefix; without the copy nothing (exit 2);
     a SAKT cell with no status file is scored on its first try (retry gate).
python -I study/tests_1f/test_p2_rescore_pred_ir_seqlen.py
"""
import contextlib
import copy
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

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
P2 = HERE.parent
sys.path.insert(0, str(P2)); sys.path.insert(0, str(P2.parent / "pykt-toolkit"))
import torch  # noqa: E402
import p2_rescore_pred_ir as RP  # noqa: E402
import p2_stats2 as S2  # noqa: E402
import p2_stats3ir as IR  # noqa: E402
from pykt.models import evaluate, load_model  # noqa: E402

RES = []
DROP = ["use_wandb", "learning_rate", "add_uuid", "l2"]


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def md5(p):
    return _reg_md5(Path(p).read_bytes())


def part7_config(config):
    """part 7's construction (p2_rescore_pred_ir.py e4d5395e... / 804deb08..., main): copy minus the four keys."""
    mc = copy.deepcopy(config["model_config"])
    for k in DROP:
        mc.pop(k, None)
    return mc


def make_ckpt(root, name, model_name, emb, model, model_config, seq_len):
    ck = root / "ckpts" / name; ck.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck / f"{emb}_model.ckpt")
    cfg = {"model_config": dict(model_config, use_wandb=0, learning_rate=0.001, add_uuid=0, l2=1e-5),
           "train_config": {"batch_size": 4, "num_epochs": 1, "optimizer": "adam", "seq_len": seq_len},
           "params": {"model_name": model_name, "dataset_name": "assist2015", "fold": 0, "emb_type": emb, "seed": 1}}
    json.dump(cfg, open(ck / "config.json", "w"))
    return ck, cfg


def load_err(model_name, mc, dc, emb, ck):
    try:
        return load_model(model_name, mc, dc, emb, str(ck)), ""
    except TypeError as e:
        return None, str(e)


def same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa)


def main():
    print(f"md5 p2_rescore_pred_ir.py {md5(P2 / 'p2_rescore_pred_ir.py')}  "
          f"this fixture {md5(Path(__file__))}", flush=True)
    torch.manual_seed(0); rng = np.random.default_rng(0)
    base = {"model_config": {"emb_size": 16, "num_attn_heads": 2, "dropout": 0.0, "use_wandb": 0, "learning_rate": 1e-3, "add_uuid": 0, "l2": 1e-5},
            "train_config": {"seq_len": 7}}
    ok1 = True
    for mn in ("saint", "sakt", "atdkt", "sparsekt", "dkt"):
        c = dict(copy.deepcopy(base), params={"model_name": mn})
        got = RP.model_config_of(c); want = part7_config(c)
        if mn in ("saint", "sakt", "atdkt"):
            want["seq_len"] = 7
        ok1 &= got == want and not any(k in got for k in DROP)
    c = {"model_config": dict(base["model_config"]), "params": {"model_name": "sparsekt"}}          # no train_config at all
    ok1 &= RP.model_config_of(c) == part7_config(c)
    check("Q1 model_config_of = pyKT wandb_predict.py lines 27-37 (seq_len for saint / sakt / atdkt only); for sparsekt and dkt it equals "
          "part 7's construction, also without a train_config", ok1)
    root = Path(tempfile.mkdtemp(prefix="rp_seqlen_"))
    try:
        L, nc, nq = 9, 8, 10
        dc = {"num_c": nc, "num_q": nq, "emb_path": ""}
        from pykt.models.sakt import SAKT
        sk_mc = {"emb_size": 16, "num_attn_heads": 2, "dropout": 0.0, "num_en": 1}
        sakt = SAKT(nc, L, **sk_mc, emb_type="qid")
        ck, cfg = make_ckpt(root, "sakt", "sakt", "qid", sakt, sk_mc, L)
        m_old, err = load_err("sakt", part7_config(cfg), dc, "qid", ck)
        m_new, err2 = load_err("sakt", RP.model_config_of(cfg), dc, "qid", ck)
        check("Q2 SAKT: part 7's construction fails in pyKT's load_model (missing seq_len, as three earlier jobs); the corrected one loads, "
              "weights equal", m_old is None and "seq_len" in err and m_new is not None and same_weights(m_new, sakt), err + err2)
        # Q3: score end to end
        n_rows, Lr = 24, L                                        # every row has L responses (positions 0..L-1)
        cs = rng.integers(0, nc, (n_rows, Lr)); rs = rng.integers(0, 2, (n_rows, Lr))
        df = pd.DataFrame([{"fold": -1, "uid": i, "concepts": ",".join(map(str, cs[i])), "responses": ",".join(map(str, rs[i])),
                            "selectmasks": ",".join(["1"] * Lr)} for i in range(n_rows)])
        T = lambda a: torch.tensor(a, dtype=torch.long)
        loader = []
        for b in range(0, n_rows, 8):
            c_, r_ = cs[b:b + 8], rs[b:b + 8]
            loader.append({"qseqs": T(np.zeros_like(c_[:, :-1])), "cseqs": T(c_[:, :-1]), "rseqs": T(r_[:, :-1]),
                           "shft_qseqs": T(np.zeros_like(c_[:, 1:])), "shft_cseqs": T(c_[:, 1:]), "shft_rseqs": T(r_[:, 1:]),
                           "masks": torch.ones(len(c_), Lr - 1, dtype=torch.bool), "smasks": torch.ones(len(c_), Lr - 1, dtype=torch.bool)})
        auc0 = evaluate(m_new, loader, "sakt")[0]
        rec = {"ckpt": str(ck), "testauc": float(auc0)}
        outd = root / "out"; outd.mkdir()
        st, ok = RP.score_one(rec, 0, "sakt", 1, "assist2015", outd, df, lambda path: evaluate(m_new, loader, "sakt", save_path=path)[0])
        gz = ck / "qid_test_predictions.txt.gz"
        repo = root / "pykt-toolkit"; (repo / "configs").mkdir(parents=True); (repo / "examples").mkdir()
        json.dump({"assist2015": {"dpath": "../data/assist2015", "test_file": "test_sequences.csv"}}, open(repo / "configs" / "data_config.json", "w"))
        (repo / "data" / "assist2015").mkdir(parents=True); df.to_csv(repo / "data" / "assist2015" / "test_sequences.csv", index=False)
        u, stt = IR.kc_unit(gz, root, "assist2015") if gz.exists() else (None, "no gz")
        got = S2.AUCPrep(u["y"], u["p"]).auc() if u else None
        check("Q3 the loaded SAKT scored end to end with pyKT's evaluate (save_path by keyword): matched, npz and the KC-level gz written; "
              "the registered IRA reader's kc_unit reads it back with the recorded AUC (2e-4)",
              ok and st.get("ckpt_gz") == "written" and (outd / "assist2015_sakt_f0_s1.npz").exists() and stt == "ok"
              and got is not None and abs(got - auc0) <= 2e-4 and st["n_positions"] == n_rows * (Lr - 1), json.dumps(st)[:300])
        # Q4: SAINT and AT-DKT
        from pykt.models.saint import SAINT
        from pykt.models.atdkt import ATDKT
        sa_mc = {"emb_size": 16, "num_attn_heads": 2, "dropout": 0.0, "n_blocks": 1}
        saint = SAINT(nq, nc, L, **sa_mc, emb_type="qid")
        ck2, cfg2 = make_ckpt(root, "saint", "saint", "qid", saint, sa_mc, L)
        at_mc = {"emb_size": 20, "dropout": 0.0, "num_layers": 1, "num_attn_heads": 2}
        with contextlib.redirect_stdout(io.StringIO()):
            atd = ATDKT(nq, nc, L, **at_mc, emb_type="qiddelxembhistranscembpredcurc")
        ck3, cfg3 = make_ckpt(root, "atdkt", "atdkt", "qiddelxembhistranscembpredcurc", atd, at_mc, L)
        with contextlib.redirect_stdout(io.StringIO()):
            r = [load_err("saint", part7_config(cfg2), dc, "qid", ck2), load_err("saint", RP.model_config_of(cfg2), dc, "qid", ck2),
                 load_err("atdkt", part7_config(cfg3), dc, "qiddelxembhistranscembpredcurc", ck3),
                 load_err("atdkt", RP.model_config_of(cfg3), dc, "qiddelxembhistranscembpredcurc", ck3)]
        check("Q4 SAINT and AT-DKT: part 7's construction fails (seq_len), the corrected one loads with equal weights",
              r[0][0] is None and "seq_len" in r[0][1] and r[1][0] is not None and same_weights(r[1][0], saint)
              and r[2][0] is None and "seq_len" in r[2][1] and r[3][0] is not None and same_weights(r[3][0], atd), str([x[1] for x in r]))
        # Q5: sparseKT unchanged
        from pykt.models.sparsekt import sparseKT
        sp_mc = {"d_model": 16, "n_blocks": 1, "dropout": 0.0, "d_ff": 16, "num_attn_heads": 2, "seq_len": 200}
        sp = sparseKT(nc, nq, **sp_mc, emb_type="qid_sparseattn")
        ck4, cfg4 = make_ckpt(root, "sparsekt", "sparsekt", "qid_sparseattn", sp, sp_mc, L)
        mc_old, mc_new = part7_config(cfg4), RP.model_config_of(cfg4)
        a4, e4 = load_err("sparsekt", mc_old, dc, "qid_sparseattn", ck4)
        b4, f4 = load_err("sparsekt", mc_new, dc, "qid_sparseattn", ck4)
        check("Q5 sparseKT: both constructions give the same model_config (its own seq_len kept, train_config not used) and load the same weights",
              mc_old == mc_new and a4 is not None and b4 is not None and same_weights(a4, b4) and same_weights(b4, sp), e4 + f4)
        print("SKIP Q6 scheduler staging needs the private cluster driver. Q1-Q5 only.")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    n_fail = sum(not x for x in RES)
    print(f"P2_RESCORE_SEQLEN_TESTS {'ALL PASS' if n_fail == 0 else 'FAILED'}: {len(RES) - n_fail}/{len(RES)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
