"""This study, addendum 1f part 7 (1F-P7-IRA-1): KC-level per-position test predictions of the IRA runs (results_p2ir), re-scored
from their saved checkpoints. Derived from study/p2_rescore_pred.py (99ec20dc..., registered in addendum 1c and unchanged);
the scoring core is the same: pyKT's own evaluate() with the save path passed BY KEYWORD (pyKT's wandb_predict.py passes it
positionally, so it lands in evaluate()'s `rel` argument and the KC-level predictions were never written; see rescore_kc.py),
the row / label alignment with the plain test file (<= 0.1% of rows may fail), and the check that the AUC of the saved
predictions and the AUC evaluate() returns both equal the recorded testauc within 2e-4. Changes against p2_rescore_pred.py:
  * one more source: --src p2ir:<arm>_s<seed> -> results_p2ir/<arm>_s<seed>/results.jsonl, the record whose train_args
    carry that seed (arms as study/p2ir_run.py); the checkpoint's config.json must carry the arm's emb_type and the seed;
  * the output stem names the arm (sparseKT-soft and sparseKT-topK share the model name "sparsekt");
  * when the check passes, pyKT's own text output is also kept, gzipped, in the checkpoint folder as
    <emb_type>_test_predictions.txt.gz - the file kt20_pykt_baselines.py keeps when pyKT writes it, and the file the
    registered IRA reader (p2_stats3ir.py, 1F-IRA-6) reads for AS2015. An existing file of that name is never
    overwritten (status "ckpt_gz": "exists, kept");
  * the per-record scoring is a function (score_one) so that the fixture can run it with a stand-in for evaluate();
  * seq_len (addendum 1f part 8, 1F-P8-1): the model configuration is built exactly as pyKT's examples/wandb_predict.py builds
    it (lines 27-30: copy of config["model_config"] without use_wandb, learning_rate, add_uuid, l2; lines 34-37: for saint,
    sakt and atdkt, model_config["seq_len"] = config["train_config"]["seq_len"]); part 7 had the first step only, so SAKT's
    checkpoints could not be loaded (TypeError: SAKT.__init__() missing seq_len). Nothing changes for other models;
  * registration gate (1F-P7-IRA-1, as kt19d's --require_registration): a run that scores (not --dry) refuses (exit 2)
    unless --require_registration <prefix> is given and some <prefix>*.md contains this file's MD5 (the stamped part-7 copy);
  * no second try (1F-P7-IRA-4): a cell whose status file exists with matched false is not scored again (counted as not
    written), unless --allow_retry "<dated written coordinator decision>" is given, and then at most once and only on the
    card type of the first try (the status records the card; the retry's status keeps the first attempt's status).
Nothing about the level of any metric is printed or stored: stdout and the status file carry counts, absolute differences
to the recorded AUC and pass / fail. Output: <out>/<dataset>_<arm>_f<fold>_s<seed>.{npz,status.json} and the gz file.
python -I study/p2_rescore_pred_ir.py --out p2_results/rescore_ira/assist2015 --dataset assist2015 --model sparsekt \
       --folds 0,1,2,3,4 --src p2ir:sparsekt_soft_s42          (cwd: kit root; --kit DIR for another kit; --dry)
"""
import argparse
import ast
import copy
import gzip
import hashlib
import json
import os
import re
import sys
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

ARM_EMB = {"sparsekt_topk": ("sparsekt", "qid_sparseattn"), "sparsekt_soft": ("sparsekt", "qid_accumulative_attn"),
           "sakt": ("sakt", "qid"), "atdkt": ("atdkt", "qiddelxembhistranscembpredcurc"), "dkt": ("dkt", "qid")}
t0 = time.time()


def log(*x):
    print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)


def good(r):
    return isinstance(r, dict) and r.get("rc") == 0 and "testauc" in r and "error" not in r and not r.get("max_epochs") \
        and bool(r.get("ckpt"))


def targs(ta):
    """(seed, lr, dropout) of a kt20 train_args string; None where the flag is absent."""
    t = " ".join(str(ta or "").split()).split()
    get = lambda k: float(t[t.index(k) + 1]) if k in t and t.index(k) + 1 < len(t) else None
    s = get("--seed")
    return (int(s) if s is not None else None), get("--learning_rate"), get("--dropout")


def parse_src(src):
    """(arm, seed) of --src p2ir:<arm>_s<seed>, or (None, None)."""
    m = re.fullmatch(r"p2ir:(sparsekt_topk|sparsekt_soft|sakt|atdkt|dkt)_s(\d+)", src or "")
    return (m.group(1), int(m.group(2))) if m else (None, None)


def find_record(kit, src, ds, model, fold):
    """(record, file, line) or (None, file, problem). Only the p2ir source (the others stay in p2_rescore_pred.py)."""
    arm, s = parse_src(src)
    if arm is None:
        return None, src, f"unknown --src {src} (this copy takes p2ir:<arm>_s<seed> only)"
    if ARM_EMB[arm][0] != model:
        return None, src, f"--model {model} is not the model of arm {arm}"
    f = Path(kit) / "results_p2ir" / f"{arm}_s{s}" / "results.jsonl"
    if not f.exists():
        return None, str(f), "source file missing"
    hits = []
    with open(f, encoding="utf8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("dataset") == ds and r.get("model") == model and r.get("fold") == fold and good(r) and targs(r.get("train_args"))[0] == s:
                hits.append((r, i))
    if not hits:
        return None, str(f), "no finished record"
    if len(hits) > 1:
        return None, str(f), f"duplicate records (lines {[i for _, i in hits]}): not scored, the coordinator decides"
    return hits[0][0], str(f), hits[0][1]


def md5(p):
    return _reg_md5(open(p, "rb").read())


def keep_gz(ck, emb_type, text_bytes):
    """pyKT's text output into <ckpt>/<emb>_test_predictions.txt.gz; never overwrite. (status, sha256 of the gz)."""
    gz = Path(ck) / f"{emb_type}_test_predictions.txt.gz"
    if gz.exists():
        return "exists, kept", hashlib.sha256(gz.read_bytes()).hexdigest()
    tmp = gz.with_name("." + gz.name + f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wb") as fh:
        fh.write(text_bytes)
    os.replace(tmp, gz)
    return "written", hashlib.sha256(gz.read_bytes()).hexdigest()


def model_config_of(config):
    """Model configuration for pyKT's load_model, as pyKT's examples/wandb_predict.py (md5 d29029a3...) lines 27-37 build it."""
    model_config = copy.deepcopy(config["model_config"])
    for k in ["use_wandb", "learning_rate", "add_uuid", "l2"]:
        model_config.pop(k, None)
    if config["params"]["model_name"] in ["saint", "sakt", "atdkt"]:
        model_config["seq_len"] = config["train_config"]["seq_len"]
    return model_config


def registration_ok(prefix, me):
    """(ok, message): some <prefix>*.md contains the MD5 `me` (kt19d's --require_registration)."""
    if not prefix:
        return False, "no --require_registration given"
    pref = Path(prefix)
    cands = sorted(pref.parent.glob(pref.name + "*.md")) if pref.parent.is_dir() else []
    hit = [p for p in cands if me in p.read_text(encoding="utf-8", errors="replace")]
    return (True, f"registration {hit[0].name} carries MD5 {me}") if hit else (False, f"no {prefix}*.md contains MD5 {me}")


def retry_gate(stp, allow_retry, card):
    """(action, why, previous status): action 'done' (matched before), 'score' (first try or an allowed retry), 'refuse'."""
    stp = Path(stp)
    if not stp.exists():
        return "score", "first try", None
    prev = json.load(open(stp))
    if prev.get("matched"):
        return "done", "already done (matched)", None
    if not allow_retry or not re.search(r"20\d\d-\d\d-\d\d", allow_retry):
        return "refuse", "an earlier try did not match; no second try without a dated written coordinator decision (--allow_retry)", prev
    if prev.get("retry"):
        return "refuse", "already retried once; no third try", prev
    if prev.get("card") != card:
        return "refuse", f"the retry must run on the card type of the first try ({prev.get('card')}), not {card}", prev
    return "score", "retry allowed by " + allow_retry, prev


def score_one(rec, fold, arm, seed_want, ds_want, outd, test_file_df, run_evaluate, rel=str, script_md5=""):
    """Score one record. run_evaluate(save_path) -> AUC returned by evaluate() and writes pyKT's text file at save_path.
    Returns (status dict, ok bool)."""
    from sklearn.metrics import roc_auc_score
    ck = Path(rec["ckpt"])
    config = json.load(open(ck / "config.json"))
    tp = config["params"]; seed = tp.get("seed")
    stem = f"{ds_want}_{arm}_f{fold}_s{seed}"
    stp = Path(outd) / f"{stem}.status.json"
    status = {"dataset": ds_want, "arm": arm, "fold": fold, "seed": seed, "ckpt": rel(ck), "script": "p2_rescore_pred_ir.py", "script_md5": script_md5}
    model_name, emb = ARM_EMB[arm]
    if tp.get("model_name") != model_name or tp.get("dataset_name") != ds_want or int(tp.get("fold", -1)) != fold or tp.get("emb_type") != emb \
            or int(seed if seed is not None else -1) != int(seed_want):
        status.update(matched=False, problem=f"checkpoint config says {tp.get('model_name')} / {tp.get('dataset_name')} / fold {tp.get('fold')} / "
                                             f"emb_type {tp.get('emb_type')} / seed {seed}")
        json.dump(status, open(stp, "w"), indent=1); return status, False
    tmp = Path(outd) / f".{stem}.{os.getpid()}.txt"
    auc = run_evaluate(str(tmp))
    text = tmp.read_bytes()
    lines = [ast.literal_eval(x.replace("nan", "None")) for x in text.decode("utf8").splitlines() if x.strip()]
    tmp.unlink()
    df = test_file_df
    if len(lines) != len(df):
        status.update(matched=False, problem=f"row count: scored {len(lines)}, file {len(df)}")
        json.dump(status, open(stp, "w"), indent=1); return status, False
    rows, poss, ps, ys, bad = [], [], [], [], 0
    for i, ln in enumerate(lines):
        r = np.array(str(df["responses"].iloc[i]).split(","), dtype=int)
        s = np.array(str(df["selectmasks"].iloc[i]).split(","), dtype=int)
        pp = [t for t in range(1, len(r)) if s[t] == 1 and r[t] >= 0]
        ts, pr = ln[3], ln[4]
        if len(ts) != len(pp) or any(int(a) != int(r[t]) for a, t in zip(ts, pp)):
            bad += 1; continue
        rows += [i] * len(pp); poss += pp; ps += list(pr); ys += list(ts)
    status.update(n_rows=len(lines), bad_rows=bad, level="kc")
    if bad > 0.001 * len(lines):
        status.update(matched=False, problem=f"alignment failed on {bad} of {len(lines)} rows")
        json.dump(status, open(stp, "w"), indent=1); return status, False
    ys = np.array(ys, float); ps = np.array(ps, float)
    want = float(rec["testauc"]); got = float(roc_auc_score(ys, ps))
    status.update(n_positions=int(len(ys)), tol=2e-4, abs_diff_saved_vs_recorded=abs(got - want), abs_diff_evaluate_vs_recorded=abs(float(auc) - want))
    status["matched"] = bool(abs(got - want) <= 2e-4 and abs(float(auc) - want) <= 2e-4)
    if status["matched"]:
        np.savez_compressed(Path(outd) / f"{stem}.npz", row=np.array(rows, np.int32), pos=np.array(poss, np.int32), y=ys.astype(np.int8), p=ps)
        status["npz"] = f"{stem}.npz"
        status["ckpt_gz"], status["ckpt_gz_sha256"] = keep_gz(ck, emb, text)
    else:
        status["problem"] = "AUC of the re-scored predictions differs from the recorded testauc beyond the tolerance"
    json.dump(status, open(stp, "w"), indent=1)
    return status, status["matched"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--out", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--src", required=True)
    ap.add_argument("--dry", action="store_true", help="only locate the records and checkpoints; score nothing")
    ap.add_argument("--require_registration", default="", help="path prefix of the stamped part-7 copy (no wildcard)")
    ap.add_argument("--allow_retry", default="", help="dated written coordinator decision allowing one more try on the same card type")
    A = ap.parse_args(argv)
    me = md5(Path(__file__).resolve())
    if not A.dry:
        ok, msg = registration_ok(A.require_registration, me)
        log(("" if ok else "REFUSED - ") + msg)
        if not ok:
            return 2
    KIT = Path(A.kit).resolve()
    OUTD = Path(A.out) if Path(A.out).is_absolute() else KIT / A.out
    OUTD.mkdir(parents=True, exist_ok=True)
    arm, seed_want = parse_src(A.src)

    def rel(p):
        try:
            return Path(p).resolve().relative_to(KIT).as_posix()
        except ValueError:
            return str(p)
    plan = []
    for fold in [int(x) for x in A.folds.split(",") if x != ""]:
        rec, src_file, line = find_record(KIT, A.src, A.dataset, A.model, fold)
        if rec is None:
            log(f"{A.dataset} {A.model} fold {fold} ({A.src}): {line} [{rel(src_file)}]"); plan.append((fold, None)); continue
        ck = Path(rec["ckpt"])
        if not (ck / "config.json").exists() or not list(ck.glob("*model.ckpt")):
            log(f"{A.dataset} {A.model} fold {fold}: checkpoint folder lacks config.json or the model file"); plan.append((fold, None)); continue
        plan.append((fold, rec))
        log(f"{A.dataset} {A.model} fold {fold}: record {rel(src_file)}#{line}, checkpoint {rel(ck)}")
    if A.dry:
        log(f"dry run: nothing scored; records found {sum(r is not None for _, r in plan)} of {len(plan)}"); return 0
    repo = KIT / "pykt-toolkit"; ex = repo / "examples"
    sys.path[:0] = [str(repo), str(ex)]; os.chdir(ex)
    import pandas as pd
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _load = torch.load
    torch.load = lambda *a, **k: _load(*a, **{"map_location": dev, **k})        # checkpoints were saved on GPUs
    from pykt.datasets import init_test_datasets
    from pykt.models import evaluate, load_model
    n_ok = n_bad = 0
    card = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    for fold, rec in plan:
        if rec is None:
            n_bad += 1; continue
        ck = Path(rec["ckpt"]); config = json.load(open(ck / "config.json"))
        stp = OUTD / f"{A.dataset}_{arm}_f{fold}_s{config['params'].get('seed')}.status.json"
        act, why, prev = retry_gate(stp, A.allow_retry, card)
        if act == "done":
            log(stp.name, why, "- skipped"); n_ok += 1; continue
        if act == "refuse":
            log(stp.name, "NOT SCORED:", why); n_bad += 1; continue
        model_config = model_config_of(config)
        tp = config["params"]
        data_config = copy.deepcopy(json.load(open("../configs/data_config.json"))[A.dataset]); data_config["dataset_name"] = A.dataset
        test_loader = init_test_datasets(data_config, tp["model_name"], 64)[0]
        model = load_model(tp["model_name"], model_config, data_config, tp["emb_type"], str(ck))
        df = pd.read_csv(Path(data_config["dpath"]) / data_config["test_file"])
        run_eval = lambda path, m=model, tl=test_loader, mn=tp["model_name"]: evaluate(m, tl, mn, save_path=path)[0]   # keyword
        st, ok = score_one(rec, fold, arm, seed_want, A.dataset, OUTD, df, run_eval, rel=rel, script_md5=me)
        st["device"] = dev; st["card"] = card
        if prev is not None:
            st["retry"] = {"decision": A.allow_retry, "previous_attempt": prev}
        json.dump(st, open(OUTD / f"{A.dataset}_{arm}_f{fold}_s{st.get('seed')}.status.json", "w"), indent=1)
        n_ok += int(ok); n_bad += int(not ok)
        log(f"{A.dataset} {arm} f{fold}: matched {st.get('matched')} | positions {st.get('n_positions')} | rows dropped {st.get('bad_rows')} | "
            f"gz {st.get('ckpt_gz')}" + (f" | |saved - recorded| {st['abs_diff_saved_vs_recorded']:.1e}" if 'abs_diff_saved_vs_recorded' in st else ""))
        del model
    log(f"RESCORE_PRED_IR_DONE ok {n_ok}, not written {n_bad}")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
