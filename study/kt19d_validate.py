"""This study, addendum 1e (section 9.2): kt19d - validation of the kt19c audit on the same networks (readout agreement with
pyKT's own evaluate(), native legal edits, current-item sentinel and response-shift injection), exhaustive (b), witness
reconstruction with a float64 replay, single-tensor attribution, inference-time sampling, and the trained-weight mode
used by addendum 1f S6.  Behaviour, outputs and fixtures: kt19d_validate_SPEC.md (2026-12-12).

Frozen code is not changed and not imported (kt19c / kt16d parse their command line at module level): the definitions
listed in REUSE are cut verbatim out of the frozen files with ast (decorators included) and executed in a namespace
that kt19d provides; the SHA-256 of every reused segment goes into _meta.reused.  The MD5 (LF) of every frozen file a
run depends on is checked before any data is opened (exit 4 on a mismatch).  The model construction and condition
loop of kt19c (module-level code, kt19c_audit.py lines 638-666) is reproduced in make_model() below.

Parts (SPEC section 2):  readout | native | sw | exh_b | witness | single_tensor | sampling | census | trained
  readout     init seed 0, as built and re-randomised: fold-0 validation rows, first --val_batches batches of 16;
              pyKT evaluate() (one batch per call, torch / numpy seeds 1234 before each call, save_path parsed, AUC
              discarded) vs the kt19c predict() on the same model object and batch (SPEC 4.1).  KeenKT: kt16d's
              predict and mask expression vs kt19c's predict_keenkt.  Row identity against the train_valid file.
  native      same rows and conditions: legal edits (a)(b)(d)(e) at question-occurrence level on the file rows, rebuilt
              by the model's own pyKT dataset class and scored by evaluate(); the same edits on the kt19c-rebuilt tensors
              scored by predict(); per-target comparison, native threshold witnesses with a same-input replay (SPEC 4.4).
  sw          init seeds 0-2 x both modes: current-item sentinel S and response-shift wrapper W on the first
              --g4_batches test batches with G4's cuts (stream 1000 + seed); W runs the reused audit_batch (SPEC 4.2-4.3).
  exh_b       the same six conditions, first --exh_batches test batches: one forward per scored key with only r_t of the
              target row flipped (stacking only under the SPEC 4.5 conditions); per-key time caps.
  witness / single_tensor / sampling / census / trained: SPEC 4.6, 4.7, 4.8 (+ 1E-G4-14 census), 4.10.
Outputs: <out>/<label>_<part>_init<seeds>.json (raw numbers and counts only; no verdict is used downstream: the reading
code recomputes every label).  stdout carries model names, conditions, counts and completion markers only.

python -I study/kt19d_validate.py <pyKT repo> --dataset assist2009 --models g1 --part readout,native,sw --label g1 \
       --out ../p2_results/kt19d/assist2009 --quiet_verdicts
python -I study/kt19d_validate.py --fixtures [--out DIR]          (CPU; no pyKT, data or GPU; F1-F22 of SPEC section 6)
"""
import argparse
import ast
import bisect
import contextlib
import copy
import gc
import hashlib
import inspect
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
import types
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import one_hot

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
KIT = HERE.parent
TOL = 1e-6
FROZEN = {"kt19c": "b062c7780ddf041d32fd7eb8daa4cf9a", "kt16d": "7b5838d305d278d89a36b81cd44f93dc",
          "kt18b": "e8f4582bcdd4901e7e7ad983f520e915", "evaluate_model": "fb40529987388bfff8d63851eddb8a5e",
          "keenkt": "40629d594f337acb7190a9f598c57603"}
REUSE_KT19C = ("flip", "_tensor_keys", "future_items", "truncate", "batch_mates", "audit_batch", "summarize", "run_audit",
               "judged_ok", "defaults", "build", "predict", "keenkt_module", "build_keenkt", "predict_keenkt", "keenkt_patches",
               "shift_mask_patch", "skvmn_clone_patch", "variant_patch", "data_lock", "build_any", "get_batches", "rerandomize",
               "G1", "G1S", "G1G", "G2", "G3", "G4", "ENH", "GROUPS", "EXPECT", "BASE", "run_fixtures")
REUSE_KT16D = ("to_dev", "predict", "full", "auc_standard")
EDITS = ("a", "b", "d", "e")
KEEN_MASK_TARGET = 'm = (d["masks"] & d["smasks"]).bool()'


# ===================================================================================================== frozen code
def md5_lf(p):
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


def md5_raw(p):
    """md5sum of the bytes on disk. The registered MD5s of the frozen files are md5sum values of the cluster copies, and
    two of them (kt19c_audit.py, kt18b_finer.py) are stored with CRLF line ends on cluster, so the check uses the raw
    bytes (SPEC 1.1 says LF; with LF the two CRLF files would be refused although they are the registered files)."""
    return _reg_md5(Path(p).read_bytes())


def frozen_paths(repo=None, keenkt_dir=None):
    out = {"kt19c": HERE / "kt19c_audit.py", "kt16d": HERE / "kt16d_keenkt.py", "kt18b": HERE / "kt18b_finer.py"}
    if repo is not None:
        out["evaluate_model"] = Path(repo) / "pykt" / "models" / "evaluate_model.py"
    if keenkt_dir is not None:
        out["keenkt"] = Path(keenkt_dir) / "keenkt" / "KeenKT.py"
    return out


def check_frozen(keys, paths):
    got = {}
    bad = []
    for k in keys:
        p = paths[k]
        got[k] = md5_raw(p) if Path(p).exists() else "missing"
        if got[k] != FROZEN[k]:
            bad.append(f"{Path(p).name} ({got[k]}, registered {FROZEN[k]})")
    if bad:
        print("kt19d: REFUSED - frozen dependency differs from the registered MD5: " + "; ".join(bad), flush=True)
        sys.exit(4)
    got["_lf_normalised"] = {k: md5_lf(paths[k]) for k in keys}
    return got


def _defined(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        out = []
        for t in node.targets:
            if isinstance(t, ast.Name):
                out.append(t.id)
            elif isinstance(t, (ast.Tuple, ast.List)):
                out += [e.id for e in t.elts if isinstance(e, ast.Name)]
        return out
    return []


class Frozen:
    """Top-level definitions cut verbatim (decorators included) out of a frozen file."""

    def __init__(self, path, names):
        self.path = Path(path)
        self.src = self.path.read_text(encoding="utf-8").replace("\r\n", "\n")
        tree = ast.parse(self.src)
        lines = self.src.split("\n")
        self.segs, self.text, self.span, self.node = [], {}, {}, {}
        want = set(names)
        for node in tree.body:
            defined = _defined(node)
            hit = [n for n in defined if n in want]
            if not hit:
                continue
            start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
            text = "\n".join(lines[start - 1:node.end_lineno]) + "\n"
            self.segs.append((start, node.end_lineno, tuple(defined), text))
            for n in hit:
                self.text[n], self.span[n], self.node[n] = text, [start, node.end_lineno], node
        miss = sorted(want - set(self.text))
        if miss:
            raise RuntimeError(f"{self.path.name}: definitions not found: {miss}")

    def sha(self):
        return {n: {"sha256": hashlib.sha256(t.encode("utf-8")).hexdigest(), "lines": self.span[n]} for n, t in sorted(self.text.items())}

    def exec_into(self, ns, only=None, skip=()):
        for start, end, defined, text in self.segs:
            if only is not None and not set(defined) & set(only):
                continue
            if set(defined) & set(skip) and not set(defined) - set(skip):
                continue
            exec(compile("\n" * (start - 1) + text, str(self.path), "exec"), ns)


def keen_mask_expression(fz16):
    """The mask expression of kt16d's auc_standard (computation of A), taken from its AST (SPEC 1.2, F19)."""
    node = fz16.node["auc_standard"]
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name) and sub.targets[0].id == "m":
            seg = ast.get_source_segment(fz16.src, sub)
            if seg and seg.replace(" ", "") == KEEN_MASK_TARGET.replace(" ", ""):
                expr = ast.get_source_segment(fz16.src, sub.value)
                return expr, compile(expr, str(fz16.path) + " (auc_standard mask)", "eval")
    raise RuntimeError("kt16d auc_standard: mask expression not found")


class RecordingRNG:
    """Wraps a numpy Generator for the reused audit_batch: records every cut it draws."""

    def __init__(self, g):
        self.g, self.log = g, []

    def integers(self, *a, **k):
        v = self.g.integers(*a, **k)
        self.log.append(int(v))
        return v


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def say(*x):
    print(*x, flush=True)


# ===================================================================================================== generic helpers
def fullseq(d, k):
    return torch.cat((d[k][:, 0:1], d["shft_" + k]), 1)


def lens_of(d):
    m = d["masks"].bool()
    return torch.cat((torch.ones_like(m[:, :1]), m), 1).sum(1).cpu().numpy()


def draw_cuts(lens, rng, n_cuts):
    """The cut loop of kt19c's audit_batch: n_cuts rounds; in each, rows with >= 6 valid positions in row order,
    u ~ integers(2, len - 2).  Returns one array per round (-1 = no cut)."""
    keep = np.flatnonzero(np.asarray(lens) >= 6)
    out = []
    for _ in range(n_cuts):
        u = np.full(len(lens), -1)
        for b in keep:
            u[b] = rng.integers(2, lens[b] - 2)
        out.append(u)
    return out


def dstat(x, strict=False):
    """|dp| summary: counts, valid (finite) pairs, max, median and min in units of 1e-6, share over the tolerance."""
    x = np.abs(np.asarray(x, dtype=np.float64).ravel())
    fin = np.isfinite(x)
    xf = x[fin]
    out = {"n": int(x.size), "n_valid_pairs": int(fin.sum())}
    if xf.size == 0:
        out.update(max=None, median_e6=None, min_e6=None, share_over_tol=None)
        return out
    out.update(max=float(xf.max()), median_e6=float(np.median(xf) / 1e-6), min_e6=float(xf.min() / 1e-6),
               share_over_tol=float(((xf > TOL) if strict else (xf >= TOL)).mean()))
    return out


def jdump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------- pyKT row encoding (file -> batch)
def _ints(s):
    return [int(x) for x in str(s).split(",")]


def parse_row(rec, que):
    """One CSV row (dict of strings) -> dict of int lists; question-level concepts become lists of KC ids."""
    row = {}
    for k, v in rec.items():
        if k in ("fold", "uid"):
            row[k] = v
        elif k == "concepts" and que:
            row[k] = [[-1] if x == "-1" else [int(y) for y in x.split("_")] for x in str(v).split(",")]
        elif k in ("questions", "concepts", "responses", "timestamps", "usetimes", "selectmasks", "is_repeat"):
            row[k] = _ints(v)
        else:
            row[k] = v
    return row


def row_to_csv(row, cols, fold, que):
    out = []
    for k in cols:
        if k == "fold":
            out.append(str(fold))
        elif k == "uid":
            out.append(str(row["uid"]))
        elif k == "concepts" and que:
            out.append(",".join("_".join(str(y) for y in x) for x in row[k]))
        elif isinstance(row.get(k), list):
            out.append(",".join(str(x) for x in row[k]))
        else:
            out.append(str(row.get(k, "")))
    return out


def write_rows_csv(path, rows, cols, fold, que):
    import csv
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow(row_to_csv(r, cols, fold, que))


def encode_rows(rows, input_type, que, max_concepts=None):
    """pyKT's encoding of sequence rows into a collated batch (KTDataset / KTQueDataset __load_data__ + __getitem__):
    seqs[:-1] * mask and seqs[1:] * mask; masks from concepts (KC level) or responses (question level); question-level
    cseqs keep their -1 KC padding and are not multiplied by the mask; smasks = selectmasks[1:] != -1."""
    B = len(rows)
    r = torch.tensor([x["responses"] for x in rows], dtype=torch.float32)
    sm = torch.tensor([x["selectmasks"] for x in rows])
    if que:
        K = max_concepts or max(len(c) for x in rows for c in x["concepts"])
        c = torch.tensor([[cc + [-1] * (K - len(cc)) for cc in x["concepts"]] for x in rows])
        masks = (r[:, :-1] != -1) & (r[:, 1:] != -1)
    else:
        c = torch.tensor([x["concepts"] for x in rows])
        masks = (c[:, :-1] != -1) & (c[:, 1:] != -1)
    d = {}
    seqs = {"qseqs": torch.tensor([x["questions"] for x in rows]) if "questions" in input_type else None,
            "cseqs": c, "rseqs": r,
            "tseqs": torch.tensor([x["timestamps"] for x in rows]) if all("timestamps" in x for x in rows) else None,
            "utseqs": torch.tensor([x["usetimes"] for x in rows]) if all("usetimes" in x for x in rows) else None}
    for k, v in seqs.items():
        if v is None:
            d[k] = torch.zeros((B, 0), dtype=torch.long)
            d["shft_" + k] = torch.zeros((B, 0), dtype=torch.long)
        elif k == "cseqs" and que:
            d[k], d["shft_" + k] = v[:, :-1, :], v[:, 1:, :]
        else:
            d[k], d["shft_" + k] = v[:, :-1] * masks, v[:, 1:] * masks
    d["masks"] = masks
    d["smasks"] = sm[:, 1:] != -1
    return d


def batch_identity(enc, batch, keys=("qseqs", "cseqs", "rseqs", "masks", "smasks", "tseqs")):
    """Element-wise equality of the re-encoded file rows with the loader batch on the identity keys present in both."""
    bad = []
    for k in keys:
        for kk in (k, "shft_" + k):
            if kk not in batch or kk not in enc:
                continue
            a, b = enc[kk].cpu(), batch[kk].cpu() if torch.is_tensor(batch[kk]) else None
            if b is None:
                continue
            if a.numel() == 0 and b.numel() == 0:
                continue
            if a.shape != b.shape or not torch.equal(a.to(torch.float64), b.to(torch.float64)):
                bad.append(kk)
    return bad


# ----------------------------------------------------------------------------------- readout (SPEC 4.1)
def save_lines_like_pykt(q, r, d, t, m, sm, p):
    """The row format of pyKT's save_cur_predict_result (evaluate_model.py lines 18-50) for synthetic fixtures:
    str([qs, rs, ds, ts, ps, prelabels, auc, acc]); auc / acc are not needed here and written as -1."""
    out = []
    for i in range(t.shape[0]):
        cps = torch.masked_select(p[i], sm[i]).detach().cpu()
        cts = torch.masked_select(t[i], sm[i]).detach().cpu()
        cqs = torch.masked_select(q[i], m[i]).detach().cpu()
        crs = torch.masked_select(r[i], m[i]).detach().cpu()
        cds = torch.masked_select(d[i], sm[i]).detach().cpu()
        qs = [int(x.item()) for x in cqs.int()]
        rs = [int(x.item()) for x in crs.int()]
        ts = [int(x.item()) for x in cts.int()]
        ps = [x.item() for x in cps]
        ds = [int(x.item()) for x in cds.int()]
        out.append(str([qs, rs, ds, ts, ps, [1 if x >= 0.5 else 0 for x in ps], -1, -1]))
    return "\n".join(out)


def parse_save_text(text):
    return [ast.literal_eval(x.replace("nan", "None")) for x in text.splitlines() if x.strip()]


def native_rows_from_save(lines, batch):
    """Per row: scored positions (full coordinates, from the batch's smasks, in masked_select order), labels and
    predictions parsed from evaluate()'s save file."""
    sm = batch["smasks"].bool().cpu()
    out = []
    for i in range(sm.shape[0]):
        pos = (torch.nonzero(sm[i]).flatten() + 1).tolist()
        ln = lines[i] if i < len(lines) else None
        if ln is None or len(ln[4]) != len(pos):
            out.append({"pos": pos, "ts": [], "ps": [], "length_mismatch": True})
        else:
            out.append({"pos": pos, "ts": [int(x) for x in ln[3]], "ps": [float(x) for x in ln[4]]})
    return out


def adapter_rows(y, batch):
    sm = batch["smasks"].bool().cpu()
    rs = batch["shft_rseqs"].cpu()
    y = y.detach().double().cpu()
    out = []
    for i in range(sm.shape[0]):
        idx = torch.nonzero(sm[i]).flatten()
        out.append({"pos": (idx + 1).tolist(), "ts": [int(round(float(x))) for x in rs[i, idx]], "ps": y[i, idx].tolist()})
    return out


def readout_compare(nat, ada, batch, row_offset=0):
    """SPEC 4.1 criterion per row: same scored positions, same labels, max |p_native - p_adapter| <= 1e-6."""
    lens = lens_of(batch)
    L = batch["masks"].shape[1] + 1
    recs, dps, over = [], [], []
    for i, (a, b) in enumerate(zip(nat, ada)):
        na = dict(zip(a["pos"], zip(a["ts"], a["ps"]))) if not a.get("length_mismatch") else {}
        nb = dict(zip(b["pos"], zip(b["ts"], b["ps"])))
        common = sorted(set(na) & set(nb))
        mm = len(set(na) ^ set(nb)) + (len(b["pos"]) if a.get("length_mismatch") else 0)
        lm = sum(int(na[t][0] != nb[t][0]) for t in common)
        d = [abs(na[t][1] - nb[t][1]) for t in common]
        dps += d
        for t, x in zip(common, d):
            if not (x <= TOL):
                over.append({"row": row_offset + i, "t": t, "padded_row": bool(lens[i] < L), "last_valid": bool(t == lens[i] - 1),
                             "abs_dp": x})
        recs.append({"row": row_offset + i, "positions": len(common), "mask_mismatch": mm, "label_mismatch": lm,
                     "max_abs_dp": max(d) if d else None})
    return recs, dps, over


def readout_summary(recs, dps, over, row_identity):
    arr = np.asarray(dps, dtype=np.float64)
    fin = np.isfinite(arr)
    ok = (row_identity == "ok" and all(r["mask_mismatch"] == 0 and r["label_mismatch"] == 0 for r in recs)
          and bool(arr.size) and bool(fin.all()) and float(arr.max()) <= TOL)
    return {"rows": len(recs), "positions": int(arr.size), "label_mismatch": int(sum(r["label_mismatch"] for r in recs)),
            "mask_mismatch": int(sum(r["mask_mismatch"] for r in recs)),
            "max_abs_dp": float(arr[fin].max()) if fin.any() else None,
            "median_abs_dp": float(np.median(arr[fin])) if fin.any() else None,
            "min_abs_dp": float(arr[fin].min()) if fin.any() else None,
            "n_over_tol": int((~(arr <= TOL)).sum()), "row_identity": row_identity, "status": "pass" if ok else "fail",
            "mismatch_positions": over[:200], "n_mismatch_positions": len(over)}


# ----------------------------------------------------------------------------------- sentinel and shift (SPEC 4.2, 4.3)
def sentinel_batch(base, u, num_q, num_c):
    """At each row's cut u: question id -> (q + 1) mod num_q (unchanged when num_q = 0) and every KC slot (>= 0) ->
    (c + 1) mod num_c, in the unshifted and the shifted copy; nothing else changes."""
    d = dict(base)
    rows = [b for b in range(len(u)) if u[b] >= 0]
    for k, n in (("qseqs", num_q), ("cseqs", num_c)):
        if k not in base or not torch.is_tensor(base[k]) or base[k].numel() == 0 or not n or n <= 0:
            continue
        fs = fullseq(base, k).clone()
        for b in rows:
            t = int(u[b])
            if fs.dim() == 3:
                v = fs[b, t]
                fs[b, t] = torch.where(v >= 0, (v + 1) % n, v)
            else:
                fs[b, t] = (fs[b, t] + 1) % n
        d[k] = fs[:, :-1].to(base[k].dtype)
        d["shft_" + k] = fs[:, 1:].to(base["shft_" + k].dtype)
    return d


def shift_responses(d):
    """W's input transform (SPEC 4.3): R'_t = R_{t+1} for t before the row's last valid position, R'_last = R_last;
    written back to rseqs and shft_rseqs; items, KCs and masks unchanged."""
    m = d["masks"].bool()
    rf = fullseq(d, "rseqs")
    vf = torch.cat((torch.ones_like(m[:, :1]), m), 1).to(rf.device)
    last = (vf.sum(1) - 1)[:, None]
    idx = torch.arange(rf.shape[1], device=rf.device)[None, :]
    nxt = torch.cat((rf[:, 1:], rf[:, -1:]), 1)
    rn = torch.where(idx < last, nxt, rf)
    out = dict(d)
    out["rseqs"] = rn[:, :-1].to(d["rseqs"].dtype)
    out["shft_rseqs"] = rn[:, 1:].to(d["shft_rseqs"].dtype)
    return out


def flip_cells(d, cells):
    """Flip r at the given (row, full position) cells only (both copies)."""
    B, L1 = d["masks"].shape
    mf = torch.zeros((B, L1 + 1), dtype=torch.bool)
    for b, t in cells:
        mf[b, t] = True
    return NSX["flip"](d, mf)


def sw_condition(P, batches, seed, n_cuts, num_q, num_c, L_full):
    """S and W for one condition on the given (loader) test batches; cuts as G4 (stream 1000 + seed)."""
    audit_batch, truncate = NSX["audit_batch"], NSX["truncate"]
    rng_s, rng_w = np.random.default_rng(1000 + seed), np.random.default_rng(1000 + seed)
    S = {"full": [], "padded": []}
    W = {k: {"full": [], "padded": []} for k in ("b", "c")}
    Wa = []
    cuts_ok, n_cut_rows = True, 0
    PW = (lambda dd: P(shift_responses(dd)))
    for dcur in batches:
        m = dcur["masks"].bool()
        base = truncate(dcur, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool, device=m.device))
        lens = lens_of(dcur)
        cuts = draw_cuts(lens, rng_s, n_cuts)
        with torch.no_grad():
            y0 = P(base)
            for u in cuts:
                ys = P(sentinel_batch(base, u, num_q, num_c))
                for b in np.flatnonzero(u >= 0):
                    dp = float((ys[b, u[b] - 1] - y0[b, u[b] - 1]).abs())
                    S["full" if lens[b] >= L_full else "padded"].append(dp)
                    n_cut_rows += 1
        rec = RecordingRNG(rng_w)
        arr, _, _, _ = audit_batch(PW, dcur, rec, n_cuts)
        want = [int(x) for u in cuts for x in u[u >= 0]]
        cuts_ok &= (rec.log == want)
        kb = 0
        for u in cuts:
            for b in np.flatnonzero(u >= 0):
                part = "full" if lens[b] >= L_full else "padded"
                W["b"][part].append(float(arr["b"][kb]) if kb < len(arr["b"]) else float("nan"))
                W["c"][part].append(float(arr["c"][kb]) if kb < len(arr["c"]) else float("nan"))
                kb += 1
        Wa.append(arr["a"])
    out = {"cuts": n_cut_rows, "cuts_identical_to_audit_batch": bool(cuts_ok)}
    for part in ("full", "padded"):
        out[f"S_{part}"] = dstat(S[part], strict=True)
        out[f"Wb_{part}"] = dstat(W["b"][part])
        out[f"Wc_{part}"] = dstat(W["c"][part], strict=True)
    out["S_all"] = dstat(S["full"] + S["padded"], strict=True)
    out["Wb_all"] = dstat(W["b"]["full"] + W["b"]["padded"])
    out["Wc_all"] = dstat(W["c"]["full"] + W["c"]["padded"], strict=True)
    out["Wa_all_descriptive"] = dstat(np.concatenate(Wa) if Wa else np.zeros(0))
    return out


def s_satisfied(rec):
    x = rec.get("S_all", {})
    return bool(x.get("n_valid_pairs")) and (x.get("share_over_tol") or 0) > 0


def w_satisfied(rec):
    x = rec.get("Wb_all", {})
    return x.get("max") is not None and x["max"] >= TOL


# ----------------------------------------------------------------------------------- native legal edits (SPEC 4.4)
class QMap:
    """question id -> its KC tuple, from the data file (inputs only); next question with the same number of KCs."""

    def __init__(self, q2k):
        self.q2k = dict(q2k)
        self.by_n = {}
        for q, k in sorted(self.q2k.items()):
            self.by_n.setdefault(len(k), []).append(q)

    def next_q(self, q, n_kc):
        lst = self.by_n.get(n_kc, [])
        if not lst or (len(lst) == 1 and lst[0] == q):
            return None
        i = bisect.bisect_right(lst, q)
        q2 = lst[i % len(lst)]
        if q2 == q:
            q2 = lst[(i + 1) % len(lst)]
        return q2, self.q2k[q2]


def qmap_from_rows(rows, kc_level):
    q2k = {}
    for row in rows:
        if "questions" not in row:
            return None
        n = eff_len(row, kc_level)
        if kc_level:
            t = 0
            while t < n:
                o1 = t
                while o1 + 1 < n and same_occurrence(row, o1, o1 + 1):
                    o1 += 1
                q2k.setdefault(row["questions"][t], tuple(row["concepts"][t:o1 + 1]))
                t = o1 + 1
        else:
            for t in range(n):
                q2k.setdefault(row["questions"][t], tuple(row["concepts"][t]))
    return QMap(q2k)


def eff_len(row, kc_level):
    seq = row["concepts"] if kc_level else row["responses"]
    return sum(1 for x in seq if (x != -1 if kc_level else x != -1))


def same_occurrence(row, t0, t1):
    """t1 = t0 + 1 belongs to the occurrence of t0: sibling slot (is_repeat 1), same question id, same response."""
    if "is_repeat" not in row or "questions" not in row:
        return False
    return row["is_repeat"][t1] == 1 and row["questions"][t1] == row["questions"][t0] and row["responses"][t1] == row["responses"][t0]


def occurrence(row, u, n, kc_level):
    if not kc_level:
        return u, u
    s0 = u
    while s0 > 0 and same_occurrence(row, s0 - 1, s0):
        s0 -= 1
    s1 = u
    while s1 + 1 < n and same_occurrence(row, s1, s1 + 1):
        s1 += 1
    return s0, s1


def make_edit(kind, row, u, kc_level, qmap, num_c):
    """One legal edit at question-occurrence level (SPEC 4.4); returns the spec applied to file rows and to tensors."""
    n = eff_len(row, kc_level)
    s0, s1 = occurrence(row, u, n, kc_level)
    sp = {"kind": kind, "u": int(u), "s0": s0, "s1": s1, "n": n}
    if kind == "a":
        sp["flip"] = list(range(s1 + 1, n))
    elif kind == "b":
        sp["flip"] = list(range(s0, s1 + 1))
        sp["multi"] = s1 > s0
    elif kind == "d":
        rep, t, none = [], s1 + 1, 0
        while t < n:
            o1 = t
            while kc_level and o1 + 1 < n and same_occurrence(row, o1, o1 + 1):
                o1 += 1
            if "questions" in row and qmap is not None:
                q = row["questions"][t]
                nk = (o1 - t + 1) if kc_level else len(row["concepts"][t])
                nx = qmap.next_q(q, nk)
                if nx is None:
                    none += 1
                else:
                    q2, kcs = nx
                    if kc_level:
                        for j, tt in enumerate(range(t, o1 + 1)):
                            rep.append((tt, q2, kcs[j]))
                    else:
                        rep.append((t, q2, list(kcs)))
            else:
                for tt in range(t, o1 + 1):
                    rep.append((tt, None, (row["concepts"][tt] + 1) % num_c))
            t = o1 + 1
        sp["replace"] = rep
        sp["occurrences_without_alternative"] = none
    elif kind == "e":
        sp["delete_from"] = s1 + 1
    if kind == "b":
        sp["targets"] = [t for t in (range(s0, s1 + 1) if sp["multi"] else [u]) if t >= 1]
    else:
        sp["targets"] = list(range(1, s1 + 1))
    return sp


def apply_row(row, sp, kc_level):
    r2 = copy.deepcopy(row)
    if sp["kind"] in ("a", "b"):
        for t in sp["flip"]:
            if r2["responses"][t] in (0, 1):
                r2["responses"][t] = 1 - r2["responses"][t]
    elif sp["kind"] == "d":
        for t, qn, cn in sp["replace"]:
            if qn is not None:
                r2["questions"][t] = qn
            r2["concepts"][t] = cn
    elif sp["kind"] == "e":
        for k in ("questions", "concepts", "responses", "timestamps", "usetimes", "selectmasks", "is_repeat"):
            if k in r2:
                for t in range(sp["delete_from"], len(r2[k])):
                    r2[k][t] = [-1] if (k == "concepts" and not kc_level) else -1
    return r2


def write_items(base, repl, K=None):
    """(d) on tensors: question id and KC slots of the listed cells replaced in both copies (kt19c-rebuilt batch)."""
    d = dict(base)
    for k in ("qseqs", "cseqs"):
        if k not in base or not torch.is_tensor(base[k]) or base[k].numel() == 0:
            continue
        fs = fullseq(base, k).clone()
        for b, t, qn, cn in repl:
            if k == "qseqs":
                if qn is not None:
                    fs[b, t] = qn
            elif fs.dim() == 3:
                kk = fs.shape[2]
                fs[b, t] = torch.tensor((list(cn) + [-1] * kk)[:kk], dtype=fs.dtype)
            else:
                fs[b, t] = int(cn)
        d[k] = fs[:, :-1].to(base[k].dtype)
        d["shft_" + k] = fs[:, 1:].to(base["shft_" + k].dtype)
    return d


def broken_flip(dcur, mask_full):
    """F15 only: writes the flipped responses into rseqs but leaves shft_rseqs as it was (one copy changed)."""
    d = dict(dcur)
    r_full = fullseq(dcur, "rseqs").clone()
    mf = mask_full.to(r_full.device)
    r_full[mf] = 1 - r_full[mf]
    d["rseqs"] = r_full[:, :-1].to(dcur["rseqs"].dtype)
    return d


def apply_audit(base, specs, kind, writer="kt19c"):
    """The same edit on the kt19c-rebuilt tensors: flips with kt19c's flip, deletion with kt19c's truncate (positions
    after s1 up to the row's last valid one), item replacement with write_items."""
    B, L1 = base["masks"].shape
    L = L1 + 1
    if kind in ("a", "b"):
        mf = torch.zeros((B, L), dtype=torch.bool)
        for b, sp in specs:
            for t in sp["flip"]:
                mf[b, t] = True
        return NSX["flip"](base, mf) if writer == "kt19c" else broken_flip(base, mf)
    if kind == "e":
        af = torch.zeros((B, L), dtype=torch.bool)
        for b, sp in specs:
            af[b, sp["delete_from"]:sp["n"]] = True
        return NSX["truncate"](base, af)
    return write_items(base, [(b, t, qn, cn) for b, sp in specs for t, qn, cn in sp["replace"]])


def score_map(y, rows_idx=None):
    """[B, L-1] predictions -> per row {full position t: p} for every t."""
    y = y.detach().double().cpu()
    return [{t + 1: float(y[i, t]) for t in range(y.shape[1])} for i in range(y.shape[0])]


def compare_edit(specs, nat0, nat1, aud0, aud1, key0, key1, kind):
    """Per target: |dp_native - dp_audit| <= 1e-6 and the same side of 1e-6; common prefix (t <= s1) keys, labels
    (except the flipped cells of b) and masks equal; native witnesses (|dp_native| >= 1e-6) listed."""
    rec = {"targets": 0, "inconsistent": 0, "lost_targets": 0, "prefix_key_mismatch": 0, "max_abs_native": 0.0,
           "max_abs_audit": 0.0, "max_abs_diff": 0.0, "witness_candidates": [], "same_attempt": [], "inconsistent_cells": [],
           "targets_padded_row": 0, "targets_full_row": 0, "targets_last_valid": 0}
    for row, sp, L_full in specs:
        flipped = set(sp.get("flip", [])) if kind == "b" else set()
        for t in range(1, sp["s1"] + 1):
            k0, k1 = key0[row].get(t), key1[row].get(t)
            if k0 is None and k1 is None:
                continue
            if k0 is None or k1 is None or k0[1] != k1[1] or k0[2] != k1[2] or (t not in flipped and k0[0] != k1[0]):
                rec["prefix_key_mismatch"] += 1
        for t in sp["targets"]:
            if t not in nat0[row]:
                continue
            if t not in nat1[row] or t not in aud0[row] or t not in aud1[row]:
                rec["lost_targets"] += 1
                continue
            dn = nat1[row][t] - nat0[row][t]
            da = aud1[row][t] - aud0[row][t]
            rec["targets"] += 1
            rec["targets_full_row" if sp["n"] >= L_full else "targets_padded_row"] += 1
            rec["targets_last_valid"] += int(t == sp["n"] - 1)
            rec["max_abs_native"] = max(rec["max_abs_native"], abs(dn)) if math.isfinite(dn) else float("nan")
            rec["max_abs_audit"] = max(rec["max_abs_audit"], abs(da)) if math.isfinite(da) else float("nan")
            diff = abs(dn - da)
            bad = not (diff <= TOL) or ((abs(dn) >= TOL) != (abs(da) >= TOL))
            rec["max_abs_diff"] = max(rec["max_abs_diff"], diff) if math.isfinite(diff) else float("nan")
            if bad:
                rec["inconsistent"] += 1
                if len(rec["inconsistent_cells"]) < 100:
                    rec["inconsistent_cells"].append({"row": row, "t": t, "u": sp["u"], "dp_native": dn, "dp_audit": da})
            cell = {"row": row, "t": t, "u": sp["u"], "s0": sp["s0"], "s1": sp["s1"], "edit": kind, "dp_native": dn, "dp_audit": da}
            if kind == "b" and sp.get("multi"):
                if abs(dn) >= TOL:
                    rec["same_attempt"].append(cell)
            elif abs(dn) >= TOL:
                rec["witness_candidates"].append(cell)
    return rec


def keys_of(batch):
    """Per row {t: (label, smask, mask)} in full coordinates for the prefix comparison."""
    sm, m, rs = batch["smasks"].bool().cpu(), batch["masks"].bool().cpu(), batch["shft_rseqs"].cpu()
    out = []
    for i in range(sm.shape[0]):
        out.append({t + 1: (int(round(float(rs[i, t]))), bool(sm[i, t]), bool(m[i, t])) for t in range(sm.shape[1]) if m[i, t] or sm[i, t]})
    return out


# ----------------------------------------------------------------------------------- exhaustive (b) (SPEC 4.5)
def eligible_keys(batches, extra_keys=()):
    """Every scored key (batch, row, t): smasks true at t - 1 and the position valid; duplicates and padding positions
    (also when listed again in extra_keys) do not add coverage."""
    keys = []
    seen = set()
    for bi, d in enumerate(batches):
        sm, m = d["smasks"].bool().cpu(), d["masks"].bool().cpu()
        for b in range(sm.shape[0]):
            for t in (torch.nonzero(sm[b] & m[b]).flatten() + 1).tolist():
                if (bi, b, t) not in seen:
                    seen.add((bi, b, t))
                    keys.append((bi, b, t))
    for k in extra_keys:
        bi, b, t = k
        d = batches[bi]
        if (bi, b, t) in seen or t < 1 or t > d["masks"].shape[1]:
            continue
        if bool(d["smasks"][b, t - 1]) and bool(d["masks"][b, t - 1]):
            seen.add(k)
            keys.append(k)
    return keys


def exh_condition(P, batches, max_seconds, stack=0, check_keys=64, annot=None, seed=0):
    """Serial exhaustive (b) for one condition: per key one forward with only r_t of the target row flipped.
    Stacking (stack > 0) only if the caller established batch invariance; 64 random keys are re-measured serially
    and stacking is used only if every one agrees within 1e-6."""
    truncate = NSX["truncate"]
    t0 = time.time()
    bases, y0s = [], []
    for d in batches:
        m = d["masks"].bool()
        base = truncate(d, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool, device=m.device))
        with torch.no_grad():
            y0s.append(P(base).detach().double().cpu())
        bases.append(base)
    keys = eligible_keys(batches)
    res = {"eligible_keys": len(keys), "measured_keys": 0, "valid_pairs": 0, "flagged_keys": 0, "max": None, "flagged": [],
           "stacked": False, "stack_check": None}

    def one(k):
        bi, b, t = k
        with torch.no_grad():
            y = P(flip_cells(bases[bi], [(b, t)])).detach().double().cpu()
        return float((y[b, t - 1] - y0s[bi][b, t - 1]).abs())

    def stacked(ks):
        got, by_b = {}, {}
        for k in ks:
            by_b.setdefault(k[0], []).append(k)
        for bi, grp in by_b.items():
            base = bases[bi]
            B = base["masks"].shape[0]
            for i in range(0, len(grp), stack):
                ch = grp[i:i + stack]
                idx = torch.tensor([k[1] for k in ch])
                dd = {kk: (v[idx.to(v.device)] if (torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B) else v) for kk, v in base.items()}
                with torch.no_grad():
                    y = P(flip_cells(dd, [(j, k[2]) for j, k in enumerate(ch)])).detach().double().cpu()
                for j, k in enumerate(ch):
                    got[k] = float((y[j, k[2] - 1] - y0s[bi][k[1], k[2] - 1]).abs())
        return [got[k] for k in ks]

    vals = {}
    order = list(keys)
    if stack and len(keys) > check_keys:
        rng = np.random.default_rng(7 + seed)
        pick = [order[i] for i in rng.choice(len(order), size=check_keys, replace=False)]
        ser = [one(k) for k in pick]
        try:
            stk = stacked(pick)
            agree = all((math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-6) or (not math.isfinite(a) and not math.isfinite(b))
                        for a, b in zip(ser, stk))
            res["stack_check"] = {"keys": len(pick), "all_agree_1e-6": bool(agree)}
        except Exception as e:                  # e.g. a model with a fixed internal batch size: serial only
            agree = False
            res["stack_check"] = {"keys": len(pick), "all_agree_1e-6": False, "error": type(e).__name__}
        for k, v in zip(pick, ser):
            vals[k] = v
        if agree:
            res["stacked"] = True
            todo = [k for k in order if k not in vals]
            for i in range(0, len(todo), max(stack, 1) * 8):
                if time.time() - t0 > max_seconds:
                    break
                chunk = todo[i:i + stack * 8]
                try:
                    got = stacked(chunk)
                except Exception:
                    got = [one(k) for k in chunk]
                for k, v in zip(chunk, got):
                    vals[k] = v
    if not res["stacked"]:
        for k in order:
            if k in vals:
                continue
            if time.time() - t0 > max_seconds:
                break
            vals[k] = one(k)
    res["measured_keys"] = len(vals)
    fin = [v for v in vals.values() if math.isfinite(v)]
    res["valid_pairs"] = len(fin)
    res["max"] = max(fin) if fin else None
    fl = [(k, v) for k, v in vals.items() if math.isfinite(v) and v >= TOL]
    res["flagged_keys"] = len(fl)
    for (bi, b, t), v in sorted(fl, key=lambda kv: -kv[1])[:500]:
        a = annot(bi, b, t) if annot else {}
        res["flagged"].append(dict({"batch": bi, "row": b, "t": t, "abs_dp": v}, **a))
    timed_out = len(vals) < len(keys)
    if not keys:
        res["status"] = "不可评"
    elif timed_out:
        res["status"] = "穷举未完成（超时）"
    elif res["valid_pairs"] < len(keys):
        res["status"] = "穷举未完成（无效配对）"
    else:
        res["status"] = "穷举完整"
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ===================================================================================================== registered rules
def cond_status(S):
    """§4.8 single-condition rule as p2_stats3.cond_status (frozen reading code, line 1080) on raw kt19c numbers."""
    if S is None:
        return "missing", []
    if not isinstance(S, dict) or "error" in S:
        return "error", []
    num = lambda v: (float(v) if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)) else None)
    mx = {k: (num(S[k].get("max")) if isinstance(S.get(k), dict) and (S[k].get("n") or 0) > 0 else None) for k in "abde"}
    fails = [k for k, v in mx.items() if v is not None and v >= TOL]
    if fails:
        return "fail", fails
    c = S.get("c") if isinstance(S.get("c"), dict) else {}
    cmax = num(c.get("max"))
    if not ((c.get("n") or 0) > 0 and cmax is not None and cmax > TOL):
        return "c_unresponsive", []
    miss = [k for k, v in mx.items() if v is None]
    if miss:
        return "incomplete", miss
    return "pass", []


STATUS_ZH = {"pass": "通过", "fail": "不通过", "c_unresponsive": "c 无响应", "incomplete": "未完测", "error": "无法运行", "missing": "缺"}


def status_zh(st, det):
    return STATUS_ZH[st] + (f"（{','.join(det)}）" if st == "fail" and det else "")


def verified_label(readout_pass, s_all, w_all):
    """1E-G4-4: verified = readout (1) passes and, in every condition, S responds and W(b) is flagged."""
    if not readout_pass:
        return "未验证（读出不一致）"
    miss = [n for n, ok in (("S", s_all), ("W", w_all)) if not ok]
    return "已验证" if not miss else f"未验证（{'、'.join(miss)} 未满足）"


def n_counts(models):
    """1E-G4-2: N_G4 (registered label pass), N_val (and verified), N_up (and assets upstream-verifiable), N_nat (and
    every native legal-edit condition met, no native threshold witness)."""
    g4 = [m for m in models if m["g4"] == "pass"]
    val = [m for m in g4 if m.get("verified")]
    up = [m for m in val if m.get("upstream_ok")]
    nat = [m for m in up if m.get("native_ok") and not m.get("native_witness")]
    return {"N_G4": len(g4), "N_val": len(val), "N_up": len(up), "N_nat": len(nat)}


LEAK_EXPECT = {"keenkt_original": {"a", "b"}, "keenkt_zpfix": {"a", "b"}, "keenkt_gatefix": {"a", "b"}, "akt_shift1": {"a", "b", "d"},
               "simplekt_shift1": {"b"}, "dkt_bidir": {"a", "b", "d"}}
CTL_CELLS = [(m, ds) for m in ("akt_shift1", "simplekt_shift1", "dkt_bidir") for ds in ("assist2009", "nips_task34")] + \
            [(m, ds) for m in ("keenkt_original", "keenkt_zpfix", "keenkt_gatefix") for ds in ("assist2009", "assist2015")]
CTL_REF = {"akt_shift1": "akt", "simplekt_shift1": "simplekt", "dkt_bidir": "dkt", "keenkt_original": "keenkt_causal",
           "keenkt_zpfix": "keenkt_causal", "keenkt_gatefix": "keenkt_causal"}


def control_cell(maxes_by_cond, expect):
    """One (control, dataset): 'flagged' if every expected check is measured and >= 1e-6 in every condition; 'missed'
    if an expected check is measured < 1e-6 in some condition; otherwise 'not_measured'."""
    missed, unmeasured = [], []
    for cond, mx in maxes_by_cond.items():
        for k in sorted(expect):
            v = mx.get(k)
            if v is None:
                unmeasured.append((cond, k))
            elif v < TOL:
                missed.append((cond, k))
    return ("missed" if missed else "not_measured" if unmeasured else "flagged"), missed, unmeasured


def i1_registered(cells):
    """1E-CTL-1: I1 = flagged as expected / 12 (R1-G4-1 expectations only)."""
    st = {k: control_cell(v, LEAK_EXPECT[k[0]])[0] for k, v in cells.items()}
    return f"{sum(1 for s in st.values() if s == 'flagged')}/{len(CTL_CELLS)}", st


def i1_clean_reference(cells, ref_pass):
    """1E-CTL-2 (second column, per control x dataset): a cell is evaluable when at least one condition has its
    same-weight reference passing and every expected check measured; it counts as detected when every expected check
    is >= 1e-6 in all such conditions. 'detected / evaluable'; '无定义' when nothing is evaluable; exclusions listed."""
    det = ev = 0
    excluded = {}
    for (mdl, ds), conds in cells.items():
        okc = [c for c, mx in conds.items() if ref_pass.get((CTL_REF[mdl], ds, c)) and all(mx.get(k) is not None for k in LEAK_EXPECT[mdl])]
        if not okc:
            excluded[f"{mdl}|{ds}"] = ("参照在所有条件都未通过" if not any(ref_pass.get((CTL_REF[mdl], ds, c)) for c in conds)
                                       else "预期检查未测")
            continue
        ev += 1
        det += int(all(conds[c][k] >= TOL for c in okc for k in LEAK_EXPECT[mdl]))
    return (f"{det}/{ev}" if ev else "无定义"), det, ev


def m10_trigger(cells):
    """1E-CTL-3: any measured expected check < 1e-6 triggers the trained-weight audit; unmeasured alone does not."""
    missed = []
    for k, v in cells.items():
        st, ms, _ = control_cell(v, LEAK_EXPECT[k[0]])
        missed += [(k[0], k[1], c, chk) for c, chk in ms]
    return bool(missed), missed


def m10_after_training(missed, trained_max):
    """Missed checks stay listed as missed unless the trained-weight reading crosses 1e-6 on that same check."""
    return sorted({(m, ds, chk) for m, ds, c, chk in missed if not (trained_max.get((m, ds, chk)) is not None and trained_max[(m, ds, chk)] >= TOL)})


def dup_disclosure(copies):
    """1E-G4-17: copies of one condition key; label under 'first copy read' and whether the copies disagree."""
    labels = [status_zh(*cond_status(S)) for S in copies]
    return {"first_copy_label": labels[0], "labels": labels, "same_key_different_verdict": len(set(labels)) > 1,
            "frozen_read_g4": "重复未决"}


def asset_counts(rows):
    """1E-G4-6: upstream-verifiable assets only enter N_up; placeholder-only results are listed apart."""
    up = [r for r in rows if r["g4"] == "pass" and r.get("verified") and r.get("asset") in ("none", "upstream")]
    ph = [r for r in rows if r.get("asset") == "placeholder"]
    return {"N_up": len(up), "placeholder_only": len(ph), "placeholder_pass": sum(1 for r in ph if r["g4"] == "pass")}


# ===================================================================================================== sampling helpers
def sampled_score(U, P_hi, s_lo, s_hi):
    return s_hi if U < P_hi else s_lo


def maxprob_score(P_hi, s_lo, s_hi):
    return s_hi if P_hi >= 0.5 else s_lo


def expected_score(P_hi, s_lo, s_hi):
    return P_hi * s_hi + (1 - P_hi) * s_lo


RANDOM_OPS = re.compile(r"Categorical|multinomial|bernoulli|torch\.rand\w*|torch\.randn\w*|randint|rand_like|randn_like|"
                        r"np\.random|random\.sample|random\.random|\.uniform_\(|\.normal_\(|F\.dropout|functional\.dropout|"
                        r"\.sample\(")


@contextlib.contextmanager
def log_random_ops(log):
    """Record (op, shape) of every random draw made through the common torch entry points during a forward."""
    targets = [(torch, "rand"), (torch, "randn"), (torch, "rand_like"), (torch, "randn_like"), (torch, "randint"),
               (torch, "bernoulli"), (torch, "multinomial"), (torch.nn.functional, "dropout")]
    saved = []
    for mod, name in targets:
        f = getattr(mod, name)
        saved.append((mod, name, f))

        def wrap(*a, _f=f, _n=name, **k):
            out = _f(*a, **k)
            tr = (bool(a[2]) if len(a) > 2 else bool(k.get("training", True))) if _n == "dropout" else None
            log.append((_n, tuple(out.shape) if torch.is_tensor(out) else None, tr))
            return out
        setattr(mod, name, wrap)
    cs = torch.distributions.Categorical.sample

    def csample(self, sample_shape=torch.Size()):
        out = cs(self, sample_shape)
        log.append(("Categorical.sample", tuple(out.shape), None))
        return out
    torch.distributions.Categorical.sample = csample
    try:
        yield
    finally:
        for mod, name, f in saved:
            setattr(mod, name, f)
        torch.distributions.Categorical.sample = cs


def peer_attribution(P, d, uids, target, t, peer, thr=1e-4):
    """SPEC 4.8 peer attribution for one target (row, full position t) and one other row of the same batch: only the
    peer's responses are flipped, everything of the target fixed; a replayable change > 1e-4 is attributed to the peer
    when the peer is another learner; a peer with the same uid only gives a segment relation; the change from scoring
    the target alone is reported as batch sensitivity."""
    with torch.no_grad():
        y0 = P(d)
        lens = lens_of(d)
        cells = [(peer, s) for s in range(int(lens[peer]))]
        y1 = P(flip_cells(d, cells))
        y2 = P(flip_cells(d, cells))
        B = d["masks"].shape[0]
        sub = {k: (v[target:target + 1] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B else v) for k, v in d.items()}
        ya = P(sub)
    dp1 = float((y1[target, t - 1] - y0[target, t - 1]).abs())
    dp2 = float((y2[target, t - 1] - y0[target, t - 1]).abs())
    alone = float((ya[0, t - 1] - y0[target, t - 1]).abs())
    if uids[peer] == uids[target]:
        cls = "分段关系（同一学习者）" if dp1 > thr else "无"
    elif dp1 > thr and dp2 > thr:
        cls = "同伴作答归因（该次抽样下）"
    elif alone > thr:
        cls = "批敏感性"
    else:
        cls = "无"
    return {"dp_peer_flip": dp1, "dp_peer_flip_replay": dp2, "dp_scored_alone": alone, "class": cls}


# ===================================================================================================== namespace for reuse
NSX = {}          # the namespace the reused kt19c definitions live in (set by load_reuse)
KT16 = {}


def load_reuse(A_ns, dev, repo=None, pykt=None):
    fz = Frozen(HERE / "kt19c_audit.py", REUSE_KT19C)
    fz16 = Frozen(HERE / "kt16d_keenkt.py", REUSE_KT16D)
    ns = {"__name__": "kt19c_reused", "__builtins__": __builtins__, "A": A_ns, "dev": dev, "repo": repo, "KK": None,
          "one_hot": one_hot, "np": np, "torch": torch, "re": re, "ast": ast, "json": json, "Path": Path, "inspect": inspect,
          "textwrap": textwrap, "contextlib": contextlib, "sys": sys, "os": os,
          "KT_CONFIG": (pykt or {}).get("KT_CONFIG"), "init_model": (pykt or {}).get("init_model"),
          "init_test_datasets": (pykt or {}).get("init_test_datasets"), "que_type_models": (pykt or {}).get("que_type_models", [])}
    fz.exec_into(ns, skip=("run_fixtures",))
    NSX.clear()
    NSX.update(ns)
    ns16 = {"__name__": "kt16d_reused", "__builtins__": __builtins__, "dev": dev, "NOQ": False, "torch": torch, "np": np}
    fz16.exec_into(ns16, only=("to_dev", "predict", "full"))
    expr, code = keen_mask_expression(fz16)
    KT16.clear()
    KT16.update(ns=ns16, predict=ns16["predict"], to_dev=ns16["to_dev"], full=ns16["full"], mask_expr=expr, mask_code=code)
    return fz, fz16


def keen_mask(d):
    return eval(KT16["mask_code"], {"d": d})


# ===================================================================================================== pyKT runtime
class Runtime:
    def __init__(self, A):
        self.A = A
        self.repo = Path(A.repo).resolve()
        self.out = Path(A.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix=f"tmp_{A.label}_", dir=str(self.out)))
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        sys.path.insert(0, str(self.repo))
        os.chdir(self.repo / "examples")
        with quiet():
            from pykt.models.init_model import init_model, load_model
            from pykt.datasets.init_dataset import init_test_datasets, init_dataset4train
            from pykt.config import que_type_models
            from pykt.models.evaluate_model import evaluate
            from pykt.datasets.data_loader import KTDataset
            from pykt.datasets.que_data_loader import KTQueDataset
            from pykt.datasets.atdkt_dataloader import ATDKTDataset
            from pykt.datasets.dimkt_dataloader import DIMKTDataset
        self.pk = dict(init_model=init_model, load_model=load_model, init_test_datasets=init_test_datasets,
                       init_dataset4train=init_dataset4train, que_type_models=que_type_models, evaluate=evaluate,
                       KTDataset=KTDataset, KTQueDataset=KTQueDataset, ATDKTDataset=ATDKTDataset, DIMKTDataset=DIMKTDataset,
                       KT_CONFIG=json.load(open(self.repo / "configs" / "kt_config.json")))
        self.dc_all = json.load(open(self.repo / "configs" / "data_config.json"))
        self.dc = dict(self.dc_all[A.dataset], dataset_name=A.dataset)
        self.An = types.SimpleNamespace(dataset=A.dataset, batch=A.batch, n_batches=A.g4_batches, n_cuts=A.n_cuts, cut_len=0,
                                        float64=False, tol=TOL, keenkt_dir=str(Path(A.keenkt_dir).resolve()))
        self.fz, self.fz16 = load_reuse(self.An, self.dev, self.repo, self.pk)
        KT16["ns"]["NOQ"] = "questions" not in self.dc["input_type"]
        self.L_full = int(self.dc.get("maxlen", 200))
        self.cache = {}

    # ------------------------------------------------------------------ model construction (kt19c lines 638-666)
    def make_model(self, mn, seed, rr, float64=False):
        torch.manual_seed(seed)
        np.random.seed(seed)
        with quiet():
            model, loader_name = NSX["build_any"](mn, self.dc)
        names = NSX["rerandomize"](model, seed) if rr else []
        if float64:
            model = model.double()
        model = model.to(self.dev)
        for an, av in list(vars(model).items()):
            if torch.is_tensor(av):
                setattr(model, an, av.to(self.dev))
        base = NSX["BASE"].get(mn, mn)
        if (base in self.pk["que_type_models"]) and hasattr(model, "model"):
            model.model.eval()
        else:
            model.eval()
        if mn.startswith("keenkt_"):
            noq = "questions" not in self.dc["input_type"]
            P0 = (lambda d, m=model, noq=noq: NSX["predict_keenkt"](m, d, noq))
        else:
            P0 = (lambda d, m=model, b=base: NSX["predict"](m, b, d))

        def P(dd, P0=P0):
            torch.manual_seed(1234)
            np.random.seed(1234)
            return P0(dd)
        return model, loader_name, names, P, base

    # ------------------------------------------------------------------ batches
    def test_batches(self, loader_name, n):
        key = ("test", loader_name, n)
        if key not in self.cache:
            self.An.n_batches = n
            with quiet():
                self.cache[key] = NSX["get_batches"](loader_name, self.dc)
        return self.cache[key]

    def diff_level(self):
        return NSX["defaults"]("dimkt").get("difficult_levels", 100)

    def val_batches(self, loader_name):
        key = ("val", loader_name)
        if key not in self.cache:
            kw = {"diff_level": self.diff_level()} if loader_name == "dimkt" else {}
            with quiet():
                _, va = self.pk["init_dataset4train"](self.A.dataset, loader_name, copy.deepcopy(self.dc_all), self.A.val_fold, self.A.batch, **kw)
            out = []
            for b in va:
                out.append(b[0] if isinstance(b, (tuple, list)) else b)
                if len(out) >= self.A.val_batches:
                    break
            self.cache[key] = out
        return self.cache[key]

    def is_que(self, loader_name):
        return loader_name in self.pk["que_type_models"]

    def file_of(self, loader_name, split):
        que = self.is_que(loader_name)
        if split == "val":
            return Path(self.dc["dpath"]) / self.dc["train_valid_file_quelevel" if que else "train_valid_file"]
        return Path(self.dc["dpath"]) / self.dc["test_file_quelevel" if que else "test_file"]

    def file_rows(self, loader_name, split, n):
        """The first n rows (fold val_fold for validation, all for test) as int lists, with uid and the row's index
        among that uid's rows in the file; the column list; the question map of the whole file (inputs only)."""
        key = ("rows", loader_name, split, n)
        if key not in self.cache:
            import pandas as pd
            f = self.file_of(loader_name, split)
            df = pd.read_csv(f)
            occ = df.groupby("uid").cumcount().to_numpy()
            sel = df[df["fold"] == self.A.val_fold] if split == "val" else df
            sel = sel.head(n)
            que = self.is_que(loader_name)
            rows = []
            for idx, rec in zip(sel.index, sel.to_dict("records")):
                r = parse_row(rec, que)
                r["_file_row"] = int(idx)
                r["_uid_row"] = int(occ[idx])
                rows.append(r)
            qm = None
            if split == "val" and "questions" in df.columns:
                allrows = [parse_row(rec, que) for rec in df.to_dict("records")]
                qm = qmap_from_rows(allrows, not que)
            self.cache[key] = (rows, list(df.columns), qm, md5_raw(f))
        return self.cache[key]

    def native_dataset(self, loader_name, path):
        dc, vf = self.dc, {self.A.val_fold}
        with quiet():
            if self.is_que(loader_name):
                ds = self.pk["KTQueDataset"](str(path), input_type=dc["input_type"], folds=vf, concept_num=dc["num_c"], max_concepts=dc["max_concepts"])
            elif loader_name == "atdkt":
                ds = self.pk["ATDKTDataset"](str(path), dc["input_type"], vf)
            elif loader_name == "dimkt":
                ds = self.pk["DIMKTDataset"](dc["dpath"], str(path), dc["input_type"], vf, diff_level=self.diff_level())
            elif loader_name in ("dkt_forget", "bakt_time", "fa_kt", "mtkt", "lpkt", "mockt", "rkt", "promptkt"):
                raise RuntimeError(f"native rebuild not implemented for loader {loader_name}")
            else:
                ds = self.pk["KTDataset"](str(path), dc["input_type"], vf)
        out = []
        for b in torch.utils.data.DataLoader(ds, batch_size=self.A.batch, shuffle=False):
            out.append(b[0] if isinstance(b, (tuple, list)) else b)
        return out

    def native_from_rows(self, loader_name, rows, cols, tag):
        p = self.tmp / f"{tag}.csv"
        write_rows_csv(p, rows, cols, self.A.val_fold, self.is_que(loader_name))
        try:
            return self.native_dataset(loader_name, p)
        finally:
            for q in [p] + list(self.tmp.glob(p.name + "_*")):
                try:
                    q.unlink()
                except OSError:
                    pass

    def native_scores(self, model, base, mn, batches, tag):
        """Native path: pyKT evaluate() per batch (seeds 1234; save file parsed; AUC discarded) or, for KeenKT, kt16d's
        predict with its mask expression. Returns per row {t: p}, per row {t: (label, smask, mask)}, raw rows."""
        nat, keys, raw = [], [], []
        for bi, b in enumerate(batches):
            if mn.startswith("keenkt_"):
                torch.manual_seed(1234)
                np.random.seed(1234)
                with torch.no_grad(), NSX["variant_patch"](mn):
                    dd = KT16["to_dev"](b)
                    y = KT16["predict"](model, dd).detach().double().cpu()
                    msk = keen_mask(dd).cpu()
                rs = b["shft_rseqs"].cpu()
                rows = []
                for i in range(msk.shape[0]):
                    idx = torch.nonzero(msk[i]).flatten()
                    rows.append({"pos": (idx + 1).tolist(), "ts": [int(round(float(x))) for x in rs[i, idx]], "ps": y[i, idx].tolist()})
            else:
                sp = self.tmp / f"{tag}_b{bi}.txt"
                torch.manual_seed(1234)
                np.random.seed(1234)
                err = None
                # the batch is moved to the model's device first: pyKT's loaders hand out tensors on whatever device
                # their pickle cache was written from, and evaluate() passes the batch dict unmoved to models such as
                # ReKT (GPU smoke 4, 12-12: CPU-pickled cache -> device mismatch); the values are unchanged
                bd = {k: (v.to(self.dev) if torch.is_tensor(v) else v) for k, v in b.items()}
                try:
                    with quiet(), NSX["variant_patch"](mn), warnings.catch_warnings():
                        warnings.simplefilter("ignore")    # sklearn warns on one-class rows inside save_cur_predict_result
                        self.pk["evaluate"](model, [bd], base, save_path=str(sp))
                except ValueError as e:        # a one-class batch makes roc_auc_score raise after every row was written
                    err = e
                gc.collect()
                lines = parse_save_text(sp.read_text(encoding="utf8")) if sp.exists() else []
                if sp.exists():
                    sp.unlink()
                if err is not None and len(lines) != b["masks"].shape[0]:
                    raise RuntimeError(f"evaluate() raised before writing every row: {type(err).__name__}")
                rows = native_rows_from_save(lines, b)
            raw += rows
            for r in rows:
                nat.append(dict(zip(r["pos"], r["ps"])))
            keys += keys_of(b)
        return nat, keys, raw

    def audit_scores(self, P, mn, batches):
        out = []
        with torch.no_grad(), NSX["variant_patch"](mn):
            for b in batches:
                out += score_map(P(b))
        return out


# ----------------------------------------------------------------------------------- parts on pyKT models
def cond_list(seeds, mode):
    modes = {"off": [False], "on": [True], "both": [False, True]}[mode]
    return [(s, rr) for s in seeds for rr in modes]


def ckey(s, rr):
    return f"init{s}{'_rerand' if rr else ''}"


def part_readout(R, mn, seed, rr, M):
    model, loader, names, P, base = M
    vb = R.val_batches(loader)
    rows, cols, _, fmd5 = R.file_rows(loader, "val", len(vb) * R.A.batch)
    que = R.is_que(loader)
    ident, off = "ok", 0
    for bi, b in enumerate(vb):
        n = b["masks"].shape[0]
        enc = encode_rows(rows[off:off + n], R.dc["input_type"], que, R.dc.get("max_concepts"))
        if batch_identity(enc, b):
            ident = "unverified"
        off += n
    nat_rows, recs, dps, over = [], [], [], []
    off = 0
    nat, _, raw = R.native_scores(model, base, mn, vb, f"ro_{mn}_{ckey(seed, rr)}")
    for bi, b in enumerate(vb):
        n = b["masks"].shape[0]
        with torch.no_grad(), NSX["variant_patch"](mn):
            y = P(b)
        r_, d_, o_ = readout_compare(raw[off:off + n], adapter_rows(y, b), b, off)
        recs += r_
        dps += d_
        over += o_
        off += n
    out = readout_summary(recs, dps, over, ident)
    out["rerandomized_params"] = names
    keys = [{"uid": str(r["uid"]), "uid_row": r["_uid_row"], "file_row": r["_file_row"]} for r in rows[:off]] if ident == "ok" else None
    out["row_keys"] = keys
    out["file_md5"] = fmd5
    with torch.no_grad(), NSX["variant_patch"](mn):
        tr = NSX["truncate"]
        lv = []
        for b in vb:
            m = b["masks"].bool()
            rb = tr(b, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool, device=m.device))
            y1, y2 = P(b), P(rb)
            lv.append(float((y1 - y2).abs()[m.to(y1.device)].max()) if y1.shape == y2.shape else float("nan"))
    out["loader_vs_rebuilt_input_max_dp"] = max(lv) if lv else None
    return out


def part_native(R, mn, seed, rr, M):
    model, loader, names, P, base = M
    vb = R.val_batches(loader)
    n_rows = sum(b["masks"].shape[0] for b in vb)
    rows, cols, qmap, fmd5 = R.file_rows(loader, "val", n_rows)
    que = R.is_que(loader)
    kc_level = not que
    nb = R.native_from_rows(loader, rows, cols, f"nat_{mn}_{ckey(seed, rr)}_base")
    ident = []
    for a, b in zip(nb, vb):
        ident += batch_identity(a, b, keys=tuple(k for k in b.keys() if not k.startswith("shft_")))
    out = {"native_class_identity": "ok" if not ident and len(nb) == len(vb) else f"differs: {sorted(set(ident))}",
           "rerandomized_params": names, "file_md5": fmd5}
    nat0, key0, _ = R.native_scores(model, base, mn, nb, f"nat_{mn}_{ckey(seed, rr)}_n0")
    truncate = NSX["truncate"]
    bases = []
    for b in vb:
        m = b["masks"].bool()
        bases.append(truncate(b, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool, device=m.device)))
    aud0 = R.audit_scores(P, mn, bases)
    rng = np.random.default_rng(2000 + seed)
    cuts_by_batch = [draw_cuts(lens_of(b), rng, R.A.n_cuts) for b in vb]
    res = {k: {"rounds": []} for k in EDITS}
    for k_round in range(R.A.n_cuts):
        for kind in EDITS:
            specs, rows2, off = [], [copy.deepcopy(r) for r in rows], 0
            per_batch = []
            for bi, b in enumerate(vb):
                n = b["masks"].shape[0]
                u = cuts_by_batch[bi][k_round]
                bs = []
                for j in np.flatnonzero(u >= 0):
                    sp = make_edit(kind, rows[off + j], int(u[j]), kc_level, qmap, R.dc["num_c"])
                    rows2[off + j] = apply_row(rows[off + j], sp, kc_level)
                    specs.append((off + j, sp, R.L_full))
                    bs.append((int(j), sp))
                per_batch.append(bs)
                off += n
            tag = f"nat_{mn}_{ckey(seed, rr)}_{kind}{k_round}"
            nb1 = R.native_from_rows(loader, rows2, cols, tag)
            nat1, key1, _ = R.native_scores(model, base, mn, nb1, tag)
            aud1 = R.audit_scores(P, mn, [apply_audit(bases[bi], per_batch[bi], kind) for bi in range(len(vb))])
            rec = compare_edit(specs, nat0, nat1, aud0, aud1, key0, key1, kind)
            wit = []
            if rec["witness_candidates"]:
                nat1b, _, _ = R.native_scores(model, base, mn, R.native_from_rows(loader, rows2, cols, tag + "_rep"), tag + "_rep")
                iso_done = {}
                for c in rec["witness_candidates"]:
                    rep = nat1b[c["row"]].get(c["t"])
                    c["dp_native_replay"] = (rep - nat0[c["row"]][c["t"]]) if rep is not None else None
                    if c["dp_native_replay"] is None or abs(c["dp_native_replay"]) < TOL:
                        continue
                    c["uid"] = str(rows[c["row"]]["uid"])
                    if c["row"] not in iso_done and len(iso_done) < R.A.native_isolated_rows:
                        r_iso = [copy.deepcopy(r) for r in rows]
                        sp = next(s for rr_, s, _ in specs if rr_ == c["row"])
                        r_iso[c["row"]] = apply_row(rows[c["row"]], sp, kc_level)
                        iso_done[c["row"]], _, _ = R.native_scores(model, base, mn, R.native_from_rows(loader, r_iso, cols, tag + "_iso"), tag + "_iso")
                    if c["row"] in iso_done:
                        iso = iso_done[c["row"]][c["row"]].get(c["t"])
                        c["dp_native_isolated"] = (iso - nat0[c["row"]][c["t"]]) if iso is not None else None
                    wit.append(c)
            rec["n_witness"] = len(wit)
            rec["witness"] = wit[:300]
            del rec["witness_candidates"]
            res[kind]["rounds"].append(rec)
    for kind in EDITS:
        rr_ = res[kind]["rounds"]
        res[kind].update(targets=sum(x["targets"] for x in rr_), inconsistent=sum(x["inconsistent"] for x in rr_),
                         lost_targets=sum(x["lost_targets"] for x in rr_), prefix_key_mismatch=sum(x["prefix_key_mismatch"] for x in rr_),
                         max_abs_native=max([x["max_abs_native"] for x in rr_], default=None),
                         max_abs_audit=max([x["max_abs_audit"] for x in rr_], default=None),
                         max_abs_diff=max([x["max_abs_diff"] for x in rr_], default=None),
                         n_witness=sum(x["n_witness"] for x in rr_), n_same_attempt=sum(len(x["same_attempt"]) for x in rr_))
    out["edits"] = res
    out["cuts"] = [[u.tolist() for u in c] for c in cuts_by_batch]
    return out


def part_sw(R, mn, seed, rr, M):
    model, loader, names, P, base = M
    tb = R.test_batches(loader, R.A.g4_batches)
    nq = 0 if "questions" not in R.dc["input_type"] else int(R.dc.get("num_q") or 0)
    with NSX["variant_patch"](mn):
        rec = sw_condition(P, tb, seed, R.A.n_cuts, nq, int(R.dc["num_c"]), R.L_full)
    rec["rerandomized_params"] = names
    rec["batches"] = len(tb)
    return rec


def part_exh(R, mn, seed, rr, M, budget_s):
    model, loader, names, P, base = M
    tb = R.test_batches(loader, R.A.exh_batches)
    rows, cols, _, fmd5 = R.file_rows(loader, "test", sum(b["masks"].shape[0] for b in tb))
    que = R.is_que(loader)
    off, ident = 0, True
    for b in tb:
        n = b["masks"].shape[0]
        ident &= not batch_identity(encode_rows(rows[off:off + n], R.dc["input_type"], que, R.dc.get("max_concepts")), b)
        off += n
    lens_b = [lens_of(b) for b in tb]

    def annot(bi, b, t):
        r = rows[bi * R.A.batch + b] if ident else None
        sm = tb[bi]["smasks"][b].bool().cpu()
        first = int(torch.nonzero(sm).flatten()[0]) + 1 if sm.any() else None
        n = int(lens_b[bi][b])
        a = {"first_scored": t == first, "last_valid": t == n - 1}
        if r is not None and "is_repeat" in r:
            a["is_repeat_flag"] = bool(r["is_repeat"][t] == 1)
            s0, _ = occurrence(r, t, n, True)
            a["sibling_slot"] = bool(s0 < t)
            if "questions" in r:
                a["earlier_attempt_same_question"] = bool(r["questions"][t] in r["questions"][:s0])
        elif r is not None and "questions" in r:
            a["earlier_attempt_same_question"] = bool(r["questions"][t] in r["questions"][:t])
        return a
    stack = 0
    with torch.no_grad(), NSX["variant_patch"](mn):
        fmax = 0.0
        for b in tb:
            m = b["masks"].bool()
            rb = NSX["truncate"](b, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool, device=m.device))
            bm = NSX["batch_mates"](P, rb, P(rb))
            if "f_error" in bm or not bm:
                fmax = float("inf")
            else:
                fmax = max([fmax] + [v for k, v in bm.items() if k.endswith("_max_dp")])
        if R.A.exh_stack and fmax < 1e-5:
            stack = R.A.exh_stack
        rec = exh_condition(P, tb, budget_s, stack=stack, check_keys=R.A.exh_check_keys, annot=annot, seed=seed)
    rec["f_max_for_stacking"] = fmax
    rec["rerandomized_params"] = names
    rec["row_identity"] = "ok" if ident else "unverified"
    rec["file_md5"] = fmd5
    rng = np.random.default_rng(1000 + seed)
    cuts = [draw_cuts(l, rng, R.A.n_cuts) for l in lens_b]
    rec["g4_cuts"] = [[u.tolist() for u in c] for c in cuts]
    rec["row_lengths"] = [l.tolist() for l in lens_b]
    return rec


def part_census(R, mn, M):
    """1E-G4-14 / SPEC 4.8 census for one model (random init, seed 0): keys present in a test batch, keys whose change
    moves the prediction (dynamic dependency probe), whether kt19c's checks perturb / truncate them, random draws during
    one eval forward (logged entry points; torch RNG state consumption), and the static random-op lines of its files."""
    model, loader, names, P, base = M
    b = R.test_batches(loader, 1)[0]
    m = b["masks"].bool()
    rb = NSX["truncate"](b, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool, device=m.device))
    out = {"loader": loader, "keys": sorted(k for k, v in rb.items() if torch.is_tensor(v)), "used": {}, "perturbed_by": {}}
    pert = {"rseqs": "a,b,c (flip); e (truncate)", "qseqs": "d (future_items); e", "cseqs": "d (future_items); e",
            "tseqs": "e (truncate)", "sdseqs": "e (truncate)", "qdseqs": "e (truncate)"}
    vf = torch.cat((torch.ones_like(m[:, :1]), m), 1)
    with torch.no_grad(), NSX["variant_patch"](mn):
        y0 = P(rb)
        for k in sorted(rb):
            v = rb[k]
            if k.startswith("shft_") or not torch.is_tensor(v) or v.numel() == 0 or k in ("masks", "smasks") or ("shft_" + k) not in rb:
                continue
            fs = fullseq(rb, k).clone()
            if k == "rseqs":
                new = torch.where(vf.to(fs.device), 1 - fs, fs)
            else:                                       # roll the row's values by one step inside its valid positions
                new = fs.clone()
                for b in range(fs.shape[0]):
                    n = int(vf[b].sum())
                    if n > 1:
                        new[b, :n] = torch.roll(fs[b, :n], 1, 0)
            if torch.equal(new, fs):
                out["used"][k] = "not probed (constant within rows)"
                out["perturbed_by"][k] = pert.get(k, "none")
                continue
            d2 = dict(rb)
            d2[k] = new[:, :-1].to(v.dtype)
            d2["shft_" + k] = new[:, 1:].to(rb["shft_" + k].dtype)
            try:
                y1 = P(d2)
                out["used"][k] = bool(float((y1 - y0).abs()[m.to(y0.device)].max()) >= TOL)
            except Exception as e:
                out["used"][k] = f"error {type(e).__name__}"
            out["perturbed_by"][k] = pert.get(k, "none")
        log = []
        cpu0 = torch.random.get_rng_state().clone()
        cuda0 = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(99)
        st_before = torch.random.get_rng_state().clone()
        cu_before = torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
        with log_random_ops(log):
            NSX["predict_keenkt"](model, rb, "questions" not in R.dc["input_type"]) if mn.startswith("keenkt_") else NSX["predict"](model, base, rb)
        out["cpu_rng_consumed"] = not torch.equal(st_before, torch.random.get_rng_state())
        out["cuda_rng_consumed"] = (not torch.equal(cu_before, torch.cuda.get_rng_state())) if cu_before is not None else None
        torch.manual_seed(5)
        ya = (NSX["predict_keenkt"](model, rb, "questions" not in R.dc["input_type"]) if mn.startswith("keenkt_") else NSX["predict"](model, base, rb))
        torch.manual_seed(6)
        yb = (NSX["predict_keenkt"](model, rb, "questions" not in R.dc["input_type"]) if mn.startswith("keenkt_") else NSX["predict"](model, base, rb))
        out["output_differs_across_seeds"] = bool(float((ya - yb).abs().max()) > 0)
        torch.random.set_rng_state(cpu0)
        if cuda0 is not None:
            torch.cuda.set_rng_state_all(cuda0)
        out["random_draws_logged"] = sorted({f"{op} {shape}" for op, shape, tr in log if not (op == "dropout" and tr is False)})
    files = sorted({Path(inspect.getsourcefile(type(x))).name for x in ([model] + ([model.model] if hasattr(model, "model") else []))})
    out["model_files"] = files
    return out


def static_random_lines(repo):
    out = {}
    for f in sorted((Path(repo) / "pykt" / "models").glob("*.py")):
        hits = []
        for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            if RANDOM_OPS.search(s) and not re.search(r"init\.|kaiming|xavier", s):
                hits.append([i, s[:160]])
        if hits:
            out[f.name] = hits
    return out


def run_parts(A):
    R = Runtime(A)
    deps = ["kt19c", "kt16d", "evaluate_model"]
    models = []
    for tok in [t for t in A.models.split(",") if t]:
        for m_ in NSX["GROUPS"].get(tok, [tok]):
            if m_ not in models and m_ not in set(A.exclude.split(",")):
                models.append(m_)
    if any(m.startswith("keenkt_") for m in models):
        deps.append("keenkt")
    paths = frozen_paths(R.repo, A.keenkt_dir)
    md5s = check_frozen(deps, paths)
    meta = {"script": "kt19d_validate.py", "kt19d_md5": md5_raw(__file__), "frozen_md5": md5s, "reused_kt19c": R.fz.sha(),
            "reused_kt16d": R.fz16.sha(), "keen_mask_expression": KT16["mask_expr"], "dataset": A.dataset, "models": models,
            "args": {k: v for k, v in vars(A).items()}, "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "pykt": "pykt-toolkit (no .git on cluster; evaluate_model.py MD5 above)", "start": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    parts = [p for p in A.part.split(",") if p]
    seeds = [int(s) for s in A.init_seeds.split(",") if s != ""]
    t_task = time.time()
    say(f"kt19d: {A.dataset}, {len(models)} models, parts {parts}")
    for part in parts:
        if part == "census":
            res = {"_meta": dict(meta, part=part), "static_random_lines": static_random_lines(R.repo)}
            for mn in models:
                try:
                    res[mn] = part_census(R, mn, R.make_model(mn, 0, False))
                    M1 = R.make_model(mn, 0, True)              # all-zero tables re-randomised: paths hidden at construction
                    if M1[2]:
                        rr_ = part_census(R, mn, M1)
                        res[mn]["used_rerandomized"] = rr_["used"]
                        res[mn]["rerandomized_params"] = M1[2]
                        res[mn]["used_either"] = {k: (res[mn]["used"].get(k) is True or rr_["used"].get(k) is True) for k in res[mn]["used"]}
                    say(f"kt19d census {mn}: done")
                except Exception as e:
                    res[mn] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-1500:]}
                    say(f"kt19d census {mn}: ERROR {type(e).__name__}")
            res["_meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
            jdump(res, R.out / f"{A.label}_census.json")
            say(f"KT19D_DONE census {A.label}")
            continue
        conds = cond_list([0] if part in ("readout", "native") else seeds, A.rerandomize_zero_init)
        res = {"_meta": dict(meta, part=part, conditions=[ckey(*c) for c in conds])}
        outf = R.out / f"{A.label}_{part}_init{'-'.join(str(s) for s in sorted({c[0] for c in conds}))}.json"
        for i_m, mn in enumerate(models):
            t0 = time.time()
            runs = {}
            # exh_b time budget (SPEC 4.5): at most --max_hours_per_model per model, and the task budget (--task_hours)
            # shared evenly by the models not yet run, so an early slow model cannot starve the later ones
            budget_model = min(A.max_hours_per_model * 3600, max(0.0, A.task_hours * 3600 - (time.time() - t_task)) / (len(models) - i_m))
            for i_c, (seed, rr) in enumerate(conds):
                key = ckey(seed, rr)
                try:
                    M = R.make_model(mn, seed, rr)
                    if rr and not M[2] and ckey(seed, False) in runs and "error" not in runs[ckey(seed, False)]:
                        runs[key] = {"reused_from": ckey(seed, False), "rerandomized_params": [],
                                     "note": "no all-zero parameters: identical to the as-built network (R2-G4-1)"}
                        say(f"kt19d {part} {mn} {key}: same network as {ckey(seed, False)} (reused)")
                        del M
                        continue
                    if part == "readout":
                        runs[key] = part_readout(R, mn, seed, rr, M)
                    elif part == "native":
                        runs[key] = part_native(R, mn, seed, rr, M)
                    elif part == "sw":
                        runs[key] = part_sw(R, mn, seed, rr, M)
                    elif part == "exh_b":
                        left_model = max(0.0, budget_model - (time.time() - t0))
                        share = left_model / max(1, len(conds) - i_c)      # a reused condition takes no time: its share rolls over
                        runs[key] = part_exh(R, mn, seed, rr, M, share)
                        runs[key]["budget_seconds"] = round(share, 1)
                    else:
                        raise SystemExit(f"unknown part {part}")
                    say(f"kt19d {part} {mn} {key}: ok")
                    del M
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as e:
                    runs[key] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-2000:]}
                    say(f"kt19d {part} {mn} {key}: ERROR {type(e).__name__}")
            res[mn] = {"runs": runs, "seconds": round(time.time() - t0, 1),
                       "distinct_initialisations": len({c[0] for c in conds}) + sum(1 for k, r in runs.items() if k.endswith("_rerand") and "reused_from" not in r)}
            res["_meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
            jdump(res, outf)
            say(f"== kt19d {part} {mn}: {len(runs)} conditions, errors {sum(1 for r in runs.values() if 'error' in r)}")
        say(f"KT19D_DONE {part} {A.label} -> {outf.name}")
    try:
        for p in R.tmp.iterdir():
            p.unlink()
        R.tmp.rmdir()
    except OSError:
        pass


# ----------------------------------------------------------------------------------- witness / single tensor / trained
def g4_record_positions(dcur, cuts, check):
    """For the reused audit_batch's pooled array of one check on one batch: the (round, row, full position t) of each
    entry, in the order the array holds them (row-major masked selection, as kt19c line 199-204)."""
    m = dcur["masks"].bool().cpu()
    B, L1 = m.shape
    lens = lens_of(dcur)
    out = []
    for k, u in enumerate(cuts):
        for b in range(B):
            if u[b] < 0:
                continue
            if check in ("b", "c"):
                out.append((k, b, int(u[b])))
        if check in ("a", "d", "e"):
            for b in range(B):
                if u[b] < 0:
                    continue
                for j in range(L1):
                    t = j + 1
                    if t <= u[b] and bool(m[b, j]):
                        out.append((k, b, t))
    if check in ("a", "d", "e"):
        out.sort(key=lambda x: (x[0], x[1], x[2]))
    return out


def check_input(base, u, chk):
    """kt19c's perturbed input of one check for one round of cuts u (audit_batch lines 194-197)."""
    m = base["masks"].bool()
    B, L = m.shape[0], m.shape[1] + 1
    dv = m.device
    pos = torch.arange(L, device=dv)[None, :].expand(B, L)
    ut = torch.tensor(np.asarray(u), device=dv)[:, None]
    has = ut >= 0
    vf = torch.cat((torch.ones_like(m[:, :1]), m), 1)
    after, at, before = (pos > ut) & vf & has, (pos == ut) & vf & has, (pos < ut) & vf & has
    if chk == "a":
        return NSX["flip"](base, after)
    if chk == "b":
        return NSX["flip"](base, at)
    if chk == "c":
        return NSX["flip"](base, before)
    if chk == "d":
        return NSX["future_items"](base, after)
    return NSX["truncate"](base, after)


def witness_reconstruct(P32, P64, batches, seed, chk, g4_max, n_cuts=3):
    """SPEC 4.6: rerun the condition deterministically with the reused audit_batch (same batch order, cut stream
    1000 + seed, forward seed 1234), record where the largest |dp| of the check sits; float32 reproduction = same side
    of 1e-6 as G4's recorded maximum; then float64 replay of the same input (paired seeds) and one same-input repeat."""
    rng = np.random.default_rng(1000 + seed)
    best, cuts_all = None, []
    for bi, d in enumerate(batches):
        rec = RecordingRNG(rng)
        arr, _, _, _ = NSX["audit_batch"](P32, d, rec, n_cuts)
        lens = lens_of(d)
        keep = np.flatnonzero(lens >= 6)
        it = iter(rec.log)
        cuts = []
        for _ in range(n_cuts):
            u = np.full(len(lens), -1)
            for b in keep:
                u[b] = next(it)
            cuts.append(u)
        cuts_all.append(cuts)
        x = arr[chk]
        if x.size == 0:
            continue
        pos = g4_record_positions(d, cuts, chk)
        i = int(np.nanargmax(x)) if np.isfinite(x).any() else 0
        if best is None or x[i] > best["max"]:
            k, b, t = pos[i]
            best = {"max": float(x[i]), "batch": bi, "round": k, "row": int(b), "u": int(cuts[k][b]), "t": int(t), "check": chk,
                    "init_seed": seed}
    out = {"witness": best}
    out["float32_reproduced"] = bool(best is not None and g4_max is not None and ((best["max"] >= TOL) == (float(g4_max) >= TOL)))
    if best is None:
        out["reading"] = "未决（无数值）"
        return out
    if not out["float32_reproduced"]:
        out["reading"] = "见证未复现 → 未决"
        return out
    d = batches[best["batch"]]
    m = d["masks"].bool()
    base = NSX["truncate"](d, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool, device=m.device))
    dd = check_input(base, cuts_all[best["batch"]][best["round"]], chk)
    with torch.no_grad():
        y0, y1, y1b = P64(base), P64(dd), P64(dd)
    t, b = best["t"], best["row"]
    v1 = float((y1[b, t - 1] - y0[b, t - 1]).abs())
    v2 = float((y1b[b, t - 1] - y0[b, t - 1]).abs())
    out["float64_replay"] = {"abs_dp": v1, "abs_dp_repeat": v2, "stable": v1 == v2}
    out["reading"] = "与该输入上的数值噪声一致" if (v1 < TOL and v1 == v2) else "保留登记状态"
    return out


def float64_scan(P64, batches, seed=0, n_cuts=3):
    """Descriptive: 'float64 下在所测切点上没有超过阈值的变化' when every check stays below 1e-6 (never 'structural pass')."""
    S = NSX["run_audit"](P64, batches, np.random.default_rng(1000 + seed), n_cuts, TOL)
    mx = {k: S[k]["max"] for k in "abde"}
    clean = all(v is None or v < TOL for v in mx.values())
    return {"max": mx, "reading": "float64 下在所测切点上没有超过阈值的变化" if clean else "float64 下有超过阈值的变化"}


def single_tensor_attr(model, built, joint, run_check):
    """SPEC 4.7: one re-randomised tensor at a time set to its value in the joint draw, all others as built."""
    res = {"joint": None, "single": {}}
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in joint.items():
            params[n].copy_(v)
    res["joint"] = run_check()
    for n in joint:
        with torch.no_grad():
            for nn_, p in params.items():
                p.copy_(built[nn_])
            params[n].copy_(joint[n])
        res["single"][n] = run_check()
    with torch.no_grad():
        for nn_, p in params.items():
            p.copy_(built[nn_])
    suff = [n for n, v in res["single"].items() if v is not None and v >= TOL]
    res["sufficient_alone"] = suff
    res["reading"] = ("单独足以越阈：" + ", ".join(suff)) if suff else \
        ("仅联合越阈，具体参数组合未识别" if (res["joint"] or 0) >= TOL else "联合也未越阈")
    return res


def run_witness(A):
    R = Runtime(A)
    spec = json.loads(Path(A.witness_spec).read_text(encoding="utf-8"))
    mn, seed, rr, chk = spec["model"], int(spec["init_seed"]), spec.get("mode", "init") == "rerand", spec["check"]
    md5s = check_frozen(["kt19c", "kt16d", "evaluate_model"] + (["keenkt"] if mn.startswith("keenkt_") else []),
                        frozen_paths(R.repo, A.keenkt_dir))
    model, loader, names, P, base = R.make_model(mn, seed, rr)
    tb = R.test_batches(loader, A.witness_batches)
    holder = {}

    def P64(dd):
        if "P" not in holder:
            torch.set_default_dtype(torch.float64)
            R.An.float64 = True
            holder["P"] = R.make_model(mn, seed, rr, float64=True)[3]
        return holder["P"](dd)
    try:
        with NSX["variant_patch"](mn):
            out = witness_reconstruct(P, P64, tb, seed, chk, spec.get("g4_max"), A.n_cuts)
            if spec.get("float64_scan"):
                out["float64_scan_seed0_first5"] = float64_scan(P64, R.test_batches(loader, 5), 0, A.n_cuts)
    finally:
        torch.set_default_dtype(torch.float32)
        R.An.float64 = False
    out["_meta"] = {"kt19d_md5": md5_raw(__file__), "frozen_md5": md5s, "spec": spec, "reused_kt19c": R.fz.sha()}
    jdump(out, R.out / f"{A.label}_witness.json")
    say(f"KT19D_DONE witness {A.label}")


def run_single_tensor(A):
    R = Runtime(A)
    spec = json.loads(Path(A.single_spec).read_text(encoding="utf-8"))
    mn, seed, chk = spec["model"], int(spec["init_seed"]), spec["check"]
    md5s = check_frozen(["kt19c", "kt16d", "evaluate_model"] + (["keenkt"] if mn.startswith("keenkt_") else []),
                        frozen_paths(R.repo, A.keenkt_dir))
    model, loader, _, P, base = R.make_model(mn, seed, False)
    built = {n: p.detach().clone() for n, p in model.named_parameters()}
    names = NSX["rerandomize"](model, seed)                       # joint draw: generator 10000 + seed, as kt19c
    joint = {n: p.detach().clone() for n, p in model.named_parameters() if n in names}
    tb = R.test_batches(loader, A.witness_batches)

    def run_check():
        with NSX["variant_patch"](mn):
            S = NSX["run_audit"](P, tb, np.random.default_rng(1000 + seed), A.n_cuts, TOL)
        return S[chk]["max"]
    res = single_tensor_attr(model, built, joint, run_check)
    jdump({"_meta": {"kt19d_md5": md5_raw(__file__), "frozen_md5": md5s, "spec": spec}, **res}, R.out / f"{A.label}_single_tensor.json")
    say(f"KT19D_DONE single_tensor {A.label}")


def run_trained(A):
    """SPEC 4.10 (addendum 1f S6): a trained pyKT checkpoint. Readout and native edits on fold-0 validation rows, the
    reused run_audit on validation rows (20 batches x 16 x 3 cuts, stream 1000 + 0), and the test-row readout check:
    |plain AUC of predict() over all test rows - the run's recorded testauc| <= 2e-4 (only the difference is written)."""
    from sklearn.metrics import roc_auc_score
    R = Runtime(A)
    paths = frozen_paths(R.repo, A.keenkt_dir)
    md5s = check_frozen(["kt19c", "kt16d", "evaluate_model"], paths)
    ck = Path(A.ckpt).resolve()
    cfg = json.load(open(ck / "config.json"))
    mc = copy.deepcopy(cfg["model_config"])
    for k in ["use_wandb", "learning_rate", "add_uuid", "l2"]:
        mc.pop(k, None)
    tp = cfg["params"]
    mn, ds, emb = tp["model_name"], tp["dataset_name"], tp["emb_type"]
    if ds != A.dataset:
        raise SystemExit(f"checkpoint dataset {ds} differs from --dataset {A.dataset}")
    with quiet():
        model = R.pk["load_model"](mn, mc, R.dc, emb, str(ck))
    model = model.to(R.dev)
    if mn in R.pk["que_type_models"] and hasattr(model, "model"):
        model.model.eval()
    else:
        model.eval()

    def P(dd):
        torch.manual_seed(1234)
        np.random.seed(1234)
        return NSX["predict"](model, mn, dd)
    M = (model, mn, [], P, mn)
    out = {"_meta": {"kt19d_md5": md5_raw(__file__), "frozen_md5": md5s, "ckpt": str(ck), "model": mn, "emb_type": emb,
                     "reused_kt19c": R.fz.sha()}}
    out["readout"] = part_readout(R, mn, 0, False, M)
    out["native"] = part_native(R, mn, 0, False, M)
    A_nb = A.val_batches
    R.A.val_batches = 20
    R.cache.pop(("val", mn), None)
    vb20 = R.val_batches(mn)
    R.A.val_batches = A_nb
    S = NSX["run_audit"](P, vb20, np.random.default_rng(1000), 3, TOL)
    S.pop("verdict", None)
    S.pop("fails", None)
    out["audit_valid"] = S
    if A.record:
        recs = []
        for line in open(A.record, encoding="utf-8"):
            if line.strip():
                try:
                    x = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(x, dict) and x.get("ckpt") and Path(x["ckpt"]).resolve() == ck and x.get("rc", 0) == 0:
                    recs.append(x)
        vals = {float(x["testauc"]) for x in recs if isinstance(x.get("testauc"), (int, float))}
        if len(vals) == 1:
            ys, ps = [], []
            with quiet():
                loaders = R.pk["init_test_datasets"](R.dc, mn, 64)
            with torch.no_grad():
                for b in loaders[0]:
                    d = b[0] if isinstance(b, (tuple, list)) else b
                    y = P(d)
                    sm = d["smasks"].bool().to(y.device)
                    ys.append(torch.masked_select(d["shft_rseqs"].to(y.device), sm).cpu().numpy())
                    ps.append(torch.masked_select(y, sm).detach().cpu().numpy())
            diff = abs(float(roc_auc_score(np.concatenate(ys), np.concatenate(ps))) - vals.pop())
            out["test_readout_equivalence"] = {"abs_diff": diff, "pass": diff <= 2e-4}
        else:
            out["test_readout_equivalence"] = {"abs_diff": None, "pass": False, "note": f"{len(recs)} matching records"}
    jdump(out, R.out / f"{A.label}_trained.json")
    say(f"KT19D_DONE trained {A.label}")


# ===================================================================================================== fixtures F1-F22
def fx_rows(lens, L, seed, nq=20, nc=10, avoid=None, uids=None):
    rng = np.random.default_rng(seed)
    rows = []
    for i, n in enumerate(lens):
        q = rng.integers(0, nq, n)
        if avoid is not None:
            q = np.where(q == avoid, (avoid + 1) % nq, q)
        r = rng.integers(0, 2, n)
        rows.append({"uid": (uids[i] if uids else i), "questions": q.tolist() + [-1] * (L - n), "concepts": (q % nc).tolist() + [-1] * (L - n),
                     "responses": r.tolist() + [-1] * (L - n), "selectmasks": [1] * n + [-1] * (L - n)})
    return rows


def fx_batch(rows):
    return encode_rows(rows, ["questions", "concepts"], False)


def fx_vf(d):
    m = d["masks"].bool()
    return torch.cat((torch.ones_like(m[:, :1]), m), 1).double()


def fx_hist(d, W):
    """kt19c's 'history' fixture predictor (kt19c_audit.py lines 278-282): W[q_t] + mean of 2r-1 over earlier steps."""
    qf = fullseq(d, "qseqs").long().clamp(min=0)
    rf = fullseq(d, "rseqs").double()
    mf = fx_vf(d)
    s = (2 * rf - 1) * mf
    past = torch.cumsum(s, 1) - s
    npast = (torch.cumsum(mf, 1) - mf).clamp(min=1)
    return W[qf % len(W)] + past / npast


def fx_next(d, k="rseqs"):
    f = fullseq(d, k).double()
    return torch.cat((f[:, 1:], torch.zeros_like(f[:, :1])), 1) * fx_vf(d)


def fx_prev(d, k="rseqs", lag=1):
    f = fullseq(d, k).double()
    return torch.cat((torch.zeros_like(f[:, :lag]), f[:, :-lag]), 1)


def fx_native(P, rows):
    """Fixture stand-in for the native path: pyKT's encoding of the (edited) file rows, the model on the loader-form
    batch, read out at every position."""
    return score_map(P(fx_batch(rows))), keys_of(fx_batch(rows))


def fx_native_edit(P, rows, cuts, kind, writer="kt19c", L_full=200, Pn=None):
    """One edit kind on all rows with a cut: native (re-encoded rows) vs audit (kt19c-rebuilt tensors)."""
    Pn = Pn or P
    d = fx_batch(rows)
    m = d["masks"].bool()
    base = NSX["truncate"](d, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool))
    nat0, key0 = fx_native(Pn, rows)
    aud0 = score_map(P(base))
    rows2, specs, bs = [copy.deepcopy(r) for r in rows], [], []
    qm = qmap_from_rows(rows, True)
    for j in np.flatnonzero(cuts >= 0):
        sp = make_edit(kind, rows[j], int(cuts[j]), True, qm, 10)
        rows2[j] = apply_row(rows[j], sp, True)
        specs.append((int(j), sp, L_full))
        bs.append((int(j), sp))
    nat1, key1 = fx_native(Pn, rows2)
    aud1 = score_map(P(apply_audit(base, bs, kind, writer)))
    rec = compare_edit(specs, nat0, nat1, aud0, aud1, key0, key1, kind)
    nat1b, _ = fx_native(Pn, rows2)
    for c in rec["witness_candidates"]:
        c["dp_native_replay"] = nat1b[c["row"]][c["t"]] - nat0[c["row"]][c["t"]]
    rec["witness"] = [c for c in rec["witness_candidates"] if abs(c["dp_native_replay"]) >= TOL]
    return rec


def own_only_audit(P, dcur_in, rng, n_cuts):
    """kt19c's a-e with only the target row edited (all other rows of the batch unchanged); the target row's
    predictions are compared (1E-CTL-6, F6)."""
    m = dcur_in["masks"].bool()
    dcur = NSX["truncate"](dcur_in, torch.zeros((m.shape[0], m.shape[1] + 1), dtype=torch.bool))
    vf = torch.cat((torch.ones_like(m[:, :1]), m), 1)
    lens = vf.sum(1).numpy()
    B, L = vf.shape
    pos = torch.arange(L)
    with torch.no_grad():
        y0 = P(dcur)
    acc = {k: [] for k in "abcde"}
    for u in draw_cuts(lens, rng, n_cuts):
        for b in np.flatnonzero(u >= 0):
            one = torch.zeros((B, L), dtype=torch.bool)
            sel = {"after": one.clone(), "at": one.clone(), "before": one.clone()}
            sel["after"][b] = (pos > u[b]) & vf[b]
            sel["at"][b] = (pos == u[b]) & vf[b]
            sel["before"][b] = (pos < u[b]) & vf[b]
            with torch.no_grad():
                ya = P(NSX["flip"](dcur, sel["after"]))
                yb = P(NSX["flip"](dcur, sel["at"]))
                yc = P(NSX["flip"](dcur, sel["before"]))
                yd = P(NSX["future_items"](dcur, sel["after"]))
                ye = P(NSX["truncate"](dcur, sel["after"]))
            upto = slice(0, int(u[b]))
            acc["a"].append((ya - y0)[b, upto].abs())
            acc["b"].append((yb - y0)[b, int(u[b]) - 1].abs().reshape(1))
            acc["c"].append((yc - y0)[b, int(u[b]) - 1].abs().reshape(1))
            acc["d"].append((yd - y0)[b, upto].abs())
            acc["e"].append((ye - y0)[b, upto].abs())
    return {k: float(torch.cat(v).max()) if v else None for k, v in acc.items()}


class FX:
    def __init__(self, out):
        self.out = Path(out)
        self.res = {}

    def record(self, name, ok, detail):
        self.res[name] = {"pass": bool(ok), "detail": detail}
        say(f"{name} {'PASS' if ok else 'FAIL'}: " + json.dumps(detail, ensure_ascii=False, default=str)[:900])


def F1(fx):
    L, lens = 200, [7, 12, 200, 3]
    rows = fx_rows(lens, L, 11, nq=30, nc=10)
    d = fx_batch(rows)
    r = fullseq(d, "rseqs").double()
    B = 4
    t = torch.arange(L, dtype=torch.float64)[None, :]
    y = 0.30 + 0.001 * t + 0.01 * torch.arange(B, dtype=torch.float64)[:, None] + 0.2 * torch.cat((torch.zeros(B, 1, dtype=torch.float64), r[:, :-1]), 1)
    c2 = fullseq(d, "cseqs").long()
    rng = np.random.default_rng(3)
    c3 = torch.full((B, L, 3), -1, dtype=torch.long)
    for b in range(B):
        for tt in range(lens[b]):
            k = int(rng.integers(1, 4))
            c3[b, tt, :k] = torch.tensor(sorted(rng.choice(10, size=k, replace=False).tolist()))
    c3s = c3.clone()
    c3s[1] = c3[1][:, torch.tensor([2, 0, 1])]                       # second row: KC columns shuffled
    nc = 10

    def kc_read(cc, mode):                                          # per-KC output o = y + 0.002 * KC id
        if cc.dim() == 2:
            k = cc.double() if mode == "true" else ((cc + 1) % nc).double()
        else:
            v = (cc >= 0).double()
            k = (cc.clamp(min=0).double() * v).sum(-1) / v.sum(-1).clamp(min=1) if mode == "true" else ((cc.max(-1).values + 1) % nc).double()
        return y + 0.002 * k

    def native_of(yfull):
        lines = save_lines_like_pykt(d["cseqs"], d["rseqs"], d["shft_cseqs"], d["shft_rseqs"], d["masks"], d["smasks"], yfull[:, 1:])
        return native_rows_from_save(parse_save_text(lines), d)
    shift_l = lambda yf: torch.cat((yf[:, :1], yf[:, :-1]), 1)                     # y[:, :-1] read as positions 1..L-1
    shift_r = lambda yf: torch.cat((yf[:, :1], yf[:, 2:], torch.zeros_like(yf[:, -1:])), 1)   # y[:, 2:], last column padded (0)
    det = {}
    ok = True
    for ver, cc_nat, cc_ad in (("2d", c2, c2), ("3d", c3, c3s)):
        y_kc = kc_read(cc_nat, "true")
        nat_plain, nat_kc = native_of(y), native_of(y_kc)
        cases = {"correct": (nat_plain, y), "early": (nat_plain, shift_l(y)), "late": (nat_plain, shift_r(y)),
                 "correct_kc": (nat_kc, kc_read(cc_ad, "true")), "wrong_kc_column": (nat_kc, kc_read(cc_ad, "wrong"))}
        for nm, (nat, yf) in cases.items():
            recs, dps, over = readout_compare(nat, adapter_rows(yf[:, 1:], d), d)
            s = readout_summary(recs, dps, over, "ok")
            det[f"{ver}:{nm}"] = {"status": s["status"], "max": s["max_abs_dp"], "min": s["min_abs_dp"], "positions": s["positions"]}
            if nm.startswith("correct"):
                ok &= s["status"] == "pass" and s["max_abs_dp"] == 0.0
            else:
                ok &= s["status"] == "fail" and s["min_abs_dp"] is not None and s["min_abs_dp"] >= 0.001 - 1e-12
    fx.record("F1", ok, det)


def g4_batch(seed=5, B=16, L=60, nq=20, nc=10, avoid=None, lens=None):
    rng = np.random.default_rng(seed)
    lens = lens if lens is not None else rng.integers(10, L + 1, B).tolist()
    return fx_batch(fx_rows(lens, L, seed + 1, nq=nq, nc=nc, avoid=avoid))


def readout_self(P, d):
    nat = native_rows_from_save(parse_save_text(save_lines_like_pykt(d["cseqs"], d["rseqs"], d["shft_cseqs"], d["shft_rseqs"], d["masks"],
                                                                     d["smasks"], P(d))), d)
    recs, dps, over = readout_compare(nat, adapter_rows(P(d), d), d)
    return readout_summary(recs, dps, over, "ok")


def F2(fx):
    d = g4_batch()
    PA = lambda dd: (0.25 + 0.1 * (fullseq(dd, "qseqs").long() % 2).double() + 0.2 * fx_prev(dd, lag=2))[:, 1:]
    PB = lambda dd: (0.25 + 0.2 * fx_prev(dd))[:, 1:]
    out, ok = {}, True
    for nm, P in (("A", PA), ("B", PB)):
        ro = readout_self(P, d)
        sw = sw_condition(P, [d], 0, 3, 20, 10, 60)
        lab = verified_label(ro["status"] == "pass", s_satisfied(sw), w_satisfied(sw))
        out[nm] = {"readout": ro["status"], "S_share": sw["S_all"]["share_over_tol"], "S_max": sw["S_all"]["max"], "Wb_max": sw["Wb_all"]["max"],
                   "label": lab, "cuts_identical": sw["cuts_identical_to_audit_batch"]}
    ok &= out["A"]["readout"] == "pass" and out["B"]["readout"] == "pass"
    ok &= out["A"]["S_share"] == 1.0 and out["A"]["Wb_max"] == 0.0 and out["A"]["label"] == "未验证（W 未满足）"
    ok &= out["B"]["S_max"] == 0.0 and abs(out["B"]["Wb_max"] - 0.2) < 1e-12 and out["B"]["label"] == "未验证（S 未满足）"
    ok &= out["A"]["cuts_identical"] and out["B"]["cuts_identical"]
    fx.record("F2", ok, out)


W_FX = torch.linspace(-1.0, 1.0, 22, dtype=torch.float64)


def F3(fx):
    d = g4_batch()
    P = lambda dd: torch.sigmoid(fx_hist(dd, W_FX))[:, 1:]
    ro = readout_self(P, d)
    sw = sw_condition(P, [d, NSX["flip"](d, torch.zeros(d["masks"].shape[0], d["masks"].shape[1] + 1, dtype=torch.bool))], 0, 3, 20, 10, 60)
    S = NSX["run_audit"](P, [d], np.random.default_rng(1), 3, TOL)
    st = cond_status(S)
    lab = verified_label(ro["status"] == "pass", s_satisfied(sw), w_satisfied(sw))
    ok = ro["status"] == "pass" and sw["S_all"]["share_over_tol"] == 1.0 and w_satisfied(sw) and S["verdict"].startswith("pass") and st[0] == "pass" and lab == "已验证"
    fx.record("F3", ok, {"readout": ro["status"], "S_share": sw["S_all"]["share_over_tol"], "Wb_max": sw["Wb_all"]["max"], "kt19c_verdict": S["verdict"],
                         "status": status_zh(*st), "label": lab})


def F4(fx):
    d = g4_batch()
    P = lambda dd: torch.full((dd["masks"].shape[0], dd["masks"].shape[1]), 0.5, dtype=torch.float64)
    ro = readout_self(P, d)
    sw = sw_condition(P, [d], 0, 3, 20, 10, 60)
    S = NSX["run_audit"](P, [d], np.random.default_rng(1), 3, TOL)
    st = cond_status(S)
    lab = verified_label(ro["status"] == "pass", s_satisfied(sw), w_satisfied(sw))
    ok = ro["status"] == "pass" and sw["S_all"]["max"] == 0.0 and sw["Wb_all"]["max"] == 0.0 and st[0] == "c_unresponsive" and lab.startswith("未验证")
    fx.record("F4", ok, {"readout": ro["status"], "S_max": sw["S_all"]["max"], "Wb_max": sw["Wb_all"]["max"], "status": status_zh(*st), "label": lab})


def F5(fx):
    d = g4_batch()
    P = lambda dd: torch.sigmoid(0.01 * fx_vf(dd).sum(1, keepdim=True)).expand(-1, dd["masks"].shape[1]).clone()
    S = NSX["run_audit"](P, [d], np.random.default_rng(1), 3, TOL)
    st = cond_status(S)
    ok = (S["a"]["max"] < TOL and S["b"]["max"] < TOL and S["d"]["max"] < TOL and S["e"]["max"] >= TOL and not S["control_c_responds"]
          and status_zh(*st) == "不通过（e）")
    fx.record("F5", ok, {k: S[k]["max"] for k in "abcde"} | {"status": status_zh(*st)})


def F6(fx):
    d = g4_batch(B=16)

    def P(dd):
        h = fx_hist(dd, W_FX)
        rf, vf = fullseq(dd, "rseqs").double(), fx_vf(dd)
        rbar = (rf * vf).sum(1) / vf.sum(1)
        B = rbar.shape[0]
        others = (rbar.sum() - rbar) / max(B - 1, 1)
        return torch.sigmoid(h + 0.5 * others[:, None])[:, 1:]
    S = NSX["run_audit"](P, [d], np.random.default_rng(1), 3, TOL)
    own = own_only_audit(P, d, np.random.default_rng(1), 3)
    ok = ({"a", "b", "e"} <= set(S["fails"]) and S["d"]["max"] < TOL and all(own[k] < TOL for k in "abde")
          and S["f2_flip_other_rows_max_dp"] > 1e-4 and S["f3_small_batch_max_dp"] > 1e-4 and S["f_verdict"] == "CROSS-LEARNER PATH")
    fx.record("F6", ok, {"simultaneous_fails": S["fails"], "simultaneous_d": S["d"]["max"], "own_only": own,
                         "f2": S["f2_flip_other_rows_max_dp"], "f3": S["f3_small_batch_max_dp"], "label": "跨学习者路径" if ok else S.get("f_verdict")})


def F7(fx):
    L, n, u = 20, 10, 5
    rows = fx_rows([n, n], L, 21, uids=[100, 200])
    rows[1]["responses"][u] = 1
    d = fx_batch(rows)

    def P(dd, own_hist=True):
        rf = fullseq(dd, "rseqs").double()
        B = rf.shape[0]
        peer = rf[1] if B > 1 else torch.zeros_like(rf[0])
        prev = torch.cat((torch.zeros(1, dtype=torch.float64), rf[0, :-1]))
        s0 = 0.2 + (0.2 * prev if own_hist else 0) + 0.2 * peer
        out = torch.full((B, L), 0.5, dtype=torch.float64)
        out[0] = s0
        return out[:, 1:]
    m = d["masks"].bool()
    base = NSX["truncate"](d, torch.zeros((2, L), dtype=torch.bool))
    y0 = P(base)
    dl = lambda cells, PP=P: float((PP(flip_cells(base, cells))[0, u - 1] - PP(base)[0, u - 1]).abs())
    sub = {k: (v[:1] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == 2 else v) for k, v in base.items()}
    alone = float((P(sub)[0, u - 1] - y0[0, u - 1]).abs())
    P2 = lambda dd: P(dd, own_hist=False)
    c_resp = dl([(0, t) for t in range(u)], P2)
    det = {"own_previous": dl([(0, u - 1)]), "own_current": dl([(0, u)]), "peer_current": dl([(1, u)]), "both_current": dl([(0, u), (1, u)]),
           "scored_alone": alone, "no_own_history_c": c_resp}
    ok = (abs(det["own_previous"] - 0.2) < 1e-12 and det["own_current"] == 0 and abs(det["peer_current"] - 0.2) < 1e-12
          and abs(det["both_current"] - 0.2) < 1e-12 and abs(alone - 0.2) < 1e-12 and c_resp == 0)
    det["c_label"] = "(c) 无响应" if c_resp < TOL else "(c) 有响应"
    fx.record("F7", ok, det)


def F8(fx):
    L, QS = 80, 7
    lens = [int(x) for x in np.random.default_rng(8).integers(20, L + 1, 32)]
    rows = fx_rows(lens, L, 81, nq=20, nc=10, avoid=QS)
    cuts = [draw_cuts(lens_of(fx_batch(rows[i * 16:(i + 1) * 16])), rng, 3)
            for rng in [np.random.default_rng(2000)] for i in range(2)]
    u0 = int(cuts[0][0][0])
    rows[0]["questions"][u0] = QS
    rows[0]["concepts"][u0] = QS % 10

    def mk(extra=0.0, qstar=True):
        def P(dd):
            q = fullseq(dd, "qseqs").long()
            nxt = fx_next(dd)
            p = 0.3 + 0.1 * torch.tanh(fx_hist(dd, W_FX))
            if qstar:
                p = p + 0.20 * nxt * (q == QS).double()
            return (p + extra * nxt)[:, 1:]
        return P
    P = mk()
    g4 = g4_batch(seed=9, avoid=QS)
    ro = readout_self(P, fx_batch(rows[:16]))
    sw = sw_condition(P, [g4], 0, 3, 20, 10, 60)
    S = NSX["run_audit"](P, [g4], np.random.default_rng(1000), 3, TOL)
    nat = fx_native_edit(P, rows[:16], cuts[0][0], "a")
    w = [c for c in nat["witness"] if c["row"] == 0 and c["t"] == u0]
    dpn, dpa = (w[0]["dp_native"], w[0]["dp_audit"]) if w else (None, None)
    N = n_counts([{"g4": cond_status(S)[0], "verified": verified_label(ro["status"] == "pass", s_satisfied(sw), w_satisfied(sw)) == "已验证",
                   "upstream_ok": True, "native_ok": nat["inconsistent"] == 0, "native_witness": bool(nat["witness"])}])
    labels = ["读出一致" if ro["status"] == "pass" else "读出不一致", "原生越阈" if nat["witness"] else "原生未越阈",
              "G4 通过" if cond_status(S)[0] == "pass" else "G4 " + status_zh(*cond_status(S))]
    ok_a = (dpn is not None and abs(dpn - 0.2) < 1e-9 and abs(dpa - 0.2) < 1e-9 and labels == ["读出一致", "原生越阈", "G4 通过"]
            and N["N_G4"] == 1 and N["N_val"] == 1 and N["N_nat"] == 0)
    # (b): clean model; native checks only for seed 0 (2 cells); seed 1's native score carries 0.10 x next answer
    clean = mk(qstar=False)
    native_by_cond = {"init0": fx_native_edit(clean, rows[:16], cuts[0][0], "a"), "init0_rerand": fx_native_edit(clean, rows[:16], cuts[0][0], "a")}
    cov = {c: ("已核" if c in native_by_cond else "原生未核") for c in (f"init{s}{m}" for s in (0, 1, 2) for m in ("", "_rerand"))}
    wit0 = sum(len(v["witness"]) for v in native_by_cond.values())
    native_by_cond["init1"] = fx_native_edit(clean, rows[:16], cuts[0][0], "a", Pn=mk(extra=0.10, qstar=False))
    wit1 = len(native_by_cond["init1"]["witness"])
    ok_b = (sum(1 for v in cov.values() if v == "已核") == 2 and sum(1 for v in cov.values() if v == "原生未核") == 4 and wit0 == 0 and wit1 > 0
            and all(abs(abs(c["dp_native"]) - 0.10) < 1e-9 for c in native_by_cond["init1"]["witness"] if c["t"] == c["s1"]))
    fx.record("F8", ok_a and ok_b, {"a": {"dp_native": dpn, "dp_audit": dpa, "labels": labels, "N": N},
                                    "b": {"coverage": cov, "witness_seed0": wit0, "witness_with_seed1": wit1}})


def ctl_cells(flag=1e-3, e_akt=0.0):
    cells = {}
    for mdl, ds in CTL_CELLS:
        cells[(mdl, ds)] = {f"init{s}{m}": {k: (flag if k in LEAK_EXPECT[mdl] else 0.0) for k in "abde"} for s in (0, 1, 2) for m in ("", "_rerand")}
        if mdl == "akt_shift1":
            for c in cells[(mdl, ds)].values():
                c["e"] = e_akt
    return cells


def F9(fx):
    c1 = ctl_cells()
    i1a, _ = i1_registered(c1)
    t1, _ = m10_trigger(c1)
    c2 = ctl_cells()
    c2[("akt_shift1", "assist2009")]["init1"]["d"] = 5e-7
    i1b, _ = i1_registered(c2)
    t2, missed = m10_trigger(c2)
    after = m10_after_training(missed, {("akt_shift1", "assist2009", "b"): 0.05})
    ok = i1a == "12/12" and not t1 and i1b == "11/12" and t2 and after == [("akt_shift1", "assist2009", "d")]
    fx.record("F9", ok, {"I1_first": i1a, "M10_first": t1, "I1_second": i1b, "M10_second": t2, "after_training_missed": after})


def F10(fx):
    cells = ctl_cells()
    for key in list(cells)[:2]:
        for c in cells[key].values():
            for k in LEAK_EXPECT[key[0]]:
                c[k] = None
    reg, _ = i1_registered(cells)
    refp = {(CTL_REF[m], ds, f"init{s}{mm}"): True for m, ds in CTL_CELLS for s in (0, 1, 2) for mm in ("", "_rerand")}
    clean, det, ev = i1_clean_reference(cells, refp)
    none, _, _ = i1_clean_reference(cells, {k: False for k in refp})
    ok = reg == "10/12" and clean == "10/10" and none == "无定义"
    fx.record("F10", ok, {"registered_I1": reg, "clean_reference": clean, "all_references_fail": none})


def F11(fx):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
            self.b = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
            self.w = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))

        def forward(self, dd):
            return (0.4 + 0.0 * self.w.sum() + 0.2 * self.a[0] * self.b[0] * fx_next(dd))[:, 1:]
    toy = Toy()
    d = g4_batch()
    built = {n: p.detach().clone() for n, p in toy.named_parameters()}
    joint = {"a": torch.full((2,), 0.1, dtype=torch.float64), "b": torch.full((2,), 0.1, dtype=torch.float64)}

    def run_check():
        with torch.no_grad():
            return NSX["run_audit"](lambda dd: toy(dd), [d], np.random.default_rng(1000), 3, TOL)["a"]["max"]
    r = single_tensor_attr(toy, built, joint, run_check)
    ok = abs(r["joint"] - 0.002) < 1e-12 and r["single"]["a"] == 0.0 and r["single"]["b"] == 0.0 and r["reading"] == "仅联合越阈，具体参数组合未识别"
    fx.record("F11", ok, r)


def F12(fx):
    lo, hi = 0.1, 0.9
    i_native = (sampled_score(0.7, 0.6, lo, hi), sampled_score(0.7, 0.8, lo, hi))
    i_max = (maxprob_score(0.6, lo, hi), maxprob_score(0.8, lo, hi))
    i_exp = (expected_score(0.6, lo, hi), expected_score(0.8, lo, hi))
    sc = lambda U, r_after: 0.5 + 0.4 * float(U < 0.4 + 0.3 * r_after)
    ii = {"U0.90": abs(sc(0.90, 1) - sc(0.90, 0)), "U0.50": abs(sc(0.50, 1) - sc(0.50, 0))}
    ok = (i_native == (0.1, 0.9) and i_max == (0.9, 0.9) and abs(i_exp[0] - 0.58) < 1e-12 and abs(i_exp[1] - 0.74) < 1e-12
          and ii["U0.90"] == 0.0 and abs(ii["U0.50"] - 0.4) < 1e-12)
    fx.record("F12", ok, {"i_native": i_native, "i_maxprob": i_max, "i_expected": i_exp, "ii": ii})


def valid_pairs(before, after, mb, ma):
    n = len(before)
    ok = [i for i in range(n) if mb[i] and ma[i] and math.isfinite(before[i]) and math.isfinite(after[i])]
    return {"eligible": n, "valid": len(ok), "coverage": f"{len(ok)}/{n}", "negative_conclusion_pairs": len(ok)}


def F13(fx):
    a = valid_pairs([0.5, 0.6], [0.5, float("nan")], [True, True], [True, True])
    b = valid_pairs([0.5, 0.6], [0.5, 0.6], [True, True], [True, False])
    ok = a["coverage"] == "1/2" and b["coverage"] == "1/2" and a["negative_conclusion_pairs"] == 1
    fx.record("F13", ok, {"nan_after_edit": a, "mask_lost": b})


def F14(fx):
    L = 120
    bats = [fx_batch(fx_rows([101] * 16, L, 140 + i)) for i in range(2)]
    P = lambda dd: torch.sigmoid(fx_hist(dd, W_FX))[:, 1:]
    keys = eligible_keys(bats, extra_keys=[(0, 0, 5), (0, 0, 5), (1, 3, 110), (1, 3, 119)])
    r = exh_condition(P, bats, 3600)
    emp = [fx_batch(fx_rows([101] * 2, L, 150))]
    for d in emp:
        d["smasks"] = torch.zeros_like(d["smasks"])
    r0 = exh_condition(P, emp, 60)
    conds = [(s, rr) for s in (0, 1, 2) for rr in (False, True)]
    statuses = {ckey(s, rr): ("沿用 " + ckey(s, False)) if rr else r["status"] for s, rr in conds}
    distinct = len({s for s, _ in conds})
    ok = (len(keys) == 3200 and r["eligible_keys"] == 3200 and r["measured_keys"] == 3200 and r["status"] == "穷举完整"
          and r0["status"] == "不可评" and len(statuses) == 6 and distinct == 3)
    fx.record("F14", ok, {"eligible_with_duplicates_and_padding": len(keys), "measured": r["measured_keys"], "status": r["status"],
                          "empty": r0["status"], "six_statuses": statuses, "distinct_initialisations": distinct})


def F15(fx):
    L = 60
    rows = fx_rows([50, 40, 60, 30], L, 151)
    cuts = draw_cuts(lens_of(fx_batch(rows)), np.random.default_rng(2000), 1)[0]
    P = lambda dd: (0.3 + 0.2 * dd["shft_rseqs"].double())          # reads r_{t+1} through the shifted copy
    good = fx_native_edit(lambda dd: torch.cat((P(dd)[:, 1:], P(dd)[:, -1:]), 1), rows, cuts, "a")
    bad = fx_native_edit(lambda dd: torch.cat((P(dd)[:, 1:], P(dd)[:, -1:]), 1), rows, cuts, "a", writer="broken")
    ok = good["inconsistent"] == 0 and bad["inconsistent"] > 0
    fx.record("F15", ok, {"correct_writer_inconsistent": good["inconsistent"], "one_copy_writer_inconsistent": bad["inconsistent"],
                          "targets": bad["targets"], "verdict": "不通过" if bad["inconsistent"] else "通过"})


def F16(fx):
    d = g4_batch()
    res = {}
    for nm, Aw in (("identity", torch.eye(2, dtype=torch.float64)), ("upstream", torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64))):
        P = lambda dd, Aw=Aw: (0.3 + 0.1 * torch.tanh(fx_hist(dd, W_FX)) + 0.2 * Aw[0, 1] * fx_next(dd))[:, 1:]
        res[nm] = NSX["run_audit"](P, [d], np.random.default_rng(1000), 3, TOL)["a"]["max"]
    cnt = asset_counts([{"g4": "pass", "verified": True, "asset": "placeholder"}])
    ok = res["identity"] == 0.0 and abs(res["upstream"] - 0.2) < 1e-12 and cnt["N_up"] == 0 and cnt["placeholder_pass"] == 1
    fx.record("F16", ok, {"flip_change": res, "asset_counts": cnt})


def F17(fx):
    def S(cmax):
        z = {"n": 30, "max": 0.0, "mean": 0.0, "share_gt_tol": 0.0}
        return {"a": dict(z), "b": dict(z), "d": dict(z), "e": dict(z), "c": {"n": 30, "max": cmax, "mean": cmax / 2, "share_gt_tol": 0.5}}
    x1 = dup_disclosure([S(1e-6), S(1.5e-6)])
    x2 = dup_disclosure([S(1.5e-6), S(1e-6)])
    ok = (x1["first_copy_label"] == "c 无响应" and x2["first_copy_label"] == "通过" and x1["same_key_different_verdict"]
          and x2["same_key_different_verdict"])
    fx.record("F17", ok, {"order_1": x1, "order_2": x2})


def F18(fx):
    B, L = 16, 60

    def mkbatch(i, hi=False):
        rows = fx_rows([int(x) for x in np.random.default_rng(180 + i).integers(20, L + 1, B)], L, 300 + i, nq=200 if hi else 100, nc=10)
        if hi:
            for r in rows:
                r["questions"] = [q + 100 if q >= 0 and q < 100 else q for q in r["questions"]]
        return fx_batch(rows)
    batches20 = [mkbatch(i, hi=(i >= 6)) for i in range(20)]
    first5 = [mkbatch(50 + i) for i in range(5)]

    def model_i(seed, dt):
        def P(dd):
            q = fullseq(dd, "qseqs").long()
            p = torch.sigmoid(fx_hist(dd, W_FX.to(dt)).to(dt))
            if seed == 2:
                p = p + 0.05 * fx_next(dd).to(dt) * (q >= 100).to(dt)
            return p[:, 1:].to(dt)
        return P
    g4_seed2 = NSX["run_audit"](model_i(2, torch.float32), batches20, np.random.default_rng(1002), 3, TOL)
    w_i = witness_reconstruct(model_i(2, torch.float32), model_i(2, torch.float64), batches20, 2, "a", g4_seed2["a"]["max"])
    scan_i = float64_scan(model_i(0, torch.float64), first5, 0)
    status_i = status_zh(*cond_status(g4_seed2))
    ok_i = (scan_i["reading"].startswith("float64 下在所测切点上没有") and w_i["witness"]["batch"] >= 6 and w_i["reading"] == "保留登记状态"
            and status_i.startswith("不通过"))

    def model_ii(dt):
        def P(dd):
            h = fx_hist(dd, W_FX).to(dt)                 # causal, fractional
            rf = fullseq(dd, "rseqs").to(dt)
            fut = (torch.flip(torch.cumsum(torch.flip(rf, [1]), 1), [1]) - rf) * 1000.0
            z = (h + fut) - fut                          # exactly h; the rounding of h + fut depends on the future sum
            return torch.sigmoid(z * 0.1)[:, 1:]
        return P
    g4_ii = NSX["run_audit"](model_ii(torch.float32), first5, np.random.default_rng(1000), 3, TOL)
    w_ii = witness_reconstruct(model_ii(torch.float32), model_ii(torch.float64), first5, 0, "a", g4_ii["a"]["max"])
    ok_ii = (g4_ii["a"]["max"] >= TOL and w_ii["float64_replay"]["abs_dp"] <= 1e-12 and w_ii["float64_replay"]["stable"]
             and w_ii["reading"] == "与该输入上的数值噪声一致")

    def model_iii(dt):
        def P(dd):
            p = torch.full((dd["masks"].shape[0], dd["masks"].shape[1] + 1), 0.5, dtype=dt)
            return (p + (2.0 ** -29) * fx_next(dd).to(dt))[:, 1:]       # float32 cannot hold 0.5 + 2^-29; float64 holds it exactly
        return P
    g4_iii = NSX["run_audit"](model_iii(torch.float32), first5, np.random.default_rng(1000), 3, TOL)
    scan_iii = float64_scan(model_iii(torch.float64), first5, 0)
    ok_iii = g4_iii["a"]["max"] < TOL and scan_iii["max"]["a"] >= 1e-9
    fx.record("F18", ok_i and ok_ii and ok_iii, {
        "i": {"g4_status_seed2": status_i, "witness_batch": w_i["witness"]["batch"], "reading": w_i["reading"], "scan_seed0_first5": scan_i},
        "ii": {"float32_max_a": g4_ii["a"]["max"], "float64_replay": w_ii.get("float64_replay"), "reading": w_ii["reading"]},
        "iii": {"float32_max_a": g4_iii["a"]["max"], "float64_scan_max_a": scan_iii["max"]["a"], "planted": "2^-29 (1.86e-9)"}})


def F19(fx, fz):
    tmpA = Path(tempfile.mkdtemp(prefix="kt19c_fx_", dir=str(fx.out)))
    tmpB = Path(tempfile.mkdtemp(prefix="kt19d_reuse_fx_", dir=str(fx.out)))
    pr = subprocess.run([sys.executable, "-I", str(HERE / "kt19c_audit.py"), "--fixtures", "--out", str(tmpA)], capture_output=True, text=True)
    ref = json.loads((tmpA / "fixtures.json").read_text(encoding="utf-8"))

    class _Exit(Exception):
        pass
    ns = dict(NSX)
    ns.update(OUT=tmpB, A=types.SimpleNamespace(tol=TOL), sys=types.SimpleNamespace(exit=lambda c=0: (_ for _ in ()).throw(_Exit(c))))
    exec(compile("\n" * (fz.span["run_fixtures"][0] - 1) + fz.text["run_fixtures"], str(fz.path), "exec"), ns)
    with quiet():
        try:
            ns["run_fixtures"]()
        except _Exit:
            pass
    mine = json.loads((tmpB / "fixtures.json").read_text(encoding="utf-8"))
    same = {k: (ref[k]["verdict"] == mine.get(k, {}).get("verdict") and ref[k]["ok"] == mine.get(k, {}).get("ok")) for k in ref}
    d = g4_batch()
    d["smasks"] = d["smasks"].clone()
    d["smasks"][:, :3] = False
    mk = keen_mask(d)
    ok = (pr.returncode == 0 and len(ref) == 6 and all(same.values()) and KT16["mask_expr"].replace(" ", "") == '(d["masks"]&d["smasks"]).bool()'
          and torch.equal(mk, (d["masks"] & d["smasks"]).bool()))
    fx.record("F19", ok, {"kt19c_fixtures_rc": pr.returncode, "verdicts_identical": same, "kt16d_mask_expression": KT16["mask_expr"],
                          "verdicts": {k: ref[k]["verdict"] for k in ref}})


def F20(fx):
    L = 40
    occ = [(1, 1), (2, 2), (3, 1), (4, 2), (5, 1), (6, 2), (7, 1), (8, 1), (9, 2), (10, 1)]
    q, c, rep = [], [], []
    for qq, k in occ:
        for j in range(k):
            q.append(qq)
            c.append((qq * 3 + j) % 10)
            rep.append(0 if j == 0 else 1)
    n = len(q)
    rng = np.random.default_rng(200)
    r = []
    for qq, k in occ:
        v = int(rng.integers(0, 2))
        r += [v] * k
    row = {"uid": 1, "questions": q + [-1] * (L - n), "concepts": c + [-1] * (L - n), "responses": r + [-1] * (L - n),
           "selectmasks": [1] * n + [-1] * (L - n), "is_repeat": rep + [-1] * (L - n)}
    s0 = q.index(4)
    u = s0 + 1                                                         # second slot of question 4 (two KCs)
    s0_, s1 = occurrence(row, u, n, True)
    nxt_first = s1 + 1

    def first_of_next(qf):
        out = torch.zeros_like(qf, dtype=torch.long)
        for t in range(qf.shape[1]):
            j = t + 1
            while j < qf.shape[1] and qf[0, j] == qf[0, t]:
                j += 1
            out[0, t] = min(j, qf.shape[1] - 1)
        return out
    models = {
        "i_copy_sibling": lambda dd: (0.3 + 0.4 * fx_prev(dd) * (fullseq(dd, "qseqs") == torch.cat((fullseq(dd, "qseqs")[:, :1] - 99, fullseq(dd, "qseqs")[:, :-1]), 1)).double())[:, 1:],
        "ii_current": lambda dd: (0.3 + 0.4 * fullseq(dd, "rseqs").double())[:, 1:],
        "iii_next_question": lambda dd: (0.3 + 0.4 * torch.gather(fullseq(dd, "rseqs").double(), 1, first_of_next(fullseq(dd, "qseqs"))))[:, 1:]}
    d = fx_batch([row])
    base = NSX["truncate"](d, torch.zeros((1, L), dtype=torch.bool))
    edits = {"whole_question": [(0, t) for t in range(s0_, s1 + 1)], "second_slot_only": [(0, u)],
             "later_questions": [(0, t) for t in range(s1 + 1, n)], "kt19c_c": [(0, t) for t in range(u)],
             "earlier_questions": [(0, t) for t in range(s0_)]}
    res = {}
    for nm, P in models.items():
        y0 = P(base)
        res[nm] = {e: float((P(flip_cells(base, cells))[0, u - 1] - y0[0, u - 1]).abs()) for e, cells in edits.items()}
    single = fx_batch([{**row, "questions": list(range(1, n + 1)) + [-1] * (L - n), "is_repeat": [0] * n + [-1] * (L - n)}])
    S_ii = NSX["run_audit"](models["ii_current"], [single], np.random.default_rng(1), 3, TOL)
    i, iii = res["i_copy_sibling"], res["iii_next_question"]
    ok = (i["whole_question"] > TOL and i["second_slot_only"] == 0 and i["later_questions"] == 0 and i["kt19c_c"] > TOL and i["earlier_questions"] == 0
          and "b" in S_ii["fails"]
          and iii["later_questions"] > TOL and iii["whole_question"] == 0 and iii["second_slot_only"] == 0)
    fx.record("F20", ok, {"occurrence": [s0_, s1], "u": u, "responses": res, "ii_fails": S_ii["fails"]})


def F21(fx):
    out, ok = {}, True
    for seed in (0, 1, 2):
        bats = [g4_batch(seed=60 + i, B=16, L=60) for i in range(3)]
        rec = RecordingRNG(np.random.default_rng(1000 + seed))
        for d in bats:
            NSX["audit_batch"](lambda dd: torch.zeros(dd["masks"].shape, dtype=torch.float64), d, rec, 3)
        rng = np.random.default_rng(1000 + seed)
        mine = [int(x) for d in bats for u in draw_cuts(lens_of(d), rng, 3) for x in u[u >= 0]]
        out[seed] = {"cuts": len(mine), "identical": rec.log == mine}
        ok &= rec.log == mine and len(mine) > 0
    fx.record("F21", ok, out)


def F22(fx):
    L = 30
    rows = fx_rows([25, 20, 25], L, 220, uids=[10, 11, 10])
    d = fx_batch(rows)
    uids = [10, 11, 10]
    rbar = lambda dd, j: (fullseq(dd, "rseqs").double()[j] * fx_vf(dd)[j]).sum() / fx_vf(dd)[j].sum()

    def P_i(dd):
        B = dd["masks"].shape[0]
        return torch.full((B, L - 1), 0.5 + 0.01 * B, dtype=torch.float64)

    def mk(src):
        def P(dd):
            B = dd["masks"].shape[0]
            out = torch.full((B, L), 0.5, dtype=torch.float64)
            if B > src:
                out[0] = 0.5 + 0.2 * rbar(dd, src)
            return out[:, 1:]
        return P
    t = 5
    res = {"i_batch_size": peer_attribution(P_i, d, uids, 0, t, 1), "ii_other_uid": peer_attribution(mk(1), d, uids, 0, t, 1),
           "iii_same_uid": peer_attribution(mk(2), d, uids, 0, t, 2)}
    ok = (res["ii_other_uid"]["class"] == "同伴作答归因（该次抽样下）" and res["i_batch_size"]["class"] == "批敏感性"
          and res["iii_same_uid"]["class"] == "分段关系（同一学习者）")
    fx.record("F22", ok, res)


def run_fixtures(A):
    out = Path(A.out).resolve() if A.out else (HERE / "tests_1e" / "kt19d_fixtures")
    out.mkdir(parents=True, exist_ok=True)
    md5s = check_frozen(["kt19c", "kt16d"], frozen_paths())
    fz, fz16 = load_reuse(types.SimpleNamespace(tol=TOL, float64=False), "cpu")
    torch.set_default_dtype(torch.float32)
    fx = FX(out)
    say(f"kt19d fixtures (kt19d MD5 {md5_raw(__file__)}; kt19c {md5s['kt19c']}; kt16d {md5s['kt16d']})")
    for name, f in (("F1", F1), ("F2", F2), ("F3", F3), ("F4", F4), ("F5", F5), ("F6", F6), ("F7", F7), ("F8", F8), ("F9", F9),
                    ("F10", F10), ("F11", F11), ("F12", F12), ("F13", F13), ("F14", F14), ("F15", F15), ("F16", F16), ("F17", F17),
                    ("F18", F18), ("F19", lambda x: F19(x, fz)), ("F20", F20), ("F21", F21), ("F22", F22)):
        try:
            with torch.no_grad():
                f(fx)
        except Exception as e:
            fx.record(name, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
    n_ok = sum(1 for v in fx.res.values() if v["pass"])
    jdump({"_meta": {"kt19d_md5": md5_raw(__file__), "frozen_md5": md5s, "reused_kt19c": fz.sha(), "reused_kt16d": fz16.sha(),
                     "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "torch": torch.__version__},
           "passed": n_ok, "total": len(fx.res), "fixtures": fx.res}, out / "kt19d_fixtures.json")
    say(f"KT19D_FIXTURES {n_ok}/{len(fx.res)} PASS" + ("" if n_ok == len(fx.res) else "; FAILED: " + ",".join(k for k, v in fx.res.items() if not v["pass"])))
    return 0 if n_ok == len(fx.res) else 1


# ===================================================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default="")
    ap.add_argument("--dataset", default="assist2009"); ap.add_argument("--models", default="")
    ap.add_argument("--exclude", default="", help="models left out of the groups given in --models (e.g. dtransformer)")
    ap.add_argument("--part", default="readout,native,sw")
    ap.add_argument("--init_seeds", default="0,1,2"); ap.add_argument("--rerandomize_zero_init", default="both", choices=["off", "on", "both"])
    ap.add_argument("--val_fold", type=int, default=0); ap.add_argument("--val_batches", type=int, default=2)
    ap.add_argument("--g4_batches", type=int, default=5); ap.add_argument("--exh_batches", type=int, default=2)
    ap.add_argument("--witness_batches", type=int, default=20); ap.add_argument("--n_cuts", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--adapter", default="auto", choices=["auto", "pykt", "keenkt", "finer"])
    ap.add_argument("--keenkt_dir", default=str(KIT / "downloads_untrusted" / "ext"))
    ap.add_argument("--ckpt", default=""); ap.add_argument("--record", default="", help="trained: jsonl with the run record (matched by ckpt)")
    ap.add_argument("--witness_spec", default=""); ap.add_argument("--single_spec", default="")
    ap.add_argument("--exh_stack", type=int, default=64); ap.add_argument("--exh_check_keys", type=int, default=64)
    ap.add_argument("--max_hours_per_model", type=float, default=6.0); ap.add_argument("--task_hours", type=float, default=23.0)
    ap.add_argument("--native_isolated_rows", type=int, default=8)
    ap.add_argument("--label", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--quiet_verdicts", action="store_true", help="accepted for G4-type tasks; kt19d never prints a verdict or a |dp|")
    ap.add_argument("--require_registration", default="",
                    help="path prefix of the stamped addendum copy (no wildcard: the wq worker expands CMD unquoted); kt19d "
                         "refuses (exit 2) unless some <prefix>*.md contains its own MD5")
    ap.add_argument("--fixtures", action="store_true")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if A.fixtures:
        return run_fixtures(A)
    if A.adapter == "finer":
        say("kt19d: --adapter finer is not implemented here: addendum 1f S7 reads FINER out through its own study/kt19f_finer_audit.py")
        return 2
    if A.require_registration:
        pref = Path(A.require_registration)
        mine = md5_raw(__file__)
        cands = sorted(pref.parent.glob(pref.name + "*.md")) if pref.parent.is_dir() else []
        hit = [p for p in cands if mine in p.read_text(encoding="utf-8", errors="replace")]
        if not hit:
            say(f"kt19d: REFUSED - no {pref}*.md contains kt19d MD5 {mine} (registration not published)")
            return 2
        say(f"kt19d: registration {hit[0].name} carries kt19d MD5 {mine}")
    if not (A.repo and A.out and A.label):
        say("kt19d: give <pyKT repo>, --label and --out")
        return 2
    A.out = str(Path(A.out).resolve())
    for k in ("ckpt", "record", "witness_spec", "single_spec"):
        if getattr(A, k):
            setattr(A, k, str(Path(getattr(A, k)).resolve()))
    parts = set(p for p in A.part.split(",") if p)
    if parts == {"trained"}:
        run_trained(A)
    elif parts == {"witness"}:
        run_witness(A)
    elif parts == {"single_tensor"}:
        run_single_tensor(A)
    else:
        if parts & {"trained", "witness", "single_tensor"}:
            say("kt19d: trained / witness / single_tensor run alone")
            return 2
        run_parts(A)
    return 0


if __name__ == "__main__":
    sys.exit(main())
