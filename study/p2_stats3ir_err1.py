"""This study, addendum 1f part 7 (1F-P7-IRA-2): the one registered erratum reread of IRA (1E-0-3), limited to the cell
sparseKT (soft + topK) / 2 - SAKT on AS2015, whose 45 runs had no KC-level per-position file at the first reading
(pyKT's wandb_predict.py positional-argument bug, see rescore_kc.py) and were re-scored by
study/p2_rescore_pred_ir.py. Nothing of the frozen code is changed; it is imported after an MD5 check:
p2_stats3ir2.py (8ca9e435...) over p2_stats3ir.py (4e12b710...), p2_stats3 (48fadda5...), p2_stats2 (d65080d9...),
p2_ira_parallel.py (36e55585..., seed_ranges) and p2_ira_holm371.py (80d7ba8d..., the plan:371 side-by-side).
  names step (opens no result file): the registered IRA names ledger (IR.ledger) plus, by NAME ONLY, the 45 KC-level files
     <ckpt_root>/results_p2ir_<arm>_s<seed>/assist2015_<model>_f<fold>/**/<emb>_test_predictions.txt.gz (arms soft, topK,
     SAKT x seeds 42, 1, 2 x folds 0-4), each an expected cell: a missing file is a missing cell;
  reading: the frozen read_cells for AS2015 only (the three arms' markers, records, config.json and KC files), the frozen
     align and boot_combo with the registered substream "IRA|sparsekt|assist2015", B = 2000, seed 2027, the label of 4.7 for
     the published (positive) direction; single-variant contrasts described ("IRA|<arm>-sakt|assist2015"); the three arms'
     absolute values described (versions of record and arXiv, as p2_stats3ir2); the cell's 27 seed combinations (min, max,
     strict min < 0 < max mark, mean = point); the identity fixtures are not run again: the first reading's results for them
     are carried over and required to be ok (otherwise the cell is "未判定", 1F-IRA-9);
  erratum Holm: the five raw p of the registered table with this cell's new p and the other four raw p of the first reading
     (p2_results/p2_stats3ir/ira/result.json), Holm over the five, listed next to the first reading's labels and Holm p;
     likewise for the shared-substream version (first reading's parallel_shared_ranges.json; this cell is not a NIPS34
     cell, so its p is the same in both versions) and for the plan:371 side-by-side (p2_ira_holm371.parallel).
Output: p2_results/p2_stats3ir/ira_err1/{ledger_names.*, result.json, result.md}. Stdout: counts only (1E-0-4).
Exit: 0 done; 3 unrecognised; 5 missing cell (a KC file absent) or the first reading's result absent; 4 code MD5.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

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
sys.path.insert(0, str(HERE))
MD5 = {"p2_stats3ir2.py": "8ca9e435cbaa1f5cc2e2fa7058964113", "p2_stats3ir.py": "4e12b7104cae0e64b88644b3d8cb970a",
       "p2_stats3.py": "48fadda58fb6adddc85c9c6b8557212b", "p2_stats2.py": "d65080d936eea43ba5b7811d4d2174fe",
       "p2_ira_parallel.py": "36e55585011b5ec3498296909004f0d1", "p2_ira_holm371.py": "80d7ba8d4f0dd7221818e84347c09431"}
DS = "assist2015"
ARMS3 = ("sparsekt_soft", "sparsekt_topk", "sakt")
W = {"sparsekt_soft": 0.5, "sparsekt_topk": 0.5, "sakt": -1.0}


def md5_lf(p):
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


def kc_files(ckpt_root, IR):
    """(arm, seed, fold) -> (KC-level files found by name, number of checkpoint folders) under the kt20 layout
    <ckpt_root>/results_p2ir_<arm>_s<seed>/<ds>_<model>_f<fold>/**/config.json. A cell is present by name only when its fold
    folder holds exactly one checkpoint folder (one config.json) and that folder holds exactly one <emb>_test_predictions.txt.gz."""
    out = {}
    for arm in ARMS3:
        model, emb, s0 = IR.ARMS[arm]
        for s in (s0, 1, 2):
            for f in range(5):
                d = Path(ckpt_root) / f"results_p2ir_{arm}_s{s}" / f"{DS}_{model}_f{f}"
                cks = sorted(p.parent for p in d.rglob("config.json")) if d.is_dir() else []
                gz = sorted(cks[0].glob(f"{emb}_test_predictions.txt.gz")) if len(cks) == 1 else []
                out[(arm, s, f)] = (gz, len(cks))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--first", default="", help="first IRA reading's result.json (default p2_results/p2_stats3ir/ira/result.json)")
    ap.add_argument("--ckpt_root", default="", help="default <kit>/pykt-toolkit/examples/ckpt_kt20")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--names_only", action="store_true")
    A = ap.parse_args(argv)
    bad = [f for f, m in MD5.items() if md5_lf(HERE / f) != m]
    if bad:
        print(f"P2_STATS3IR_ERR1 refused: not the registered files {bad}", flush=True); return 4
    import p2_stats3ir2 as IR2        # swaps the published values to the versions of record, as the first reading did
    import p2_stats3ir as IR
    import p2_stats2 as S2
    import p2_stats3 as S3
    import p2_ira_parallel as PP
    import p2_ira_holm371 as H
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    kit = Path(A.kit).resolve()
    A.out = A.out or str(kit / "p2_results" / "p2_stats3ir" / "ira_err1")
    first = Path(A.first) if A.first else kit / "p2_results" / "p2_stats3ir" / "ira" / "result.json"
    root = Path(A.ckpt_root) if A.ckpt_root else kit / "pykt-toolkit" / "examples" / "ckpt_kt20"
    S2.OPENED.clear()
    ns = argparse.Namespace(kit=str(kit), out=A.out, B=A.B, seed=A.seed, names_only=A.names_only, group="ira_err1", allow_md5="")
    R = S3.Run(ns, "ira_err1")
    R.md[0] = "# This study, IRA erratum reread of AS2015 sparseKT (study/p2_stats3ir_err1.py over p2_stats3ir2 / p2_stats3ir; AUC x 100 unless noted)"
    IR.ledger(R)
    files = kc_files(root, IR)
    for (arm, s, f), (hits, nck) in files.items():
        if nck == 1 and len(hits) == 1:
            R.L.add(DS, arm, "kc_pred_gz", "rescore_ira", f, s, "KC-level file (name only)", hits[0], role="selected")
        elif nck != 1:
            R.L.notes.append(f"{arm} s{s} f{f}: {nck} checkpoint folders (config.json) in the fold folder; KC-level file not taken")
    R.L.expect("AS2015 KC-level per-position files of the three sparseKT-cell arms (re-scored, 1F-P7-IRA-1)",
               [(DS, arm, "kc_pred_gz", "rescore_ira", f, s) for (arm, s, f) in files])
    if not first.exists():
        R.L.expect("first IRA reading's result.json", [("ira", "first_reading", "result", "present", "-", "-")])
    else:
        R.L.add("ira", "first_reading", "result", "present", "-", "-", "first reading", first, role="selected")
    names = S3.write_ledger(R, "ledger_names")
    nk = sum(n == 1 and len(h) == 1 for h, n in files.values())
    print(f"[ira_err1] names-only ledger: {len(R.L.rows)} rows; unrecognised {len(R.L.unrecognised)}; missing groups {len(names['missing'])}; "
          f"KC-level files found {nk} of {len(files)}; result files opened so far {len(S2.OPENED)}", flush=True)
    if A.names_only:
        return 0
    if R.L.unrecognised:
        print(f"[ira_err1] STOP: {len(R.L.unrecognised)} unrecognised name(s); no result file opened", flush=True); return 3
    if names["missing"]:
        print(f"[ira_err1] STOP: {len(names['missing'])} missing group(s); no result file opened", flush=True); return 5
    F = S2.jload(first)["tables"]
    idf = F.get("identity_fixtures", {}).get("sparsekt (1F-IRA-9)", {})
    cells, probs = IR.read_cells(R, DS)
    R.cells = {DS: cells}
    gains_first = F[IR2.GAIN_KEY]
    pub = (IR.PUB[("sparsekt_soft", DS)] + IR.PUB[("sparsekt_topk", DS)]) / 2 - IR.PUB[("sakt", DS)]
    row = {"family": "sparsekt", "dataset": DS, "published_gain": pub, "published_gain_arxiv": IR2.gain(IR2.PUB_ARXIV, "sparsekt", DS),
           "n_models": {a: len(cells[a]) for a in ARMS3}, "problems": [p for p in probs if p.split(" ")[0] in ARMS3],
           "scorer_note": "发表口径未核实", "identity_fixture (first reading, 1F-IRA-9)": idf}
    named = {str(Path(h[0]).resolve()) for h, n in files.values() if n == 1 and len(h) == 1}
    used = {str(Path(p).resolve()) for p in S2.OPENED if str(p).endswith("_test_predictions.txt.gz")}
    row["kc_files_read_equal_names_step"] = bool(used == named)
    if not all(len(cells[a]) == 15 for a in ARMS3):
        row.update(verdict=S3.LAB["incomplete"], boot=None)
    elif used != named:
        row.update(verdict="未判定（读取的逐位置文件与名称步登记的文件不一致）", boot=None)
    elif not idf.get("ok"):
        row.update(verdict="未判定（变体身份夹具未通过）", boot=None)
    else:
        nL, ncom, ndrop = IR.align(R, DS, ARMS3)
        units = {a: cells[a] for a in ARMS3}
        bt = IR.boot_combo(units, W, nL, A.B, R.rng(f"IRA|sparsekt|{DS}"))
        row.update(boot=bt, positions={"common": ncom, "dropped_question_or_label": ndrop}, verdict=S3.ci_label(bt["ci"], +1))
        for a in ("sparsekt_soft", "sparsekt_topk"):
            row[f"described_{a}_minus_sakt"] = IR.boot_combo({a: cells[a], "sakt": cells["sakt"]}, {a: 1.0, "sakt": -1.0}, nL, A.B, R.rng(f"IRA|{a}-sakt|{DS}"))
        sr = PP.seed_ranges(units, W)
        sr["mean_minus_point"] = (sr["mean_of_combinations"] - bt["d"]) if sr.get("mean_of_combinations") is not None else None
        row["seed_ranges (27 combinations)"] = sr
    absv = []
    for a in ARMS3:
        tab = {}
        for u in cells[a]:
            tab.setdefault(u["fold"], []).append(u["recorded"])
        n_, mu, sd = S3.tab_stats(tab)
        for name, P in (("record", IR.PUB), ("arxiv", IR2.PUB_ARXIV)):
            p = P.get((a, DS)); ok = S3.band(p, mu, sd, n_) if p is not None else None
            absv.append({"arm": a, "version": name, "n": n_, "mean": mu, "seed_sd": sd, "published": p,
                         "band (described)": None if ok is None else S3.LAB["within" if ok else "outside"],
                         "env_shift (ours - published, described)": (mu - p) if (mu is not None and p is not None) else None})
    # erratum Holm over the five (registered substream version)
    five = []
    for g in gains_first:
        if (g["family"], g["dataset"]) == ("sparsekt", DS):
            five.append(dict(row, first_reading_verdict=g.get("verdict"), first_reading_p_holm=g.get("p_holm"), source="erratum reread"))
        else:
            five.append({"family": g["family"], "dataset": g["dataset"], "boot": g.get("boot"), "verdict": g.get("verdict"),
                         "first_reading_p_holm": g.get("p_holm"), "source": "first reading (unchanged)"})
    for g, a in zip(five, S2.holm([g["boot"]["p"] if g.get("boot") and g["boot"].get("p") is not None else 1.0 for g in five])):
        g["p_holm_erratum"] = a
    T = {"cell (erratum reread, 1E-0-3)": row, "gains_erratum_version (Holm over five; four from the first reading)": five,
         "absolute values of the three arms (described only)": absv,
         "plan:371 side-by-side (erratum version)": H.parallel([{k: g.get(k) for k in ("family", "dataset", "boot", "verdict")} | {"p_holm": g.get("p_holm_erratum")} for g in five])}
    ps = first.parent / "parallel_shared_ranges.json"
    if ps.exists():
        P = S2.jload(ps)
        rows = []
        for r in P.get("rows", []):
            if (r["family"], r["dataset"]) == ("sparsekt", DS):
                rows.append({"family": "sparsekt", "dataset": DS, "p_raw": (row.get("boot") or {}).get("p"), "source": "erratum reread (model-specific substream; not a NIPS34 cell)"})
            else:
                rows.append({"family": r["family"], "dataset": r["dataset"], "p_raw": r.get("p_raw"), "source": "first reading's shared-substream version"})
        for r, a in zip(rows, S2.holm([r["p_raw"] if r.get("p_raw") is not None else 1.0 for r in rows])):
            r["p_holm_erratum"] = a
        T["shared-substream version (erratum Holm)"] = rows
    else:
        T["shared-substream version (erratum Holm)"] = "first reading's parallel_shared_ranges.json not found: not computed"
    R.res["tables"] = T
    R.res["opened_files"] = sorted(set(S2.OPENED))
    for k, f in (("p2_stats3ir_err1_md5", Path(__file__)), ("p2_stats3ir_md5", HERE / "p2_stats3ir.py"), ("p2_stats3ir2_md5", HERE / "p2_stats3ir2.py")):
        R.res[k] = md5_lf(f)
    S3.write_ledger(R, "ledger")
    out = Path(A.out)
    with open(out / "result.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(R.res, fh, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    b = row.get("boot") or {}
    md = [R.md[0], "", f"B = {A.B}, bootstrap seed {A.seed}; erratum reread of one cell (1E-0-3)", "",
          f"- sparseKT AS2015: published (record) {S3.fmt(pub)}; ours {S3.fmt(b.get('d'))} [{S3.fmt((b.get('ci') or [None, None])[0])}, "
          f"{S3.fmt((b.get('ci') or [None, None])[1])}] -> {row['verdict']} (发表口径未核实; counts 0)", "", "## Erratum Holm over the five", ""]
    md += [f"- {g['family']} {g['dataset']} ({g['source']}): {g.get('verdict')}; Holm p erratum {g['p_holm_erratum']}; first reading {g.get('first_reading_p_holm')}" for g in five]
    with open(out / "result.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"P2_STATS3IR_ERR1_DONE: opened {len(set(S2.OPENED))} result files; outputs in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
