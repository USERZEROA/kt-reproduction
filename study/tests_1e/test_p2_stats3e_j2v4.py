"""Fixtures of study/p2_stats3e_j2v4.py (addendum 1e part 2: g4e with the J2V version-3 outputs bound, reading rules of
version 4, plan:190 asset binding) on synthetic folders only.  The binding fixtures of p2_stats3e_j2v3 (J1-J15) are
carried over for the version-3 names (p2_results/kt19d_natv3, tasks 0059_p2_1e_j2v3_*, part 'natv3'); J16-J18 test that
version-2 tasks or outputs cannot feed this reader and the version-4 counts through the binding.  The G4 / kt19d kit is
that of the p2_stats3e_v3 fixtures (tests_1e/test_p2_stats3e_v3.py), the version-3 records those of
tests_1e/test_p2_stats3e_v4.py (rec3).
python -I study/tests_1e/test_p2_stats3e_j2v4.py [--keep]
"""
import contextlib
import gc
import hashlib
import io
import json
import shutil
import sys
import tempfile
import time
import traceback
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
P2 = HERE.parent
if _reg_md5((HERE / "test_p2_stats3e_v3.py").read_bytes()) != "0156aa00d91302bd4b9d524f9f646d88":
    print("test_p2_stats3e_v3.py is not the registered file: refusing", flush=True)
    sys.exit(4)
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(P2))
import test_p2_stats3e_v3 as TE  # noqa: E402
import test_p2_stats3e_v4 as T4  # noqa: E402
import p2_stats3e_j2v4 as W  # noqa: E402

E, S3 = TE.E, TE.S3
RES = []
REG = "<ROOT>/ours/prereg/prereg_addendum1e_part2_"


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


GOOD = {("akt", "nips_task34"): T4.rec3(), ("dkt", "nips_task34"): T4.rec3(), ("sakt", "nips_task34"): T4.rec3(full_cov="fragment"),
        ("saint", "nips_task34"): T4.rec3(ident_b="untested"), ("qikt", "nips_task34"): T4.rec3(binding=False, start=False),
        ("dkt+", "nips_task34"): T4.rec3(rerand_reuse=True)}


def make_j2v(root, recs=GOOD, meta_patch=None, prefix=W.TASK_PREFIX):
    for ds in W.J2V_DS:
        for lab in W.J2V_LABELS:
            mdl = E.models_of(lab, S3)
            tok, ex = E.KD_LABELS[lab]
            meta = {"script": "kt19d_natv3.py", "kt19d_natv3_md5": W.FROZEN["kt19d_natv3.py"], "kt19d_natv2_md5": "189c481d79f30fdecea0a34f53d39eac",
                    "kt19d_validate_md5": W.FROZEN["kt19d_validate.py"], "dataset": ds, "part": "natv3", "models": mdl, "conditions": ["init0", "init0_rerand"],
                    "args": {"label": lab, "dataset": ds, "n_cuts": 3, "batch": 16, "val_fold": 0, "val_batches": 2, "quiet_verdicts": True},
                    "frozen_md5": {k: v for k, v in E.KT19D_DEPS.items() if k != "keenkt"}}
            if meta_patch and (ds, lab) == meta_patch[0]:
                meta.update(meta_patch[1])
            d = {"_meta": meta}
            for m in mdl:
                d[m] = {"runs": recs.get((m, ds), TE.natv_rec(ident_b="untested", start=False)), "seconds": 1.0}
            TE.wjson(root / "p2_results" / "kt19d_natv3" / ds / f"{lab}_natv3_init0.json", d)
            TE.task(root, f"{prefix}{ds}_{lab}",
                    f"../study/kt19d_natv3.py ../pykt-toolkit --dataset {ds} --models {tok}{(' --exclude ' + ex) if ex else ''} --label {lab} "
                    f"--out ../p2_results/kt19d_natv3/{ds} --quiet_verdicts --require_registration {REG}", sub="big" if lab == "dt" else "pair")
    (root / "ours" / "prereg" / "prereg_addendum1e_part2_j2v.md").write_text(f"| study/p2_stats3e_j2v4.py | {W.md5_raw(P2 / 'p2_stats3e_j2v4.py')} |\n",
                                                                                   encoding="utf-8")


def make_binding(root, bound=True, bound_model=None):
    """Synthetic asset files and binding records in the shape asset_binding_gkt_dimkt.py writes."""
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for ds in ("assist2009", "nips_task34"):
        fs = {}
        for nm in ("gkt_graph_transition.npz", "skills_difficult_100.csv", "questions_difficult_100.csv", "test_sequences.csv_-1_dimkt_100.pkl",
                   "train_valid_sequences.csv_0_dimkt_100.pkl"):
            p = root / ds / nm
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"{ds}/{nm}".encode())
            fs[nm] = {"path": str(p), "sha256": W.sha256_raw(p), "md5": W.md5_raw(p)}
        b = {m: (bound if bound_model in (None, m) else not bound) for m in ("gkt", "dimkt")}
        rec = {"dataset": ds, "bound": b, "gkt": {"asset": fs["gkt_graph_transition.npz"], "reconstruction_equal": b["gkt"]},
               "dimkt": {"tables": {"skills": fs["skills_difficult_100.csv"], "questions": fs["questions_difficult_100.csv"]},
                         "caches": {k: {"asset": fs[k], "reconstruction_equal": b["dimkt"]} for k in ("test_sequences.csv_-1_dimkt_100.pkl",
                                                                                                    "train_valid_sequences.csv_0_dimkt_100.pkl")}}}
        f = root / f"asset_binding_{ds}.json"
        f.write_text(json.dumps(rec), encoding="utf-8")
        out[ds] = (str(f), W.md5_raw(f))
    return out


def run(kit, *extra, names_only=False, reg=True, out=None):
    out = Path(out) if out else kit / "p2_results" / "p2_stats3e" / "g4e"
    args = ["--group", "g4e", "--kit", str(kit), "--out", str(out)] + (["--names_only"] if names_only else [])
    if reg and not names_only:
        args += ["--require_registration", str(kit / "ours" / "prereg" / "prereg_addendum1e_part2_")]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = W.main(args + list(extra))
    r = json.load(open(out / "result.json", encoding="utf-8")) if (rc == 0 and not names_only and (out / "result.json").exists()) else None
    b = json.load(open(out / "binding_j2v3.json", encoding="utf-8")) if (out / "binding_j2v3.json").exists() else None
    return rc, buf.getvalue(), r, b, out


def fresh(base, tmp, name):
    dst = tmp / name
    shutil.copytree(base, dst, symlinks=True)
    return dst


def main():
    keep = "--keep" in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="p2s3ej2v4_fixture_", dir=str(HERE)))
    print(f"test_p2_stats3e_j2v4: p2_stats3e_j2v4 {W.md5_raw(P2 / 'p2_stats3e_j2v4.py')}; p2_stats3e_v4 {W.md5_raw(P2 / 'p2_stats3e_v4.py')}; "
          f"this file {W.md5_raw(Path(__file__))}", flush=True)
    try:
        W.ASSET_BINDING = make_binding(tmp / "ab0", bound=False)
        plain = tmp / "plain"
        with contextlib.redirect_stdout(io.StringIO()):
            TE.make_kit(plain)
        base = fresh(plain, tmp, "base")
        make_j2v(base)
        # J1 names only
        k = fresh(base, tmp, "k1")
        rc, so, _, b, out = run(k, names_only=True)
        check("J1 names only: exit 0; 14 J2V version-3 slots bound; p2_stats3e's own names-only step ran (125 slots bound)",
              rc == 0 and b["states"] == {"绑定": 14} and json.load(open(out / "binding.json", encoding="utf-8"))["states"] == {"绑定": 125}, f"rc {rc}, {b and b['states']}")
        # J2 full
        rc, so, r, b, out = run(k)
        so_full = so
        T = r["tables"]["g4e (addendum 1e part 2)"] if r else {}
        Nn, Na = (T.get("N_1E-G4-2", {}).get(ds, {}) for ds in ("nips_task34", "assist2009"))
        check("J2 full: N_nat from the J2V version-3 records: NIPS34 4 (akt, dkt, qikt, dkt+ reused); same implementation 3; start state verified 5 "
              "models, 3 in N_nat; AS2009 0; decision table v2",
              rc == 0 and Nn.get("N_nat") == 4 and Nn.get("N_nat_same_implementation (plan:172)") == 3
              and {k_: (Nn.get("start_state_verified (plan:181)") or {}).get(k_) for k_ in ("models", "of_which_in_N_nat")} == {"models": 5, "of_which_in_N_nat": 3}
              and Na.get("N_nat") == 0 and T.get("N_nat_decision_table_version", "").startswith("N_nat 判定表 v2"), json.dumps({k_: Nn.get(k_) for k_ in ("N_nat",)}))
        check("J2 full: the version-4 parallel counts on NIPS34: effective coverage 4, own single-KC 4, cross-run 4; AS2009 all 0",
              (Nn.get("effective_coverage_pass (plan:193)"), Nn.get("own_single_kc_pass (plan:201)"), Nn.get("cross_run_pass (plan:200)")) == (4, 4, 4)
              and Na.get("effective_coverage_pass (plan:193)") == 0, str((Nn.get("effective_coverage_pass (plan:193)"), Nn.get("own_single_kc_pass (plan:201)"),
                                                                           Nn.get("cross_run_pass (plan:200)"))))
        src = T.get("J2V_1E-G4-5a", {}).get("record_source", {})
        check("J2 full: every library model x dataset has its J2V record source (64); the 14 J2V version-3 files are in opened_files",
              len(src) == 64 and all(not v.startswith("no record") for v in src.values()) and sum(1 for o in r["opened_files"] if "kt19d_natv3" in o) == 14,
              f"{len(src)} sources")
        kp = fresh(plain, tmp, "kplain")
        with contextlib.redirect_stdout(io.StringIO()):
            rcp, _, rp, _, _ = TE.run(kp, "g4e")
        check("J2 the registered tables (frozen read_g4) are those of p2_stats3e_v3 alone on the same input",
              rcp == 0 and json.dumps(rp["tables"]["g4"], sort_keys=True) == json.dumps(r["tables"]["g4"], sort_keys=True))
        led = [ln.split("\t")[2] for ln in (k / "logs" / "p2_access_ledger.tsv").read_text(encoding="utf-8").splitlines()]
        check("J2 access ledger: j2v3_names_only, names_only; then j2v3_names_only, j2v3_meta, names_only, full_start, j2v3_read, asset_binding, full_end",
              led == ["j2v3_names_only", "names_only", "j2v3_names_only", "j2v3_meta", "names_only", "full_start", "j2v3_read", "asset_binding", "full_end"], str(led))
        # refusals
        k = fresh(base, tmp, "k_miss")
        (k / "p2_results" / "kt19d_natv3" / "nips_task34" / "g3_natv3_init0.json").unlink()
        rc, so, r, b, out = run(k)
        check("J3 a missing J2V file: exit 5, no result", rc == 5 and r is None and not (out / "result.json").exists(), f"rc {rc}")
        rc, so, r, b, out = run(k, "--allow_missing", out=k / "o_allow")
        Nn = r["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if r else {}
        check("J3 with --allow_missing: exit 0, the missing split's rows add 0 to N_nat and are listed",
              rc == 0 and Nn.get("N_nat") == 4 and r["tables"]["g4e (addendum 1e part 2)"]["J2V_1E-G4-5a"]["missing_splits"] == ["kt19d_natv3|nips_task34|g3"], f"rc {rc}")
        k = fresh(base, tmp, "k_unrec")
        TE.wjson(k / "p2_results" / "kt19d_natv3" / "assist2009" / "g1_natv3_init0_copy.json", {"x": 1})
        rc, so, r, b, out = run(k)
        check("J4 an unrecognised file in p2_results/kt19d_natv3: exit 3, no result", rc == 3 and r is None, f"rc {rc}")
        k = fresh(plain, tmp, "k_meta")
        make_j2v(k, meta_patch=(("assist2009", "g2x"), {"kt19d_natv3_md5": "189c481d79f30fdecea0a34f53d39eac"}))
        rc, so, r, b, out = run(k)
        check("J5 a J2V file whose _meta names another code MD5 (here version 2's): exit 6 before any record is decoded",
              rc == 6 and r is None and "kt19d_natv3|assist2009|g2x" in (b or {}).get("leading_field_conflicts", {}), f"rc {rc}")
        k = fresh(base, tmp, "k_task")
        t = next((k / "wq" / "done" / "pair").glob(f"{W.TASK_PREFIX}assist2009_g1__*"))
        t.write_text(t.read_text(encoding="utf-8").replace("--label g1", "--label g9"), encoding="utf-8")
        rc, so, r, b, out = run(k)
        check("J6 a producing task with another label: the slot is 绑定冲突, exit 6", rc == 6 and b["slots"]["kt19d_natv3|assist2009|g1"]["state"] == "绑定冲突", f"rc {rc}")
        k = fresh(base, tmp, "k_reg")
        (k / "ours" / "prereg" / "prereg_addendum1e_part2_j2v.md").unlink()
        rc, so, r, b, out = run(k)
        check("J7 no registration copy carries this file's MD5: exit 2, nothing written", rc == 2 and r is None and b is None, f"rc {rc}")
        check("J8 stdout of the full J2 reading carries no number of any record (only counts and markers)",
              all(x not in so_full for x in ("0.5", "1e-06", "max_abs", "0.25")) and "P2_STATS3E_DONE" in so_full, so_full[-300:])
        k = fresh(base, tmp, "k_old")
        TE.wjson(k / "p2_results" / "kt19d_natv" / "assist2009" / "g1_natv_init0.json", {"_meta": {"script": "kt19d_natv.py"}})
        TE.wjson(k / "p2_results" / "kt19d_natv2" / "assist2009" / "g1_natv2_init0.json", {"_meta": {"script": "kt19d_natv2.py"}})
        rc, so, r, b, out = run(k)
        check("J9 outputs of J2V versions 1 and 2 (p2_results/kt19d_natv, kt19d_natv2) are outside the binding: never listed or opened",
              rc == 0 and r is not None and not any(("kt19d_natv/" in o or "kt19d_natv2/" in o) for o in r["opened_files"]), f"rc {rc}")
        # J16 version-2 tasks cannot feed the reader
        k = fresh(plain, tmp, "k_v2tasks")
        make_j2v(k, prefix="0057_p2_1e_j2v2_")
        rc, so, r, b, out = run(k)
        check("J16 outputs produced by tasks of the version-2 names (prefix 0057) have no finished producing task of the version-3 name: blocked, exit 6",
              rc == 6 and r is None and all(s["state"] == "来源未核" for s in b["slots"].values()), f"rc {rc}")
        # J10 / J17 plan:197 through the binding
        TE.NATIVE_PATCH.clear()
        for m in ("akt", "dkt"):
            for c in ("init0", "init0_rerand"):
                TE.NATIVE_PATCH[("nips_task34", m, c)] = {"b": {"max_abs_native": 0.25, "n_same_attempt": 2, "rounds": [{"witness": [], "same_attempt": TE.SAME}]}}
        p23 = tmp / "plain23"
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                TE.make_kit(p23)
        finally:
            TE.NATIVE_PATCH.clear()
        itv = {"round": 0, "row": 2, "u": 6, "s0": 5, "s1": 6, "first_scored": True, "complete": True, "dp_batch": {"5": 0.0, "6": 0.25},
               "dp_own": {"5": 0.0, "6": 0.25}, "dp_own_replay": {"5": 0.0, "6": 0.25}, "class": "later_only"}
        bcs = [{"round": 0, "row": r_, "t": t, "dp_batch": v} for r_ in (2, 7) for t, v in ((5, 0.0), (6, 0.25))]
        recs = dict(GOOD)
        recs[("akt", "nips_task34")] = T4.rec3(fs_items=[itv, dict(itv, row=7, u=5)], b_cells=bcs, bs=TE.bs_rec(raw=0.25), fa=TE.fa_rec(later=0.25, lwit=2))
        recs[("dkt", "nips_task34")] = T4.rec3(bs=TE.bs_rec(raw=0.25), fa=TE.fa_rec(later=0.25, lwit=2))
        k = fresh(p23, tmp, "k23")
        make_j2v(k, recs=recs)
        rc, so, r, b, out = run(k)
        Nn = r["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if r else {}
        row = lambda m: next(x for x in r["tables"]["g4e (addendum 1e part 2)"]["library_models"] if x["model"] == m and x["dataset"] == "nips_task34")
        check("J10 plan:197 through the binding: J2 same-attempt crossings 0.25 on akt and dkt, J2V aggregates later-slot-only for both; akt's J2V item "
              "records reconcile them (counts), dkt has none (undecided); NIPS34 N_nat 3 (version 3's table would give 4)",
              rc == 0 and Nn.get("N_nat") == 3 and row("akt")["counts_in"]["N_nat"] and not row("dkt")["counts_in"]["N_nat"]
              and row("dkt")["native_1E-G4-5_7"]["decision_table_plan187"]["init0"]["verdict"] == "未决：越阈来源未分清", f"rc {rc} {Nn.get('N_nat')}")
        # asset binding (plan:190)
        W.ASSET_BINDING = make_binding(tmp / "ab1", bound=True)
        k = fresh(base, tmp, "k_ab1")
        rc, so, r, b, out = run(k)
        T = r["tables"]["g4e (addendum 1e part 2)"] if r else {}
        Nn, Na = (T.get("N_1E-G4-2", {}).get(ds, {}) for ds in ("nips_task34", "assist2009"))
        rowd = lambda m, ds: next(x for x in T["library_models"] if x["model"] == m and x["dataset"] == ds)
        check("J12 plan:190: valid binding records and unchanged assets -> GKT and DIMKT count as upstream: NIPS34 N_up 28, AS2009 N_up 12",
              rc == 0 and Nn.get("N_up") == 28 and Na.get("N_up") == 12 and rowd("gkt", "nips_task34")["asset_1E-G4-6"]["class"] == "upstream"
              and "asset_binding" in (k / "logs" / "p2_access_ledger.tsv").read_text(encoding="utf-8"), f"rc {rc} {Nn.get('N_up')} {Na.get('N_up')}")
        Path(W.ASSET_BINDING["nips_task34"][0]).parent.joinpath("nips_task34", "test_sequences.csv_-1_dimkt_100.pkl").write_bytes(b"changed after binding")
        k = fresh(base, tmp, "k_ab2")
        rc, so, r, b, out = run(k)
        Nn = r["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if r else {}
        check("J13 a DIMKT cache changed after the binding: DIMKT on NIPS34 back to '上游身份未核' (N_up 27), GKT stays bound",
              rc == 0 and Nn.get("N_up") == 27 and Nn.get("upstream_identity_unverified (plan:190)") == ["dimkt"], f"rc {rc} {Nn.get('N_up')}")
        W.ASSET_BINDING = make_binding(tmp / "ab3", bound=True, bound_model="gkt")
        k = fresh(base, tmp, "k_ab3")
        rc, so, r, b, out = run(k)
        Nn = r["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if r else {}
        check("J14 a record whose DIMKT reconstruction did not match: only GKT is bound (NIPS34 N_up 27)",
              rc == 0 and Nn.get("N_up") == 27 and Nn.get("upstream_identity_unverified (plan:190)") == ["dimkt"], f"rc {rc}")
        bad = dict(W.ASSET_BINDING)
        bad["assist2009"] = (bad["assist2009"][0], "0" * 32)
        W.ASSET_BINDING = bad
        k = fresh(base, tmp, "k_ab4")
        rc, so, r, b, out = run(k)
        check("J15 a binding record whose MD5 is not the registered one: exit 4, no result", rc == 4 and r is None, f"rc {rc}")
        W.ASSET_BINDING = make_binding(tmp / "ab5", bound=False)
        k = fresh(base, tmp, "k_old_rec")
        make_j2v(k, recs={kk: TE.natv_rec(old_selector=True) for kk in GOOD})
        rc, so, r, b, out = run(k)
        Nn = r["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if r else {}
        check("J11 plan:185: records whose last positions were not chosen at the row end add 0 everywhere (N_nat 0)", rc == 0 and Nn.get("N_nat") == 0,
              f"rc {rc} {Nn.get('N_nat')}")
        k = fresh(plain, tmp, "k_v2rec")
        make_j2v(k, recs={kk: TE.natv_rec(**({"rerand_reuse": True} if kk[0] == "dkt+" else {})) for kk in GOOD})
        rc, so, r, b, out = run(k)
        Nn = r["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if r else {}
        check("J17 records without the version-3 fields (version-2 shape): N_nat as before, effective coverage 0 ('有效覆盖未核'), own single-KC 0, "
              "no cross-run count ('后缀仅按 J2 判'), early-position cross table unevaluated",
              rc == 0 and Nn.get("N_nat") == 6 and Nn.get("effective_coverage_pass (plan:193)") == 0 and Nn.get("own_single_kc_pass (plan:201)") == 0
              and Nn.get("cross_run_pass (plan:200)") is None and "后缀仅按 J2 判" in Nn.get("N_nat_suffix_source (plan:200)", "")
              and Nn["early_position_cross_table (plan:199)"]["N_nat"]["own_early_unevaluated"] == 6, f"rc {rc} {Nn.get('N_nat')}")
        rc2 = W.main(["--group", "g2be", "--kit", str(k)])
        check("J18 j2v4 reads g4e only (exit 2 for another group)", rc2 == 2)
        # J19 (F1a): addendum 1f part 5 (RT) uses the same prefix 0059; the binding looks tasks up by their full name
        k = fresh(base, tmp, "k_rt")
        rt = "0059_p2rt_s2_keen_assist2009_rel_lr0.001"
        TE.task(k, rt, "../study/kt16d_keenkt.py --dataset assist2009 --out ../p2_results/keenkt_rt/assist2009 --label rt", sub="pair", job="301")
        TE.task(k, "0059_p2rt_s2_akt_assist2009_lr0.001", "../study/kt20b_pykt_baselines.py --dataset assist2009 --label rt", sub="big", job="302")
        (k / "wq" / "todo" / "pair").mkdir(parents=True, exist_ok=True)
        (k / "wq" / "todo" / "pair" / "0059_p2rt_s2_akt_nips_task34_lr0.001").write_text("NAME=p2rt_s2_akt_nips_task34_lr0.001\nCMD=../study/kt20b_pykt_baselines.py\n", encoding="utf-8")
        rc, so, r, b, out = run(k)
        Nn = r["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if r else {}
        check("J19 RT stage-2 tasks sharing the prefix 0059 (two in wq/done, one pending in wq/todo) do not touch the binding: 14 J2V slots bound, "
              "none blocked, full reading exit 0, NIPS34 N_nat 4", rc == 0 and b["states"] == {"绑定": 14} and Nn.get("N_nat") == 4
              and all(not any("p2rt" in t for t in sl.get("task_files", [])) for sl in b["slots"].values()), f"rc {rc} {b and b['states']}")
        # J20 (F1b): g4cle is read after g4e; v3 recognises the g4e reading made through j2v4 / v4
        k = fresh(base, tmp, "k_cle")
        with contextlib.redirect_stdout(io.StringIO()):
            rc0, _, r0, _, _ = TE.run(k, "g4cle")
        rc, so, r, b, out = run(k)
        with contextlib.redirect_stdout(io.StringIO()):
            rc1, _, r1, _, _ = TE.run(k, "g4cle")
        led = [(x.split("\t")[1], x.split("\t")[2], x.split("\t")[3].split(" ")[0]) for x in (k / "logs" / "p2_access_ledger.tsv").read_text(encoding="utf-8").splitlines()]
        check("J20 g4cle before g4e: exit 7; after the g4e reading through j2v4 (v3 writes g4e full_end inside it) p2_stats3e_v3 reads g4cle: exit 0",
              rc0 == 7 and r0 is None and rc == 0 and rc1 == 0 and r1 is not None and ("g4e", "full_end", "p2_stats3e_v3.py") in led
              and ("g4cle", "full_end", "p2_stats3e_v3.py") in led, f"{rc0} {rc} {rc1}")
    except Exception:
        traceback.print_exc()
        RES.append(("exception", False))
    finally:
        if not keep:
            gc.collect()
            for _ in range(5):
                shutil.rmtree(tmp, ignore_errors=True)
                if not tmp.exists():
                    break
                time.sleep(1)
    n_ok = sum(1 for _, ok in RES if ok)
    print(f"P2_STATS3E_J2V4_TESTS {n_ok}/{len(RES)} {'PASS' if n_ok == len(RES) else 'FAIL'}", flush=True)
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
