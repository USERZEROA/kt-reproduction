"""Fixtures and the pre-reading dry run of study/p2_abstract_counts.py (1E-PL-11 two-tier counts; 9.7 item 10), synthetic only.
  D1  dry run: every registered row carries a dagger (publication protocol unverified) -> tier 1 non-empty (labels k/n,
      in-band, out-of-band, comparable counts), tier 2 m = 0, both tiers printed.  Input and output are kept in
      study/tests_1e/abstract_counts_dryrun/ (synthetic rows only).
  F1  a row whose comparator was replaced adds 0 to tier 2 (plan:136); the same row without the replacement adds 1.
  F2  band and comparable counts equal a direct recount of the per-row fields.
  F3  direction-count boundary (plan:109, :110): d > 0 with U < 0 and d = 0 with L > 0 add 0 to the definite counts.
  F4  audit line: missing N_nat -> 0 with its reason; other missing items -> 'not verified (<reason>)'; 'strict-suffix
      evidence from J2' unless a cross-run pass count is given.
  F5  descriptive rows enter no count; an unknown registered label stops the generator.
  F6  the generator's label vocabulary equals the frozen p2_stats3.LAB (MD5-checked import).
python -I study/tests_1e/test_p2_abstract_counts.py
"""
import hashlib
import json
import shutil
import sys
import tempfile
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

P2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2))
import p2_abstract_counts as AC  # noqa: E402

RES = []
DRY = Path(__file__).resolve().parent / "abstract_counts_dryrun"


def check(name, ok, info=""):
    RES.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info and not ok else ""), flush=True)


def row(i, label, band=None, comparable=True, dagger=True, replaced=False, d=None, ci=None, kind="registered", group="syn"):
    return {"id": i, "group": group, "kind": kind, "label": label, "band": band, "comparable": comparable, "dagger": dagger,
            "replaced_comparator": replaced, "d": d, "ci": ci}


def gen(tmp, name, src):
    inp = tmp / f"{name}.json"
    inp.write_text(json.dumps(src, ensure_ascii=False, indent=1), encoding="utf-8")
    AC.main(["--input", str(inp), "--out", str(tmp / name)])
    return json.load(open(tmp / name / "abstract_counts.json", encoding="utf-8")), (tmp / name / "abstract_counts.tex").read_text(encoding="utf-8")


# a synthetic table in the shape of the paper's registered cells (no real value anywhere)
ALL_DAGGER = ([row(f"V{i}", lab, band=b) for i, (lab, b) in enumerate((("repro", "in"), ("not_repro", "out"), ("repro", "in"),
                                                                       ("not_repro", "out"), ("incomplete", None)), 1)]
              + [row(f"GN{i}", lab, d=d, ci=ci) for i, (lab, d, ci) in enumerate((("gain_dir", 0.4, [0.1, 0.7]), ("gain_ns", 0.1, [-0.2, 0.4]),
                                                                                  ("gain_opp", -0.3, [-0.6, -0.1]), ("gain_dir", 0.2, [0.05, 0.3]),
                                                                                  ("gain_ns", 0.0, [-0.1, 0.1])), 1)]
              + [row("IR1", "gain_ns", comparable=False, d=0.05, ci=[-0.1, 0.2]), row("K1", "reads"), row("K2", "not_met")]
              + [row("S3", "within", kind="descriptive", band="in"), row("G1X", "outside", kind="descriptive", band="out")])
AUDIT_MISSING = {"N_nat": None, "N_G4": 20, "N_val": 18, "N_up": 16, "M": 32, "effective_coverage": None,
                 "own_b": {"single_slot_single_kc": None, "single_slot_multi_kc": None, "expanded_first_slot": None},
                 "early_intersection": None, "cross_run_pass": None,
                 "scope": "random initialisation; native check on fold 0, two validation batches, initialisation seed 0, two modes; the other four conditions not checked natively",
                 "reasons": {"N_nat": "supplementary native validation not run", "effective_coverage": "J2V record lacks the field",
                             "own_b.single_slot_single_kc": "no own-edit witness", "early_intersection": "no early-position witness"}}

tmp = Path(tempfile.mkdtemp(prefix="p2abs_fixture_"))
try:
    # D1: the dry run ------------------------------------------------------------------------------------------
    if DRY.exists():
        shutil.rmtree(DRY)
    DRY.mkdir(parents=True)
    src = {"note": "synthetic dry-run input (9.7 item 10): every registered row carries a dagger; no real value", "rows": ALL_DAGGER, "audit": AUDIT_MISSING}
    (DRY / "input_all_dagger.json").write_text(json.dumps(src, ensure_ascii=False, indent=1), encoding="utf-8")
    AC.main(["--input", str(DRY / "input_all_dagger.json"), "--out", str(DRY)])
    r = json.load(open(DRY / "abstract_counts.json", encoding="utf-8")); tx = (DRY / "abstract_counts.tex").read_text(encoding="utf-8")
    t1, t2 = r["tier1"], r["tier2"]
    check("D1 all rows dagger: tier 1 non-empty (13 registered cells; labels k/n; in-band 2, out-of-band 2 of 4; comparable 12)",
          t1["n"] == 13 and t1["labels"] and sum(v["k"] for v in t1["labels"].values()) == 13 and t1["band_in"] == 2 and t1["band_out"] == 2
          and t1["band_rows"] == 4 and t1["comparable"] == 12 and t1["dagger_rows"] == 13, json.dumps(t1, ensure_ascii=False))
    check("D1 tier 2: m = 0, definite counts 0 (every row excluded by its dagger)",
          t2["m"] == 0 and t2["definite_positive"] == 0 and t2["definite_negative"] == 0 and t2["excluded"]["dagger"] == 13, json.dumps(t2))
    check("D1 the template prints both tiers (tier-2 sentence with m = 0) and the audit line",
          "\\TierOneSentence" in tx and "\\TierTwoSentence" in tx and "m = 0 of 13" in r["tier2_sentence"] and "Tier 1" in r["tier1_sentence"]
          and "\\AuditSentence" in tx)
    # F1: replaced comparator -------------------------------------------------------------------------------------
    base = [row("A", "gain_dir", dagger=False, d=0.3, ci=[0.1, 0.5]), row("B", "gain_dir", dagger=False, d=0.2, ci=[0.05, 0.4], replaced=True)]
    r1, _ = gen(tmp, "f1a", {"rows": base})
    base[1]["replaced_comparator"] = False
    r2, _ = gen(tmp, "f1b", {"rows": base})
    check("F1 a replaced comparator adds 0 to tier 2 (m 1, positive 1); without the replacement m 2, positive 2; tier 1 n 2 both times",
          r1["tier2"]["m"] == 1 and r1["tier2"]["definite_positive"] == 1 and r2["tier2"]["m"] == 2 and r2["tier2"]["definite_positive"] == 2
          and r1["tier1"]["n"] == r2["tier1"]["n"] == 2)
    # F2: band and comparable counts ------------------------------------------------------------------------------
    reg = [x for x in ALL_DAGGER if x["kind"] == "registered"]
    check("F2 in-band, out-of-band and comparable counts equal a recount of the per-row fields; label counts equal the per-row labels",
          t1["band_in"] == sum(x["band"] == "in" for x in reg) and t1["band_out"] == sum(x["band"] == "out" for x in reg)
          and t1["comparable"] == sum(x["comparable"] is True for x in reg)
          and all(v["k"] == sum(x["label"] == k for x in reg) for k, v in t1["labels"].items()))
    # F3: direction-count boundary ---------------------------------------------------------------------------------
    rows3 = [row("P", "gain_dir", dagger=False, d=0.3, ci=[0.1, 0.5]), row("Q", "gain_ns", dagger=False, d=0.1, ci=[-0.3, -0.05]),
             row("Z", "gain_ns", dagger=False, d=0.0, ci=[0.1, 0.2]), row("N", "gain_opp", dagger=False, d=-0.2, ci=[-0.4, -0.1])]
    r3, _ = gen(tmp, "f3", {"rows": rows3})
    an = {x["id"]: x["flag"] for x in r3["tier2"]["direction_anomalies_add_0"]}
    check("F3 '点差与区间异号' and '点差为零' rows stay in the table and add 0: positive 1, negative 1, two flagged rows",
          r3["tier2"]["m"] == 4 and r3["tier2"]["definite_positive"] == 1 and r3["tier2"]["definite_negative"] == 1
          and an == {"Q": "点差与区间异号", "Z": "点差为零，点估计方向未定义"}, json.dumps(an, ensure_ascii=False))
    # F4: audit line -------------------------------------------------------------------------------------------------
    a = r["audit"]; at = r["audit_sentence"]
    check("F4 missing N_nat -> 0 with its reason; missing coverage / own-edit / early items -> 'not verified (reason)'; N_G4, N_val, N_up "
          "and the scope written; 'strict-suffix evidence from J2' without a cross-run count",
          a["N_nat"][0] == 0 and "0 (supplementary native validation not run)" in at and "effective coverage not verified (J2V record lacks the field)" in at
          and "single-slot single-KC not verified (no own-edit witness)" in at and "N_G4 20, N_val 18, N_up 16" in at
          and "strict-suffix evidence from J2" in at and "random initialisation" in at, at)
    r4, _ = gen(tmp, "f4", {"rows": [], "audit": {**AUDIT_MISSING, "N_nat": 7, "cross_run_pass": 5}})
    check("F4 with N_nat and a cross-run pass count given: 'passes 7 of 32' and the cross-run count replaces the J2 note",
          "passes 7 of 32" in r4["audit_sentence"] and "cross-run pass count 5" in r4["audit_sentence"] and "from J2" not in r4["audit_sentence"])
    # F5: descriptive rows and unknown labels --------------------------------------------------------------------------
    check("F5 descriptive rows enter no count (2 excluded; their bands not counted)", t1["descriptive_rows_excluded"] == 2 and t1["n"] == 13)
    try:
        gen(tmp, "f5", {"rows": [row("X", "made_up_label")]})
        raised = False
    except ValueError:
        raised = True
    check("F5 an unknown registered label stops the generator", raised)
    # F6: vocabulary equals the frozen labels --------------------------------------------------------------------------
    S3_MD5 = "48fadda58fb6adddc85c9c6b8557212b"
    if _reg_md5((P2 / "p2_stats3.py").read_bytes()) == S3_MD5:
        import p2_stats3 as S3
        check("F6 the label vocabulary equals the frozen p2_stats3.LAB", {k: v[0] for k, v in AC.LABELS.items()} == S3.LAB)
    else:
        check("F6 p2_stats3.py is the registered file", False)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
n_ok = sum(RES)
print(f"P2_ABSTRACT_COUNTS_TESTS {n_ok}/{len(RES)} {'PASS' if n_ok == len(RES) else 'FAIL'}", flush=True)
sys.exit(0 if n_ok == len(RES) else 1)
