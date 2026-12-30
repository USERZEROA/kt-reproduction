"""Fixtures of study/p2_stats3e_v4.py (addendum 1e part 2, reading code version 4: rounds 24-27, plan_p2.md:193, 196, 197,
199, 200, 201, 202 and the plan:89 note) on synthetic records and synthetic G4-shaped folders only: no real result, data
file or log is read.  The synthetic kit is that of the p2_stats3e_v3 fixtures (tests_1e/test_p2_stats3e_v3.py, MD5
checked: make_kit, natv_rec, j2_native, NATIVE_PATCH); J2V version-3 fields are added in the shape study/kt19d_natv3.py
writes them.
python -I study/tests_1e/test_p2_stats3e_v4.py [--keep]
"""
import contextlib
import copy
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
import p2_stats3e_v4 as V  # noqa: E402

E = V.E
TAU = 1e-6
RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info and not cond else ""), flush=True)


# ================================================================================================ version-3 J2V records
def strata(**over):
    base = {s: {"eligible": 2, "own_finite": 2, "own_over_replayed": 0, "own_over_unreplayed": 0, "batch_only": 0, "missing": 0, "max_abs_own": 0.0,
                "position": None, "not_eligible": 0} for s in V.LAYERS}
    for k, v in over.items():
        base[k].update(v)
    return base


def ic_rec(zero=()):
    return {"used_fields": {"qseqs": True, "cseqs": True, "rseqs": True},
            "per_edit": {k: {"cuts": 4, "finite_prefix_pairs": 20, "cuts_input_changed": 0 if k in zero else 3, "effective_cuts": 0 if k in zero else 3,
                             "effective_pairs": 0 if k in zero else 15, "peer_only_cut_rows": 1, "peer_only_uncut_rows": 0,
                             "d_changes": {}, "e_events": {}} for k in "ade"}}


def sk_rec(over_both=None, over_one=None, later_over=None, untested=False):
    over_both, over_one, later_over = over_both or {}, over_one or {}, later_over or {}
    out = {}
    for k in "ade":
        r0 = {"status": "untested"} if untested else {"n_pairs": 30, "over_both_orders": over_both.get(k, 0), "over_one_order": over_one.get(k, 0), "cells": []}
        out[k] = {"rounds": [{"round": 0, "n_over": over_both.get(k, 0)}, {"round": 1, "n_over": later_over.get(k, 0)}, {"round": 2, "n_over": 0}],
                  "round0_two_orders": r0}
    return out


def ep_rec(evaluable=3, over_rep=0, over_unrep=0, batch_both=0):
    return {"own": {"items": 5, "items_evaluable": evaluable, "n_pairs": 40, "max_abs": 0.25 if over_rep else 0.0, "position": None,
                    "items_over_replayed": over_rep, "items_over_unreplayed": over_unrep, "over_cells": []},
            "batch_two_orders": {"b": {"over_both_orders": batch_both}, "b_last": {"over_both_orders": 0}}}


def rec3(ss=None, null_ok=True, ic=None, sk=None, ep=None, fs_items=None, b_cells=None, self_items=None, **kw):
    """A J2V version-3 record: version 2's fields (TE.natv_rec) plus the version-3 fields."""
    rec = TE.natv_rec(**kw)
    for c, M in rec.items():
        if "reused_from" in M:
            continue
        M.update({"self_single": copy.deepcopy(ss) if ss is not None else strata(), "own_path_null": {"status": "ok" if null_ok else "fail"},
                  "input_change": copy.deepcopy(ic) if ic is not None else ic_rec(), "suffix_keys": copy.deepcopy(sk) if sk is not None else sk_rec(),
                  "early_pos": copy.deepcopy(ep) if ep is not None else ep_rec(), "firstslot_items": copy.deepcopy(fs_items or []),
                  "b_cells": copy.deepcopy(b_cells or []), "self_items": copy.deepcopy(self_items or []), "j2v_version": 3})
    return rec


def j2_ade(k, mx=0.0, wit_replay=None):
    """J2 native record with (k) maximum mx and, optionally, one witness whose same-input replay is wit_replay."""
    r = TE.j2_native()
    e = r["edits"][k]
    e["max_abs_native"] = mx
    if wit_replay is not None:
        e["rounds"] = [{"witness": [{"row": 0, "t": 2, "u": 3, "s0": 3, "s1": 3, "edit": k, "dp_native": mx, "dp_native_replay": wit_replay}], "same_attempt": []}]
        e["n_witness"] = 1 if abs(wit_replay) >= TAU else 0
    return r


# ---------------------------------------------------------------- plan:197 synthetic acceptance (one complete three-slot occurrence)
S0, S1, ROW, U = 4, 6, 2, 5


def j2_cells(vec, replay=True, summary_only=False):
    """J2 (b) cells of the occurrence: per-slot |dp| vector; listed only at crossings (as kt19d_validate's compare_edit);
    'each row independent, each same-input replay successful' -> dp_native_replay and dp_native_isolated equal dp."""
    if summary_only:
        r = TE.j2_native(b_max=max(vec))
        r["edits"]["b"]["n_same_attempt"] = sum(1 for v in vec if v >= TAU)
        r["edits"]["b"]["max_position"] = [0, ROW, S0 + vec.index(max(vec))]
        return r
    cells = []
    for j, v in enumerate(vec):
        if v >= TAU:
            c = {"row": ROW, "t": S0 + j, "u": U, "s0": S0, "s1": S1, "edit": "b", "dp_native": v}
            if replay:
                c.update(dp_native_replay=v, dp_native_isolated=v)
            cells.append(c)
    return TE.j2_native(b_max=max(vec), same_cells=cells)


def j2v_item(vec):
    """J2V version-3 (b) record of the same occurrence: own-only per slot with replays, batch per slot."""
    d = {str(S0 + j): v for j, v in enumerate(vec)}
    first = vec[0] >= TAU
    later = any(v >= TAU for v in vec[1:])
    cls = "first_slot_witness" if first else ("later_only" if later else "no_response")
    it = {"round": 0, "row": ROW, "u": U, "s0": S0, "s1": S1, "row_type": "padded", "first_scored": True, "complete": True,
          "dp_batch": dict(d), "dp_own": dict(d), "dp_own_replay": dict(d), "class": cls, "uid": "7", "segment": 0, "n_slots": 3, "distinct_kcs": 3}
    fa = TE.fa_rec(first=vec[0], fwit=int(first), later=max(vec[1:]) if later else 0.0, lwit=int(later), attributable=1)
    bcs = [{"round": 0, "row": ROW, "uid": "7", "segment": 0, "u": U, "s0": S0, "s1": S1, "multi": True, "t": S0 + j, "dp_batch": v} for j, v in enumerate(vec)]
    return dict(fs_items=[it], b_cells=bcs, fa=fa, bs=TE.bs_rec(raw=max(vec)))


def test_units():
    M3 = lambda **kw: rec3(**kw)["init0"]
    # ---------------------------------------------------------------- plan:197 (1E-G4-7a supplement)
    j2v_vec = (0.75 * TAU, 1.25 * TAU, 0.25)
    j2_vec = (1.25 * TAU, 0.75 * TAU, 0.25)
    case = {"J2 first-slot witness (J2 (1.25, 0.75, 0.25) tau / J2V (0.75, 1.25, 0.25) tau)": (j2_cells(j2_vec), M3(**j2v_item(j2v_vec)), "排除：合格编辑有可重放见证", 1),
            "J2 keeps only the maximum, its position and the crossing count": (j2_cells(j2_vec, summary_only=True), M3(**j2v_item(j2v_vec)), "未决：越阈来源未分清", 1),
            "both runs (0.75, 1.25, 0.25) tau, slots and attribution complete": (j2_cells(j2v_vec), M3(**j2v_item(j2v_vec)), "计入", 1)}
    got = []
    for nm, (r_, m_, want, v3c) in case.items():
        d = V.nnat_decision_v2(r_, m_)
        d3 = V.NNAT_V1(r_, m_)
        got.append(int(d["counts"]))
        check(f"plan:197 {nm} -> {want}; version 3's table counted {v3c}", d["verdict"] == want and int(d3["counts"]) == v3c
              and d["table_version"].startswith("N_nat 判定表 v2"), f"{d['verdict']} / v3 {d3['verdict']}")
    check("plan:197 synthetic acceptance: 0, 0, 1 (version 3's table: 1, 1, 1)", got == [0, 0, 1], str(got))
    rc = V.nnat_decision_v2(j2_cells(j2_vec), M3(**j2v_item(j2v_vec)))["j2_reconciliation_plan197"]
    check("plan:197: the reconciliation lists the J2 crossings and their classes (first-slot witness 1, later slot unreconciled 1)",
          rc["j2_crossings"] == 2 and rc["witness"] == 1 and rc["unreconciled"] == 1, json.dumps({k: rc[k] for k in ("j2_crossings", "witness", "unreconciled")}))
    # J2's real shape: same-attempt cells at later slots without replay; J2V recomputes the batch and replays the own-only edit
    real = TE.j2_native(0.25, TE.SAME)
    itv = {"round": 0, "row": 2, "u": 6, "s0": 5, "s1": 6, "first_scored": True, "complete": True, "dp_batch": {"5": 0.0, "6": 0.25},
           "dp_own": {"5": 0.0, "6": 0.25}, "dp_own_replay": {"5": 0.0, "6": 0.25}, "class": "later_only"}
    itv2 = dict(itv, row=7, u=5)
    bcs = [{"round": 0, "row": r_, "t": t, "dp_batch": v, "u": u_, "s0": 5, "s1": 6} for r_, u_ in ((2, 6), (7, 5)) for t, v in ((5, 0.0), (6, 0.25))]
    ok_rec = M3(fs_items=[itv, itv2], b_cells=bcs, bs=TE.bs_rec(raw=0.25), fa=TE.fa_rec(later=0.25, lwit=2))
    d = V.nnat_decision_v2(real, ok_rec)
    check("plan:197 with J2's real cell shape (same-attempt, no replay): J2V's batch recomputation replays and its own-only edit attributes the "
          "later-slot crossings -> later-slot-only, counts", d["verdict"] == "计入" and d["j2_reconciliation_plan197"]["later_only"] == 2, d["verdict"])
    off = M3(fs_items=[itv, itv2], b_cells=[dict(b, dp_batch=(0.2499 if b["t"] == 6 else 0.0)) for b in bcs], bs=TE.bs_rec(raw=0.2499),
             fa=TE.fa_rec(later=0.2499, lwit=2))
    d = V.nnat_decision_v2(real, off)
    check("1E-J2V-17: a J2V recomputation that crosses but does not repeat J2's value within 1e-6 (0.2499 vs 0.25) is no replay of J2's cell -> "
          "unreconciled, undecided", d["verdict"] == "未决：越阈来源未分清" and d["j2_reconciliation_plan197"]["unreconciled"] == 2, d["verdict"])
    d = V.nnat_decision_v2(real, dict(ok_rec, _cross_run_identity=False))
    check("1E-J2V-17: for a model whose construction identity is not verified, J2V records neither replay nor attribute J2's cells -> the "
          "reconciled case becomes undecided", d["verdict"] == "未决：越阈来源未分清" and "not verified" in d["j2_reconciliation_plan197"]["cross_run_identity"],
          d["verdict"])
    d = V.nnat_decision_v2(j2_cells(j2_vec), dict(M3(**j2v_item(j2v_vec)), _cross_run_identity=False))
    check("1E-J2V-17: J2's own replay and isolated edit still make a first-slot witness without J2V (excluded)", d["verdict"] == "排除：合格编辑有可重放见证",
          d["verdict"])
    no_items = M3(bs=TE.bs_rec(raw=0.25), fa=TE.fa_rec(later=0.25, lwit=2))
    d = V.nnat_decision_v2(real, no_items)
    check("plan:197: the same J2 cells without J2V item records (first slot not shown scored) -> unreconciled, undecided",
          d["verdict"] == "未决：越阈来源未分清" and d["j2_reconciliation_plan197"]["unreconciled"] == 2, d["verdict"])
    first_real = TE.j2_native(0.25, TE.SAME_FIRST)
    d = V.nnat_decision_v2(first_real, M3(fs_items=[dict(itv, dp_own={"5": 0.25, "6": 0.0}, dp_own_replay={"5": 0.25, "6": 0.0},
                                                       dp_batch={"5": 0.25, "6": 0.0}, class_="x")],
                                          b_cells=[dict(b, dp_batch=(0.25 if b["t"] == 5 else 0.0)) for b in bcs], bs=TE.bs_rec(raw=0.25),
                                          fa=TE.fa_rec(first=0.25, fwit=1)))
    check("plan:197: a J2 first-slot crossing replayed by J2V's batch recomputation and attributed by J2V's own-only replay -> excluded",
          d["verdict"] == "排除：合格编辑有可重放见证", d["verdict"])
    # version-3 J2V single-slot part: own-only edits replace the batch reading
    d = V.nnat_decision_v2(TE.j2_native(), M3(ss=strata(sampled_single_slot_single_kc={"own_over_replayed": 1, "max_abs_own": 2 ** -18})))
    check("plan:201 in the decision table: a replayed own-only crossing of a single-slot target -> excluded", d["verdict"] == "排除：合格编辑有可重放见证", d["verdict"])
    si = [{"source": "sampled", "round": 0, "row": 3, "t": 5, "dp_batch": 0.3, "dp_own": 0.0, "dp_own_replay": None}]
    jb = TE.j2_native(0.3, (), [{"row": 3, "t": 5, "u": 5, "edit": "b", "dp_native": 0.3, "dp_native_replay": 0.3, "dp_native_isolated": 0.0}])
    mb = M3(bs=TE.bs_rec(mx=0.3, wit=1, raw=0.3), self_items=si, b_cells=[{"round": 0, "row": 3, "t": 5, "dp_batch": 0.3}])
    d = V.nnat_decision_v2(jb, mb)
    check("1E-G4-7a: a single-slot crossing only in the batch edit (J2 replays it, own-only 0 in J2 and J2V) is unclassified, undecided "
          "(version 3's table: excluded)", d["verdict"] == "未决：越阈来源未分清" and V.NNAT_V1(jb, mb)["verdict"].startswith("排除")
          and d["j2_reconciliation_plan197"]["unreconciled"] == 1, d["verdict"])
    jn = TE.j2_native(0.3, (), [{"row": 3, "t": 5, "u": 5, "edit": "b", "dp_native": 0.3, "dp_native_replay": 0.0}])
    d = V.nnat_decision_v2(jn, M3(bs=TE.bs_rec(raw=0.3)))
    check("1E-G4-7a: a qualified J2 crossing that its replay does not repeat (J2V shows nothing at that key) -> '未决：合格越阈未复现'",
          d["verdict"] == "未决：合格越阈未复现", d["verdict"])
    d = V.nnat_decision_v2(TE.j2_native(), M3(null_ok=False, ss=strata(end_full={"own_over_replayed": 1, "max_abs_own": 0.5})))
    check("own path not reproducing the fact scores: own-only crossings become unclassified (undecided, not excluded)", d["verdict"] == "未决：越阈来源未分清", d["verdict"])
    check("everything below 1e-6 with a version-3 record -> counts", V.nnat_decision_v2(TE.j2_native(), M3())["verdict"] == "计入")
    # ---------------------------------------------------------------- plan:193 (1E-G4-5c)
    ok = V.eff_coverage(rec3())
    z = V.eff_coverage(rec3(ic=ic_rec(zero=("d",))))
    n2 = V.eff_coverage(TE.natv_rec())
    check("plan:193: effective coverage in (a)(d)(e) of both modes -> ok; (d) with 0 effective pairs -> 0 with reason; a version-2 record -> "
          "'有效覆盖未核（缺逐行输入实变记录）'", ok["ok"] and not z["ok"] and any("(d) 零有效覆盖" in p for p in z["problems"]) and not n2["ok"]
          and any("缺逐行输入实变记录" in p for p in n2["problems"]), json.dumps(z["problems"][:2], ensure_ascii=False))
    # ---------------------------------------------------------------- plan:200 (1E-G4-7c), per edit
    for k in "ade":
        c1 = V.cross_run({c: j2_ade(k, 0.75 * TAU) for c in E.COND_RO}, rec3(sk=sk_rec(over_both={k: 1})))
        c2 = V.cross_run({c: j2_ade(k, 1.25 * TAU, 1.25 * TAU) for c in E.COND_RO}, rec3())
        c3 = V.cross_run({c: j2_ade(k, 0.75 * TAU) for c in E.COND_RO}, rec3(sk=sk_rec(over_one={k: 1})))
        c4 = V.cross_run({c: j2_ade(k, 0.75 * TAU) for c in E.COND_RO}, rec3())
        c5 = V.cross_run({c: j2_ade(k, 0.75 * TAU) for c in E.COND_RO}, TE.natv_rec())
        check(f"plan:200 ({k}): J2 0.75 tau / J2V 1.25 tau both orders -> 排除; swapped -> 排除; the only crossing without its replay -> 未决; "
              f"both 0.75 tau -> 通过; no J2V suffix record -> '后缀仅按 J2 判'",
              (c1["verdict"], c2["verdict"], c3["verdict"], c4["verdict"], c5["verdict"]) == ("排除", "排除", "未决", "通过", "后缀仅按 J2 判"),
              str((c1["verdict"], c2["verdict"], c3["verdict"], c4["verdict"], c5["verdict"])))
    c6 = V.cross_run({c: j2_ade("a", 1.25 * TAU, 0.0) for c in E.COND_RO}, rec3())
    check("plan:200: a J2 crossing whose replay does not repeat it -> 未决", c6["verdict"] == "未决", c6["verdict"])
    # ---------------------------------------------------------------- plan:201, 202 (1E-G4-21a)
    clean = V.own_coverage(rec3())
    check("plan:201-202: clean model, every layer non-empty and own-verified below 1e-6 -> single-KC own pass and all five layers",
          clean["single_kc_pass"] and all(clean["layer_pass"].values()) and len(clean["covered_types"]) == 5, json.dumps(clean["per_condition"], ensure_ascii=False)[:300])
    v2r = V.own_coverage(TE.natv_rec())
    check("plan:201: with version-2 records (batch flips only, both joint flips 0) the own result stays unverified", not v2r["single_kc_pass"]
          and all(s.startswith("有目标但本人未核") for s in v2r["per_condition"]["init0"].values()))
    w = V.own_coverage(rec3(ss=strata(sampled_single_slot_single_kc={"own_over_replayed": 1, "max_abs_own": 2 ** -18})))
    check("plan:201 16-row fixture as a record: the own-only +2^-18 replay at a target outside the single-row replay subset -> layer excluded, "
          "single-KC pass 0", not w["single_kc_pass"] and "sampled_single_slot_single_kc" in w["excluded_layers"])
    half = V.own_coverage(rec3(rerand_reuse=True, ss=strata(sampled_single_slot_single_kc={"eligible": 1, "own_finite": 1},
                                                           sampled_single_slot_multi_kc={"eligible": 1, "own_finite": 0, "missing": 1})))
    check("plan:202: single-label question verified, single-slot double-label question with only the joint flip -> single-slot own coverage 1/2, "
          "the multi-KC layer 'has targets, own unverified'", half["single_slot_own_coverage"] == "1/2"
          and half["per_condition"]["init0"]["sampled_single_slot_multi_kc"] == "有目标但本人未核", half["single_slot_own_coverage"])
    ex = V.own_coverage(rec3(ss=strata(sampled_single_slot_multi_kc={"own_over_replayed": 2, "max_abs_own": 0.25})))
    check("plan:202: an own crossing replayed in the single-slot multi-KC layer excludes that layer; the single-KC pass is kept",
          not ex["layer_pass"]["sampled_single_slot_multi_kc"] and ex["single_kc_pass"] and ex["excluded_layers"] == ["sampled_single_slot_multi_kc"])
    zero = V.own_coverage(rec3(ss=strata(end_padded={"eligible": 0, "own_finite": 0})))
    check("plan:201: an empty necessary layer (no padded row-end target) -> '零合格', single-KC pass 0",
          not zero["single_kc_pass"] and zero["per_condition"]["init0"]["end_padded"] == "零合格")
    # ---------------------------------------------------------------- plan:196, 199 (1E-G4-24)
    early = {"A": V.early_diag(rec3(ep=ep_rec(over_rep=1))), "B": V.early_diag(rec3(ep=ep_rec(evaluable=0))), "C": V.early_diag(rec3(ep=ep_rec()))}
    t1 = V.cross_table(["A", "B"], early)
    early2 = {"A": V.early_diag(rec3(ep=ep_rec())), "B": early["B"], "C": V.early_diag(rec3(ep=ep_rec(over_rep=1)))}
    t2 = V.cross_table(["A", "B"], early2)
    check("plan:199: A, B in both pass lists, C fails another check, B not evaluated: pass 2, unevaluated 1; moving the only +0.25 own witness "
          "from A to C changes witness / evaluable from 1/1 to 0/1",
          (t1["pass_total"], t1["own_early_unevaluated"], t1["witness_over_evaluable"]) == (2, 1, "1/1")
          and (t2["pass_total"], t2["own_early_unevaluated"], t2["witness_over_evaluable"]) == (2, 1, "0/1"), f"{t1} / {t2}")
    bo = V.cross_table(["A"], {"A": V.early_diag(rec3(ep=ep_rec(batch_both=1)))})
    check("plan:196: a batch-only early response is marked apart, not counted as an own witness; a version-2 record -> 未测",
          bo["batch_only_marked"] == ["A"] and bo["with_replayable_witness"] == 0 and V.early_diag(TE.natv_rec())["status"] == "未测")


def test_pipeline(tmp):
    """The version-4 rules installed into p2_stats3e_v3 on the synthetic kit; g2be through p2_stats3e_v4.main."""
    TE.NATIVE_PATCH.clear()
    for m in ("akt", "dkt", "stablekt"):
        for c in E.COND_RO:
            TE.NATIVE_PATCH[("nips_task34", m, c)] = {"b": {"max_abs_native": 0.25, "n_same_attempt": 2, "rounds": [{"witness": [], "same_attempt": TE.SAME}]}}
    base = tmp / "base4"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            TE.make_kit(base)
    finally:
        TE.NATIVE_PATCH.clear()
    itv = {"round": 0, "row": 2, "u": 6, "s0": 5, "s1": 6, "first_scored": True, "complete": True, "dp_batch": {"5": 0.0, "6": 0.25},
           "dp_own": {"5": 0.0, "6": 0.25}, "dp_own_replay": {"5": 0.0, "6": 0.25}, "class": "later_only"}
    bcs = [{"round": 0, "row": r_, "t": t, "dp_batch": v} for r_ in (2, 7) for t, v in ((5, 0.0), (6, 0.25))]
    sib = dict(fs_items=[itv, dict(itv, row=7, u=5)], b_cells=bcs, bs=TE.bs_rec(raw=0.25), fa=TE.fa_rec(later=0.25, lwit=2))
    recs = {("akt", "nips_task34"): rec3(**sib),                                                   # sibling copy reconciled -> N_nat
            ("dkt", "nips_task34"): rec3(bs=TE.bs_rec(raw=0.25), fa=TE.fa_rec(later=0.25, lwit=2)),  # no item records -> undecided
            ("sparsekt", "nips_task34"): rec3(ic=ic_rec(zero=("e",))),                             # N_nat but no effective (e) coverage
            ("simplekt", "nips_task34"): rec3(ep=ep_rec(over_rep=1)),                              # N_nat with an own early witness
            ("saint", "nips_task34"): TE.natv_rec(),                                               # version-2 record: N_nat, parallel counts unverified
            ("sakt", "nips_task34"): rec3(sk=sk_rec(over_both={"a": 1})),                          # N_nat, cross-run excluded
            ("stablekt", "nips_task34"): rec3(**sib)}                                              # as akt, but construction identity unverified
    check("1E-J2V-17: no library model is registered as construction-identity unverified (all 32 checked)", V.IDENTITY_UNVERIFIED == frozenset())
    saved_unv = V.IDENTITY_UNVERIFIED
    V.IDENTITY_UNVERIFIED = frozenset({"stablekt"})          # fixture only: exercise the rule on one model
    k = TE.fresh(base, tmp, "k4")
    V.install()
    E.NATV_RECORDS.clear(); E.NATV_RECORDS.update(recs)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rc, so, r, b, out = TE.run(k, "g4e")
    finally:
        E.NATV_RECORDS.clear()
        V.uninstall()
    T = r["tables"]["g4e (addendum 1e part 2)"] if r else {}
    Nn = T.get("N_1E-G4-2", {}).get("nips_task34", {})
    row = lambda m: TE.lib_row(r, m, "nips_task34")
    check("pipeline: N_nat on NIPS34 = akt (later-slot copy reconciled item by item) + sparsekt + simplekt + saint + sakt = 5; dkt (J2 crossings "
          "without J2V item records) adds 0; decision table v2 named",
          rc == 0 and Nn.get("N_nat") == 5 and row("akt")["counts_in"]["N_nat"] and not row("dkt")["counts_in"]["N_nat"]
          and T.get("N_nat_decision_table_version", "").startswith("N_nat 判定表 v2"),
          json.dumps({m: row(m)["native_1E-G4-5_7"]["decision_table_plan187"]["init0"]["verdict"] for m in ("akt", "dkt", "saint")}, ensure_ascii=False) if r else so)
    check("pipeline 1E-J2V-17 (fixture sets stablekt as unverified): stablekt with akt's records (J2 later-slot crossings reconciled by J2V) "
          "is undecided; akt counts", r is not None and row("stablekt")["native_1E-G4-5_7"]["decision_table_plan187"]["init0"]["verdict"]
          == "未决：越阈来源未分清" and not row("stablekt")["counts_in"]["N_nat"] and row("akt")["counts_in"]["N_nat"])
    check("pipeline plan:193: effective coverage pass = 3 (akt, simplekt, sakt); sparsekt (no effective (e)) and saint (version-2 record) listed as unverified",
          Nn.get("effective_coverage_pass (plan:193)") == 3 and Nn.get("effective_coverage_unverified_in_N_nat") == ["saint", "sparsekt"],
          str({k_: Nn.get(k_) for k_ in ("effective_coverage_pass (plan:193)", "effective_coverage_unverified_in_N_nat")}))
    check("pipeline plan:201-202: own single-KC pass 4 (saint has no own-only records); five layers counted; single-slot own coverage reported",
          Nn.get("own_single_kc_pass (plan:201)") == 4 and len(Nn.get("own_pass_by_layer (plan:202)", {})) == 5
          and Nn.get("single_slot_own_coverage_in_N_nat (plan:202)") == "32/32", str(Nn.get("own_pass_by_layer (plan:202)")))
    check("pipeline plan:200: saint has no J2V suffix record -> no cross-run count, the registered N_nat labelled '后缀仅按 J2 判'",
          Nn.get("cross_run_pass (plan:200)") is None and "后缀仅按 J2 判" in Nn.get("N_nat_suffix_source (plan:200)", ""))
    ct = Nn.get("early_position_cross_table (plan:199)", {})
    check("pipeline plan:199: N_nat list pass 5, own early evaluable 4 (saint not evaluated), witness 1 (simplekt); effective-coverage list 3, witness 1",
          ct.get("N_nat", {}).get("pass_total") == 5 and ct["N_nat"]["own_early_unevaluated"] == 1 and ct["N_nat"]["witness_over_evaluable"] == "1/4"
          and ct.get("effective_coverage_pass", {}).get("witness_over_evaluable") == "1/3", json.dumps(ct, ensure_ascii=False)[:300])
    # without saint's version-2 record the cross-run count is reported
    recs2 = dict(recs)
    recs2[("saint", "nips_task34")] = rec3()
    k = TE.fresh(base, tmp, "k4b")
    V.install()
    E.NATV_RECORDS.clear(); E.NATV_RECORDS.update(recs2)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rc, so, r2, b, out = TE.run(k, "g4e")
    finally:
        E.NATV_RECORDS.clear()
        V.uninstall()
    N2_ = r2["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"] if r2 else {}
    check("pipeline plan:200: with version-3 records everywhere the cross-run count is 3 (akt, simplekt, saint; sakt excluded by J2V, sparsekt lacks "
          "coverage); the registered N_nat stays 5", rc == 0 and N2_.get("cross_run_pass (plan:200)") == 3 and N2_.get("N_nat") == 5, str(N2_.get("cross_run_pass (plan:200)")))
    V.IDENTITY_UNVERIFIED = saved_unv
    k = TE.fresh(base, tmp, "k4c")
    V.install()
    E.NATV_RECORDS.clear(); E.NATV_RECORDS.update(recs)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rc, so, r3, b, out = TE.run(k, "g4e")
    finally:
        E.NATV_RECORDS.clear()
        V.uninstall()
    row3 = lambda m: TE.lib_row(r3, m, "nips_task34")
    check("1E-J2V-17 with the registered (empty) set: stablekt with akt's records is reconciled like akt and counts (NIPS34 N_nat 6)",
          rc == 0 and row3("stablekt")["counts_in"]["N_nat"] and r3["tables"]["g4e (addendum 1e part 2)"]["N_1E-G4-2"]["nips_task34"]["N_nat"] == 6)
    kp = TE.fresh(base, tmp, "k4p")
    with contextlib.redirect_stdout(io.StringIO()):
        rcp, _, rp, _, _ = TE.run(kp, "g4e")
    check("pipeline: the registered tables (frozen read_g4) equal those of p2_stats3e_v3 alone; version 3's module is restored after uninstall()",
          rcp == 0 and json.dumps(rp["tables"]["g4"], sort_keys=True) == json.dumps(r["tables"]["g4"], sort_keys=True)
          and E.nnat_decision is V.NNAT_V1 and "v4_rules" not in rp["tables"]["g4e (addendum 1e part 2)"])
    # g2be through p2_stats3e_v4.main
    k = TE.fresh(base, tmp, "k4g")
    (k / "ours" / "prereg" / "prereg_addendum1e_part2_v4.md").write_text(f"| study/p2_stats3e_v4.py | {V.md5_raw(P2 / 'p2_stats3e_v4.py')} |\n", encoding="utf-8")
    args = ["--group", "g2be", "--kit", str(k), "--out", str(k / "o_g2be"), "--require_registration", str(k / "ours" / "prereg" / "prereg_addendum1e_part2_")]
    with contextlib.redirect_stdout(io.StringIO()):
        rc = V.main(args)
    rg = json.load(open(k / "o_g2be" / "result.json", encoding="utf-8")) if rc == 0 else None
    note = (rg or {}).get("tables", {}).get("g2be (addendum 1e part 2)", {}).get("validation_round_selection_plan89", {})
    check("plan:89: g2be through version 4 carries the note '验证选轮的贡献未核' (per fold '未核'); the ledger has a v4_rules line",
          rc == 0 and note.get("per_fold") == "未核" and "验证选轮的贡献未核" in note.get("note", "")
          and "v4_rules" in (k / "logs" / "p2_access_ledger.tsv").read_text(encoding="utf-8"), f"rc {rc}")
    k = TE.fresh(base, tmp, "k4r")
    with contextlib.redirect_stdout(io.StringIO()):
        rc1 = V.main(["--group", "g2be", "--kit", str(k), "--out", str(k / "o"), "--require_registration", str(k / "ours" / "prereg" / "prereg_addendum1e_part2_")])
        rc2 = V.main(["--group", "g4e", "--kit", str(k), "--out", str(k / "o2")])
        rc3 = V.main(["--group", "cl0e", "--kit", str(k), "--out", str(k / "o3")])
    check("version 4 refuses g2be without a registration copy carrying its MD5 (exit 2), and does not read g4e (only via j2v4) or cl0e (exit 2)",
          (rc1, rc2, rc3) == (2, 2, 2) and not (k / "o" / "result.json").exists(), str((rc1, rc2, rc3)))


def main():
    keep = "--keep" in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="p2s3e4_fixture_", dir=str(HERE)))
    print(f"test_p2_stats3e_v4: p2_stats3e_v4 {V.md5_raw(P2 / 'p2_stats3e_v4.py')}; p2_stats3e_v3 {V.md5_raw(P2 / 'p2_stats3e_v3.py')}; "
          f"this file {V.md5_raw(Path(__file__))}", flush=True)
    try:
        test_units()
        test_pipeline(tmp)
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
    print(f"P2_STATS3E_V4_TESTS {n_ok}/{len(RES)} {'PASS' if n_ok == len(RES) else 'FAIL'}", flush=True)
    return 0 if n_ok == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
