"""This study, addendum 1e part 2, reading code version 4: the rules of rounds 24-27 (plan_p2.md:193, 196, 197, 199, 200,
201, 202; candidate 1E-G4-5c, 1E-G4-7a supplement, 1E-G4-7c, 1E-G4-21a, 1E-G4-24) and the round-24 note of plan:89 on
top of p2_stats3e_v3.py, which is imported unchanged after its MD5 check (and with it the frozen p2_stats3.py,
p2_stats2.py and kt19d_validate.py; exit 4 on any mismatch).  Written before any G4, kt19d, J2V, g4cl, cl0 or g2b reading.

What changes (version 3's functions are replaced at run time in the imported module, never edited):
  nnat_decision (N_nat decision table v2, plan:197).  Version 3 took the J2V classification whenever J2's raw (b) maximum
    and J2V's recomputed maximum agreed within 1e-6.  Version 4 reconciles every J2 (b) crossing item by item against the
    J2V record of the same key (mode, round, row = uid and segment, occurrence s0..s1, scored slot t, edit scope):
      - a replayed crossing at the first slot of a complete occurrence (or at a single-slot target) whose attribution to
        the learner is shown (J2's own-only replay dp_native_isolated, or J2V's own-only edit of the same key with its
        replay) is a witness: the row adds 0 (excluded);
      - a crossing at a later slot counts as later-slot-only (disclosed, not excluding) only when J2's complete cell list
        shows the same occurrence's first slot below 1e-6, J2V shows that first slot scored in a complete occurrence, and
        the later crossing itself is replayed and attributed; otherwise it is unreconciled (undecided, adds 0);
      - a J2 record that keeps only maxima, positions or counts (the round maximum is not among its listed cells, or the
        witness list is truncated) cannot be reconciled: its maximum is unreconciled (undecided, adds 0).
    With J2V version-3 records the single-slot (b) part is the own-only edit: a replayed own crossing is a witness, an
    unreplayed one undecided, and a crossing seen only in the batch edit is unclassified (1E-G4-7a: 'only in the batch
    edit, own-only below threshold').  Everything else of table v1 is kept.  Table version 'N_nat 判定表 v2'.
  effective coverage (plan:193): per model x dataset, both seed-0 modes and (a)(d)(e), at least one effective cut (a used
    input field changed in the edited row after s1, finite native prefix pairs); counted within N_nat.
  own coverage by type (plan:201, 202): per stratum (sampled single-slot single-KC, sampled single-slot multi-KC,
    expanded occurrence's first slot, end of full row, end of padded row) eligible / finite own / replayable own crossings /
    batch-only / missing; a layer passes when non-empty, fully own-verified and below 1e-6 in both modes; the single-KC
    own pass needs the sampled single-KC and both row-end layers; a replayable own crossing excludes the model from every
    pass covering that layer; single-slot own coverage = own-verified / eligible single-slot targets.
  cross-run count (plan:200): J2 and J2V (round 0 in two independent call orders; rounds 1-2 unreplayed); any replayed
    qualified crossing excludes, any other crossing is undecided; without J2V suffix records the registered N_nat is
    labelled 'the strict-suffix evidence is J2's only'.  The registered N_nat is unchanged.
  early-position diagnosis and the RQ3 cross table (plan:196, 199): descriptive only.
  g2be (plan:89): table note 'the contribution of validation-round selection is not verified'.

Version 4 does not read g4e alone: g4e is read through p2_stats3e_j2v4.py (which binds the J2V version-3 outputs and calls
these rules); g2be is read with this file; g4cle and cl0e are read with p2_stats3e_v3.py.
python -I study/p2_stats3e_v4.py --group g2be --names_only
python -I study/p2_stats3e_v4.py --group g2be --require_registration <ROOT>/ours/prereg/prereg_addendum1e_part2_
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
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
FROZEN = {"p2_stats3e_v3.py": "68ce2d82298903f3813325d00ec024af", "p2_stats3.py": "48fadda58fb6adddc85c9c6b8557212b",
          "p2_stats2.py": "d65080d936eea43ba5b7811d4d2174fe", "kt19d_validate.py": "3354a55926153a5e8c100fb58d2d8220"}
TOL = 1e-6
TABLE_VERSION = "N_nat 判定表 v2（plan:187、197；p2_stats3e 第 4 版）"
LAYERS = {"sampled_single_slot_single_kc": "抽样目标：单槽单 KC", "sampled_single_slot_multi_kc": "抽样目标：单槽多 KC",
          "expanded_first_slot": "抽样目标：展开题的物理首槽", "end_full": "满行实际末位（完整单 KC）", "end_padded": "补齐行实际末位（完整单 KC）"}
SINGLE_KC_LAYERS = ("sampled_single_slot_single_kc", "end_full", "end_padded")
SUFFIX_SOURCE = "严格后缀 (a)(d)(e) 的证据取自 J2（1E-G4-7a 的合格部分；1E-G4-7c，plan:200）"
# 1E-J2V-17 (synthetic shapes): J2 and J2V version 3 build bit-identical networks from the same seed for all 32 library models
# on both datasets (27 on CPU; the five GPU-only models extrakt, fluckt, folibikt, lefokt_akt,
# stablekt on an RTX A6000).  A model listed here would have its cross-run replay 'not verified': J2V's
# records of a key would neither replay nor attribute J2's crossing at that key.  No model is listed.
IDENTITY_UNVERIFIED = frozenset()
NATV_ABSENT_V4 = ("补充原生验证（kt19d_natv3）未运行或未登记：编辑身份未核（plan:169），满行与补齐行末位 (b) 未测（plan:185），"
                  "多 KC 题首槽未判读（plan:186）；对 N_nat 加 0（1E-G4-5a）")


def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


def _load_v3():
    for f, want in FROZEN.items():
        got = md5_raw(HERE / f) if (HERE / f).exists() else "missing"
        if got != want:
            print(f"[p2_stats3e_v4] REFUSED: {f} MD5 {got} is not the registered {want}; nothing listed or opened", flush=True)
            sys.exit(4)
    sys.path.insert(0, str(HERE))
    import p2_stats3e_v3 as e3
    if Path(e3.__file__).resolve() != (HERE / "p2_stats3e_v3.py").resolve():
        print("[p2_stats3e_v4] REFUSED: imported p2_stats3e_v3 is not the checked file", flush=True)
        sys.exit(4)
    return e3


E = _load_v3()
NNAT_V1 = E.nnat_decision                      # version 3's decision table v1, captured before install()
num = E.num
COND_RO = E.COND_RO


def big(x):
    return x is not None and abs(x) >= TOL


def cond_record(rec_v, c):
    """The J2V record of one condition, following 'reused_from' (as natv_eval)."""
    if not isinstance(rec_v, dict):
        return None
    M = rec_v.get(c)
    if isinstance(M, dict) and M.get("reused_from") in COND_RO and M.get("reused_from") != c:
        M = rec_v.get(M["reused_from"])
    return M if isinstance(M, dict) and "error" not in M else None


def is_v3(M):
    return isinstance(M, dict) and isinstance(M.get("self_single"), dict) and isinstance(M.get("b_cells"), list)


# ===================================================================================================== plan:197 reconciliation
def j2v_index(M):
    """J2V keys: batch dp per (round, row, t); own-only dp and replay per (round, row, t); first-slot status per (round, row)."""
    bc, own, first = {}, {}, {}
    if not isinstance(M, dict):
        return bc, own, first
    for c in M.get("b_cells") or []:
        bc[(c.get("round"), c.get("row"), c.get("t"))] = num(c.get("dp_batch"))
    for it in M.get("firstslot_items") or []:
        k = (it.get("round"), it.get("row"))
        first[k] = {"s0": it.get("s0"), "first_scored": it.get("first_scored"), "complete": it.get("complete")}
        rp = it.get("dp_own_replay") or {}
        for t, v in (it.get("dp_own") or {}).items():
            own[(k[0], k[1], int(t))] = (num(v), num(rp.get(t, rp.get(str(t)))) if rp else None)
        for t, v in (it.get("dp_batch") or {}).items():
            bc.setdefault((k[0], k[1], int(t)), num(v))
    for it in M.get("self_items") or []:
        if it.get("source") == "sampled":
            own[(it.get("round"), it.get("row"), it.get("t"))] = (num(it.get("dp_own")), num(it.get("dp_own_replay")))
    return bc, own, first


def reconcile_j2_b(r, M):
    """plan:197: every J2 (b) crossing (|dp| >= 1e-6) against the J2V record of the same key."""
    e = ((r or {}).get("edits") or {}).get("b") or {}
    rounds = e.get("rounds") or []
    raw = num(e.get("max_abs_native"))
    out = {"j2_crossings": 0, "witness": 0, "qualified_unresolved": 0, "later_only": 0, "unreconciled": 0,
           "max": {"witness": 0.0, "qualified_unresolved": 0.0, "later_only": 0.0, "unreconciled": 0.0},
           "incomplete_rounds": [], "nonfinite": raw is None, "cells": [], "tau": TOL}
    if raw is None:
        return out
    cross_ok = not (isinstance(M, dict) and M.get("_cross_run_identity") is False)
    out["cross_run_identity"] = "verified (1E-J2V-17)" if cross_ok else "not verified (1E-J2V-17): J2V records do not replay or attribute J2 cells"
    bc, own, first = j2v_index(M)
    if not cross_ok:
        bc, own = {}, {}                                    # first-slot scoring and completeness stay: J2V's own facts about the row
    listed = []
    for k, rd in enumerate(rounds):
        cs = [(c, "same_attempt") for c in (rd.get("same_attempt") or [])] + [(c, "witness") for c in (rd.get("witness") or [])]
        lmax = max((abs(num(c.get("dp_native")) or 0.0) for c, _ in cs), default=0.0)
        nw = rd.get("n_witness")
        rmax = num(rd.get("max_abs_native"))
        if (isinstance(nw, int) and nw > len(rd.get("witness") or [])) or (rmax is not None and rmax >= TOL and lmax < rmax - 1e-12):
            out["incomplete_rounds"].append(k)
        listed += [(k, c, src) for c, src in cs]
    lmax_all = max((abs(num(c.get("dp_native")) or 0.0) for _, c, _ in listed), default=0.0)
    if raw >= TOL and lmax_all < raw - 1e-12:
        out["incomplete_rounds"].append("all")
        out["unreconciled"] += 1
        out["max"]["unreconciled"] = max(out["max"]["unreconciled"], raw)
        out["cells"].append({"class": "unreconciled", "why": "原次只存汇总：最大值不在已列出的逐格记录中", "max_abs": raw})
    cross_at = {(k, c.get("row"), c.get("t")) for k, c, _ in listed if big(num(c.get("dp_native")))}
    for k, c, src in listed:
        dp = num(c.get("dp_native"))
        if dp is None:
            out["nonfinite"] = True
            continue
        if abs(dp) < TOL:
            continue
        out["j2_crossings"] += 1
        row, t = c.get("row"), c.get("t")
        s0, s1 = c.get("s0", t), c.get("s1", t)
        jv_b = bc.get((k, row, t))
        jv_o = own.get((k, row, t))
        # a J2V recomputation replays J2's cell only when it crosses and repeats J2's value within 1e-6 (same input, same network)
        replayed = big(num(c.get("dp_native_replay"))) or (big(jv_b) and abs(jv_b - dp) <= TOL)
        attributed = big(num(c.get("dp_native_isolated"))) or bool(jv_o and big(jv_o[0]) and big(jv_o[1]))
        if t == s0 or s0 == s1:
            if replayed and attributed:
                cls, why = "witness", "首槽或单槽：可重放且归属本人"
            elif not replayed:
                cls, why = "qualified_unresolved", "首槽或单槽越阈未复现"
            else:
                cls, why = "unreconciled", "首槽或单槽：整批越阈可重放，本人单改不越阈或未核（只在整批编辑中越阈）"
        else:
            fi = first.get((k, row)) or {}
            first_ok = (k not in out["incomplete_rounds"] and "all" not in out["incomplete_rounds"] and (k, row, s0) not in cross_at
                        and fi.get("first_scored") is True and fi.get("complete") is True)
            if first_ok and replayed and attributed:
                cls, why = "later_only", "后槽：原次首槽已计分且低于阈值，后槽越阈可重放且归属本人"
            else:
                cls = "unreconciled"
                why = ("原次首槽越阈或原次记录不完整" if not first_ok and ((k, row, s0) in cross_at or k in out["incomplete_rounds"]) else
                       "首槽计分或题次完整未核（缺 J2V 逐项记录）" if not first_ok else ("后槽越阈未复现" if not replayed else "后槽本人归属缺证"))
        out[cls] += 1
        out["max"][cls] = max(out["max"][cls], abs(dp))
        if len(out["cells"]) < 100:
            out["cells"].append({"round": k, "row": row, "t": t, "s0": s0, "s1": s1, "u": c.get("u"), "source": src, "dp_native": dp,
                                 "replayed": replayed, "attributed": attributed, "class": cls, "why": why})
    return out


def own_rows(M):
    """Version-3 J2V: the own-only single-slot (b) rows of the decision table and the batch-only single-slot crossings."""
    rows = []
    SS = M.get("self_single") or {}
    null_ok = (M.get("own_path_null") or {}).get("status") == "ok"
    for part, strata in (("(b) 单槽目标的本人单改（J2V 第 3 版）", ("sampled_single_slot_single_kc", "sampled_single_slot_multi_kc")),
                         ("(b) 末位的本人单改（J2V 第 3 版）", ("end_full", "end_padded"))):
        A = [SS.get(s) or {} for s in strata]
        mx = max((num(a.get("max_abs_own")) or 0.0 for a in A), default=0.0)
        wit = sum(int(a.get("own_over_replayed") or 0) for a in A)
        unrep = sum(int(a.get("own_over_unreplayed") or 0) for a in A)
        rows.append({"part": part, "kind": "qualified" if null_ok else "unclassified", "max_abs": mx, "position": [a.get("position") for a in A],
                     "n_witness": wit if null_ok else 0, "n_unreplayed": unrep, "own_path_null": null_ok})
    bo = [it for it in (M.get("self_items") or []) if it.get("source") == "sampled" and big(num(it.get("dp_batch")))
          and not big(num(it.get("dp_own")))]
    rows.append({"part": "(b) 单槽目标只在整批编辑中越阈（本人单改不越阈或未核）", "kind": "unclassified",
                 "max_abs": max((abs(num(it.get("dp_batch"))) for it in bo), default=0.0), "position": ([bo[0].get("round"), bo[0].get("row"), bo[0].get("t")] if bo else None),
                 "n": len(bo)})
    return rows


def verdict_of(rows):
    q = [x for x in rows if x["kind"] == "qualified"]
    u = [x for x in rows if x["kind"] == "unclassified"]
    if any(x["max_abs"] is None for x in q + u):
        return "未决：非数"
    if any(x["max_abs"] >= TOL for x in q):
        return "排除：合格编辑有可重放见证" if any(x["max_abs"] >= TOL and x.get("n_witness") for x in q) else "未决：合格越阈未复现"
    if any(x["max_abs"] >= TOL for x in u):
        return "未决：越阈来源未分清"
    return "计入"


def nnat_decision_v2(r, M):
    """N_nat decision table v2 (plan:187, 197).  Same return shape as version 3's nnat_decision."""
    d = NNAT_V1(r, M)
    rows = list(d["rows"])
    if is_v3(M):
        rows = [x for x in rows if not x["part"].startswith("(b) 单槽目标（直接本答；J2V 重算）")] + own_rows(M)
    rc = reconcile_j2_b(r, M)
    rows += [{"part": "(b) J2 原次逐项对账：首槽或单槽的可重放、归属本人的见证（plan:197）", "kind": "qualified", "max_abs": rc["max"]["witness"],
              "position": None, "n_witness": rc["witness"]},
             {"part": "(b) J2 原次逐项对账：首槽或单槽越阈未复现或本人归属缺证", "kind": "qualified", "max_abs": rc["max"]["qualified_unresolved"],
              "position": None, "n_witness": 0, "n": rc["qualified_unresolved"]},
             {"part": "(b) J2 原次逐项对账：仅后槽（已对账，单列披露）", "kind": "later_only", "max_abs": rc["max"]["later_only"], "position": None,
              "n_witness": rc["later_only"]},
             {"part": "(b) J2 原次逐项对账：未能对账的越阈（含只存汇总的原次记录）", "kind": "unclassified",
              "max_abs": None if rc["nonfinite"] else rc["max"]["unreconciled"], "position": None, "n": rc["unreconciled"]}]
    v = verdict_of(rows)
    lo_rows = [x for x in rows if x["kind"] == "later_only" and (x["max_abs"] or 0) >= TOL]
    return {"raw_max_by_edit": d["raw_max_by_edit"], "rows": rows, "verdict": v, "counts": v == "计入", "witness": v.startswith("排除"),
            "later_only_disclosed": (max(lo_rows, key=lambda x: x["max_abs"]) if lo_rows else None),
            "whole_item_observation_1EA-3": d["whole_item_observation_1EA-3"], "j2_reconciliation_plan197": rc,
            "j2v_record_version": 3 if is_v3(M) else (2 if isinstance(M, dict) else None), "table_version": TABLE_VERSION}


# ===================================================================================================== plan:193, 200, 201-202, 196/199
def eff_coverage(rec_v):
    out = {"ok": True, "problems": [], "per_condition": {}}
    for c in COND_RO:
        M = cond_record(rec_v, c)
        ic = (M or {}).get("input_change")
        if not isinstance(ic, dict):
            out["ok"] = False
            out["problems"].append(f"{c}: 有效覆盖未核（缺逐行输入实变记录）")
            continue
        pc = {}
        for k in "ade":
            pe = (ic.get("per_edit") or {}).get(k) or {}
            pc[k] = {f: pe.get(f) for f in ("cuts", "finite_prefix_pairs", "cuts_input_changed", "effective_cuts", "effective_pairs",
                                             "peer_only_cut_rows", "peer_only_uncut_rows")}
            if k == "d":
                pc[k]["d_changes"] = pe.get("d_changes")
            if k == "e":
                pc[k]["e_events"] = pe.get("e_events")
            if not (pe.get("effective_pairs") or 0) >= 1:
                out["ok"] = False
                out["problems"].append(f"{c}: ({k}) 零有效覆盖（没有本行输入实变且前缀计分有限的配对）")
        out["per_condition"][c] = pc
    if not isinstance(rec_v, dict):
        out["problems"] = ["有效覆盖未核（无补充验证记录）"]
    return out


def layer_status(A, null_ok):
    if not isinstance(A, dict):
        return "有目标但本人未核（记录无本人单改）"
    if not null_ok:
        return "本人路径未核（无编辑时本人路径不复现事实分数）"
    if not A.get("eligible"):
        return "零合格"
    if A.get("own_over_replayed"):
        return "本人越阈（可重放）"
    if A.get("own_over_unreplayed"):
        return "本人越阈未复现"
    if (A.get("missing") or 0) > 0 or (A.get("own_finite") or 0) < A["eligible"]:
        return "有目标但本人未核"
    if (num(A.get("max_abs_own")) or 0.0) >= TOL:
        return "本人越阈未复现"
    return "通过"


def own_coverage(rec_v):
    per, cov_n, cov_d = {}, 0, 0
    for c in COND_RO:
        M = cond_record(rec_v, c)
        SS = (M or {}).get("self_single") if isinstance(M, dict) else None
        null_ok = ((M or {}).get("own_path_null") or {}).get("status") == "ok"
        if not isinstance(SS, dict):
            per[c] = {l: ("有目标但本人未核（第 2 版记录没有单槽与末位的本人单改）" if isinstance(M, dict) else "未测（无补充验证记录）") for l in LAYERS}
            continue
        per[c] = {l: layer_status(SS.get(l), null_ok) for l in LAYERS}
        if isinstance((rec_v or {}).get(c), dict) and (rec_v or {})[c].get("reused_from"):
            continue                                          # the same record as init0: its targets are counted once
        for l in ("sampled_single_slot_single_kc", "sampled_single_slot_multi_kc"):
            A = SS.get(l) or {}
            cov_d += int(A.get("eligible") or 0)
            cov_n += int(A.get("own_finite") or 0) if null_ok else 0
    layer_pass = {l: all(per[c][l] == "通过" for c in COND_RO) for l in LAYERS}
    excluded = sorted(l for l in LAYERS if any(per[c][l] == "本人越阈（可重放）" for c in COND_RO))
    return {"per_condition": per, "layer_pass": layer_pass, "single_kc_pass": all(layer_pass[l] for l in SINGLE_KC_LAYERS) and not
            any(l in excluded for l in SINGLE_KC_LAYERS), "excluded_layers": excluded,
            "covered_types": [LAYERS[l] for l in LAYERS if layer_pass[l]],
            "single_slot_own_coverage": f"{cov_n}/{cov_d}" if cov_d else "无定义"}


def cross_run(nat_by_cond, rec_v):
    """plan:200: J2 and J2V on (a)(d)(e); any replayed qualified crossing excludes; other crossings are undecided."""
    det, excl, undec, j2v_missing = {}, [], [], []
    for c in COND_RO:
        r = nat_by_cond.get(c)
        M = cond_record(rec_v, c)
        for k in "ade":
            e = ((r or {}).get("edits") or {}).get(k) or {}
            mx = num(e.get("max_abs_native"))
            wits = [w for rd in (e.get("rounds") or []) for w in (rd.get("witness") or []) if big(num(w.get("dp_native_replay")))]
            if r is None or mx is None:
                j2 = "未决：J2 缺或非数"
            elif mx >= TOL:
                j2 = "排除：J2 可重放见证" if (wits or e.get("n_witness")) else "未决：J2 越阈未复现"
            else:
                j2 = "通过"
            sk = ((M or {}).get("suffix_keys") or {}).get(k) if isinstance(M, dict) else None
            if not isinstance(sk, dict):
                jv = "J2V 未核"
            else:
                r0 = sk.get("round0_two_orders") or {}
                later = [x for x in (sk.get("rounds") or []) if (x.get("round") or 0) >= 1 and (x.get("n_over") or 0) > 0]
                r0_main = [x for x in (sk.get("rounds") or []) if x.get("round") == 0 and (x.get("n_over") or 0) > 0]
                if "status" in r0:
                    jv = "未决：J2V 第 0 轮两个调用顺序未核"
                elif (r0.get("over_both_orders") or 0) > 0:
                    jv = "排除：J2V 两个调用顺序都越阈"
                elif (r0.get("over_one_order") or 0) > 0:
                    jv = "未决：J2V 只在一个调用顺序越阈"
                elif later or r0_main:
                    jv = "未决：J2V 越阈未重放"
                else:
                    jv = "通过"
            det[f"{c}|{k}"] = {"J2": j2, "J2V": jv}
            for s, who in ((j2, "J2"), (jv, "J2V")):
                if s.startswith("排除"):
                    excl.append(f"{c}|{k}|{who}")
                elif s.startswith("未决"):
                    undec.append(f"{c}|{k}|{who}")
            if jv == "J2V 未核":
                j2v_missing.append(f"{c}|{k}")
    v = "排除" if excl else ("未决" if undec else ("后缀仅按 J2 判" if j2v_missing else "通过"))
    return {"verdict": v, "excluded_by": excl, "undecided": undec, "j2v_missing": j2v_missing, "detail": det}


def early_diag(rec_v):
    out = {"own_evaluable": False, "own_witness": False, "own_unreplayed": False, "batch_witness": False, "per_condition": {}, "status": "未测"}
    for c in COND_RO:
        M = cond_record(rec_v, c)
        ep = (M or {}).get("early_pos") if isinstance(M, dict) else None
        if not isinstance(ep, dict):
            out["per_condition"][c] = "未测（记录没有早位字段）"
            continue
        out["status"] = "已测"
        o = ep.get("own") or {}
        bt = ep.get("batch_two_orders") or {}
        bw = any(isinstance(v, dict) and (v.get("over_both_orders") or 0) > 0 for v in bt.values())
        out["own_evaluable"] |= (o.get("items_evaluable") or 0) > 0
        out["own_witness"] |= (o.get("items_over_replayed") or 0) > 0
        out["own_unreplayed"] |= (o.get("items_over_unreplayed") or 0) > 0
        out["batch_witness"] |= bw
        out["per_condition"][c] = {"own_items_evaluable": o.get("items_evaluable"), "own_max_abs": o.get("max_abs"), "own_position": o.get("position"),
                                   "own_items_over_replayed": o.get("items_over_replayed"), "batch_over_both_orders":
                                   {k: (v.get("over_both_orders") if isinstance(v, dict) else None) for k, v in bt.items()}}
    return out


def cross_table(members, early):
    """plan:199: for one pass list, pass total, own early-position evaluable, of which with a replayable >= 1e-6 witness,
    unevaluated; batch-only responses marked apart."""
    ev = [m for m in members if early.get(m, {}).get("own_evaluable")]
    wi = [m for m in ev if early[m].get("own_witness")]
    bo = [m for m in members if early.get(m, {}).get("batch_witness") and not early[m].get("own_witness")]
    return {"pass_total": len(members), "own_early_evaluable": len(ev), "with_replayable_witness": len(wi), "own_early_unevaluated": len(members) - len(ev),
            "witness_over_evaluable": f"{len(wi)}/{len(ev)}", "batch_only_marked": sorted(bo), "members_with_witness": sorted(wi)}


# ===================================================================================================== pipeline (installed into p2_stats3e_v3)
ORIG = {}


def g4e_tables_v4(R, S2, S3, KD, sp, B):
    for key, runs in list(E.NATV_RECORDS.items()):          # 1E-J2V-17: marked copies, in memory only (records and files unchanged)
        if key[0] in IDENTITY_UNVERIFIED and isinstance(runs, dict):
            E.NATV_RECORDS[key] = {c: (dict(M, _cross_run_identity=False) if isinstance(M, dict) else M) for c, M in runs.items()}
    out = ORIG["g4e_tables"](R, S2, S3, KD, sp, B)
    T = R.res["tables"]["g4e (addendum 1e part 2)"]
    KDR, _ = E.collect_kt19d(R, S2, sp, B)
    by_ds = {}
    for row in T["library_models"]:
        mdl, ds, lab = row["model"], row["dataset"], row["kt19d_label"]
        nat = {c: E.kd_get(KDR, ds, lab, "native", mdl, c)[0] for c in COND_RO}
        rec_v = E.NATV_RECORDS.get((mdl, ds))
        ci = row["counts_in"]
        eff, own, cr, ea = eff_coverage(rec_v), own_coverage(rec_v), cross_run(nat, rec_v), early_diag(rec_v)
        in_nat = bool(ci["N_nat"])
        row["v4_rounds24_27"] = {"effective_coverage_1E-G4-5c": eff, "own_coverage_1E-G4-21a": own, "cross_run_1E-G4-7c": cr,
                                 "early_position_1E-G4-24": ea, "suffix_source": SUFFIX_SOURCE}
        ci["effective_coverage_pass (plan:193)"] = in_nat and eff["ok"]
        ci["own_single_kc_pass (plan:201)"] = in_nat and own["single_kc_pass"]
        ci["own_pass_by_layer (plan:202)"] = {l: in_nat and own["layer_pass"][l] for l in LAYERS}
        ci["cross_run_pass (plan:200)"] = in_nat and eff["ok"] and cr["verdict"] == "通过"
        by_ds.setdefault(ds, []).append((row, eff, own, cr, ea))
    for ds, lst in by_ds.items():
        N = T["N_1E-G4-2"][ds]
        nat_m = [r["model"] for r, *_ in lst if r["counts_in"]["N_nat"]]
        eff_m = [r["model"] for r, *_ in lst if r["counts_in"]["effective_coverage_pass (plan:193)"]]
        early = {r["model"]: ea for r, _, _, _, ea in lst}
        N["effective_coverage_pass (plan:193)"] = len(eff_m)
        N["effective_coverage_unverified_in_N_nat"] = sorted(r["model"] for r, eff, *_ in lst if r["counts_in"]["N_nat"] and not eff["ok"])
        N["own_single_kc_pass (plan:201)"] = sum(1 for r, *_ in lst if r["counts_in"]["own_single_kc_pass (plan:201)"])
        N["own_pass_by_layer (plan:202)"] = {LAYERS[l]: sum(1 for r, *_ in lst if r["counts_in"]["own_pass_by_layer (plan:202)"][l]) for l in LAYERS}
        cov = [own["single_slot_own_coverage"] for r, eff, own, *_ in lst if r["counts_in"]["N_nat"] and "/" in own["single_slot_own_coverage"]]
        N["single_slot_own_coverage_in_N_nat (plan:202)"] = (f"{sum(int(x.split('/')[0]) for x in cov)}/{sum(int(x.split('/')[1]) for x in cov)}"
                                                            if cov else "无定义")
        j2_only = any(cr["verdict"] == "后缀仅按 J2 判" for r, eff, own, cr, ea in lst if r["counts_in"]["N_nat"])
        N["cross_run_pass (plan:200)"] = (sum(1 for r, *_ in lst if r["counts_in"]["cross_run_pass (plan:200)"]) if not j2_only else None)
        N["N_nat_suffix_source (plan:200)"] = SUFFIX_SOURCE + ("；J2V 后缀记录缺：跨次通过数不报，登记数旁写'后缀仅按 J2 判'" if j2_only else "")
        N["early_position_cross_table (plan:199)"] = {"N_nat": cross_table(nat_m, early), "effective_coverage_pass": cross_table(eff_m, early)}
    T["N_nat_decision_table_version"] = TABLE_VERSION
    T["v4_rules"] = {"reader": "p2_stats3e_v4.py", "md5": md5_raw(__file__),
                     "decision_table": TABLE_VERSION + "：J2 原次 (b) 的越阈逐项对账，两次最大值相同时也不直接采用 J2V 的分类",
                     "effective_coverage": "1E-G4-5c：两种模式、(a)(d)(e) 各至少一个有效切点（本行所用字段在 s1 之后实变、前缀有限计分配对）；在 N_nat 内计数",
                     "own_coverage": "1E-G4-21a：五层（抽样单槽单 KC、抽样单槽多 KC、展开题首槽、满行末位、补齐行末位），层通过须非空、全部本人已核且 < 1e-6",
                     "cross_run": "1E-G4-7c：J2 与 J2V 任一次可重放的合格越阈即排除；其余越阈记未决；登记 N_nat 不变",
                     "early_position": "1E-G4-24：只作描述；交叉表按 plan:199",
                     "cross_run_identity": ("1E-J2V-17：J2V 的同键整批重算只有在越阈且与 J2 的值相差 ≤ 1e-6 时才算 J2 格的重放；全部 32 个库模型的构造一致已核"
                                            + ("；构造一致未核、J2V 记录不用于重放或归属 J2 格的模型：" + "、".join(sorted(IDENTITY_UNVERIFIED)) if IDENTITY_UNVERIFIED else ""))}
    md = R.md
    md += ["", "## Addendum 1e part 2, reading code version 4 (rounds 24-27): parallel counts next to the registered N_nat", ""]
    for ds in sorted(by_ds):
        N = T["N_1E-G4-2"][ds]
        md.append(f"- {ds}: N_nat {N['N_nat']}; effective coverage pass {N['effective_coverage_pass (plan:193)']}; own single-KC pass "
                  f"{N['own_single_kc_pass (plan:201)']}; own pass by layer {N['own_pass_by_layer (plan:202)']}; cross-run pass "
                  f"{N['cross_run_pass (plan:200)']}; {N['N_nat_suffix_source (plan:200)']}")
    return out


def g2be_tables_v4(R, S2, B):
    out = ORIG["g2be_tables"](R, S2, B)
    T = R.res["tables"]["g2be (addendum 1e part 2)"]
    T["validation_round_selection_plan89"] = {
        "per_fold": "未核",
        "note": ("验证选轮的贡献未核：G2、G2b 两侧各自按批 32、128 的验证顺序与尾批规则选轮，逐轮验证分数与参与选轮的段、位置和标签没有绑定到本读取；"
                 "同位置差是分别选轮之后的差（plan:89 允许的表注写法）")}
    R.md.append("- G2b - G2: the contribution of validation-round selection is not verified (plan:89 note)")
    return out


def install():
    """Replace version 3's rule functions in the imported module (the module file is not changed)."""
    if ORIG:
        return
    ORIG.update(nnat_decision=E.nnat_decision, g4e_tables=E.g4e_tables, g2be_tables=E.g2be_tables, NATV_ABSENT=E.NATV_ABSENT)
    E.nnat_decision = nnat_decision_v2
    E.g4e_tables = g4e_tables_v4
    E.g2be_tables = g2be_tables_v4
    E.NATV_ABSENT = NATV_ABSENT_V4


def uninstall():
    if not ORIG:
        return
    E.nnat_decision, E.g4e_tables, E.g2be_tables, E.NATV_ABSENT = (ORIG["nnat_decision"], ORIG["g4e_tables"], ORIG["g2be_tables"], ORIG["NATV_ABSENT"])
    ORIG.clear()


def ledger_line(path, group, step, me, extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\t{group}\t{step}\tp2_stats3e_v4.py {me}\tjob {os.environ.get('SLURM_JOB_ID', '')}\t{extra}\n")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--group", default=""); ap.add_argument("--kit", default=str(HERE.parent))
    ap.add_argument("--names_only", action="store_true"); ap.add_argument("--require_registration", default="")
    ap.add_argument("--access_ledger", default="")
    A, _ = ap.parse_known_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if A.group == "g4e":
        print("[g4e] p2_stats3e_v4 reads g4e only through p2_stats3e_j2v4.py (J2V version 3 bound); nothing opened", flush=True)
        return 2
    if A.group != "g2be":
        print(f"[{A.group}] read {A.group} with p2_stats3e_v3.py; nothing opened", flush=True)
        return 2
    me = md5_raw(__file__)
    if not A.names_only:
        pref = Path(A.require_registration) if A.require_registration else None
        cands = sorted(pref.parent.glob(pref.name + "*.md")) if pref is not None and pref.parent.is_dir() else []
        if not any(me in p.read_text(encoding="utf-8", errors="replace") for p in cands):
            print(f"[g2be] REFUSED: no registration copy carries p2_stats3e_v4 MD5 {me} (1E-0-5); nothing opened", flush=True)
            return 2
    led = Path(A.access_ledger) if A.access_ledger else Path(A.kit).resolve() / "logs" / "p2_access_ledger.tsv"
    ledger_line(led, "g2be", "v4_rules", me, "names_only" if A.names_only else "full")
    install()
    try:
        return E.main(argv)
    finally:
        uninstall()


if __name__ == "__main__":
    sys.exit(main())
