"""This study, addendum 1e part 2: J2V version 3, the supplementary native verification with the records that rounds 24-27
require (plan_p2.md:193, 196, 197, 200, 201, 202; candidate 1E-J2V-12, plan A, coordinator's decision 12-13).  It
replaces study/kt19d_natv2.py (version 2), whose 14 staged tasks were never released.

kt19d_validate.py (3354a55926153a5e8c100fb58d2d8220, stamped with addendum 1e part 1) and kt19d_natv2.py (version 2,
189c481d79f30fdecea0a34f53d39eac) are imported unchanged after their MD5s are checked (exit 4 otherwise).  Every record
of version 2 is computed by the same code in the same forward loop (edit_identity, lastpos_b, firstslot_b, b_single,
state_binding, start_state, j2_recompute_descriptive); version 3 adds, per condition (init0, init0_rerand):

  used_fields     The input fields the tested version reads, probed on the fold-0 validation batch through the same model
                  object (responses flipped, other sequence fields rolled by one step inside each row's valid positions, as
                  kt19d's census); bound to the version under test.
  input_change    (plan:193) For every (a)(d)(e) round and row with a cut: the native loader's rebuilt input compared with
                  the fact input after the occurrence's last slot s1, field by field; the used fields that changed; the
                  finite native pairs on the common prefix (the J2 targets 1..s1); effective = a used field changed and at
                  least one finite prefix pair.  (d): original question replaced, used question id, ordered non-padding
                  KCs, derived fields (e.g. DIMKT difficulty), empty suffix, only unused fields, unverified.  (e): valid
                  events before / after and the mask change.  The rows the batch edit changed per round, and the rows
                  where only a peer changed, are listed.
  own_path_null   The own-only path (each own-only edit rebuilds only the batch that holds the row, peers and batch shape
                  fixed) on the unedited rows must reproduce the fact scores (max difference, key sets).
  self_single     (plan:201, 202) An own-only native flip (only this learner's current answer and its copies) for every
                  sampled (b) target and for the full / padded row-end targets; per item the number of slots of the
                  occurrence and its distinct non-padding KCs, the stratum (sampled single-slot single-KC, sampled
                  single-slot multi-KC, expanded occurrence's first slot, end of full row, end of padded row), the own dp
                  at the target, the same-input replay when it crosses 1e-6, and the batch dp of the same key.
  early_pos       (plan:196) Signed dp at every common finite scored key before the flipped occurrence's first slot s0:
                  own-only (each own flip above, with replay) and batch (round-0 (b) and the row-end (b), both paths, the
                  two call orders of the start-state check).
  suffix_keys     (plan:200) Round 0: per key the native signed dp of (a)(d)(e) in the two independent call orders of the
                  start-state check (two independent scorings = the replay); rounds 1-2: the J2 recomputation's crossing
                  cells, one computation, listed as unreplayed.  Keys: round, row, uid, segment, u, s0, s1, t.
  b_cells         (plan:197) Every target of every (b) round with its batch dp (round, row, uid, segment, u, s0, s1, t),
                  the J2V side of the item-by-item reconciliation with J2's cells.

Output: <out>/<label>_natv3_init0.json, per model {"runs": {"init0": M, "init0_rerand": M | {"reused_from": "init0"}}}.
Raw numbers and counts only; stdout carries model names, conditions, counts and completion markers.  Only fold-0
validation rows (two batches of 16), random initialisation, seed 0 in both modes; no AUC is computed or kept; no test row
is read.

python -I study/kt19d_natv3.py ../pykt-toolkit --dataset assist2009 --models g1 --label g1 --out ../p2_results/kt19d_natv3/assist2009 \
       --quiet_verdicts --require_registration <ROOT>/ours/prereg/prereg_addendum1e_part2_
python -I study/kt19d_natv3.py --fixtures [--out DIR]   (CPU; no pyKT, data or GPU; version 2's V1-V13 and V14-V20)
"""
import argparse
import copy
import hashlib
import math
import sys
import time
import traceback
import types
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
KT19D_MD5 = "3354a55926153a5e8c100fb58d2d8220"          # kt19d_validate.py, addendum 1e part 1
NATV2_MD5 = "189c481d79f30fdecea0a34f53d39eac"          # kt19d_natv2.py, J2V version 2 (its functions are reused unchanged)
TOL = 1e-6
STRATA = ("sampled_single_slot_single_kc", "sampled_single_slot_multi_kc", "expanded_first_slot", "end_full", "end_padded")
OWN_METHOD = ("own-only native edit: only this learner's row is replaced by its edited row (the current answer and all its "
              "copies); the batch that holds the row is rebuilt by the native loader with the same 15 peers in the same order "
              "and scored by pyKT evaluate() with the same seeds; the other batch has no changed input and is not re-scored; "
              "a change >= 1e-6 at any reported key is replayed on the same input")
PROBE_METHOD = ("dynamic probe on the fold-0 validation batch 0 through the model object under test (kt19d census rule): "
                "responses flipped, other sequence fields rolled by one step inside each row's valid positions; a field is "
                "used when the prediction moves by >= 1e-6 on a masked position")
CELL_CAP = 200


def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


def _import_v2():
    for f, want in (("kt19d_validate.py", KT19D_MD5), ("kt19d_natv2.py", NATV2_MD5)):
        got = md5_raw(HERE / f) if (HERE / f).exists() else "missing"
        if got != want:
            print(f"kt19d_natv3: REFUSED - {f} MD5 {got} is not the registered {want}", flush=True)
            sys.exit(4)
    sys.path.insert(0, str(HERE))
    import kt19d_natv2 as n2
    if Path(n2.__file__).resolve() != (HERE / "kt19d_natv2.py").resolve() or \
            Path(n2.KD.__file__).resolve() != (HERE / "kt19d_validate.py").resolve():
        print("kt19d_natv3: REFUSED - the imported kt19d_natv2 / kt19d_validate is not the checked file", flush=True)
        sys.exit(4)
    return n2


N2 = _import_v2()
KD = N2.KD
import numpy as np  # noqa: E402
import torch  # noqa: E402

say = KD.say


def fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def big(x):
    return fin(x) and abs(x) >= TOL


def row_ids(row):
    return str(row.get("uid")), int(row.get("_uid_row", 0))


# ===================================================================================================== used fields (plan:193)
def used_fields_probe(P, d):
    """Which sequence fields the version under test reads (see PROBE_METHOD).  Returns {field: True | False | note}."""
    m = d["masks"].bool()
    vf = torch.cat((torch.ones_like(m[:, :1]), m), 1)
    out = {}
    y0 = P(d)
    for k in sorted(d):
        v = d[k]
        if k.startswith("shft_") or not torch.is_tensor(v) or v.numel() == 0 or k in ("masks", "smasks") or ("shft_" + k) not in d:
            continue
        fs = KD.fullseq(d, k).clone()
        vfd = vf.to(fs.device)
        if k == "rseqs":
            new = torch.where(vfd if fs.dim() == 2 else vfd[..., None], 1 - fs, fs)
        else:
            new = fs.clone()
            for b in range(fs.shape[0]):
                n = int(vf[b].sum())
                if n > 1:
                    new[b, :n] = torch.roll(fs[b, :n], 1, 0)
        if torch.equal(new, fs):
            out[k] = "not probed (constant within rows)"
            continue
        d2 = dict(d)
        d2[k] = new[:, :-1].to(v.dtype)
        d2["shft_" + k] = new[:, 1:].to(d["shft_" + k].dtype)
        try:
            y1 = P(d2)
            out[k] = bool(float((y1 - y0).abs()[m.to(y0.device)].max()) >= TOL)
        except Exception as e:                                  # recorded, never raised: the field counts as unverified
            out[k] = f"error {type(e).__name__}"
    return out


# ===================================================================================================== input change (plan:193)
def field_rows(batches):
    """Per global row: full-coordinate values (cpu) of every field with an unshifted / shifted pair, and the valid mask."""
    out = []
    for d in batches:
        m = d["masks"].bool().cpu()
        vf = torch.cat((torch.ones_like(m[:, :1]), m), 1)
        fulls = {}
        for k in d:
            if k.startswith("shft_") or ("shft_" + k) not in d or not torch.is_tensor(d[k]) or d[k].numel() == 0 or k in ("masks", "smasks"):
                continue
            fulls[k] = KD.fullseq(d, k).detach().cpu()
        for i in range(m.shape[0]):
            out.append({"f": {k: v[i] for k, v in fulls.items()}, "valid": vf[i]})
    return out


def suffix_change(F0, F1, s1):
    """Fields whose values after position s1 differ (KC vectors: the ordered non-padding KCs per slot), and whether
    the valid mask after s1 differs."""
    ch = []
    for k in sorted(set(F0["f"]) | set(F1["f"])):
        a, b = F0["f"].get(k), F1["f"].get(k)
        if a is None or b is None or a.shape != b.shape:
            ch.append(k)
            continue
        lo = s1 + 1
        if a.shape[0] <= lo:
            continue
        if a.dim() == 2:
            if any([x for x in a[t].tolist() if x != -1] != [x for x in b[t].tolist() if x != -1] for t in range(lo, a.shape[0])):
                ch.append(k)
        elif bool((a[lo:].double() - b[lo:].double()).abs().max() > 0):
            ch.append(k)
    vch = bool((F0["valid"][s1 + 1:] != F1["valid"][s1 + 1:]).any()) if F0["valid"].shape[0] > s1 + 1 else False
    return ch, vch


def ic_new():
    return {"rounds": 0, "cuts": 0, "finite_prefix_pairs": 0, "cuts_input_changed": 0, "effective_cuts": 0, "effective_pairs": 0,
            "peer_only_cut_rows": 0, "peer_only_uncut_rows": 0, "rows_changed_without_cut": 0,
            "d_changes": {"original_question_replaced": 0, "used_question_id": 0, "ordered_kcs": 0, "derived_fields": 0, "empty_suffix": 0,
                          "unused_fields_only": 0, "unverified": 0, "no_change": 0},
            "e_events": {"valid_events_before": 0, "valid_events_after": 0, "mask_changed_cuts": 0},
            "edited_rows_by_round": [], "rows": [], "rows_truncated": False}


def input_change_update(A, kind, k_round, rows, rows2, specs, F0, F1, nat0, nat1, used, bounds):
    """plan:193 for one (a)(d)(e) round: per row with a cut, the suffix fields that changed, the used ones, the finite
    native prefix pairs (targets 1..s1) and whether the cut is effective; rows where only peers changed."""
    A["rounds"] += 1
    by_row = {r: sp for r, sp, _ in specs}
    own_used, changed = {}, []
    for i in range(len(rows)):
        sp = by_row.get(i)
        s1 = sp["s1"] if sp is not None else -1
        ch, vch = suffix_change(F0[i], F1[i], s1)
        uch = [k for k in ch if used.get(k) is True]
        unprobed = [k for k in ch if not isinstance(used.get(k), bool)]
        own_used[i] = uch
        if ch or vch:
            changed.append(i)
        if sp is None:
            A["rows_changed_without_cut"] += int(bool(ch or vch))
            continue
        A["cuts"] += 1
        fp = sum(1 for t in sp["targets"] if t in nat0[i] and t in nat1[i] and fin(nat0[i][t]) and fin(nat1[i][t]))
        A["finite_prefix_pairs"] += fp
        A["cuts_input_changed"] += int(bool(uch))
        eff = bool(uch) and fp > 0
        A["effective_cuts"] += int(eff)
        A["effective_pairs"] += fp if eff else 0
        uid, seg = row_ids(rows[i])
        det = {"round": k_round, "row": i, "uid": uid, "segment": seg, "u": sp["u"], "s1": sp["s1"], "n": sp["n"],
               "changed_fields": ch, "used_fields_changed": uch, "unprobed_fields_changed": unprobed, "valid_mask_changed": vch,
               "finite_prefix_pairs": fp, "effective": eff}
        if kind == "d":
            D = A["d_changes"]
            empty = sp["s1"] >= sp["n"] - 1
            oq = "questions" in rows[i] and any(rows2[i]["questions"][t] != rows[i]["questions"][t] for t in range(sp["s1"] + 1, len(rows[i]["questions"])))
            derived = [k for k in uch if k not in ("qseqs", "cseqs", "rseqs")]
            D["original_question_replaced"] += int(oq)
            D["used_question_id"] += int("qseqs" in uch)
            D["ordered_kcs"] += int("cseqs" in uch)
            D["derived_fields"] += int(bool(derived))
            D["empty_suffix"] += int(empty)
            D["unused_fields_only"] += int(bool(ch) and not uch and not unprobed)
            D["unverified"] += int(not uch and bool(unprobed))
            D["no_change"] += int(not ch and not empty)
            det.update(original_question_replaced=oq, derived_fields=derived, empty_suffix=empty)
        if kind == "e":
            vb_, va_ = int(F0[i]["valid"].sum()), int(F1[i]["valid"].sum())
            A["e_events"]["valid_events_before"] += vb_
            A["e_events"]["valid_events_after"] += va_
            A["e_events"]["mask_changed_cuts"] += int(vch)
            det.update(valid_events_before=vb_, valid_events_after=va_)
        if len(A["rows"]) < 3 * CELL_CAP:
            A["rows"].append(det)
        else:
            A["rows_truncated"] = True
    A["edited_rows_by_round"].append(changed)
    for lo, hi in bounds:
        movers = [i for i in range(lo, hi) if own_used.get(i)]
        for i in range(lo, hi):
            if not own_used.get(i) and any(j != i for j in movers):
                A["peer_only_cut_rows" if i in by_row else "peer_only_uncut_rows"] += 1


def input_change_finish(IC, used):
    return {"used_fields": used, "per_edit": IC,
            "effective_coverage_present": {k: IC[k]["effective_pairs"] >= 1 for k in IC},
            "rule": "effective = a used field changed after s1 in the edited row and at least one finite native prefix pair (plan:193)"}


# ===================================================================================================== own-only edits (plan:201, 202, 196)
def early_of(nat0_row, o_row, s0):
    """Signed dp at every common finite scored key before s0 (keys t >= 1)."""
    dp = {}
    nonfinite = 0
    for t in sorted(nat0_row):
        if t >= s0 or t < 1 or t not in o_row:
            continue
        if fin(nat0_row[t]) and fin(o_row[t]):
            dp[t] = o_row[t] - nat0_row[t]
        else:
            nonfinite += 1
    best = max(dp.items(), key=lambda kv: abs(kv[1]), default=None)
    return {"n_pairs": len(dp), "nonfinite": nonfinite, "max_abs": abs(best[1]) if best else 0.0, "key": best[0] if best else None,
            "signed": best[1] if best else None, "over": [t for t, v in dp.items() if abs(v) >= TOL], "_dp": dp}


class OwnRunner:
    """Own-only native edits (OWN_METHOD) on a runtime R with native_from_rows / native_scores."""

    def __init__(self, R, model, base, mn, loader, cols, rows, bounds, tag0):
        self.R, self.model, self.base, self.mn, self.loader, self.cols = R, model, base, mn, loader, cols
        self.rows, self.bounds, self.tag0, self.calls = rows, bounds, tag0, 0

    def scores(self, i, new_row, tag):
        lo, hi = next((a, b) for a, b in self.bounds if a <= i < b)
        sub = list(self.rows[lo:hi])
        if new_row is not None:
            sub[i - lo] = new_row
        self.calls += 1
        nat = self.R.native_scores(self.model, self.base, self.mn, self.R.native_from_rows(self.loader, sub, self.cols, tag), tag)[0]
        return nat if len(nat) == hi - lo else None

    def null_check(self, nat0):
        """The own-only path with no edit reproduces the fact scores of every batch."""
        mx, mism = 0.0, 0
        for bi, (lo, hi) in enumerate(self.bounds):
            nat = self.scores(lo, None, f"{self.tag0}_ownnull{bi}")
            if nat is None:
                mism += hi - lo
                continue
            for j in range(hi - lo):
                a, b = nat[j], nat0[lo + j]
                if set(a) != set(b):
                    mism += 1
                for t in set(a) & set(b):
                    d = abs(a[t] - b[t])
                    mx = max(mx, d) if math.isfinite(d) else float("nan")
        ok = mism == 0 and math.isfinite(mx) and mx <= TOL
        return {"status": "ok" if ok else "fail", "max_abs_diff": mx, "key_set_mismatch_rows": mism, "batches": len(self.bounds)}

    def flip(self, i, new_row, nat0_row, slots, s0, tag):
        """dp at the given slots and the early record (keys < s0) of an own-only change of row i; one replay on the
        same input when any of them crosses 1e-6."""
        lo = next(a for a, b in self.bounds if a <= i < b)
        nat = self.scores(i, new_row, tag)
        o = nat[i - lo] if nat is not None else {}
        dp = {t: ((o[t] - nat0_row[t]) if t in o else None) for t in slots if t in nat0_row}
        early = early_of(nat0_row, o, s0)
        rep = None
        if any(big(v) for v in dp.values()) or early["over"] or any(v is not None and not fin(v) for v in dp.values()):
            nat2 = self.scores(i, new_row, tag + "_rep")
            o2 = nat2[i - lo] if nat2 is not None else {}
            rep = {t: ((o2[t] - nat0_row[t]) if t in o2 else None) for t in dp}
            e2 = early_of(nat0_row, o2, s0)
            early["over_replayed"] = [t for t in early["over"] if big(e2["_dp"].get(t))]
        else:
            early["over_replayed"] = []
        early["over_cells"] = [{"t": t, "dp": early["_dp"][t], "replayed": t in early["over_replayed"]} for t in early["over"][:20]]
        return dp, rep, early


def pub_early(e):
    return {k: v for k, v in e.items() if not k.startswith("_") and k != "over"} | {"n_over": len(e.get("over", []))}


def stratum_of(source, n_slots, nk):
    if source == "end_full":
        return "end_full"
    if source == "end_padded":
        return "end_padded"
    if n_slots is None or nk is None:
        return "unknown_occurrence"
    if n_slots >= 2:
        return "expanded_first_slot"
    return "sampled_single_slot_single_kc" if nk == 1 else ("sampled_single_slot_multi_kc" if nk > 1 else "unknown_occurrence")


def bsingle_update3(BS, FS, BC, SELF, R, own, rows, rows2, specs, nat0, nat1, rec, k_round, kc, ctx):
    """Version 2's bsingle_update on one round's J2 (b) edit (single-slot maxima with batch replays; multi-KC items with
    their own-only first-slot reading), with the own-only edits made by `own` (OWN_METHOD), plus: the batch dp of every
    target (b_cells, plan:197), an own-only flip of every single-slot target (plan:201, 202) and the early keys of every
    own flip (plan:196)."""
    rep1 = None
    for row_, sp_, _L in specs:                                           # ---- version 2, unchanged
        if sp_.get("multi"):
            continue
        t_ = sp_["u"]
        if t_ < 1 or t_ not in nat0[row_]:
            continue
        if t_ not in nat1[row_]:
            BS["lost"] += 1
            continue
        dn = nat1[row_][t_] - nat0[row_][t_]
        BS["targets"] += 1
        if not math.isfinite(dn):
            BS["max_abs_native"], BS["position"] = float("nan"), [k_round, row_, t_]
            continue
        if math.isfinite(BS["max_abs_native"]) and abs(dn) > BS["max_abs_native"]:
            BS["max_abs_native"], BS["position"] = abs(dn), [k_round, row_, t_]
        if abs(dn) >= TOL:
            BS["n_over_tol"] += 1
            if rep1 is None:
                rep1 = R.native_scores(own.model, own.base, own.mn, R.native_from_rows(own.loader, rows2, own.cols, f"{own.tag0}_b{k_round}_srep"),
                                       f"{own.tag0}_b{k_round}_srep")[0]
            rp = rep1[row_].get(t_)
            if rp is not None and abs(rp - nat0[row_][t_]) >= TOL:
                BS["n_witness"] += 1
            else:
                BS["n_unreplayed"] += 1
    rm = rec["max_abs_native"]
    BS["raw_max_all_targets"] = max(BS["raw_max_all_targets"], rm) if (math.isfinite(rm) and math.isfinite(BS["raw_max_all_targets"])) else float("nan")
    for row_, sp_, _L in specs:                                           # ---- b_cells (plan:197)
        uid, seg = row_ids(rows[row_])
        for t in sp_["targets"]:
            if t not in nat0[row_]:
                continue
            v = nat1[row_].get(t)
            BC.append({"round": k_round, "row": row_, "uid": uid, "segment": seg, "u": sp_["u"], "s0": sp_["s0"], "s1": sp_["s1"],
                       "multi": bool(sp_.get("multi")), "t": t, "dp_batch": (v - nat0[row_][t]) if v is not None else None})
    for row_, sp_, _L in specs:                                           # ---- own-only edits
        row = rows[row_]
        n_ = N2.eff_n(row)
        occ = N2.occ_slots(row, sp_["u"], kc, n_) if 0 <= sp_["u"] < n_ else None
        nk = N2.kc_distinct(row, occ, kc) if occ else None
        uid, seg = row_ids(row)
        rt = "full" if n_ >= R.L_full else "padded"
        if not sp_.get("multi"):
            t_ = sp_["u"]
            st = stratum_of("sampled", len(occ) if occ else None, nk)
            if st == "expanded_first_slot":
                st = "inconsistent_occurrence"                            # is_repeat says several slots, the J2 edit flipped one
            it = {"source": "sampled", "round": k_round, "row": row_, "uid": uid, "segment": seg, "u": t_, "t": t_, "s0": sp_["s0"],
                  "s1": sp_["s1"], "n_slots": len(occ) if occ else None, "distinct_kcs": nk, "row_type": rt, "stratum": st,
                  "scored": bool(t_ >= 1 and t_ in nat0[row_]),
                  "dp_batch": (nat1[row_][t_] - nat0[row_][t_]) if (t_ in nat0[row_] and t_ in nat1[row_]) else None}
            if occ:
                comp, ev = N2.item_complete(row, min(occ), max(occ), n_, kc, R.L_full, ctx.boundary_evidence(row_))
            else:
                comp, ev = None, "occurrence not derivable"
            it["complete"], it["complete_evidence"] = comp, ev
            it["dp_own"], it["dp_own_replay"], it["early_own"] = None, None, None
            if it["scored"] and comp is True and st in ("sampled_single_slot_single_kc", "sampled_single_slot_multi_kc"):
                dp, rp, early = own.flip(row_, rows2[row_], nat0[row_], [t_], sp_["s0"], f"{own.tag0}_b{k_round}_own{row_}")
                it["dp_own"], it["dp_own_replay"] = dp.get(t_), (rp or {}).get(t_)
                it["early_own"] = pub_early(early)
            SELF.append(it)
            continue
        s0, s1, n2_ = sp_["s0"], sp_["s1"], sp_["n"]                       # ---- version 2's plan:186 item, own via `own`
        it = {"round": k_round, "row": row_, "u": sp_["u"], "s0": s0, "s1": s1, "row_type": "full" if n2_ >= R.L_full else "padded",
              "first_scored": bool(s0 >= 1 and s0 in nat0[row_]),
              "dp_batch": {t: nat1[row_][t] - nat0[row_][t] for t in range(s0, s1 + 1) if t in nat0[row_] and t in nat1[row_]},
              "uid": uid, "segment": seg, "n_slots": len(occ) if occ else None, "distinct_kcs": nk}
        comp, ev = N2.item_complete(rows[row_], s0, s1, n2_, kc, R.L_full, ctx.boundary_evidence(row_))
        it["complete"], it["complete_evidence"] = comp, ev
        own_, rp, early = {}, None, None
        if it["first_scored"] and comp is True:
            own_, rp, early = own.flip(row_, rows2[row_], nat0[row_], list(range(s0, s1 + 1)), s0, f"{own.tag0}_b{k_round}_ownm{row_}")
        it["dp_own"], it["dp_own_replay"] = own_, rp
        it["early_own"] = pub_early(early) if early is not None else None
        it["class"] = N2.firstslot_classify(it)
        FS.append(it)


def end_own(SELF, R, own, rows, sel, deltas, nat0, kc, qmap, num_c):
    """Own-only flips of the row-end targets (complete single-KC occurrences at the row's last event, plan:185, 201)."""
    for s in sel:
        if s.get("class") != "complete_single" or s.get("t") is None:
            continue
        i, t = s["row"], s["t"]
        sp = KD.make_edit("b", rows[i], t, kc, qmap, num_c)
        new = KD.apply_row(rows[i], sp, kc)
        uid, seg = row_ids(rows[i])
        src = "end_full" if s["row_type"] == "full" else "end_padded"
        it = {"source": src, "round": None, "row": i, "uid": uid, "segment": seg, "u": t, "t": t, "s0": sp["s0"], "s1": sp["s1"],
              "n_slots": 1, "distinct_kcs": s.get("occurrence_distinct_kcs"), "row_type": s["row_type"], "stratum": src,
              "scored": t in nat0[i], "complete": True, "complete_evidence": s.get("evidence"),
              "dp_batch": (deltas.get(i) or {}).get("dp_native"), "dp_own": None, "dp_own_replay": None, "early_own": None}
        if it["scored"]:
            dp, rp, early = own.flip(i, new, nat0[i], [t], sp["s0"], f"{own.tag0}_endown{i}")
            it["dp_own"], it["dp_own_replay"], it["early_own"] = dp.get(t), (rp or {}).get(t), pub_early(early)
        SELF.append(it)


def self_aggregate(SELF, FS):
    """Per stratum (plan:201, 202): eligible targets (complete, scored), finite own pairs, replayable own crossings,
    unreplayed own crossings, batch-only crossings, missing own evidence, maximum own |dp| and its position."""
    agg = {s: {"eligible": 0, "own_finite": 0, "own_over_replayed": 0, "own_over_unreplayed": 0, "batch_only": 0, "missing": 0,
               "max_abs_own": 0.0, "position": None, "not_eligible": 0} for s in STRATA}
    agg["inconsistent_occurrence"] = {"items": 0}
    agg["unknown_occurrence"] = {"items": 0}

    def add(st, eligible, own, rep, batch, pos):
        if st not in STRATA:
            agg[st]["items"] += 1
            return
        A = agg[st]
        if not eligible:
            A["not_eligible"] += 1
            return
        A["eligible"] += 1
        if not fin(own):
            A["missing"] += 1
            return
        A["own_finite"] += 1
        if abs(own) > A["max_abs_own"]:
            A["max_abs_own"], A["position"] = abs(own), pos
        if abs(own) >= TOL:
            A["own_over_replayed" if big(rep) else "own_over_unreplayed"] += 1
        elif big(batch):
            A["batch_only"] += 1
    for it in SELF:
        add(it["stratum"], bool(it["scored"] and it["complete"] is True), it["dp_own"], it["dp_own_replay"], it["dp_batch"],
            [it["source"], it["round"], it["row"], it["t"]])
    for it in FS:
        s0 = it["s0"]
        own = (it.get("dp_own") or {}).get(s0)
        rep = (it.get("dp_own_replay") or {}).get(s0)
        add("expanded_first_slot", bool(it["first_scored"] and it["complete"] is True), own, rep, (it.get("dp_batch") or {}).get(s0),
            ["sampled", it["round"], it["row"], s0])
    ss = [agg[s] for s in ("sampled_single_slot_single_kc", "sampled_single_slot_multi_kc")]
    agg["single_slot_own_coverage"] = {"own_finite": sum(a["own_finite"] for a in ss), "eligible": sum(a["eligible"] for a in ss)}
    return agg


def early_own_aggregate(SELF, FS):
    """plan:196, own-only part: items with early keys, pairs, maximum, replayable crossings."""
    out = {"items": 0, "items_evaluable": 0, "n_pairs": 0, "max_abs": 0.0, "position": None, "items_over_replayed": 0,
           "items_over_unreplayed": 0, "over_cells": []}
    for src, it in [("self", x) for x in SELF] + [("firstslot", x) for x in FS]:
        e = it.get("early_own")
        if not isinstance(e, dict):
            continue
        out["items"] += 1
        out["items_evaluable"] += int(e["n_pairs"] > 0)
        out["n_pairs"] += e["n_pairs"]
        if e["n_pairs"] and e["max_abs"] > out["max_abs"]:
            out["max_abs"], out["position"] = e["max_abs"], [it.get("source", "sampled"), it["round"], it["row"], e["key"], e["signed"]]
        if e["n_over"]:
            rep = bool(e.get("over_replayed"))
            out["items_over_replayed" if rep else "items_over_unreplayed"] += 1
            for c in e.get("over_cells", []):
                if len(out["over_cells"]) < CELL_CAP:
                    out["over_cells"].append({"source": it.get("source", "sampled"), "round": it["round"], "row": it["row"], "uid": it.get("uid"),
                                              "segment": it.get("segment"), "s0": it["s0"], **c})
    out["scope"] = "own-only (本人单改): only this learner's answer and its copies changed; peers, batch shape, weights fixed"
    return out


# ===================================================================================================== two call orders (plan:196, 200)
def two_order_pairs(got, keys, st, i, pick, fact="fact"):
    """Per key t of row i (common to both paths, pick(t) true): native signed dp in orders A and B, adapter likewise."""
    out = []
    for t in sorted(keys[st][i]):
        if not pick(t):
            continue
        v = {}
        for pn in ("nat", "aud"):
            for on in ("A", "B"):
                S = got[(pn, on, "fresh")]
                a, b = S[st][i].get(t), S[fact][i].get(t)
                v[(pn, on)] = (a - b) if (a is not None and b is not None and fin(a) and fin(b)) else None
        if any(x is None for x in v.values()):
            continue
        out.append((t, v[("nat", "A")], v[("nat", "B")], v[("aud", "A")], v[("aud", "B")]))
    return out


def two_order_summary(pairs_by_row, rows, label):
    s = {"rows": 0, "n_pairs": 0, "max_abs_native_order_A": 0.0, "max_abs_native_order_B": 0.0, "position": None,
         "over_both_orders": 0, "over_one_order": 0, "max_abs_native_minus_adapter": 0.0, "class_mismatch": 0, "cells": [], "scope": label}
    for i, (meta, pairs) in pairs_by_row.items():
        if not pairs:
            continue
        s["rows"] += 1
        uid, seg = row_ids(rows[i])
        for t, nA, nB, aA, aB in pairs:
            s["n_pairs"] += 1
            if abs(nA) > s["max_abs_native_order_A"]:
                s["max_abs_native_order_A"], s["position"] = abs(nA), [i, uid, seg, t, nA, nB]
            s["max_abs_native_order_B"] = max(s["max_abs_native_order_B"], abs(nB))
            s["max_abs_native_minus_adapter"] = max(s["max_abs_native_minus_adapter"], abs(nA - aA), abs(nB - aB))
            s["class_mismatch"] += int((abs(nA) >= TOL) != (abs(aA) >= TOL)) + int((abs(nB) >= TOL) != (abs(aB) >= TOL))
            ov = (abs(nA) >= TOL, abs(nB) >= TOL)
            if all(ov):
                s["over_both_orders"] += 1
            elif any(ov):
                s["over_one_order"] += 1
            if any(ov) and len(s["cells"]) < CELL_CAP:
                s["cells"].append({"round": 0, "row": i, "uid": uid, "segment": seg, **meta, "t": t, "dp_native_order_A": nA,
                                   "dp_native_order_B": nB, "dp_adapter_order_A": aA, "dp_adapter_order_B": aB, "replayed": all(ov)})
    return s


def early_two_orders(got, keys, state_specs, rows):
    """plan:196, batch part: round-0 (b) and the row-end (b) states of the start-state check, keys before s0."""
    if got is None:
        return {"status": "untested (start-state scores unavailable)"}
    out = {}
    for st, specs in state_specs.items():
        if st not in keys or not specs:
            out[st] = {"status": "untested (state not scored)"}
            continue
        pr = {i: ({"u": sp["u"], "s0": sp["s0"], "s1": sp["s1"]}, two_order_pairs(got, keys, st, i, lambda t, s0=sp["s0"]: 1 <= t < s0))
              for i, sp in specs}
        out[st] = two_order_summary(pr, rows, "整批：第 0 轮 (b) 或末位 (b) 的整批翻答，两条路径，起点核对的两个调用顺序（独立副本）")
    return out


def suffix_keys_record(got, keys, specs0, rows, SUF):
    """plan:200: round 0 per key in two independent call orders; rounds 1-2 one computation (crossings unreplayed)."""
    out = {}
    for k in "ade":
        rec = {"rounds": SUF[k]["rounds"]}
        if got is None or k not in keys or not specs0.get(k):
            rec["round0_two_orders"] = {"status": "untested (start-state scores unavailable)"}
        else:
            pr = {i: ({"u": sp["u"], "s0": sp["s0"], "s1": sp["s1"]}, two_order_pairs(got, keys, k, i, lambda t, s1=sp["s1"]: 1 <= t <= s1))
                  for i, sp, _ in specs0[k]}
            rec["round0_two_orders"] = two_order_summary(pr, rows, "第 0 轮：起点核对的两个独立调用顺序（独立副本）即同输入重放")
        rec["replay_scope"] = ("round 0: two independent call orders from the pre-batch state; rounds 1-2: one batch computation, "
                               "crossings listed with replayed false")
        out[k] = rec
    return out


def suffix_round_summary(k_round, rec, rows):
    cells = []
    for c in rec.get("witness_candidates", []):
        if len(cells) >= CELL_CAP:
            break
        uid, seg = row_ids(rows[c["row"]])
        cells.append({"round": k_round, "row": c["row"], "uid": uid, "segment": seg, "u": c["u"], "s0": c["s0"], "s1": c["s1"], "t": c["t"],
                      "dp_native": c["dp_native"], "dp_audit": c["dp_audit"], "replayed": False})
    return {"round": k_round, "targets": rec["targets"], "max_abs_native": rec["max_abs_native"], "n_over": len(rec.get("witness_candidates", [])),
            "over_cells": cells}


def jsonable_items(items):
    out = []
    for it in items:
        x = dict(it)
        for f in ("dp_own", "dp_own_replay", "dp_batch"):
            if isinstance(x.get(f), dict):
                x[f] = {str(t): v for t, v in x[f].items()}
        out.append(x)
    return out


# ===================================================================================================== one condition on pyKT
def batch_bounds(vb):
    out, off = [], 0
    for b in vb:
        n = b["masks"].shape[0]
        out.append((off, off + n))
        off += n
    return out


def natv3_condition(R, mn, seed, rr, M):
    """Version 2's natv_condition (same rows, cuts, edits and records) with the version-3 records in the same loop."""
    model, loader, names, P, base = M
    snap = copy.deepcopy(model)                       # the pre-batch state: taken before the network's first forward
    vb = R.val_batches(loader)
    n_rows = sum(b["masks"].shape[0] for b in vb)
    rows, cols, qmap, fmd5 = R.file_rows(loader, "val", n_rows)
    ctx = N2.Ctx(R, loader, rows)
    kc = ctx.kc_level
    num_c = int(R.dc["num_c"])
    tag0 = f"natv3_{mn}_{KD.ckey(seed, rr)}"
    trunc = KD.NSX["truncate"]
    zero = lambda b: torch.zeros((b["masks"].shape[0], b["masks"].shape[1] + 1), dtype=torch.bool, device=b["masks"].device)
    bases = [trunc(b, zero(b)) for b in vb]
    bounds = batch_bounds(vb)
    nb0 = R.native_from_rows(loader, rows, cols, tag0 + "_base")
    nat0 = R.native_scores(model, base, mn, nb0, tag0 + "_n0")[0]
    aud_score = N2.adapter_scorer(R, mn, base)
    nat_score = N2.native_scorer(R, mn, base, tag0 + "_ss")
    aud0 = aud_score(model, bases)
    out = {"rerandomized_params": names, "file_md5": fmd5, "loader": loader, "kc_level": kc,
           "occurrence_basis": "is_repeat (answers not used)" if kc else "question-level: one slot per attempt",
           "pre_segmentation": ctx.c["pre_note"], "j2v_version": 3, "own_method": OWN_METHOD}
    try:
        with torch.no_grad(), KD.NSX["variant_patch"](mn):
            used = used_fields_probe(P, vb[0])
    except Exception as e:                                   # no field counts as used: every input change is 'unverified'
        used = {"_probe_error": f"{type(e).__name__}: {str(e)[:200]}"}
    out["used_fields"] = {"method": PROBE_METHOD, "fields": used}
    own = OwnRunner(R, model, base, mn, loader, cols, rows, bounds, tag0)
    out["own_path_null"] = own.null_check(nat0)
    bind = N2.binding_new()
    N2.binding_update(bind, nat0, aud0, bases, "null")
    ident0 = N2.identity_check("null", rows, rows, {}, nb0, nb0, bases, bases, kc, ctx.q2k, ctx.q2k_sorted, num_c)
    rng = np.random.default_rng(2000 + seed)                       # the J2 cut stream (1EA-3)
    cuts_by_batch = [KD.draw_cuts(KD.lens_of(b), rng, R.A.n_cuts) for b in vb]
    ident = {k: {"edits": 0, "problems": [], "n_problems": 0, "status": "untested"} for k in "abde"}
    j2cmp = {k: {"targets": 0, "inconsistent": 0, "max_abs_native": 0.0, "max_abs_audit": 0.0, "max_abs_diff": 0.0} for k in "abde"}
    ss_in = {"nat": {"fact": nb0}, "aud": {"fact": bases}}
    natS = {"fact": nat0}
    BS = {"targets": 0, "lost": 0, "max_abs_native": 0.0, "position": None, "n_over_tol": 0, "n_witness": 0, "n_unreplayed": 0,
          "raw_max_all_targets": 0.0}
    FS, BC, SELF = [], [], []
    F0 = field_rows(nb0)
    IC = {k: ic_new() for k in "ade"}
    SUF = {k: {"rounds": []} for k in "ade"}
    specs0 = {}
    for k_round in range(R.A.n_cuts):
        for kind in "abde":
            specs, rows2, per_batch, cut_by_row, off = [], [copy.deepcopy(r) for r in rows], [], {}, 0
            for bi, b in enumerate(vb):
                n = b["masks"].shape[0]
                u = cuts_by_batch[bi][k_round]
                bs = []
                for j in np.flatnonzero(u >= 0):
                    sp = KD.make_edit(kind, rows[off + j], int(u[j]), kc, qmap, R.dc["num_c"])
                    rows2[off + j] = KD.apply_row(rows[off + j], sp, kc)
                    specs.append((off + j, sp, R.L_full))
                    bs.append((int(j), sp))
                    cut_by_row[off + j] = int(u[j])
                per_batch.append(bs)
                off += n
            tag = f"{tag0}_{kind}{k_round}"
            nb1 = R.native_from_rows(loader, rows2, cols, tag)
            nat1, key1, _ = R.native_scores(model, base, mn, nb1, tag)
            ab1 = [KD.apply_audit(bases[bi], per_batch[bi], kind) for bi in range(len(vb))]
            aud1 = aud_score(model, ab1)
            ic = N2.identity_check(kind, rows, rows2, cut_by_row, nb0, nb1, bases, ab1, kc, ctx.q2k, ctx.q2k_sorted, num_c)
            I = ident[kind]
            I["edits"] += ic["edits"]
            I["n_problems"] += ic["n_problems"]
            I["problems"] += [f"round {k_round}: {p}" for p in ic["problems"]][:max(0, 40 - len(I["problems"]))]
            N2.binding_update(bind, nat1, aud1, ab1, f"{kind}{k_round}")
            key0 = sum((KD.keys_of(b) for b in nb0), [])
            rec = KD.compare_edit(specs, nat0, nat1, aud0, aud1, key0, key1, kind)
            C = j2cmp[kind]
            C["targets"] += rec["targets"]
            C["inconsistent"] += rec["inconsistent"]
            for f in ("max_abs_native", "max_abs_audit", "max_abs_diff"):
                C[f] = max(C[f], rec[f]) if math.isfinite(rec[f]) and math.isfinite(C[f]) else float("nan")
            if kind in "ade":
                input_change_update(IC[kind], kind, k_round, rows, rows2, specs, F0, field_rows(nb1), nat0, nat1, used, bounds)
                SUF[kind]["rounds"].append(suffix_round_summary(k_round, rec, rows))
            if kind == "b":
                bsingle_update3(BS, FS, BC, SELF, R, own, rows, rows2, specs, nat0, nat1, rec, k_round, kc, ctx)
            if k_round == 0:
                ss_in["nat"][kind], ss_in["aud"][kind], natS[kind] = nb1, ab1, nat1
                specs0[kind] = specs
    for kind in "abde":
        I = ident[kind]
        I["status"] = "untested" if I["edits"] == 0 else ("ok" if I["n_problems"] == 0 else "fail")
    # ---- row-end (b) of full and padded rows (plan:185), as version 2
    sel = N2.lastpos_select(rows, kc, R.L_full, ctx, scored=[set(x) for x in nat0])
    rows_l, cut_l, cells, last_specs = [copy.deepcopy(r) for r in rows], {}, [], []
    for s in sel:
        if s["t"] is not None:
            sp = KD.make_edit("b", rows[s["row"]], s["t"], kc, qmap, R.dc["num_c"])
            rows_l[s["row"]] = KD.apply_row(rows[s["row"]], sp, kc)
            cut_l[s["row"]] = s["t"]
            cells.append((s["row"], s["t"]))
            last_specs.append((s["row"], sp))
    deltas, witnesses = {}, {}
    if cells:
        tag = f"{tag0}_last"
        nbl = R.native_from_rows(loader, rows_l, cols, tag)
        natl = R.native_scores(model, base, mn, nbl, tag)[0]
        abl, off = [], 0
        for bi, b in enumerate(vb):
            n = b["masks"].shape[0]
            mf = torch.zeros((n, b["masks"].shape[1] + 1), dtype=torch.bool)
            for r_, t_ in cells:
                if off <= r_ < off + n:
                    mf[r_ - off, t_] = True
            abl.append(KD.NSX["flip"](bases[bi], mf))
            off += n
        audl = aud_score(model, abl)
        icl = N2.identity_check("b_last", rows, rows_l, cut_l, nb0, nbl, bases, abl, kc, ctx.q2k, ctx.q2k_sorted, num_c)
        N2.binding_update(bind, natl, audl, abl, "b_last")
        for r_, t_ in cells:
            a0, a1, n0, n1 = aud0[r_].get(t_), audl[r_].get(t_), nat0[r_].get(t_), natl[r_].get(t_)
            if None in (a0, a1, n0, n1):
                deltas[r_] = {"t": t_, "dp_native": float("nan"), "dp_audit": None, "inconsistent": True, "lost": True}
                continue
            dn, da = n1 - n0, a1 - a0
            bad = not (abs(dn - da) <= TOL) or ((abs(dn) >= TOL) != (abs(da) >= TOL))
            deltas[r_] = {"t": t_, "dp_native": dn, "dp_audit": da, "inconsistent": bool(bad)}
        cand = [r_ for r_, d in deltas.items() if isinstance(d["dp_native"], float) and math.isfinite(d["dp_native"]) and abs(d["dp_native"]) >= TOL]
        if cand:
            nat_rep = R.native_scores(model, base, mn, R.native_from_rows(loader, rows_l, cols, tag + "_rep"), tag + "_rep")[0]
            for r_ in cand:
                t_ = deltas[r_]["t"]
                rep = nat_rep[r_].get(t_)
                deltas[r_]["dp_native_replay"] = (rep - nat0[r_][t_]) if rep is not None else None
                if rep is not None and abs(rep - nat0[r_][t_]) >= TOL:
                    witnesses[r_] = deltas[r_]
        ident["b"]["lastpos_identity"] = icl["status"]
        if icl["status"] == "fail":
            ident["b"]["status"] = "fail"
            ident["b"]["problems"] += [f"last position: {p}" for p in icl["problems"]][:20]
        ss_in["nat"]["b_last"], ss_in["aud"]["b_last"], natS["b_last"] = nbl, abl, natl
        lp_ident = icl["status"]
    else:
        lp_ident = "untested"
    end_own(SELF, R, own, rows, sel, deltas, nat0, kc, qmap, R.dc["num_c"])
    out["lastpos_b"] = N2.lastpos_aggregate(sel, deltas, witnesses, lp_ident)
    out["lastpos_targets"] = [dict(s, **({k: v for k, v in deltas.get(s["row"], {}).items() if k != "t"})) for s in sel]
    out["edit_identity"] = {k: ident[k]["status"] for k in "abde"}
    out["edit_identity_detail"] = {"null_state": {"status": ident0["status"] if ident0["n_problems"] else "ok", "problems": ident0["problems"][:20]},
                                   **{k: {f: ident[k].get(f) for f in ("edits", "n_problems", "problems", "lastpos_identity")} for k in "abde"}}
    if ident0["n_problems"]:
        for k in "abde":
            out["edit_identity"][k] = "fail"
    out["state_binding"] = N2.binding_status(bind)
    out["j2_recompute_descriptive"] = j2cmp
    out["b_single"] = BS
    out["firstslot_b"] = N2.firstslot_aggregate(FS)
    out["firstslot_items"] = jsonable_items(FS)
    # ---- start state (plan:180-181, 188), as version 2; its two call orders also give plan:196 and plan:200
    states = ["fact"] + [k for k in ("a", "b", "d", "e", "b_last") if k in ss_in["nat"]]
    ck0 = N2.common_keys(nat0, bases)
    keys = {st: [a & b for a, b in zip(ck0, N2.common_keys(natS[st], ss_in["aud"][st]))] for st in states}
    got = None
    try:
        ss = N2.start_state_check(snap, {"nat": nat_score, "aud": aud_score}, ss_in, states, keys)
        got = ss.pop("_scores", None)
    except Exception as e:                                   # e.g. a network that cannot be deep-copied
        ss = {"status": "untested", "error": f"{type(e).__name__}: {str(e)[:200]}"}
    ss.update(rounds_checked=[0], rounds_total=int(R.A.n_cuts), lastpos="b_last" in states)
    out["start_state"] = ss
    st_specs = {"b": [(i, sp) for i, sp, _ in specs0.get("b", [])], "b_last": last_specs}
    out["early_pos"] = {"own": early_own_aggregate(SELF, FS), "batch_two_orders": early_two_orders(got, keys, st_specs, rows)}
    out["suffix_keys"] = suffix_keys_record(got, keys, specs0, rows, SUF)
    out["input_change"] = input_change_finish(IC, used)
    out["self_single"] = self_aggregate(SELF, FS)
    out["self_items"] = jsonable_items(SELF)
    out["b_cells"] = BC
    out["own_forward_calls"] = own.calls
    del snap, got
    return out


def run(A):
    R = KD.Runtime(A)
    deps = ["kt19c", "kt16d", "evaluate_model"]
    models = []
    for tok in [t for t in A.models.split(",") if t]:
        for m_ in KD.NSX["GROUPS"].get(tok, [tok]):
            if m_ not in models and m_ not in set(A.exclude.split(",")):
                models.append(m_)
    if any(m.startswith("keenkt_") for m in models):
        deps.append("keenkt")
    md5s = KD.check_frozen(deps, KD.frozen_paths(R.repo, A.keenkt_dir))
    meta = {"script": "kt19d_natv3.py", "kt19d_natv3_md5": md5_raw(__file__), "kt19d_natv2_md5": NATV2_MD5, "kt19d_validate_md5": KT19D_MD5,
            "frozen_md5": md5s, "reused_kt19c": R.fz.sha(), "reused_kt16d": R.fz16.sha(), "dataset": A.dataset, "models": models, "part": "natv3",
            "conditions": ["init0", "init0_rerand"], "args": {k: v for k, v in vars(A).items()}, "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "start": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    res = {"_meta": meta}
    outf = R.out / f"{A.label}_natv3_init0.json"
    say(f"kt19d_natv3: {A.dataset}, {len(models)} models")
    for mn in models:
        t0 = time.time()
        runs = {}
        for seed, rr in ((0, False), (0, True)):
            key = KD.ckey(seed, rr)
            try:
                M = R.make_model(mn, seed, rr)
                if rr and not M[2] and "init0" in runs and "error" not in runs["init0"]:
                    runs[key] = {"reused_from": "init0", "rerandomized_params": [],
                                 "note": "no all-zero parameters: identical to the as-built network (R2-G4-1)"}
                    say(f"kt19d_natv3 {mn} {key}: same network as init0 (reused)")
                    del M
                    continue
                runs[key] = natv3_condition(R, mn, seed, rr, M)
                say(f"kt19d_natv3 {mn} {key}: ok")
                del M
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                runs[key] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-2000:]}
                say(f"kt19d_natv3 {mn} {key}: ERROR {type(e).__name__}")
        res[mn] = {"runs": runs, "seconds": round(time.time() - t0, 1)}
        res["_meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        KD.jdump(res, outf)
        say(f"== kt19d_natv3 {mn}: {len(runs)} conditions, errors {sum(1 for r in runs.values() if 'error' in r)}")
    say(f"KT19D_NATV3_DONE {A.label} -> {outf.name}")
    try:
        for p in R.tmp.iterdir():
            p.unlink()
        R.tmp.rmdir()
    except OSError:
        pass


# ===================================================================================================== fixtures V14-V20
class FxRq(N2.FxR):
    """Formula runtime for question-level rows (KC vectors)."""

    def native_from_rows(self, loader, rows, cols, tag):
        return [enc_q(rows)]


def enc_q(rows):
    return KD.encode_rows(rows, ["questions", "concepts"], True)


def own_fx(R_, model, rows):
    return OwnRunner(R_, model, None, "fx", None, None, rows, [(0, len(rows))], "fx")


def fx_b3(model, rows, cuts_by_round, L, ctx=None, que=False):
    """J2's (b) rounds on formula models through bsingle_update3 (the J2V version-3 computation itself)."""
    R_ = FxRq(L) if que else N2.FxR(L)
    E_ = enc_q if que else N2.enc
    ctx = ctx or N2.FxCtx(rows)
    BS = {"targets": 0, "lost": 0, "max_abs_native": 0.0, "position": None, "n_over_tol": 0, "n_witness": 0, "n_unreplayed": 0,
          "raw_max_all_targets": 0.0}
    FS, BC, SELF = [], [], []
    nat0 = N2.fx_nat(model, [E_(rows)])
    d0 = E_(rows)
    b0 = N2.base_of(d0)
    aud0 = N2.fx_aud(model, [b0])
    own = own_fx(R_, model, rows)
    for k, cut in enumerate(cuts_by_round):
        rows2, specs, bs = [copy.deepcopy(r) for r in rows], [], []
        for i, u in cut.items():
            sp = KD.make_edit("b", rows[i], u, not que, None, 10)
            rows2[i] = KD.apply_row(rows[i], sp, not que)
            specs.append((i, sp, L)); bs.append((i, sp))
        nat1 = N2.fx_nat(model, [E_(rows2)])
        aud1 = N2.fx_aud(model, [KD.apply_audit(b0, bs, "b")])
        rec = KD.compare_edit(specs, nat0, nat1, aud0, aud1, KD.keys_of(d0), KD.keys_of(E_(rows2)), "b")
        bsingle_update3(BS, FS, BC, SELF, R_, own, rows, rows2, specs, nat0, nat1, rec, k, not que, ctx)
    return BS, FS, BC, SELF, own


def V14(fx):
    """plan:193: (1) slots 0-7, u = 4, slots 4-7 one last question, positions 1-7 scored: (a)(d)(e) each 7 finite pairs,
    0 effective; (2) one single-KC question appended whose legal replacement changes the KC: 7 effective pairs each for a
    model that uses KCs and answers; (3) catalogue Q0(A), Q1(A), Q2(B): Q0 -> Q1 and Q1 -> Q2 pass edit identity; for a
    model that reads KCs and answers only, effective (d) cuts 0/1 and 1/1; p = 0.5 + 0.25 I(next KC is B): dp 0, +0.25."""
    L = 12
    mk = N2.mk_row
    kc_model = N2.FxModel(lambda q, c, r, rc: 0.3 + 0.02 * c + 0.1 * torch.cat((torch.zeros_like(r[:, :1]), r[:, :-1]), 1))
    nxt = lambda c: torch.cat((c[:, 1:], torch.zeros_like(c[:, :1])), 1)
    next_kc = N2.FxModel(lambda q, c, r, rc: 0.5 + 0.25 * (nxt(c) == 2).double() + 0.01 * torch.cat((torch.zeros_like(r[:, :1]), r[:, :-1]), 1))

    def case(model, rows, cut, kinds):
        qmap = KD.qmap_from_rows(rows, True)
        q2k = N2.q2k_independent(rows, True)
        qs = {}
        for q, k in sorted(q2k.items()):
            qs.setdefault(len(k), []).append(q)
        d0 = N2.enc(rows)
        b0 = N2.base_of(d0)
        used = used_fields_probe(model, d0)
        F0, nat0 = field_rows([d0]), N2.fx_nat(model, rows)
        res = {}
        for kind in kinds:
            rows2, specs, bs = [copy.deepcopy(r) for r in rows], [], []
            for i, u in cut.items():
                sp = KD.make_edit(kind, rows[i], u, True, qmap, 10)
                rows2[i] = KD.apply_row(rows[i], sp, True)
                specs.append((i, sp, L)); bs.append((i, sp))
            A = ic_new()
            nat1 = N2.fx_nat(model, rows2)
            input_change_update(A, kind, 0, rows, rows2, specs, F0, field_rows([N2.enc(rows2)]), nat0, nat1, used, [(0, len(rows))])
            ident = N2.identity_check(kind, rows, rows2, cut, [d0], [N2.enc(rows2)], [b0], [KD.apply_audit(b0, bs, kind)], True, q2k, qs, 10)
            res[kind] = {"ic": A, "identity": ident["status"], "dp": {i: nat1[i].get(sp["s1"], 0) - nat0[i].get(sp["s1"], 0) for i, sp, _ in specs}}
        return res, used
    det, ok = {}, True
    head = [(20, [1], 1), (21, [2], 0), (22, [3], 1), (23, [4], 0), (30, [5, 6, 7, 8], 1)]
    cat = mk(9, [(42, [10], 0), (43, [11], 1), (31, [1, 2, 3, 4], 0), (44, [12], 1), (45, [9], 0), (46, [10], 1)], L)
    r1, _ = case(kc_model, [mk(0, head, L), cat], {0: 4}, "ade")
    det["(1) empty suffix"] = {k: (v["ic"]["finite_prefix_pairs"], v["ic"]["effective_pairs"]) for k, v in r1.items()}
    ok &= all(v["ic"]["finite_prefix_pairs"] == 7 and v["ic"]["effective_pairs"] == 0 for v in r1.values())
    r2, used2 = case(kc_model, [mk(0, head + [(41, [9], 0)], L), cat], {0: 4}, "ade")
    det["(2) appended single-KC question"] = {k: (v["ic"]["finite_prefix_pairs"], v["ic"]["effective_pairs"], v["ic"]["rows"][0]["used_fields_changed"])
                                              for k, v in r2.items()}
    det["(2) used fields"] = used2
    ok &= all(v["ic"]["finite_prefix_pairs"] == 7 and v["ic"]["effective_pairs"] == 7 for v in r2.values())
    ok &= used2.get("cseqs") is True and used2.get("rseqs") is True and used2.get("qseqs") is False
    pre = [(50, [3], 1), (51, [4], 0), (52, [5], 1), (53, [6], 0), (54, [7], 1)]
    catq = mk(8, [(55, [8], 0), (56, [9], 1), (57, [3], 0), (12, [2], 1), (58, [4], 1), (59, [5], 0)], L)      # KC B inside the scored range
    for nm, q, want_eff, want_dp in (("Q0 -> Q1", 10, 0, 0.0), ("Q1 -> Q2", 11, 1, 0.25)):
        rows = [mk(0, pre + [(q, [1], 0)], L), catq, mk(7, [(10, [1], 1), (11, [1], 0), (60, [6], 1), (61, [7], 0), (62, [8], 1), (63, [9], 0)], L)]
        r3, used3 = case(next_kc, rows, {0: 4}, "d")
        D = r3["d"]
        det[f"(3) {nm}"] = {"identity": D["identity"], "effective (d)": f"{D['ic']['effective_cuts']}/{D['ic']['cuts']}", "dp at s1": D["dp"][0],
                            "used": used3, "d_changes": D["ic"]["d_changes"]}
        ok &= D["identity"] == "ok" and D["ic"]["effective_cuts"] == want_eff and D["ic"]["cuts"] == 1 and abs(D["dp"][0] - want_dp) < 1e-12
        ok &= D["ic"]["d_changes"]["original_question_replaced"] == 1 and D["ic"]["d_changes"]["ordered_kcs"] == want_eff
    fx.record("V14", ok, det)


def V15(fx):
    """plan:196: an inner scored item X (slot 3) and two later items Y, Z (slots 4, 5) answered 0; X gains 0.25 only when
    both are present and answered (1, 0).  The whole-suffix flip (a) and the registered (b) comparison at Y are 0; flipping
    Y alone gives +0.25 at X in both call orders (batch record, both paths) and in the own-only record (replayed); a
    causal control gives 0."""
    L = 10
    rows = [N2.mk_row(0, [(1, [1], 1), (2, [2], 0), (3, [3], 1), (4, [4], 1), (5, [5], 0), (6, [1], 0), (7, [2], 1), (8, [3], 0)], L),
            N2.mk_row(1, [(11, [1], 0), (12, [2], 1), (13, [3], 0), (14, [4], 1), (15, [5], 1), (16, [1], 0), (17, [2], 1)], L)]
    for r in rows:
        r["responses"][4], r["responses"][5] = 0, 0

    def F(q, c, r, rc):
        out = torch.full_like(r, 0.3)
        out[:, 3] = 0.3 + 0.25 * ((r[:, 4] == 1) & (r[:, 5] == 0)).double()
        return out

    def C(q, c, r, rc):
        out = torch.full_like(r, 0.3)
        out[:, 3] = 0.3 + 0.25 * r[:, 2]
        return out
    det, ok = {}, True
    for nm, f, want in (("future-pair model", F, 0.25), ("causal control", C, 0.0)):
        P = N2.FxModel(f)
        reg = {}
        for kind, u in (("a", 3), ("b", 4)):
            rows2, specs, bs = [copy.deepcopy(r) for r in rows], [], []
            sp = KD.make_edit(kind, rows[0], u, True, None, 10)
            rows2[0] = KD.apply_row(rows[0], sp, True)
            specs.append((0, sp, L)); bs.append((0, sp))
            d0 = N2.enc(rows)
            rec = KD.compare_edit(specs, N2.fx_nat(P, rows), N2.fx_nat(P, rows2), N2.fx_aud(P, [N2.base_of(d0)]),
                                  N2.fx_aud(P, [KD.apply_audit(N2.base_of(d0), bs, kind)]), KD.keys_of(d0), KD.keys_of(N2.enc(rows2)), kind)
            reg[kind] = rec["max_abs_native"]
            if kind == "b":
                spb, rows_b = sp, rows2
        inputs = {"nat": {"fact": rows, "b": rows_b}, "aud": {"fact": [N2.base_of(N2.enc(rows))], "b": [N2.base_of(N2.enc(rows_b))]}}
        keys = {"fact": [set(range(1, 8)), set(range(1, 7))], "b": [set(range(1, 8)), set(range(1, 7))]}
        ss = N2.start_state_check(P, {"nat": N2.fx_nat, "aud": N2.fx_aud}, inputs, ["fact", "b"], keys)
        e2 = early_two_orders(ss["_scores"], keys, {"b": [(0, spb)]}, rows)["b"]
        own = own_fx(N2.FxR(L), P, rows)
        nat0 = N2.fx_nat(P, rows)
        dp, rp, early = own.flip(0, rows_b[0], nat0[0], [4], spb["s0"], "fx15")
        det[nm] = {"registered (a) at cut X, (b) at Y": reg, "batch two orders at X": (e2["position"], e2["over_both_orders"]),
                   "own early": (early["key"], early["signed"], early["over_replayed"]), "own dp at Y": dp.get(4)}
        ok &= reg["a"] == 0.0 and reg["b"] == 0.0 and abs(dp.get(4)) < 1e-12
        if want:
            ok &= e2["position"][3] == 3 and abs(e2["position"][4] - want) < 1e-12 and abs(e2["position"][5] - want) < 1e-12 and e2["over_both_orders"] == 1
            ok &= early["key"] == 3 and abs(early["signed"] - want) < 1e-12 and early["over_replayed"] == [3]
        else:
            ok &= e2["n_pairs"] > 0 and e2["max_abs_native_order_A"] == 0 and e2["over_both_orders"] == 0 and early["max_abs"] == 0 and early["n_pairs"] == 3
    fx.record("V15", ok, det)


def V16(fx):
    """plan:200 (J2V side): a prefix key that responds to the (a) suffix edit by 1.25 tau in both independent call orders
    is a replayed crossing; 0.75 tau in both gives none; a crossing in one order only is listed unreplayed."""
    L = 10
    rows = [N2.mk_row(i, [(10 * i + j, [j % 4], (i + j) % 2) for j in range(8)], L) for i in range(2)]
    det, ok = {}, True
    for nm, amp, want in (("1.25 tau", 1.25 * TOL, (1, 0)), ("0.75 tau", 0.75 * TOL, (0, 0))):
        def f(q, c, r, rc, amp=amp):
            out = torch.full_like(r, 0.3)
            out[:, 2] = 0.3 + amp * r[:, 5]
            return out
        P = N2.FxModel(f)
        rows2, specs = [copy.deepcopy(r) for r in rows], []
        for i in range(2):
            sp = KD.make_edit("a", rows[i], 3, True, None, 10)
            rows2[i] = KD.apply_row(rows[i], sp, True)
            specs.append((i, sp, L))
        inputs = {"nat": {"fact": rows, "a": rows2}, "aud": {"fact": [N2.base_of(N2.enc(rows))], "a": [N2.base_of(N2.enc(rows2))]}}
        keys = {"fact": [set(range(1, 8))] * 2, "a": [set(range(1, 8))] * 2}
        ss = N2.start_state_check(P, {"nat": N2.fx_nat, "aud": N2.fx_aud}, inputs, ["fact", "a"], keys)
        got = ss["_scores"]
        rec = suffix_keys_record(got, keys, {"a": specs}, rows, {k: {"rounds": []} for k in "ade"})["a"]["round0_two_orders"]
        det[nm] = (rec["over_both_orders"], rec["over_one_order"], rec["n_pairs"])
        ok &= (rec["over_both_orders"], rec["over_one_order"]) == (2 * want[0], 0) and rec["n_pairs"] == 6
        if want[0]:
            ok &= all(c["replayed"] and c["t"] == 2 for c in rec["cells"])
            g1 = copy.deepcopy(got)
            for i in range(2):
                g1[("nat", "B", "fresh")]["a"][i][2] = g1[("nat", "B", "fresh")]["fact"][i][2]
                g1[("aud", "B", "fresh")]["a"][i][2] = g1[("aud", "B", "fresh")]["fact"][i][2]
            r1 = suffix_keys_record(g1, keys, {"a": specs}, rows, {k: {"rounds": []} for k in "ade"})["a"]["round0_two_orders"]
            det["one order only"] = (r1["over_both_orders"], r1["over_one_order"], [c["replayed"] for c in r1["cells"]])
            ok &= r1["over_both_orders"] == 0 and r1["over_one_order"] == 2 and not any(c["replayed"] for c in r1["cells"])
    fx.record("V16", ok, det)


def V17(fx):
    """plan:201: 16 rows, the target row 12 (outside the 8-row single-row replay subset of J2) and a peer row 13 of
    another uid, both answered 0 at slot 5; the score at slot 5 of rows 12, 13 gains 2^-18 when the two answers differ.
    Own-only, peer-only and both: +2^-18, +2^-18, 0.  The J2 batch flip (all rows) gives 0, so version 2's records leave
    the target unverified; the own-only flip detects it and replays it.  Without the term every own target is 0."""
    L = 12
    rows = [N2.mk_row(i, [(100 * i + j, [j % 4], (i + j) % 2) for j in range(10)], L) for i in range(16)]
    for i in (12, 13):
        rows[i]["responses"][5] = 0
    eps = 2.0 ** -18

    def mk(term):
        def f(q, c, r, rc):
            out = torch.full_like(r, 0.3)
            if term and r.shape[0] == 16:
                diff = (r[12, 5] != r[13, 5]).double()
                out[12, 5] = 0.3 + eps * diff
                out[13, 5] = 0.3 + eps * diff
            return out
        return N2.FxModel(f)
    det, ok = {}, True
    P = mk(True)
    nat0 = N2.fx_nat(P, rows)
    flip = lambda idx: [dict(copy.deepcopy(r), responses=[(1 - x) if (j == 5 and i in idx) else x for j, x in enumerate(r["responses"])])
                        for i, r in enumerate(rows)]
    trio = tuple(N2.fx_nat(P, flip(s))[12][5] - nat0[12][5] for s in ({12}, {13}, {12, 13}))
    det["own, peer, both at row 12"] = trio
    ok &= abs(trio[0] - eps) < 1e-15 and abs(trio[1] - eps) < 1e-15 and trio[2] == 0.0
    BS, FS, BC, SELF, own = fx_b3(P, rows, [{i: 5 for i in range(16)}], L)
    it = next(x for x in SELF if x["row"] == 12)
    A = self_aggregate(SELF, FS)["sampled_single_slot_single_kc"]
    det["row 12 item"] = {"dp_batch": it["dp_batch"], "dp_own": it["dp_own"], "replay": it["dp_own_replay"], "stratum": it["stratum"]}
    det["stratum aggregate"] = A
    ok &= it["dp_batch"] == 0.0 and abs(it["dp_own"] - eps) < 1e-15 and abs(it["dp_own_replay"] - eps) < 1e-15
    ok &= A["eligible"] == 16 and A["own_finite"] == 16 and A["own_over_replayed"] == 2 and BS["max_abs_native"] == 0.0
    BS, FS, BC, SELF, own = fx_b3(mk(False), rows, [{i: 5 for i in range(16)}], L)
    A0 = self_aggregate(SELF, FS)["sampled_single_slot_single_kc"]
    det["clean control"] = A0
    ok &= A0["eligible"] == 16 and A0["own_finite"] == 16 and A0["max_abs_own"] == 0.0 and A0["own_over_replayed"] == 0
    fx.record("V17", ok, det)


def V18(fx):
    """plan:202: one question [A, padding] and one [A, B]; the latter also encoded as two adjacent KC slots; two learners
    of different uids answered 0; only the double-label question's first scored slot has p = 1/2 + (own - peer) / 4.
    Own-only, peer-only and both: +0.25, -0.25, 0 in both encodings; the strata are single-slot single-KC, single-slot
    multi-KC and the expanded occurrence's first slot; the own-only record detects (+0.25, replayed) what the joint flip
    (0) misses."""
    A_, B_ = 5, 6
    det, ok = {}, True
    # question level
    Lq = 7

    def qrow(uid):
        return {"uid": uid, "_uid_row": 0, "questions": [1, 2, 3, 4, 7, -1, -1], "concepts": [[1, -1], [2, -1], [A_, -1], [A_, B_], [3, -1], [-1, -1], [-1, -1]],
                "responses": [1, 0, 0, 0, 1, -1, -1], "selectmasks": [1, 1, 1, 1, 1, -1, -1]}
    rq = [qrow(0), qrow(1)]

    def Fq(q, c, r, rc):
        out = torch.full_like(r, 0.3)
        out[:, 3] = 0.5 + (r[:, 3] - r.flip(0)[:, 3]) / 4
        return out
    Pq = N2.FxModel(Fq)
    nat0 = N2.fx_nat(Pq, [enc_q(rq)])
    fl = lambda rs, idx, t: [dict(copy.deepcopy(r), responses=[(1 - x) if (j == t and i in idx) else x for j, x in enumerate(r["responses"])])
                             for i, r in enumerate(rs)]
    tri = tuple(N2.fx_nat(Pq, [enc_q(fl(rq, s, 3))])[0][3] - nat0[0][3] for s in ({0}, {1}, {0, 1}))
    det["question level own, peer, both"] = tri
    ok &= [round(x, 12) for x in tri] == [0.25, -0.25, 0.0]
    BS, FS, BC, SELF, own = fx_b3(Pq, rq, [{0: 2, 1: 2}, {0: 3, 1: 3}], Lq, que=True)
    st = {(x["round"], x["row"]): (x["stratum"], x["dp_batch"], x["dp_own"], x["dp_own_replay"]) for x in SELF}
    det["question level items"] = {f"round {k[0]} row {k[1]}": v for k, v in st.items()}
    ok &= st[(0, 0)][0] == "sampled_single_slot_single_kc" and st[(1, 0)][0] == "sampled_single_slot_multi_kc"
    ok &= st[(1, 0)][1] == 0.0 and abs(st[(1, 0)][2] - 0.25) < 1e-12 and abs(st[(1, 0)][3] - 0.25) < 1e-12
    agg = self_aggregate(SELF, FS)
    ok &= agg["single_slot_own_coverage"] == {"own_finite": 4, "eligible": 4} and agg["sampled_single_slot_multi_kc"]["own_over_replayed"] == 2
    # KC level: [A, B] as two adjacent slots (is_repeat), slots 3-4
    Lk = 8
    rk = [N2.mk_row(u, [(1, [1], 1), (2, [2], 0), (3, [A_], 0), (4, [A_, B_], 0), (7, [3], 1)], Lk) for u in (0, 1)]

    def Fk(q, c, r, rc):
        out = torch.full_like(r, 0.3)
        out[:, 3] = 0.5 + (r[:, 3] - r.flip(0)[:, 3]) / 4
        return out
    Pk = N2.FxModel(Fk)
    nat0k = N2.fx_nat(Pk, rk)
    flk = lambda idx: [dict(copy.deepcopy(r), responses=[(1 - x) if (j in (3, 4) and i in idx) else x for j, x in enumerate(r["responses"])])
                       for i, r in enumerate(rk)]
    trk = tuple(N2.fx_nat(Pk, flk(s))[0][3] - nat0k[0][3] for s in ({0}, {1}, {0, 1}))
    det["KC level own, peer, both"] = trk
    ok &= [round(x, 12) for x in trk] == [0.25, -0.25, 0.0]
    BS, FS, BC, SELF, own = fx_b3(Pk, rk, [{0: 4, 1: 4}], Lk)
    it = next(x for x in FS if x["row"] == 0)
    det["KC level first-slot item"] = {"class": it["class"], "dp_batch": it["dp_batch"], "dp_own": it["dp_own"], "n_slots": it["n_slots"],
                                       "distinct_kcs": it["distinct_kcs"]}
    ok &= it["class"] == "first_slot_witness" and it["dp_batch"][3] == 0.0 and abs(it["dp_own"][3] - 0.25) < 1e-12 and it["n_slots"] == 2 and it["distinct_kcs"] == 2
    ok &= self_aggregate(SELF, FS)["expanded_first_slot"]["own_over_replayed"] == 2
    fx.record("V18", ok, det)


def V19(fx):
    """plan:197 (record format): a complete three-slot occurrence, rows independent, flipped by (b); per-slot changes
    (0.75 tau, 1.25 tau, 0.25).  The b_cells carry the batch dp of every slot with the keys of J2's cells (round, row,
    u, s0, s1, t); J2's own record (kt19d compare_edit) lists exactly the two later slots; the own-only item replays both
    and is 'later_only'."""
    L = 10
    v = (0.75 * TOL, 1.25 * TOL, 0.25)
    rows = [N2.mk_row(i, [(1, [1], 1), (2, [2], 0), (3, [3], 1), (4, [4], 0), (50, [1, 2, 3], 0), (6, [4], 1)], L) for i in range(2)]

    def f(q, c, r, rc):
        out = torch.full_like(r, 0.3)
        for j in range(3):
            out[:, 4 + j] = 0.3 + v[j] * r[:, 4]
        return out
    P = N2.FxModel(f)
    BS, FS, BC, SELF, own = fx_b3(P, rows, [{0: 5, 1: 5}], L)
    cells = [c for c in BC if c["row"] == 0]
    d0 = N2.enc(rows)
    rows2 = [KD.apply_row(r, KD.make_edit("b", r, 5, True, None, 10), True) for r in rows]
    specs = [(i, KD.make_edit("b", rows[i], 5, True, None, 10), L) for i in range(2)]
    rec = KD.compare_edit(specs, N2.fx_nat(P, rows), N2.fx_nat(P, rows2), N2.fx_aud(P, [N2.base_of(d0)]),
                          N2.fx_aud(P, [KD.apply_audit(N2.base_of(d0), [(i, s) for i, s, _ in specs], "b")]), KD.keys_of(d0), KD.keys_of(N2.enc(rows2)), "b")
    it = next(x for x in FS if x["row"] == 0)
    det = {"b_cells row 0": [(c["t"], c["dp_batch"]) for c in cells], "J2 same-attempt slots": sorted({c["t"] for c in rec["same_attempt"] if c["row"] == 0}),
           "item class": it["class"], "own": it["dp_own"], "replay": it["dp_own_replay"]}
    ok = [c["t"] for c in cells] == [4, 5, 6] and all(abs(c["dp_batch"] - w) < 1e-15 for c, w in zip(cells, v))
    ok &= all(c["s0"] == 4 and c["s1"] == 6 and c["u"] == 5 and c["round"] == 0 for c in cells)
    ok &= det["J2 same-attempt slots"] == [5, 6] and it["class"] == "later_only"
    ok &= all(abs(it["dp_own"][4 + j] - v[j]) < 1e-15 for j in range(3)) and abs(it["dp_own_replay"][5] - v[1]) < 1e-15
    fx.record("V19", ok, det)


def V20(fx):
    """Version-2 equivalence: on the fixtures V11 and V12 of version 2 the version-3 computation gives the same b_single
    record, the same first-slot classes and own changes, and the same decision mirror."""
    L = 12
    rows = N2.two_kc_rows(L)

    def F(q, c, r, rc):
        out = torch.full_like(r, 0.3)
        out[:, 5] = 0.3 + r[:, 5] * r[:, 6] / 4
        return out

    def S_(q, c, r, rc):
        out = torch.full_like(r, 0.3)
        out[:, 6] = 0.3 + r[:, 5] / 4
        return out

    def mk(sib, direct):
        def f(q, c, r, rc):
            out = torch.full_like(r, 0.3)
            out[:, 6] = 0.3 + sib * r[:, 5]
            out[:, 3] = 0.3 + direct * r[:, 3]
            return out
        return f
    cases = [("V11 F later", F, [{0: 6, 1: 6}]), ("V11 F first", F, [{0: 5, 1: 5}]), ("V11 S later", S_, [{0: 6, 1: 6}]),
             ("V12 sibling", mk(0.25, 0.0), [{0: 3, 1: 3}, {0: 6, 1: 6}]), ("V12 direct", mk(0.0, 0.25), [{0: 3, 1: 3}, {0: 6, 1: 6}]),
             ("V12 mixed", mk(0.25, 0.125), [{0: 3, 1: 3}, {0: 6, 1: 6}])]
    det, ok = {}, True
    for nm, f, cuts in cases:
        P = N2.FxModel(f)
        BS2, FS2, FA2, _ = N2.fx_b_rounds(P, rows, cuts, L)
        BS3, FS3, BC, SELF, _ = fx_b3(P, rows, cuts, L)
        FA3 = N2.firstslot_aggregate(FS3)
        same = (BS2 == BS3 and [x["class"] for x in FS2] == [x["class"] for x in FS3] and [x["dp_own"] for x in FS2] == [x["dp_own"] for x in FS3]
                and N2.decision_mirror(BS2, FA2) == N2.decision_mirror(BS3, FA3) and FA2 == FA3)
        det[nm] = {"same": same, "classes": [x["class"] for x in FS3], "decision": N2.decision_mirror(BS3, FA3)}
        ok &= same
    fx.record("V20", ok, det)


def run_fixtures(A):
    out = Path(A.out).resolve() if A.out else (HERE / "tests_1e" / "kt19d_natv3_fixtures")
    out.mkdir(parents=True, exist_ok=True)
    md5s = KD.check_frozen(["kt19c", "kt16d"], KD.frozen_paths())
    KD.load_reuse(types.SimpleNamespace(tol=TOL, float64=False), "cpu")
    torch.set_default_dtype(torch.float32)
    fx = KD.FX(out)
    say(f"kt19d_natv3 fixtures (kt19d_natv3 MD5 {md5_raw(__file__)}; kt19d_natv2 {md5_raw(HERE / 'kt19d_natv2.py')}; "
        f"kt19d_validate {md5_raw(HERE / 'kt19d_validate.py')}; kt19c {md5s['kt19c']}; kt16d {md5s['kt16d']})")
    fx_list = [(f"V{i}", getattr(N2, f"V{i}")) for i in range(1, 14)] + [("V14", V14), ("V15", V15), ("V16", V16), ("V17", V17), ("V18", V18),
                                                                        ("V19", V19), ("V20", V20)]
    for name, f in fx_list:
        try:
            with torch.no_grad():
                f(fx)
        except Exception as e:
            fx.record(name, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
    n_ok = sum(1 for v in fx.res.values() if v["pass"])
    KD.jdump({"_meta": {"kt19d_natv3_md5": md5_raw(__file__), "kt19d_natv2_md5": NATV2_MD5, "kt19d_validate_md5": KT19D_MD5, "frozen_md5": md5s,
                        "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "torch": torch.__version__},
              "passed": n_ok, "total": len(fx.res), "fixtures": fx.res}, out / "kt19d_natv3_fixtures.json")
    say(f"KT19D_NATV3_FIXTURES {n_ok}/{len(fx.res)} PASS" + ("" if n_ok == len(fx.res) else "; FAILED: " + ",".join(k for k, v in fx.res.items() if not v["pass"])))
    return 0 if n_ok == len(fx.res) else 1


# ===================================================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default="")
    ap.add_argument("--dataset", default="assist2009"); ap.add_argument("--models", default="")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--val_fold", type=int, default=0); ap.add_argument("--val_batches", type=int, default=2)
    ap.add_argument("--g4_batches", type=int, default=5); ap.add_argument("--n_cuts", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--keenkt_dir", default=str(KD.KIT / "downloads_untrusted" / "ext"))
    ap.add_argument("--label", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--quiet_verdicts", action="store_true", help="recorded only; kt19d_natv3 never prints a verdict or a |dp|")
    ap.add_argument("--require_registration", default="", help="path prefix of the stamped part-2 copy; some <prefix>*.md must carry this MD5")
    ap.add_argument("--fixtures", action="store_true")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if A.fixtures:
        return run_fixtures(A)
    if A.require_registration:
        pref = Path(A.require_registration)
        mine = md5_raw(__file__)
        cands = sorted(pref.parent.glob(pref.name + "*.md")) if pref.parent.is_dir() else []
        hit = [p for p in cands if mine in p.read_text(encoding="utf-8", errors="replace")]
        if not hit:
            say(f"kt19d_natv3: REFUSED - no {pref}*.md contains kt19d_natv3 MD5 {mine} (registration not published)")
            return 2
        say(f"kt19d_natv3: registration {hit[0].name} carries kt19d_natv3 MD5 {mine}")
    if not (A.repo and A.out and A.label):
        say("kt19d_natv3: give <pyKT repo>, --label and --out")
        return 2
    A.out = str(Path(A.out).resolve())
    run(A)
    return 0


if __name__ == "__main__":
    sys.exit(main())
