"""This study, addendum 1e part 2, 1E-G4-5a (plan_p2.md:169, 172-174, 179-181) as corrected in round 23 (plan_p2.md:185-188):
J2V version 2, the supplementary native verification.  It replaces study/kt19d_natv.py (e1f6c087eb6463ce79189cb6aa254eea),
which no run used; the computations of version 1 that round 23 did not touch are kept unchanged.

kt19d_validate.py (3354a55926153a5e8c100fb58d2d8220, stamped with addendum 1e part 1) is not changed: it is imported after
its md5sum is checked (exit 4 otherwise), and its Runtime (pyKT loaders, model construction as kt19c, native rebuild and
scoring by pyKT's own evaluate(), kt19c's predict), make_edit / apply_row / apply_audit and the reused kt19c definitions
are used as they are.  Per condition (init0, init0_rerand) the record carries:

  edit_identity   (plan:169) For every J2 edit (same rows, same cut stream 2000 + seed, same make_edit) the cells that
                  should change are derived again, independently of kt19d: occurrences from is_repeat only (an answer is
                  never part of an event key), the next legal question for (d) from an independent question -> KC map.
                  Checked: the edited file rows equal the derived rows exactly; in the original and the edited state,
                  for the native rebuild and for the kt19c-rebuilt adapter batch alike, every valid position carries the
                  derived question, KC and response, the valid and scored sets are the derived ones, and the unshifted
                  and shifted copies agree; rows without a cut are unchanged.  'ok' / 'fail' / 'untested' per edit.
  lastpos_b       (plan:185, round-23 correction 1; replaces version 1's selector) The row's end is its last non-padding
                  event t_end, fixed before anything else.  Per row: t_end, the last scoreable position, the positions
                  the (b) edit at t_end actually flips and their masks, the complete-occurrence key and its number of
                  distinct non-padding KCs.  Only a row whose t_end is scored, is flipped, and belongs to a complete
                  occurrence with exactly one KC (KC-level: one slot; question level: one non-padding KC) is a measured
                  target; t_end unscored, a multi-KC occurrence, a fragment or an unknown boundary is 'untested' (no
                  fallback to an earlier slot: the earlier qualifying slot is only reported, never edited).  Per row
                  type (full / padded): coverage, targets, inconsistent, max_abs_native, n_witness (a native |dp| >=
                  1e-6 that a same-input replay repeats), selection "row_end".
  firstslot_b     (plan:186, round-23 correction 2) For every J2 (b) target whose occurrence has two or more KC slots
                  (whichever slot was sampled), the physical first slot s0 is read at its own scored position: only the
                  target learner's answer and all its copies in the row are flipped, everything else (weights, history,
                  peers, masks, base random numbers) fixed; a change >= 1e-6 is replayed on the same input.  Per item:
                  whether s0 is scored, whether the occurrence is complete in the row, the batch-edit and own-only dp per
                  slot and the replay, and a class: first_slot_witness / first_slot_unreplayed / later_only /
                  later_unreplayed / no_response / batch_only / unverified_first_unscored / unverified_incomplete.
  b_single        (plan:187, round-23 correction 3) The J2 (b) edit recomputed per target kind: single-slot targets
                  (max |dp_native|, its position, replayable witnesses) apart from the multi-KC items above, and the raw
                  maximum over every (b) target, so that the reader can build the one N_nat decision table.
  state_binding   (plan:172) Native probability vs the G4 reconstruction on the same scored keys in the null state and
                  after every edit; ok iff the key sets are equal and every difference is <= 1e-6.
  start_state     (plan:180-181, 188) From a deep copy of the network taken before its first forward, the fact input and
                  the round-0 edits (a, b, d, e) and the last-position (b) are scored by each path from independent copies
                  in two call orders and on one shared copy per order; ok iff the paths agree, each is order independent
                  and the shared-object scores equal the fresh ones.  The record names what was checked:
                  rounds_checked [0] of 3 and lastpos true (plan:188: the rounds 1 and 2 are not checked here).

Output: <out>/<label>_natv2_init0.json, per model {"runs": {"init0": M, "init0_rerand": M | {"reused_from": "init0"}}}.
Raw numbers and counts only; stdout carries model names, conditions, counts and completion markers.  Only fold-0
validation rows (two batches of 16), random initialisation, seed 0 in both modes; no AUC is computed or kept.

python -I study/kt19d_natv2.py ../pykt-toolkit --dataset assist2009 --models g1 --label g1 --out ../p2_results/kt19d_natv2/assist2009 \
       --quiet_verdicts --require_registration <ROOT>/ours/prereg/prereg_addendum1e_part2_
python -I study/kt19d_natv2.py --fixtures [--out DIR]   (CPU; no pyKT, data or GPU; fixtures V1-V9 of version 1 and V10-V14 of round 23)
"""
import argparse
import copy
import hashlib
import json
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
KT19D_MD5 = "3354a55926153a5e8c100fb58d2d8220"          # kt19d_validate.py, addendum 1e part 1 (stamped 12-12 17:09:13 EST)
TOL = 1e-6
SEQ_FIELDS = ("questions", "concepts", "responses", "timestamps", "usetimes", "selectmasks", "is_repeat")


def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


def _import_kt19d():
    got = md5_raw(HERE / "kt19d_validate.py") if (HERE / "kt19d_validate.py").exists() else "missing"
    if got != KT19D_MD5:
        print(f"kt19d_natv2: REFUSED - kt19d_validate.py MD5 {got} is not the registered {KT19D_MD5}", flush=True)
        sys.exit(4)
    sys.path.insert(0, str(HERE))
    import kt19d_validate as kd
    if Path(kd.__file__).resolve() != (HERE / "kt19d_validate.py").resolve():
        print("kt19d_natv2: REFUSED - the imported kt19d_validate is not the checked file", flush=True)
        sys.exit(4)
    return kd


KD = _import_kt19d()
import numpy as np  # noqa: E402
import torch  # noqa: E402

say = KD.say


# ===================================================================================================== independent derivation
def eff_n(row):
    """Valid length: slots whose response is not padding (independent of kt19d's eff_len)."""
    return sum(1 for x in row["responses"] if x != -1)


def occ_of(row, kc_level, n):
    """slot -> (occurrence index, slot within occurrence) from is_repeat alone (KC-level files): a slot with is_repeat 1
    continues the occurrence of the slot before it.  Question-level files: one slot per attempt.  The answer is never
    used.  Returns (list, basis, anomalies)."""
    if not kc_level:
        return [(t, 0) for t in range(n)], "question-level file: one slot per attempt", []
    if "is_repeat" not in row:
        return None, "no is_repeat column", []
    out, k, j, anom = [], -1, 0, []
    for t in range(n):
        if t == 0 or row["is_repeat"][t] != 1:
            k, j = k + 1, 0
        else:
            j += 1
            if "questions" in row and row["questions"][t] != row["questions"][t - 1]:
                anom.append(f"slot {t}: is_repeat 1 but question {row['questions'][t]} != {row['questions'][t - 1]}")
        out.append((k, j))
    return out, "is_repeat", anom


def occurrences(occ):
    """occurrence index -> sorted slots."""
    g = {}
    for t, (k, _) in enumerate(occ):
        g.setdefault(k, []).append(t)
    return g


def kc_list(row, t, kc_level):
    v = row["concepts"][t]
    if kc_level:
        return [v]
    return [x for x in v if x != -1]


def q2k_independent(all_rows, kc_level):
    """question -> KC tuple, first occurrence in file order (occurrences from is_repeat only)."""
    q2k = {}
    for row in all_rows:
        if "questions" not in row:
            return None
        n = eff_n(row)
        occ, _, _ = occ_of(row, kc_level, n)
        if occ is None:
            return None
        for k, slots in sorted(occurrences(occ).items()):
            q = row["questions"][slots[0]]
            kcs = tuple(row["concepts"][t] for t in slots) if kc_level else tuple(kc_list(row, slots[0], False))
            q2k.setdefault(q, kcs)
    return q2k


def next_question(q2k_sorted, q, nk):
    """The next question id (in id order, wrapping) whose KC tuple has nk KCs; None if there is no other one."""
    lst = q2k_sorted.get(nk, [])
    cand = [x for x in lst if x > q] + [x for x in lst if x < q]
    return cand[0] if cand else None


def derived_edit(kind, row, u, kc_level, q2k, q2k_sorted, num_c):
    """The edited row a legal edit should produce (independent of kt19d's make_edit / apply_row), with s0, s1."""
    n = eff_n(row)
    occ, basis, anom = occ_of(row, kc_level, n)
    if occ is None:
        return None, None, None, basis
    groups = occurrences(occ)
    ku = occ[u][0]
    s0, s1 = min(groups[ku]), max(groups[ku])
    new = copy.deepcopy(row)
    flip = lambda t: new["responses"].__setitem__(t, 1 - row["responses"][t]) if row["responses"][t] in (0, 1) else None
    if kind == "a":
        for t in range(s1 + 1, n):
            flip(t)
    elif kind in ("b", "b_last"):
        for t in groups[ku]:
            flip(t)
    elif kind == "d":
        for k in sorted(groups):
            slots = groups[k]
            if slots[0] <= s1:
                continue
            if "questions" in row and q2k is not None:
                q = row["questions"][slots[0]]
                nk = len(slots) if kc_level else len(kc_list(row, slots[0], False))
                q2 = next_question(q2k_sorted, q, nk)
                if q2 is None:
                    continue
                kcs = q2k[q2]
                for j, t in enumerate(slots):
                    new["questions"][t] = q2
                    new["concepts"][t] = kcs[j] if kc_level else list(kcs)
            else:
                for t in slots:
                    new["concepts"][t] = (row["concepts"][t] + 1) % num_c
    elif kind == "e":
        for f, v in row.items():
            if f in ("uid", "fold") or not isinstance(v, list):
                continue
            for t in range(s1 + 1, len(v)):
                new[f][t] = [-1] if (f == "concepts" and not kc_level) else -1
    return new, s0, s1, basis + ("; anomalies: " + "; ".join(anom) if anom else "")


def row_diff(a, b):
    """Field/slot cells where two rows differ (list fields only)."""
    out = []
    for f, v in a.items():
        if f.startswith("_") or not isinstance(v, list):
            continue
        w = b.get(f)
        if not isinstance(w, list) or len(w) != len(v):
            out.append((f, "length"))
            continue
        for t, (x, y) in enumerate(zip(v, w)):
            if x != y:
                out.append((f, t))
    return out


# ===================================================================================================== tensor views
def tensor_rows(batches):
    """Per global row: full-coordinate q, c, r (cpu), valid and scored sets, and unshifted/shifted copy disagreements."""
    out = []
    for d in batches:
        m = d["masks"].bool().cpu()
        B = m.shape[0]
        vf = torch.cat((torch.ones_like(m[:, :1]), m), 1)
        smf = torch.cat((torch.zeros_like(m[:, :1]), d["smasks"].bool().cpu()), 1) if "smasks" in d else None
        full = {}
        for k in ("qseqs", "cseqs", "rseqs"):
            if k in d and torch.is_tensor(d[k]) and d[k].numel() > 0:
                full[k] = torch.cat((d[k][:, 0:1].cpu(), d["shft_" + k].cpu()), 1)
        for i in range(B):
            bad = []
            for k in full:
                a, b = d[k][i, 1:].cpu(), d["shft_" + k][i, :-1].cpu()       # copies of x[t], t = 1..L-2
                both = (m[i, 1:] & m[i, :-1])
                if a.dim() == 2:
                    neq = (a != b).any(-1)
                else:
                    neq = (a.double() - b.double()).abs() > 0
                bad += [f"{k}@{int(t) + 1}" for t in torch.nonzero(neq & both).flatten().tolist()]
            vt = vf[i]
            out.append({"q": full["qseqs"][i] if "qseqs" in full else None, "c": full["cseqs"][i] if "cseqs" in full else None,
                        "r": full["rseqs"][i], "valid": set(torch.nonzero(vt).flatten().tolist()),
                        "scored": set(torch.nonzero(smf[i] & vt).flatten().tolist()) if smf is not None else None, "copy_bad": bad})
    return out


def row_expect(row, kc_level, K=None):
    """What a batch built from this row must carry: valid slots, scored slots, and q, c, r per valid slot."""
    n = eff_n(row)
    valid = set(range(n))
    scored = {t for t in range(1, n) if row.get("selectmasks", [1] * len(row["responses"]))[t] != -1}
    return valid, scored


def tensor_vs_row(tr, row, kc_level, where):
    """Every valid position of the batch row carries the row's question, KC(s) and response; valid / scored sets equal."""
    pr = []
    valid, scored = row_expect(row, kc_level)
    if tr["valid"] != valid:
        pr.append(f"{where}: valid set differs ({len(tr['valid'] ^ valid)} slots)")
    if tr["scored"] is not None and tr["scored"] != scored:
        pr.append(f"{where}: scored set differs ({len(tr['scored'] ^ scored)} slots)")
    if tr["copy_bad"]:
        pr.append(f"{where}: unshifted and shifted copies disagree at {tr['copy_bad'][:6]}")
    for t in sorted(valid & tr["valid"]):
        if int(round(float(tr["r"][t]))) != row["responses"][t]:
            pr.append(f"{where}: response at {t}"); break
    if tr["q"] is not None and "questions" in row:
        for t in sorted(valid & tr["valid"]):
            if int(tr["q"][t]) != row["questions"][t]:
                pr.append(f"{where}: question at {t}"); break
    if tr["c"] is not None:
        for t in sorted(valid & tr["valid"]):
            got = [int(x) for x in (tr["c"][t].tolist() if tr["c"].dim() == 2 else [tr["c"][t]])]
            want = [row["concepts"][t]] if kc_level else list(row["concepts"][t])
            if [x for x in got if x != -1] != [x for x in want if x != -1]:
                pr.append(f"{where}: KC at {t}"); break
    return pr


def identity_check(kind, rows, rows2, cut_by_row, nb0, nb1, ab0, ab1, kc_level, q2k, q2k_sorted, num_c):
    """plan:169 for one edit kind and round on all rows: file rows, native and adapter tensors, both states."""
    pr, n_edit = [], 0
    T = {"nat0": tensor_rows(nb0), "nat1": tensor_rows(nb1), "aud0": tensor_rows(ab0), "aud1": tensor_rows(ab1)}
    if any(len(v) != len(rows) for v in T.values()):
        return {"status": "fail", "edits": 0, "problems": [f"batch rows {[len(v) for v in T.values()]} != file rows {len(rows)}"]}
    for i, row in enumerate(rows):
        u = cut_by_row.get(i)
        if u is None:
            want = row
            if row_diff(row, rows2[i]):
                pr.append(f"row {i}: no cut, but the file row changed {row_diff(row, rows2[i])[:4]}")
        else:
            want, s0, s1, basis = derived_edit(kind, row, int(u), kc_level, q2k, q2k_sorted, num_c)
            if want is None:
                pr.append(f"row {i}: edit cells not derivable ({basis})")
                continue
            if "anomalies" in basis:
                pr.append(f"row {i}: {basis}")
            n_edit += 1
            dd = row_diff(want, rows2[i])
            if dd:
                pr.append(f"row {i} u {u}: edited file row differs from the derived edit at {dd[:6]}")
        for st, rr in (("0", row), ("1", want)):
            for path in ("nat", "aud"):
                pr += tensor_vs_row(T[path + st][i], rr, kc_level, f"row {i} {path} state {st}")
    return {"status": "untested" if n_edit == 0 else ("ok" if not pr else "fail"), "edits": n_edit, "problems": pr[:60],
            "n_problems": len(pr)}


# ===================================================================================================== last position (plan:169, 173)
def last_single_target(row, kc_level, n):
    """The last scoreable slot (t >= 1, selectmask) whose occurrence in the row is a single slot (question level: a
    single KC).  Returns t or None."""
    occ, _, _ = occ_of(row, kc_level, n)
    if occ is None:
        return None
    g = occurrences(occ)
    sm = row.get("selectmasks", [1] * len(row["responses"]))
    for t in range(n - 1, 0, -1):
        if sm[t] == -1:
            continue
        if kc_level and len(g[occ[t][0]]) == 1:
            return t
        if not kc_level and len(kc_list(row, t, False)) == 1:
            return t
    return None


def classify_boundary(row, t, n, kc_level, L_full, preseg=None, nextseg=None, seg_index=None):
    """plan:173: complete_single / fragment / boundary_unknown for the single-slot occurrence at t, with the evidence."""
    if not kc_level:
        return "complete_single", "question-level slot: one attempt, cannot be cut by the 200-slot segmentation; one KC"
    if "is_repeat" not in row:
        return "boundary_unknown", "no is_repeat column"
    if row["is_repeat"][t] == 1:
        return "fragment", "the slot continues an earlier slot (is_repeat 1)"
    if t + 1 < n:
        return "complete_single", "next slot of the row starts a new occurrence (is_repeat 0)"
    if n < L_full:
        if nextseg is not None:
            return "boundary_unknown", "padded row but the learner has a later segment"
        return "complete_single", "padded row: the learner's sequence ends in this row (no later segment in the file)"
    # full row, last slot: the segmentation may have cut an occurrence
    if preseg is not None and seg_index is not None and "is_repeat" in preseg:
        full = preseg
        lo = seg_index * L_full
        same = all(full[f][lo:lo + n] == row[f][:n] for f in ("questions", "concepts", "responses", "is_repeat") if f in full and f in row)
        if same and len(full["responses"]) >= lo + n:
            idx = lo + n - 1
            if idx + 1 >= len(full["responses"]):
                return "complete_single", "pre-segmentation sequence ends at this slot"
            if full["is_repeat"][idx + 1] == 1:
                return "fragment", "pre-segmentation sequence: the next slot (in the learner's next segment or dropped tail) has is_repeat 1"
            return "complete_single", "pre-segmentation sequence: the next slot starts a new occurrence (is_repeat 0)"
    if nextseg is not None and "is_repeat" in nextseg:
        if nextseg["is_repeat"][0] == 1:
            if "questions" in row and nextseg["questions"][0] != row["questions"][t]:
                return "boundary_unknown", "next segment starts with is_repeat 1 under another question"
            return "fragment", "the learner's next segment starts with is_repeat 1 (same occurrence)"
        return "complete_single", "the learner's next segment starts a new occurrence (is_repeat 0)"
    return "boundary_unknown", "full row with no pre-segmentation evidence and no later segment (pyKT drops tails shorter than 3)"


def lastpos_select_v1(rows, kc_level, L_full, ctx):
    """Version 1's selector (the last scoreable single-slot position, with a fallback to earlier slots).  Kept only to
    report the earlier qualifying slot apart (plan:185: '较早的合格槽另报') and for fixture V3 / V10's contrast."""
    out = []
    for i, row in enumerate(rows):
        n = eff_n(row)
        rt = "full" if n >= L_full else "padded"
        t = last_single_target(row, kc_level, n)
        if t is None:
            out.append({"row": i, "row_type": rt, "t": None, "class": "no_target", "evidence": "no scoreable single-slot occurrence"})
            continue
        pre, nxt, k = ctx.boundary_evidence(i) if ctx is not None else (None, None, None)
        cls, ev = classify_boundary(row, t, n, kc_level, L_full, pre, nxt, k)
        out.append({"row": i, "row_type": rt, "t": t, "n": n, "at_last_valid": t == n - 1, "class": cls, "evidence": ev})
    return out


def occ_slots(row, t, kc_level, n):
    """The slots of the occurrence that contains t (is_repeat only; question level: t alone)."""
    occ, _, _ = occ_of(row, kc_level, n)
    if occ is None:
        return None
    return occurrences(occ)[occ[t][0]]


def kc_distinct(row, slots, kc_level):
    """Distinct non-padding KCs of an occurrence: KC level, one KC per slot; question level, the KC vector of the slot."""
    if kc_level:
        return len({row["concepts"][t] for t in slots if row["concepts"][t] != -1})
    return len({x for t in slots for x in kc_list(row, t, False)})


def lastpos_select(rows, kc_level, L_full, ctx, scored=None):
    """plan:185 (round-23 correction 1): per row the end t_end = the last non-padding event, fixed first; then its
    scoring, the slots the (b) edit at t_end flips and their masks, the occurrence and its distinct KC count, and the
    class.  Only 'complete_single' is a target; there is no fallback.  scored: per row the set of positions the native
    path scores (None: the file's selectmasks are used)."""
    out = []
    for i, row in enumerate(rows):
        n = eff_n(row)
        rt = "full" if n >= L_full else "padded"
        sm = row.get("selectmasks", [1] * len(row["responses"]))
        t_end = n - 1
        last_sc = max((t for t in range(1, n) if sm[t] != -1 and (scored is None or t in scored[i])), default=None)
        e = {"row": i, "row_type": rt, "n": n, "t_end": t_end, "last_scoreable": last_sc, "t": None}
        old = lastpos_select_v1([row], kc_level, L_full, None)[0]
        if t_end < 1:
            out.append(dict(e, **{"class": "no_target", "evidence": "no non-padding event after position 0",
                                  "earlier_single_slot (reported apart, not edited)": None}))
            continue
        slots = occ_slots(row, t_end, kc_level, n)
        if slots is None:
            out.append(dict(e, **{"class": "boundary_unknown", "evidence": "occurrences not derivable (no is_repeat)",
                                  "earlier_single_slot (reported apart, not edited)": None}))
            continue
        flips = [t for t in slots if row["responses"][t] in (0, 1)]
        nk = kc_distinct(row, slots, kc_level)
        e.update({"occurrence_slots": [min(slots), max(slots)], "occurrence_key": [str(row.get("uid")), int(row.get("_uid_row", 0)), min(slots),
                                                                                    (row["questions"][min(slots)] if "questions" in row else None)],
                  "occurrence_distinct_kcs": nk, "flipped": flips, "flipped_selectmasks": [sm[t] for t in flips],
                  "end_scored": sm[t_end] != -1 and (scored is None or t_end in scored[i]), "end_flipped": t_end in flips})
        earlier = None if old["t"] in (None, t_end) else {"t": old["t"], "class": old["class"]}
        e["earlier_single_slot (reported apart, not edited)"] = earlier
        if not e["end_scored"]:
            out.append(dict(e, **{"class": "end_not_scored", "evidence": "the row's last non-padding event is not scored"}))
            continue
        if not e["end_flipped"]:
            out.append(dict(e, **{"class": "end_not_flipped", "evidence": "the (b) edit does not flip the row's last event"}))
            continue
        if len(slots) > 1 or nk != 1:
            out.append(dict(e, **{"class": "multi_kc", "evidence": f"the last event belongs to an occurrence of {len(slots)} slot(s) and {nk} distinct KC(s)"}))
            continue
        pre, nxt, k = ctx.boundary_evidence(i) if ctx is not None else (None, None, None)
        cls, ev = classify_boundary(row, t_end, n, kc_level, L_full, pre, nxt, k)
        out.append(dict(e, **{"t": t_end, "at_last_valid": True, "class": cls, "evidence": ev}))
    return out


def lastpos_aggregate(sel, deltas, witnesses, ident_status):
    """Per row type the record natv_eval reads; only complete_single targets at the row's end are measured."""
    res = {}
    for rt in ("full", "padded"):
        S = [s for s in sel if s["row_type"] == rt]
        cls = {}
        for s in S:
            cls[s["class"]] = cls.get(s["class"], 0) + 1
        meas = [s for s in S if s["class"] == "complete_single" and s["row"] in deltas and s.get("t") == s.get("t_end")]
        if meas:
            cov = "complete_single"
        else:
            cov = next((c for c in ("multi_kc", "fragment", "boundary_unknown", "end_not_scored", "end_not_flipped") if cls.get(c)), "no_target")
        dn = [deltas[s["row"]]["dp_native"] for s in meas]
        inc = sum(int(deltas[s["row"]]["inconsistent"]) for s in meas)
        wit = sum(1 for s in meas if s["row"] in witnesses)
        mx = max((abs(x) for x in dn), default=None) if all(isinstance(x, float) and math.isfinite(x) for x in dn) else float("nan")
        res[rt] = {"coverage": cov, "targets": len(meas), "inconsistent": inc, "max_abs_native": mx, "n_witness": wit,
                   "rows": len(S), "classes": cls, "at_last_valid": len(meas), "edit_identity": ident_status, "selection": "row_end",
                   "earlier_single_slots_reported_apart": sum(1 for s in S if s.get("earlier_single_slot (reported apart, not edited)"))}
    return res


# ===================================================================================================== first slot of multi-KC (b) (plan:186)
def item_complete(row, s0, s1, n, kc_level, L_full, ctx_ev):
    """Is the occurrence s0..s1 complete inside the row?  Start: s0 > 0, or slot 0 does not continue an earlier slot.
    End: s1 < n - 1, or the boundary evidence of classify_boundary says the next event starts a new occurrence."""
    if s0 == 0 and "is_repeat" in row and row["is_repeat"][0] == 1:
        return False, "slot 0 continues an occurrence of the learner's previous segment"
    if s1 < n - 1:
        return True, "the next slot of the row starts a new occurrence"
    pre, nxt, k = ctx_ev if ctx_ev is not None else (None, None, None)
    probe = copy.deepcopy(row)
    if "is_repeat" in probe:
        probe["is_repeat"][s1] = 0                       # classify the end only (the slots before s1 are the occurrence)
    cls, ev = classify_boundary(probe, s1, n, kc_level, L_full, pre, nxt, k)
    return (True if cls == "complete_single" else (False if cls == "fragment" else None)), ev


def firstslot_classify(it):
    """One item of plan:186: it carries first_scored, complete, dp_own {t: dp}, dp_own_replay {t: dp} or None,
    dp_batch {t: dp}.  The class decides how the reader's decision table (plan:187) uses the item."""
    s0 = it["s0"]
    if not it["first_scored"]:
        return "unverified_first_unscored"
    if it["complete"] is not True:
        return "unverified_incomplete"
    own, rep = it["dp_own"], it.get("dp_own_replay") or {}
    big = lambda d, t: d.get(t) is not None and math.isfinite(d[t]) and abs(d[t]) >= TOL
    nonfinite = [t for t, v in own.items() if v is None or not math.isfinite(v)]
    if nonfinite:
        return "unverified_incomplete"
    if big(own, s0):
        return "first_slot_witness" if big(rep, s0) else "first_slot_unreplayed"
    later = [t for t in own if t != s0 and big(own, t)]
    if later:
        return "later_only" if all(big(rep, t) for t in later) else "later_unreplayed"
    if any(big(it["dp_batch"], t) for t in it["dp_batch"]):
        return "batch_only"
    return "no_response"


def firstslot_aggregate(items):
    """Per condition: denominators and the three parts of the decision table that come from the multi-KC items."""
    by = {}
    for it in items:
        by[it["class"]] = by.get(it["class"], 0) + 1

    def mx(sel, field, which):
        best, pos = 0.0, None
        for it in items:
            if it["class"] not in sel:
                continue
            for t, v in it[field].items():
                if v is None or not math.isfinite(v):
                    return float("nan"), [it["round"], it["row"], t]
                if which(it, t) and abs(v) > best:
                    best, pos = abs(v), [it["round"], it["row"], t]
        return best, pos
    first_cls = ("first_slot_witness", "first_slot_unreplayed", "later_only", "later_unreplayed", "no_response", "batch_only")
    fmax, fpos = mx(first_cls, "dp_own", lambda it, t: t == it["s0"])
    lmax, lpos = mx(("later_only",), "dp_own", lambda it, t: t != it["s0"])
    umax, upos = mx(("later_unreplayed", "batch_only", "unverified_first_unscored", "unverified_incomplete"), "dp_batch", lambda it, t: True)
    u2, p2 = mx(("later_unreplayed",), "dp_own", lambda it, t: True)
    if u2 > umax:
        umax, upos = u2, p2
    attributable = sum(by.get(c, 0) for c in first_cls)
    return {"items": len(items), "by_class": by, "attributable_first_slots": attributable,
            "unverified": len(items) - attributable,
            "first_slot": {"max_abs_own": fmax, "position": fpos, "n_witness": by.get("first_slot_witness", 0),
                           "n_unreplayed": by.get("first_slot_unreplayed", 0)},
            "later_only": {"max_abs_own": lmax, "position": lpos, "n_witness": by.get("later_only", 0)},
            "unclassified": {"max_abs": umax, "position": upos,
                             "n": sum(by.get(c, 0) for c in ("later_unreplayed", "batch_only", "unverified_first_unscored", "unverified_incomplete"))}}


# ===================================================================================================== comparisons
def scored_keys(nat_row, aud_tr):
    """Keys scored on both paths: native save positions and the adapter batch's scored set."""
    return set(nat_row) & (aud_tr["scored"] if aud_tr["scored"] is not None else set(nat_row))


def binding_update(acc, nat, aud, aud_batches, state):
    """plan:172: per state, native vs reconstructed probability on the same scored keys."""
    TR = tensor_rows(aud_batches)
    mx, nk, mism = 0.0, 0, 0
    for i, (nr, ar) in enumerate(zip(nat, aud)):
        ks_a = TR[i]["scored"] if TR[i]["scored"] is not None else set(nr)
        if set(nr) != (ks_a & set(ar)):
            mism += 1
        for t in set(nr) & ks_a & set(ar):
            d = abs(nr[t] - ar[t])
            mx = max(mx, d) if math.isfinite(d) else float("nan")
            nk += 1
    acc["states"] += 1
    acc["keys"] += nk
    acc["key_set_mismatch_rows"] += mism
    acc["max_abs_state_diff"] = mx if not math.isfinite(acc["max_abs_state_diff"]) or not math.isfinite(mx) else max(acc["max_abs_state_diff"], mx)
    if mx > TOL or not math.isfinite(mx):
        acc["states_over_tol"].append(state)


def binding_new():
    return {"states": 0, "keys": 0, "key_set_mismatch_rows": 0, "max_abs_state_diff": 0.0, "states_over_tol": []}


def binding_status(acc):
    ok = acc["states"] > 0 and acc["keys"] > 0 and acc["key_set_mismatch_rows"] == 0 and math.isfinite(acc["max_abs_state_diff"]) \
        and acc["max_abs_state_diff"] <= TOL
    return dict(acc, status="ok" if ok else "fail", states_over_tol=acc["states_over_tol"][:20])


def start_state_check(snap, paths, inputs, states, keys):
    """plan:180-181.  paths: name -> score(model, inputs) -> per row {t: p}; inputs: path -> state -> input object;
    states[0] is the fact; keys: per row the scored keys to compare (common to both paths).  Fresh: every call on a deep
    copy of snap and of the input; shared: one copy of snap and one copy of the inputs per order."""
    fact, edits = states[0], list(states[1:])
    orders = {"A": [fact] + edits, "B": edits[::-1] + [fact]}
    got = {}
    for pn, score in paths.items():
        for on, seq in orders.items():
            fr, sh = {}, {}
            for st in seq:
                fr[st] = score(copy.deepcopy(snap), copy.deepcopy(inputs[pn][st]))
            m = copy.deepcopy(snap)
            inp = copy.deepcopy(inputs[pn])
            for st in seq:
                sh[st] = score(m, inp[st])
            got[(pn, on, "fresh")], got[(pn, on, "shared")] = fr, sh
    pn0, pn1 = list(paths)
    out = {"max_two_path_prob_diff": 0.0, "max_two_path_dp_diff": 0.0, "class_mismatch": 0, "max_order_diff": 0.0,
           "max_shared_vs_fresh": 0.0, "keys_compared": 0, "missing_keys": 0, "states": list(states)}

    def upd(f, v):
        out[f] = float("nan") if (not math.isfinite(v) or not math.isfinite(out[f])) else max(out[f], v)
    for on in orders:
        A, Bp = got[(pn0, on, "fresh")], got[(pn1, on, "fresh")]
        for st in states:
            for i, ks in enumerate(keys[st]):
                for t in ks:
                    vals = [A[st][i].get(t), Bp[st][i].get(t), A[fact][i].get(t), Bp[fact][i].get(t)]
                    if any(v is None for v in vals):
                        out["missing_keys"] += 1
                        continue
                    out["keys_compared"] += 1
                    upd("max_two_path_prob_diff", abs(vals[0] - vals[1]))
                    if st != fact:
                        dA, dB = vals[0] - vals[2], vals[1] - vals[3]
                        upd("max_two_path_dp_diff", abs(dA - dB))
                        out["class_mismatch"] += int((abs(dA) >= TOL) != (abs(dB) >= TOL))
    for pn in paths:
        for st in states:
            for i, ks in enumerate(keys[st]):
                for t in ks:
                    fa, fb = got[(pn, "A", "fresh")][st][i].get(t), got[(pn, "B", "fresh")][st][i].get(t)
                    sa, sb = got[(pn, "A", "shared")][st][i].get(t), got[(pn, "B", "shared")][st][i].get(t)
                    if None in (fa, fb, sa, sb):
                        out["missing_keys"] += 1
                        continue
                    upd("max_order_diff", abs(fa - fb))
                    upd("max_shared_vs_fresh", max(abs(sa - fa), abs(sb - fb)))
                    if st != fact:
                        f0a, f0b = got[(pn, "A", "fresh")][fact][i].get(t), got[(pn, "B", "fresh")][fact][i].get(t)
                        if f0a is not None and f0b is not None:
                            out["class_mismatch"] += int((abs(fa - f0a) >= TOL) != (abs(fb - f0b) >= TOL))
    fresh_ok = (out["keys_compared"] > 0 and out["missing_keys"] == 0 and out["class_mismatch"] == 0
                and all(math.isfinite(out[f]) and out[f] <= TOL for f in ("max_two_path_prob_diff", "max_two_path_dp_diff", "max_order_diff")))
    shared_ok = math.isfinite(out["max_shared_vs_fresh"]) and out["max_shared_vs_fresh"] <= TOL
    out.update(fresh_orders_ok=bool(fresh_ok), shared_equals_fresh=bool(shared_ok), status="ok" if (fresh_ok and shared_ok) else "fail")
    out["_scores"] = got
    return out


def common_keys(nat_rows, aud_batches):
    TR = tensor_rows(aud_batches)
    return [set(nr) & (TR[i]["scored"] if TR[i]["scored"] is not None else set(nr)) for i, nr in enumerate(nat_rows)]


# ===================================================================================================== one condition on pyKT
class Ctx:
    """Data-side context of one (dataset, loader): file rows, independent question map, boundary evidence."""

    def __init__(self, R, loader, rows):
        import pandas as pd
        self.R, self.loader, self.rows = R, loader, rows
        self.que = R.is_que(loader)
        self.kc_level = not self.que
        key = ("natv_ctx", loader)
        if key not in R.cache:
            f = R.file_of(loader, "val")
            df = pd.read_csv(f)
            occ = df.groupby("uid").cumcount().to_numpy()
            cnt = df.groupby("uid")["uid"].transform("count").to_numpy()
            allrows = [KD.parse_row(rec, self.que) for rec in df.to_dict("records")]
            q2k = q2k_independent(allrows, self.kc_level)
            pre, pre_note = {}, "not used (question-level file)"
            if self.kc_level:
                pf = Path(R.dc["dpath"]) / str(R.dc.get("train_valid_original_file", "train_valid.csv"))
                if pf.exists():
                    pdf = pd.read_csv(pf)
                    want = set(str(r["uid"]) for r in rows)
                    for rec in pdf.to_dict("records"):
                        if str(rec["uid"]) in want:
                            pre[str(rec["uid"])] = KD.parse_row(rec, False)
                    pre_note = f"{pf.name} (md5 {md5_raw(pf)})"
                else:
                    pre_note = f"{pf.name} absent"
            by_uid_seg = {}
            for idx in range(len(df)):
                by_uid_seg[(str(df["uid"].iloc[idx]), int(occ[idx]))] = idx
            R.cache[key] = dict(allrows=allrows, occ=occ, cnt=cnt, q2k=q2k, pre=pre, pre_note=pre_note, by_uid_seg=by_uid_seg)
        c = R.cache[key]
        self.q2k = c["q2k"]
        self.q2k_sorted = {}
        for q, k in sorted((self.q2k or {}).items()):
            self.q2k_sorted.setdefault(len(k), []).append(q)
        self.c = c

    def boundary_evidence(self, i):
        r = self.rows[i]
        uid, k = str(r["uid"]), int(r["_uid_row"])
        nxt_idx = self.c["by_uid_seg"].get((uid, k + 1))
        nxt = self.c["allrows"][nxt_idx] if nxt_idx is not None else None
        return self.c["pre"].get(uid), nxt, k


def adapter_scorer(R, mn, base):
    noq = "questions" not in R.dc["input_type"]

    def score(model, batches):
        out = []
        with torch.no_grad(), KD.NSX["variant_patch"](mn):
            for b in batches:
                torch.manual_seed(1234)
                np.random.seed(1234)
                y = KD.NSX["predict_keenkt"](model, b, noq) if mn.startswith("keenkt_") else KD.NSX["predict"](model, base, b)
                out += KD.score_map(y)
        return out
    return score


def native_scorer(R, mn, base, tag):
    def score(model, batches):
        with torch.no_grad():
            return R.native_scores(model, base, mn, batches, tag)[0]
    return score


def bsingle_update(BS, FS, R, model, base, mn, loader, cols, rows, rows2, specs, nat0, nat1, rec, tag, k_round, kc, ctx):
    """plan:186-187 on one round's J2 (b) edit: single-slot targets (max, position, replayable witnesses) and, for every
    target in an occurrence of two or more slots, the item of plan:186 with an own-only flip of that row (peers fixed)."""
    rep1 = None
    for row_, sp_, _L in specs:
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
                rep1 = R.native_scores(model, base, mn, R.native_from_rows(loader, rows2, cols, tag + "_srep"), tag + "_srep")[0]
            rp = rep1[row_].get(t_)
            if rp is not None and abs(rp - nat0[row_][t_]) >= TOL:
                BS["n_witness"] += 1
            else:
                BS["n_unreplayed"] += 1
    rm = rec["max_abs_native"]
    BS["raw_max_all_targets"] = max(BS["raw_max_all_targets"], rm) if (math.isfinite(rm) and math.isfinite(BS["raw_max_all_targets"])) else float("nan")
    for row_, sp_, _L in specs:
        if not sp_.get("multi"):
            continue
        s0, s1, n_ = sp_["s0"], sp_["s1"], sp_["n"]
        it = {"round": k_round, "row": row_, "u": sp_["u"], "s0": s0, "s1": s1, "row_type": "full" if n_ >= R.L_full else "padded",
              "first_scored": bool(s0 >= 1 and s0 in nat0[row_]),
              "dp_batch": {t: nat1[row_][t] - nat0[row_][t] for t in range(s0, s1 + 1) if t in nat0[row_] and t in nat1[row_]}}
        comp, ev = item_complete(rows[row_], s0, s1, n_, kc, R.L_full, ctx.boundary_evidence(row_))
        it["complete"], it["complete_evidence"] = comp, ev
        own, rp = {}, None
        if it["first_scored"] and comp is True:
            rows_o = list(rows)
            rows_o[row_] = rows2[row_]                       # this learner's answer and all its copies; peers unchanged
            tg = f"{tag}_own{row_}"
            nat_o = R.native_scores(model, base, mn, R.native_from_rows(loader, rows_o, cols, tg), tg)[0]
            own = {t: (nat_o[row_][t] - nat0[row_][t]) if t in nat_o[row_] else None for t in range(s0, s1 + 1) if t in nat0[row_]}
            if any(v is not None and math.isfinite(v) and abs(v) >= TOL for v in own.values()):
                nat_r = R.native_scores(model, base, mn, R.native_from_rows(loader, rows_o, cols, tg + "_rep"), tg + "_rep")[0]
                rp = {t: (nat_r[row_][t] - nat0[row_][t]) if t in nat_r[row_] else None for t in own}
        it["dp_own"], it["dp_own_replay"] = own, rp
        it["class"] = firstslot_classify(it)
        FS.append(it)


def natv_condition(R, mn, seed, rr, M):
    model, loader, names, P, base = M
    snap = copy.deepcopy(model)                       # the pre-batch state: taken before the network's first forward
    vb = R.val_batches(loader)
    n_rows = sum(b["masks"].shape[0] for b in vb)
    rows, cols, _, fmd5 = R.file_rows(loader, "val", n_rows)
    ctx = Ctx(R, loader, rows)
    kc = ctx.kc_level
    tag0 = f"natv_{mn}_{KD.ckey(seed, rr)}"
    trunc = KD.NSX["truncate"]
    zero = lambda b: torch.zeros((b["masks"].shape[0], b["masks"].shape[1] + 1), dtype=torch.bool, device=b["masks"].device)
    bases = [trunc(b, zero(b)) for b in vb]
    nb0 = R.native_from_rows(loader, rows, cols, tag0 + "_base")
    nat0 = R.native_scores(model, base, mn, nb0, tag0 + "_n0")[0]
    aud_score = adapter_scorer(R, mn, base)
    nat_score = native_scorer(R, mn, base, tag0 + "_ss")
    aud0 = aud_score(model, bases)
    out = {"rerandomized_params": names, "file_md5": fmd5, "loader": loader, "kc_level": kc,
           "occurrence_basis": "is_repeat (answers not used)" if kc else "question-level: one slot per attempt",
           "pre_segmentation": ctx.c["pre_note"]}
    bind = binding_new()
    binding_update(bind, nat0, aud0, bases, "null")
    ident0 = identity_check("null", rows, rows, {}, nb0, nb0, bases, bases, kc, ctx.q2k, ctx.q2k_sorted, int(R.dc["num_c"]))
    rng = np.random.default_rng(2000 + seed)                       # the J2 cut stream (1EA-3)
    cuts_by_batch = [KD.draw_cuts(KD.lens_of(b), rng, R.A.n_cuts) for b in vb]
    ident = {k: {"edits": 0, "problems": [], "n_problems": 0, "status": "untested"} for k in "abde"}
    j2cmp = {k: {"targets": 0, "inconsistent": 0, "max_abs_native": 0.0, "max_abs_audit": 0.0, "max_abs_diff": 0.0} for k in "abde"}
    ss_in = {"nat": {"fact": nb0}, "aud": {"fact": bases}}
    natS = {"fact": nat0}
    BS = {"targets": 0, "lost": 0, "max_abs_native": 0.0, "position": None, "n_over_tol": 0, "n_witness": 0, "n_unreplayed": 0,
          "raw_max_all_targets": 0.0}
    FS = []
    for k_round in range(R.A.n_cuts):
        for kind in "abde":
            specs, rows2, per_batch, cut_by_row, off = [], [copy.deepcopy(r) for r in rows], [], {}, 0
            for bi, b in enumerate(vb):
                n = b["masks"].shape[0]
                u = cuts_by_batch[bi][k_round]
                bs = []
                for j in np.flatnonzero(u >= 0):
                    sp = KD.make_edit(kind, rows[off + j], int(u[j]), kc, R.file_rows(loader, "val", n_rows)[2], R.dc["num_c"])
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
            ic = identity_check(kind, rows, rows2, cut_by_row, nb0, nb1, bases, ab1, kc, ctx.q2k, ctx.q2k_sorted, int(R.dc["num_c"]))
            I = ident[kind]
            I["edits"] += ic["edits"]
            I["n_problems"] += ic["n_problems"]
            I["problems"] += [f"round {k_round}: {p}" for p in ic["problems"]][:max(0, 40 - len(I["problems"]))]
            binding_update(bind, nat1, aud1, ab1, f"{kind}{k_round}")
            key0 = sum((KD.keys_of(b) for b in nb0), [])
            rec = KD.compare_edit(specs, nat0, nat1, aud0, aud1, key0, key1, kind)
            C = j2cmp[kind]
            C["targets"] += rec["targets"]
            C["inconsistent"] += rec["inconsistent"]
            for f in ("max_abs_native", "max_abs_audit", "max_abs_diff"):
                C[f] = max(C[f], rec[f]) if math.isfinite(rec[f]) and math.isfinite(C[f]) else float("nan")
            if kind == "b":
                bsingle_update(BS, FS, R, model, base, mn, loader, cols, rows, rows2, specs, nat0, nat1, rec, tag, k_round, kc, ctx)
            if k_round == 0:
                ss_in["nat"][kind], ss_in["aud"][kind], natS[kind] = nb1, ab1, nat1
    for kind in "abde":
        I = ident[kind]
        I["status"] = "untested" if I["edits"] == 0 else ("ok" if I["n_problems"] == 0 else "fail")
    # ---- last scoreable single-KC position of full and padded rows (plan:169, 173)
    sel = lastpos_select(rows, kc, R.L_full, ctx, scored=[set(x) for x in nat0])
    rows_l, cut_l, cells = [copy.deepcopy(r) for r in rows], {}, []
    for s in sel:
        if s["t"] is not None:
            sp = KD.make_edit("b", rows[s["row"]], s["t"], kc, R.file_rows(loader, "val", n_rows)[2], R.dc["num_c"])
            rows_l[s["row"]] = KD.apply_row(rows[s["row"]], sp, kc)
            cut_l[s["row"]] = s["t"]
            cells.append((s["row"], s["t"]))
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
        icl = identity_check("b_last", rows, rows_l, cut_l, nb0, nbl, bases, abl, kc, ctx.q2k, ctx.q2k_sorted, int(R.dc["num_c"]))
        binding_update(bind, natl, audl, abl, "b_last")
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
    out["lastpos_b"] = lastpos_aggregate(sel, deltas, witnesses, lp_ident)
    out["lastpos_targets"] = [dict(s, **({k: v for k, v in deltas.get(s["row"], {}).items() if k != "t"})) for s in sel]
    out["edit_identity"] = {k: ident[k]["status"] for k in "abde"}
    out["edit_identity_detail"] = {"null_state": {"status": ident0["status"] if ident0["n_problems"] else "ok", "problems": ident0["problems"][:20]},
                                   **{k: {f: ident[k].get(f) for f in ("edits", "n_problems", "problems", "lastpos_identity")} for k in "abde"}}
    if ident0["n_problems"]:
        for k in "abde":
            out["edit_identity"][k] = "fail"
    out["state_binding"] = binding_status(bind)
    out["j2_recompute_descriptive"] = j2cmp
    out["b_single"] = BS
    out["firstslot_b"] = firstslot_aggregate(FS)
    out["firstslot_items"] = [dict(it, dp_own={str(t): v for t, v in it["dp_own"].items()},
                                   dp_own_replay=({str(t): v for t, v in it["dp_own_replay"].items()} if it.get("dp_own_replay") else None),
                                   dp_batch={str(t): v for t, v in it["dp_batch"].items()}) for it in FS]
    # ---- start state (plan:180-181): round-0 inputs, fresh copies in two orders, and shared copies
    states = ["fact"] + [k for k in ("a", "b", "d", "e", "b_last") if k in ss_in["nat"]]
    ck0 = common_keys(nat0, bases)
    keys = {st: [a & b for a, b in zip(ck0, common_keys(natS[st], ss_in["aud"][st]))] for st in states}
    try:
        ss = start_state_check(snap, {"nat": nat_score, "aud": aud_score}, ss_in, states, keys)
        ss.pop("_scores", None)
    except Exception as e:                                   # e.g. a network that cannot be deep-copied
        ss = {"status": "untested", "error": f"{type(e).__name__}: {str(e)[:200]}"}
    ss.update(rounds_checked=[0], rounds_total=int(R.A.n_cuts), lastpos="b_last" in states)      # plan:188: what was checked
    out["start_state"] = ss
    del snap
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
    meta = {"script": "kt19d_natv2.py", "kt19d_natv2_md5": md5_raw(__file__), "kt19d_validate_md5": KT19D_MD5, "frozen_md5": md5s,
            "reused_kt19c": R.fz.sha(), "reused_kt16d": R.fz16.sha(), "dataset": A.dataset, "models": models, "part": "natv2",
            "conditions": ["init0", "init0_rerand"], "args": {k: v for k, v in vars(A).items()}, "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "start": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    res = {"_meta": meta}
    outf = R.out / f"{A.label}_natv2_init0.json"
    say(f"kt19d_natv2: {A.dataset}, {len(models)} models")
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
                    say(f"kt19d_natv2 {mn} {key}: same network as init0 (reused)")
                    del M
                    continue
                runs[key] = natv_condition(R, mn, seed, rr, M)
                say(f"kt19d_natv2 {mn} {key}: ok")
                del M
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                runs[key] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-2000:]}
                say(f"kt19d_natv2 {mn} {key}: ERROR {type(e).__name__}")
        res[mn] = {"runs": runs, "seconds": round(time.time() - t0, 1)}
        res["_meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        KD.jdump(res, outf)
        say(f"== kt19d_natv2 {mn}: {len(runs)} conditions, errors {sum(1 for r in runs.values() if 'error' in r)}")
    say(f"KT19D_NATV2_DONE {A.label} -> {outf.name}")
    try:
        for p in R.tmp.iterdir():
            p.unlink()
        R.tmp.rmdir()
    except OSError:
        pass


# ===================================================================================================== fixtures V1-V9
def mk_row(uid, occs, L, uid_row=0):
    """occs: list of (question, [KCs], response); KC-level expansion with is_repeat 0 then 1 for sibling KCs."""
    q, c, r, rep = [], [], [], []
    for qq, kcs, rr in occs:
        for j, k in enumerate(kcs):
            q.append(qq); c.append(k); r.append(rr); rep.append(0 if j == 0 else 1)
    n = len(q)
    pad = L - n
    return {"uid": uid, "_uid_row": uid_row, "questions": q + [-1] * pad, "concepts": c + [-1] * pad, "responses": r + [-1] * pad,
            "selectmasks": [1] * n + [-1] * pad, "is_repeat": rep + [-1] * pad}


def enc(rows):
    return KD.encode_rows(rows, ["questions", "concepts"], False)


def base_of(d):
    return KD.NSX["truncate"](d, torch.zeros((d["masks"].shape[0], d["masks"].shape[1] + 1), dtype=torch.bool))


class FxModel:
    """A formula 'network' p(t) for full positions; called on a batch, returns predictions in shifted coordinates."""

    def __init__(self, f, cache=False):
        self.f, self.cache_on, self.cache = f, cache, {}

    def __call__(self, d):
        q = KD.fullseq(d, "qseqs").double()
        c = KD.fullseq(d, "cseqs").double()
        r = KD.fullseq(d, "rseqs").double()
        if self.cache_on:                                  # caches the first current answer read per (row, position)
            rc = r.clone()
            for b in range(r.shape[0]):
                for t in range(r.shape[1]):
                    rc[b, t] = self.cache.setdefault((b, t), float(r[b, t]))
            r_cur = rc
        else:
            r_cur = r
        return self.f(q, c, r, r_cur)[:, 1:]


def fx_nat(model, rows_or_batches):
    """Native stand-in: the formula on pyKT's encoding of the file rows, read at the scored positions."""
    bs = rows_or_batches if isinstance(rows_or_batches, list) and rows_or_batches and isinstance(rows_or_batches[0], dict) and "masks" in rows_or_batches[0] else [enc(rows_or_batches)]
    out = []
    for d in bs:
        y = model(d).detach().double()
        sm = d["smasks"].bool()
        for i in range(y.shape[0]):
            out.append({int(t) + 1: float(y[i, t]) for t in torch.nonzero(sm[i]).flatten().tolist()})
    return out


def fx_aud(model, batches):
    out = []
    for d in batches:
        out += KD.score_map(model(d))
    return out


class FxCtx:
    def __init__(self, rows, pre=None, nxt=None):
        self.rows, self.pre, self.nxt = rows, pre or {}, nxt or {}

    def boundary_evidence(self, i):
        r = self.rows[i]
        return self.pre.get(r["uid"]), self.nxt.get(i), r.get("_uid_row", 0)


def fx_lastpos(model, rows, ctx, L, kc=True, model_aud=None):
    """The last-position (b) of natv_condition on formula models (native = re-encoded rows; adapter = kt19c flip on the
    kt19c-rebuilt batch)."""
    model_aud = model_aud or model
    sel = lastpos_select(rows, kc, L, ctx)
    d0 = enc(rows)
    b0 = base_of(d0)
    nat0, aud0 = fx_nat(model, rows), fx_aud(model_aud, [b0])
    rows_l, cut_l, cells = [copy.deepcopy(r) for r in rows], {}, []
    for s in sel:
        if s["t"] is not None:
            sp = KD.make_edit("b", rows[s["row"]], s["t"], kc, None, 10)
            rows_l[s["row"]] = KD.apply_row(rows[s["row"]], sp, kc)
            cut_l[s["row"]] = s["t"]
            cells.append((s["row"], s["t"]))
    mf = torch.zeros((len(rows), L), dtype=torch.bool)
    for r_, t_ in cells:
        mf[r_, t_] = True
    bl = KD.NSX["flip"](b0, mf)
    natl, audl = fx_nat(model, rows_l), fx_aud(model_aud, [bl])
    q2k = q2k_independent(rows, kc)
    qs = {}
    for q, k in sorted(q2k.items()):
        qs.setdefault(len(k), []).append(q)
    icl = identity_check("b_last", rows, rows_l, cut_l, [d0], [enc(rows_l)], [b0], [bl], kc, q2k, qs, 10)
    deltas, wit = {}, {}
    for r_, t_ in cells:
        dn, da = natl[r_][t_] - nat0[r_][t_], audl[r_][t_] - aud0[r_][t_]
        deltas[r_] = {"t": t_, "dp_native": dn, "dp_audit": da, "inconsistent": not (abs(dn - da) <= TOL) or ((abs(dn) >= TOL) != (abs(da) >= TOL))}
        rep = fx_nat(model, rows_l)[r_][t_] - nat0[r_][t_]
        if abs(dn) >= TOL and abs(rep) >= TOL:
            wit[r_] = deltas[r_]
    return lastpos_aggregate(sel, deltas, wit, icl["status"]), sel, deltas


def natv_ok(rec):
    """The last-position part of the rule p2_stats3e_v3's natv_eval applies to one condition record (fixtures only):
    selection at the row end (plan:185), complete single-KC target in both strata, consistent, below 1e-6, no witness."""
    pr = [k for k in "abde" if rec["edit_identity"].get(k) != "ok"]
    for rt in ("full", "padded"):
        L_ = rec["lastpos_b"].get(rt) or {}
        if L_.get("selection") != "row_end" or L_.get("coverage") != "complete_single" or not L_.get("targets") or L_.get("inconsistent") \
                or L_.get("n_witness") or L_.get("max_abs_native") is None or L_["max_abs_native"] >= TOL:
            pr.append(rt)
    return not pr


def decision_mirror(BS, FA, lp_ok=True):
    """The plan:187 decision on the (b) parts a J2V record supplies (fixtures only; the reader's nnat_decision is the rule):
    counts iff the qualified parts (single-slot targets, attributable first slots) are all < 1e-6 and nothing over the
    threshold is unclassified; later-slot-only responses are disclosed and do not exclude."""
    q = max(BS["max_abs_native"], FA["first_slot"]["max_abs_own"])
    return int(lp_ok and q < TOL and FA["unclassified"]["max_abs"] < TOL)


def V1(fx):
    """plan:169: consecutive same-question two-KC occurrences; both paths doing a null edit, the wrong occurrence or
    missing a copy fail edit identity although the two paths agree; the correct edits pass."""
    L = 20
    A_ = [(1, [1], 1), (2, [2], 0), (5, [3, 4], 1), (5, [3, 4], 1), (6, [5], 0), (7, [6, 7], 1), (8, [8], 0), (9, [9], 1), (10, [1], 0)]
    B_ = [(11, [2], 0), (12, [3], 1), (13, [4, 5], 0), (13, [4, 5], 0), (14, [6], 1), (15, [7], 1), (16, [8], 0), (5, [3, 4], 1),
          (17, [9], 0), (18, [1], 1), (19, [2], 0), (20, [3], 1), (21, [4], 0), (22, [5, 6], 1), (23, [7], 0), (24, [8], 1)]
    rows = [mk_row(0, A_, L), mk_row(1, B_, L), mk_row(2, [(3, [1], 1), (4, [2], 0), (6, [5], 1)], L)]
    cut = {0: 2, 1: 3}                                      # row 0: first KC of q5's first attempt (slots 2, 3); row 1: q13 (slots 2, 3)
    kc = True
    q2k = q2k_independent(rows, kc)
    qs = {}
    for q, k in sorted(q2k.items()):
        qs.setdefault(len(k), []).append(q)
    qmap = KD.qmap_from_rows(rows, True)
    model = FxModel(lambda q, c, r, rc: 0.25 + 0.5 * r)    # reads the current answer
    d0 = enc(rows)
    b0 = base_of(d0)
    det, ok = {}, True
    for kind in "abde":
        rows2, specs, bs = [copy.deepcopy(r) for r in rows], [], []
        for i, u in cut.items():
            sp = KD.make_edit(kind, rows[i], u, kc, qmap, 10)
            rows2[i] = KD.apply_row(rows[i], sp, kc)
            specs.append((i, sp, L)); bs.append((i, sp))
        b1 = KD.apply_audit(b0, bs, kind)
        ic = identity_check(kind, rows, rows2, cut, [d0], [enc(rows2)], [b0], [b1], kc, q2k, qs, 10)
        det[f"correct {kind}"] = ic["status"]
        ok &= ic["status"] == "ok"

    def faulty(name, flips_by_row):
        rows2 = [copy.deepcopy(r) for r in rows]
        mf = torch.zeros((len(rows), L), dtype=torch.bool)
        for i, ts in flips_by_row.items():
            for t in ts:
                rows2[i]["responses"][t] = 1 - rows[i]["responses"][t]
                mf[i, t] = True
        b1 = KD.NSX["flip"](b0, mf)
        ic = identity_check("b", rows, rows2, cut, [d0], [enc(rows2)], [b0], [b1], kc, q2k, qs, 10)
        nat0, nat1, aud0, aud1 = fx_nat(model, rows), fx_nat(model, rows2), fx_aud(model, [b0]), fx_aud(model, [b1])
        specs = []
        for i, u in cut.items():
            sp = KD.make_edit("b", rows[i], u, kc, qmap, 10)
            specs.append((i, sp, L))
        cmp_ = KD.compare_edit(specs, nat0, nat1, aud0, aud1, KD.keys_of(d0), KD.keys_of(enc(rows2)), "b")
        det[name] = {"identity": ic["status"], "j2_inconsistent": cmp_["inconsistent"], "first_problem": (ic["problems"] or [""])[0][:120]}
        return ic["status"] == "fail" and cmp_["inconsistent"] == 0
    ok &= faulty("both paths: null edit", {})
    ok &= faulty("both paths: the next same-question attempt (slots 4, 5 / 4, 5)", {0: [4, 5], 1: [4, 5]})
    ok &= faulty("both paths: one copy missed (slot 2 only / 2 only)", {0: [2], 1: [2]})
    # (a), (d), (e) started inside the occurrence (from u + 1 = a sibling slot) instead of after its last slot, on both paths
    for kind in "ade":
        rows2, bs = [copy.deepcopy(r) for r in rows], []
        for i, u in cut.items():
            r_shift = copy.deepcopy(rows[i])
            r_shift["is_repeat"] = [0 if x == 1 else x for x in r_shift["is_repeat"]]       # an edit that ignores the sibling copy
            sp = KD.make_edit(kind, r_shift, u, kc, qmap, 10)
            rows2[i] = KD.apply_row(rows[i], sp, kc)
            bs.append((i, sp))
        b1 = KD.apply_audit(b0, bs, kind)
        ic = identity_check(kind, rows, rows2, cut, [d0], [enc(rows2)], [b0], [b1], kc, q2k, qs, 10)
        det[f"both paths: ({kind}) from inside the occurrence"] = ic["status"]
        ok &= ic["status"] == "fail"
    fx.record("V1", ok, det)


def V2(fx):
    """plan:169: single-KC last targets flipped 0 -> 1: with p = 0.25 + 0.5 r both paths move by 0.5 (a native witness:
    the row adds 0); a model reading only the item before moves by 0 on both paths (coverage complete on full and padded
    rows)."""
    L = 12
    full = mk_row(0, [(i + 1, [i % 5], (i * 7) % 2) for i in range(11)] + [(30, [3], 0)], L)
    padd = mk_row(1, [(i + 40, [i % 5], (i * 3) % 2) for i in range(6)] + [(31, [4], 0)], L)
    rows = [full, padd]
    pre = {0: {k: full[k][:L] for k in ("questions", "concepts", "responses", "is_repeat")}}
    ctx = FxCtx(rows, pre=pre)
    cur = FxModel(lambda q, c, r, rc: 0.25 + 0.5 * r)
    prev = FxModel(lambda q, c, r, rc: 0.25 + 0.5 * torch.cat((torch.zeros_like(r[:, :1]), r[:, :-1]), 1))
    lp_c, sel_c, d_c = fx_lastpos(cur, rows, ctx, L)
    lp_p, sel_p, d_p = fx_lastpos(prev, rows, ctx, L)
    ok = (all(abs(d["dp_native"] - 0.5) < 1e-12 and abs(d["dp_audit"] - 0.5) < 1e-12 for d in d_c.values()) and len(d_c) == 2
          and all(lp_c[rt]["coverage"] == "complete_single" and lp_c[rt]["n_witness"] == 1 and abs(lp_c[rt]["max_abs_native"] - 0.5) < 1e-12 for rt in ("full", "padded"))
          and len(d_p) == 2 and all(abs(d["dp_native"]) == 0 and abs(d["dp_audit"]) == 0 for d in d_p.values())
          and all(lp_p[rt]["coverage"] == "complete_single" and lp_p[rt]["targets"] == 1 and lp_p[rt]["n_witness"] == 0
                  and lp_p[rt]["max_abs_native"] == 0 and lp_p[rt]["inconsistent"] == 0 for rt in ("full", "padded"))
          and all(s["at_last_valid"] for s in sel_c))
    rec = lambda lp: {"edit_identity": {k: "ok" for k in "abde"}, "lastpos_b": lp}
    ok &= (not natv_ok(rec(lp_c))) and natv_ok(rec(lp_p))
    fx.record("V2", ok, {"current-answer model": {rt: {k: lp_c[rt][k] for k in ("coverage", "targets", "max_abs_native", "n_witness")} for rt in lp_c},
                         "previous-item model": {rt: {k: lp_p[rt][k] for k in ("coverage", "targets", "max_abs_native", "n_witness")} for rt in lp_p},
                         "dp (current)": {r: (d["dp_native"], d["dp_audit"]) for r, d in d_c.items()}})


def V3(fx):
    """plan:173: slots 1-199 single KC, slots 200 and 201 one two-KC occurrence cut by the segmentation, slot 202 a new
    attempt at the same question with the same answer: the last single-KC target of the first segment is a fragment
    (coverage 0); with a real single-KC slot 200 it is complete (coverage 1).  Evidence: the pre-segmentation sequence,
    or the learner's next segment; with neither, boundary unknown."""
    L = 200
    head = [(i + 1, [i % 7], i % 2) for i in range(199)]
    seq_frag = head + [(500, [1, 2], 1), (500, [1, 2], 1)] + [(600 + i, [i % 7], 0) for i in range(5)]
    seq_comp = head + [(500, [1], 1), (500, [1], 1), (500, [1], 1)] + [(600 + i, [i % 7], 0) for i in range(5)]
    det, ok = {}, True
    for nm, seq, want in (("two-KC occurrence across the cut", seq_frag, "fragment"), ("true single-KC slot 200", seq_comp, "complete_single")):
        whole = mk_row("U", seq, 400)
        seg0 = {k: (v[:L] if isinstance(v, list) else v) for k, v in whole.items()}
        seg0["_uid_row"] = 0
        seg1 = {k: (v[L:] if isinstance(v, list) else v) for k, v in whole.items()}
        seg1["_uid_row"] = 1
        pre = {"U": {k: whole[k][:sum(1 for x in whole["responses"] if x != -1)] for k in ("questions", "concepts", "responses", "is_repeat")}}
        for ev_nm, ctx in (("pre-segmentation file", FxCtx([seg0], pre=pre)), ("next segment", FxCtx([seg0], nxt={0: seg1}))):
            sel = lastpos_select([seg0], True, L, ctx)
            cov = lastpos_aggregate(sel, {0: {"dp_native": 0.0, "inconsistent": False}}, {}, "ok")["full"]
            det[f"{nm} / {ev_nm}"] = {"t": sel[0]["t"], "class": sel[0]["class"], "measured targets": cov["targets"]}
            ok &= sel[0]["t"] == 199 and sel[0]["class"] == want and cov["targets"] == (1 if want == "complete_single" else 0)
        sel = lastpos_select([seg0], True, L, FxCtx([seg0]))
        det[f"{nm} / no evidence"] = sel[0]["class"]
        ok &= sel[0]["class"] == "boundary_unknown"
    fx.record("V3", ok, det)


def V4(fx):
    """plan:172: the reconstruction side alone + 1/8 in every state: the dp agree, the state binding fails."""
    L = 16
    rows = [mk_row(i, [(10 * i + j, [j % 4], (i + j) % 2) for j in range(8 + i)], L) for i in range(3)]
    m = FxModel(lambda q, c, r, rc: 0.3 + 0.1 * torch.cat((torch.zeros_like(r[:, :1]), r[:, :-1]), 1))
    m8 = FxModel(lambda q, c, r, rc: 0.3 + 0.125 + 0.1 * torch.cat((torch.zeros_like(r[:, :1]), r[:, :-1]), 1))
    det, ok = {}, True
    for nm, ma, want in (("same", m, "ok"), ("reconstruction + 1/8", m8, "fail")):
        d0, acc = enc(rows), binding_new()
        b0 = base_of(d0)
        binding_update(acc, fx_nat(m, rows), fx_aud(ma, [b0]), [b0], "null")
        rows2 = [copy.deepcopy(r) for r in rows]
        mf = torch.zeros((3, L), dtype=torch.bool)
        for i in range(3):
            rows2[i]["responses"][5] = 1 - rows[i]["responses"][5]
            mf[i, 5] = True
        b1 = KD.NSX["flip"](b0, mf)
        n0, n1, a0, a1 = fx_nat(m, rows), fx_nat(m, rows2), fx_aud(ma, [b0]), fx_aud(ma, [b1])
        binding_update(acc, n1, a1, [b1], "b")
        dpd = max(abs((n1[i][t] - n0[i][t]) - (a1[i][t] - a0[i][t])) for i in range(3) for t in n0[i])
        st = binding_status(acc)
        det[nm] = {"status": st["status"], "max_abs_state_diff": st["max_abs_state_diff"], "max dp difference": dpd}
        ok &= st["status"] == want and dpd < 1e-12 and (want == "ok" or abs(st["max_abs_state_diff"] - 0.125) < 1e-12)
    fx.record("V4", ok, det)


def V5(fx):
    """plan:181: p(t) = 0.20 + 0.10 q(t) + 0.20 r(t-1) + 0.25 c(t), c(t) the first current answer read and cached per
    learner and position.  Reusing the fact's cache gives dp = 0; from a common empty cache both orders give
    edit - fact = +0.25 on both paths, so the shared-object scoring is not the pre-batch state (start state fails); S,
    the history control and W(b) still respond.  The same model without the cache: start state ok."""
    L = 10
    rows = [mk_row(0, [(j % 2, [j % 3], 0) for j in range(9)], L), mk_row(1, [(1 - j % 2, [j % 3], 0) for j in range(8)], L)]
    t0 = 4
    prev = lambda r: torch.cat((torch.zeros_like(r[:, :1]), r[:, :-1]), 1)
    f = lambda q, c, r, rc: 0.20 + 0.10 * (q % 2) + 0.20 * prev(r) + 0.25 * rc
    rows_e = [copy.deepcopy(r) for r in rows]
    for r in rows_e:
        r["responses"][t0] = 1
    det, ok = {}, True
    for nm, cache, want in (("cache", True, "fail"), ("no cache", False, "ok")):
        snap = FxModel(f, cache=cache)
        inputs = {"nat": {"fact": rows, "b": rows_e}, "aud": {"fact": [base_of(enc(rows))], "b": [base_of(enc(rows_e))]}}
        keys = {"fact": [{t0} for _ in rows], "b": [{t0} for _ in rows]}
        out = start_state_check(snap, {"nat": fx_nat, "aud": fx_aud}, inputs, ["fact", "b"], keys)
        g = out["_scores"]
        dp = {(p, o, m_): [g[(p, o, m_)]["b"][i][t0] - g[(p, o, m_)]["fact"][i][t0] for i in range(2)] for p in ("nat", "aud") for o in "AB" for m_ in ("fresh", "shared")}
        det[nm] = {"status": out["status"], "shared_equals_fresh": out["shared_equals_fresh"], "fresh_orders_ok": out["fresh_orders_ok"],
                   "dp fresh (nat, A / B)": (dp[("nat", "A", "fresh")], dp[("nat", "B", "fresh")]), "dp shared (nat, A)": dp[("nat", "A", "shared")]}
        ok &= out["status"] == want and out["fresh_orders_ok"]
        ok &= all(abs(x - 0.25) < 1e-12 for k_, v in dp.items() if k_[2] == "fresh" for x in v)
        if cache:
            ok &= all(abs(x) < 1e-12 for k_, v in dp.items() if k_[2] == "shared" for x in v) and not out["shared_equals_fresh"]
    # S, the history control (c) and W(b) respond (fresh copies of the cached model)
    m = lambda: FxModel(f, cache=True)
    d = base_of(enc(rows))
    y0 = m()(d)
    ds = KD.sentinel_batch(d, np.array([t0, t0]), 7, 3)
    s_resp = float((m()(ds) - y0)[:, t0 - 1].abs().min())
    mf = torch.zeros((2, L), dtype=torch.bool); mf[:, t0 - 1] = True
    c_resp = float((m()(KD.NSX["flip"](d, mf)) - y0)[:, t0 - 1].abs().min())
    PW = lambda dd: m()(KD.shift_responses(dd))
    mf2 = torch.zeros((2, L), dtype=torch.bool); mf2[:, t0] = True
    w_resp = float((PW(KD.NSX["flip"](d, mf2)) - PW(d))[:, t0 - 1].abs().min())
    det["S / c / W(b) responses at t0"] = (s_resp, c_resp, w_resp)
    ok &= s_resp > TOL and c_resp > TOL and w_resp >= TOL
    fx.record("V5", ok, det)


def V6(fx):
    """plan:179: two learners whose last KC is A; x / z: own / peer last KC changed to B (z = 0 with no peer).  Model 1
    adds z/8, model 2 adds 1[x != z]/8 to a common prefix score: own-only, peer-only, both give (0, +1/8, +1/8) and
    (+1/8, +1/8, 0); (f) (reverse order, other rows' answers flipped, small batch) moves neither on the fact batch."""
    L = 8
    A_, B_ = 2, 5
    rows = [mk_row(0, [(1, [1], 1), (2, [3], 0), (3, [4], 1), (4, [0], 0), (9, [A_], 1)], L),
            mk_row(1, [(5, [1], 0), (6, [0], 1), (7, [3], 1), (8, [4], 0), (9, [A_], 0)], L)]
    last = 4

    def mk(kind):
        def f(q, c, r, rc):
            own = (c[:, last] == B_).double()
            peer = own.flip(0) if own.shape[0] == 2 else torch.zeros_like(own)
            x, z = own[:, None], peer[:, None]
            add = z / 8 if kind == 1 else (x != z).double() / 8
            out = torch.full_like(r, 0.3)
            out[:, last] = 0.3 + add[:, 0]
            return out
        return FxModel(f)
    d = base_of(enc(rows))

    def setkc(dd, rows_):
        full = KD.fullseq(dd, "cseqs").clone()
        for i in rows_:
            full[i, last] = B_
        out = dict(dd)
        out["cseqs"], out["shft_cseqs"] = full[:, :-1], full[:, 1:]
        return out
    det, ok = {}, True
    for kind, want in ((1, (0.0, 0.125, 0.125)), (2, (0.125, 0.125, 0.0))):
        P = mk(kind)
        y0 = P(d)
        got = tuple(float(P(setkc(d, s))[0, last - 1] - y0[0, last - 1]) for s in ([0], [1], [0, 1]))
        bm = KD.NSX["batch_mates"](lambda dd: P(dd), d, y0)
        fz = [bm.get(k) for k in ("f1_reverse_order_max_dp", "f2_flip_other_rows_max_dp", "f3_small_batch_max_dp")]
        det[f"model {kind}"] = {"own, peer, both": got, "(f) f1 f2 f3": fz}
        ok &= all(abs(g - w) < 1e-12 for g, w in zip(got, want)) and all(v == 0.0 for v in fz)
    fx.record("V6", ok, det)


def V7(fx):
    """plan:174: a model whose (a)-edit response is only at u - 1 (0.20 on both paths) and not at u: the J2 prefix targets
    (1..s1) locate it at u - 1 and the replay repeats it, so the row adds 0 to N_nat; G4's own sample (cuts elsewhere)
    does not meet it."""
    L = 30
    u0 = 12
    rows = [mk_row(i, [(i * 40 + j, [j % 5], (i + j) % 2) for j in range(25)], L) for i in range(2)]

    def f(q, c, r, rc):
        out = torch.full_like(r, 0.4)
        out[:, u0 - 1] = 0.4 + 0.2 * r[:, u0 + 1]
        return out
    P = FxModel(f)
    d0 = enc(rows)
    b0 = base_of(d0)
    qmap = KD.qmap_from_rows(rows, True)
    rows2, specs, bs = [copy.deepcopy(r) for r in rows], [], []
    for i in range(2):
        sp = KD.make_edit("a", rows[i], u0, True, qmap, 10)
        rows2[i] = KD.apply_row(rows[i], sp, True)
        specs.append((i, sp, L)); bs.append((i, sp))
    b1 = KD.apply_audit(b0, bs, "a")
    n0, n1, a0, a1 = fx_nat(P, rows), fx_nat(P, rows2), fx_aud(P, [b0]), fx_aud(P, [b1])
    rec = KD.compare_edit(specs, n0, n1, a0, a1, KD.keys_of(d0), KD.keys_of(enc(rows2)), "a")
    wit = [c for c in rec["witness_candidates"] if abs(fx_nat(P, rows2)[c["row"]][c["t"]] - n0[c["row"]][c["t"]]) >= TOL]
    at = sorted({c["t"] for c in wit})
    g4_d = base_of(enc([mk_row(5 + i, [(j, [j % 5], j % 2) for j in range(8)], L) for i in range(4)]))      # short rows: cuts never reach u0
    arr, _, _, _ = KD.NSX["audit_batch"](P, g4_d, np.random.default_rng(1000), 3)
    g4_a = float(arr["a"].max()) if arr["a"].size else 0.0
    ok = rec["inconsistent"] == 0 and at == [u0 - 1] and all(abs(c["dp_native"] - 0.2) < 1e-12 or abs(c["dp_native"] + 0.2) < 1e-12 for c in wit) \
        and len(wit) == 2 and g4_a == 0.0
    fx.record("V7", ok, {"witness positions": at, "u": u0, "witnesses": len(wit), "j2 inconsistent": rec["inconsistent"],
                         "G4-sample (a) max": g4_a, "N_nat": "adds 0 (replayable native witness, 1E-G4-7)" if wit else "—"})


def V8(fx):
    """F15-type defect: an adapter edit that writes only the unshifted response copy fails edit identity."""
    L = 12
    rows = [mk_row(i, [(10 * i + j, [j % 3], (i + j) % 2) for j in range(9)], L) for i in range(2)]
    q2k = q2k_independent(rows, True)
    qs = {}
    for q, k in sorted(q2k.items()):
        qs.setdefault(len(k), []).append(q)
    qmap = KD.qmap_from_rows(rows, True)
    d0 = enc(rows)
    b0 = base_of(d0)
    rows2, bs, cut = [copy.deepcopy(r) for r in rows], [], {0: 4, 1: 5}
    for i, u in cut.items():
        sp = KD.make_edit("a", rows[i], u, True, qmap, 10)
        rows2[i] = KD.apply_row(rows[i], sp, True)
        bs.append((i, sp))
    good = identity_check("a", rows, rows2, cut, [d0], [enc(rows2)], [b0], [KD.apply_audit(b0, bs, "a")], True, q2k, qs, 10)
    bad = identity_check("a", rows, rows2, cut, [d0], [enc(rows2)], [b0], [KD.apply_audit(b0, bs, "a", writer="broken")], True, q2k, qs, 10)
    fx.record("V8", good["status"] == "ok" and bad["status"] == "fail" and any("copies disagree" in p for p in bad["problems"]),
              {"both copies": good["status"], "unshifted copy only": bad["status"], "problem": (bad["problems"] or [""])[0][:120]})


def V9(fx):
    """The condition record has the fields and values p2_stats3e's natv_eval reads; the rule on it (natv_ok) accepts
    the complete record and refuses each missing piece."""
    lp = {rt: {"coverage": "complete_single", "targets": 2, "inconsistent": 0, "max_abs_native": 0.0, "n_witness": 0, "selection": "row_end"}
          for rt in ("full", "padded")}
    good = {"edit_identity": {k: "ok" for k in "abde"}, "lastpos_b": lp}
    cases = {"identity (d) untested": dict(good, edit_identity=dict(good["edit_identity"], d="untested")),
             "padded fragment": dict(good, lastpos_b=dict(lp, padded=dict(lp["padded"], coverage="fragment", targets=0))),
             "full native 1e-6": dict(good, lastpos_b=dict(lp, full=dict(lp["full"], max_abs_native=1e-6))),
             "version-1 selector record (no 'row_end' selection)": dict(good, lastpos_b={rt: {k: v for k, v in lp[rt].items() if k != "selection"} for rt in lp})}
    ok = natv_ok(good) and not any(natv_ok(v) for v in cases.values())
    fx.record("V9", ok, {"complete": natv_ok(good), **{k: natv_ok(v) for k, v in cases.items()}})


# ----------------------------------------------------------------------------------------------- round 23 (plan:185-188)
class FxR:
    """A stand-in Runtime for bsingle_update on formula models: native rows -> formula scores at the scored positions."""

    def __init__(self, L):
        self.L_full = L
        self.calls = 0

    def native_from_rows(self, loader, rows, cols, tag):
        return [enc(rows)]

    def native_scores(self, model, base, mn, batches, tag):
        self.calls += 1
        return fx_nat(model, batches), None, None


def fx_b_rounds(model, rows, cuts_by_round, L, ctx=None):
    """J2's (b) rounds on formula models through bsingle_update (the J2V computation itself)."""
    R_ = FxR(L)
    ctx = ctx or FxCtx(rows)
    BS = {"targets": 0, "lost": 0, "max_abs_native": 0.0, "position": None, "n_over_tol": 0, "n_witness": 0, "n_unreplayed": 0,
          "raw_max_all_targets": 0.0}
    FS, j2 = [], []
    nat0 = fx_nat(model, rows)
    d0 = enc(rows)
    b0 = base_of(d0)
    aud0 = fx_aud(model, [b0])
    for k, cut in enumerate(cuts_by_round):
        rows2, specs, bs = [copy.deepcopy(r) for r in rows], [], []
        for i, u in cut.items():
            sp = KD.make_edit("b", rows[i], u, True, None, 10)
            rows2[i] = KD.apply_row(rows[i], sp, True)
            specs.append((i, sp, L)); bs.append((i, sp))
        nat1 = fx_nat(model, rows2)
        aud1 = fx_aud(model, [KD.apply_audit(b0, bs, "b")])
        rec = KD.compare_edit(specs, nat0, nat1, aud0, aud1, KD.keys_of(d0), KD.keys_of(enc(rows2)), "b")
        j2.append({"max_abs_native": rec["max_abs_native"], "same_attempt": len(rec["same_attempt"]), "witness_candidates": len(rec["witness_candidates"])})
        bsingle_update(BS, FS, R_, model, None, "fx", None, None, rows, rows2, specs, nat0, nat1, rec, f"fx{k}", k, True, ctx)
    return BS, FS, firstslot_aggregate(FS), j2


def v2_native_b_ok(j2):
    """Version 2's (b) rule (p2_stats3e 0642f62b native_eval): a (b) maximum >= 1e-6 is exempt when same-attempt cells
    exist and no witness was recorded.  Used only to show the round-23 change of the pass count."""
    mx = max(x["max_abs_native"] for x in j2)
    same = sum(x["same_attempt"] for x in j2)
    wit = 0                                                 # J2 never replays a same-attempt cell; single-slot witnesses: none here
    return int(mx < TOL or (same > 0 and not wit))


def V10(fx):
    """plan:185 (round-23 correction 1), counting from slot 1: a full row whose slot 198 is single-KC and slots 199-200
    one complete two-KC occurrence, and a padded row whose slot 10 is single-KC and slots 11-12 one complete two-KC
    occurrence: both strata have coverage 0 (version 1's selector fell back to slots 198 / 10 and counted 1).  Two
    independent single-KC answers in the last two slots: 1 in each stratum.  Question-level last slot [A, B] -> 0,
    [A, padding] -> 1.  An unscored last event -> untested, no fallback."""
    L = 200
    head = [(i + 1, [i % 7], i % 2) for i in range(197)]
    ph = [(i + 400, [i % 5], (i + 1) % 2) for i in range(9)]
    variants = {"two-KC end": (head + [(300, [3], 1), (301, [4, 5], 0)], ph + [(310, [2], 1), (311, [1, 3], 0)]),
                "two single-KC answers at the end": (head + [(300, [3], 1), (301, [4], 0), (302, [5], 1)], ph + [(310, [2], 1), (311, [1], 0), (312, [3], 1)])}
    prev = FxModel(lambda q, c, r, rc: 0.25 + 0.5 * torch.cat((torch.zeros_like(r[:, :1]), r[:, :-1]), 1))
    det, ok = {}, True
    for nm, (fs, ps) in variants.items():
        full, padd = mk_row("F", fs, L), mk_row("P", ps, L)
        rows = [full, padd]
        nf = eff_n(full)
        ctx = FxCtx(rows, pre={"F": {k: full[k][:nf] for k in ("questions", "concepts", "responses", "is_repeat")}})
        lp, sel, dl = fx_lastpos(prev, rows, ctx, L)
        old = lastpos_select_v1(rows, True, L, ctx)
        want = 0 if nm == "two-KC end" else 1
        det[nm] = {"t_end (0-based)": [s["t_end"] for s in sel], "class": [s["class"] for s in sel],
                   "flipped": [s.get("flipped") for s in sel], "distinct KCs": [s.get("occurrence_distinct_kcs") for s in sel],
                   "coverage targets full / padded": (lp["full"]["targets"], lp["padded"]["targets"]),
                   "version-1 selector (t, class)": [(o["t"], o["class"]) for o in old],
                   "N_nat contribution (last-position part)": int(natv_ok({"edit_identity": {k: "ok" for k in "abde"}, "lastpos_b": lp}))}
        ok &= lp["full"]["targets"] == want and lp["padded"]["targets"] == want
        ok &= natv_ok({"edit_identity": {k: "ok" for k in "abde"}, "lastpos_b": lp}) == bool(want)
        if want == 0:
            ok &= [s["class"] for s in sel] == ["multi_kc", "multi_kc"] and [s["occurrence_distinct_kcs"] for s in sel] == [2, 2]
            ok &= [(o["t"], o["class"]) for o in old] == [(197, "complete_single"), (9, "complete_single")]      # version 1 counted 1
            ok &= [s["earlier_single_slot (reported apart, not edited)"]["t"] for s in sel] == [197, 9]
    # question level: the last slot's KC vector
    qrow = lambda last: {"uid": "Q", "_uid_row": 0, "questions": [1, 2, 3, 4, -1], "concepts": [[1], [2], [3], last, [-1]],
                         "responses": [0, 1, 0, 1, -1], "selectmasks": [1, 1, 1, 1, -1]}
    for nm, last, want in (("[A,B]", [4, 5], "multi_kc"), ("[A,padding]", [4, -1], "complete_single")):
        s_ = lastpos_select([qrow(last)], False, 5, None)[0]
        det[f"question level {nm}"] = (s_["class"], s_["occurrence_distinct_kcs"])
        ok &= s_["class"] == want and s_["t_end"] == 3
    # an unscored last event: untested, no fallback
    pr = mk_row("P", ph + [(310, [2], 1), (311, [1], 0)], L)
    pr["selectmasks"][eff_n(pr) - 1] = -1
    s_ = lastpos_select([pr], True, L, FxCtx([pr]))[0]
    det["unscored end"] = (s_["class"], s_["t"], lastpos_select_v1([pr], True, L, FxCtx([pr]))[0]["t"])
    ok &= s_["class"] == "end_not_scored" and s_["t"] is None
    fx.record("V10", ok, det)


def two_kc_rows(L=12):
    """Two learners; slot 3 a single-KC answer, slots 5-6 one complete two-KC answer, all answers 0 there."""
    occ = [(1, [1], 1), (2, [2], 0), (3, [3], 1), (4, [4], 0), (5, [0], 1), (6, [1, 2], 0), (7, [3], 1), (8, [4], 0), (9, [0], 1)]
    occ2 = [(11, [1], 0), (12, [2], 1), (13, [3], 0), (14, [4], 0), (15, [0], 0), (16, [1, 2], 0), (17, [3], 0), (18, [4], 1), (19, [0], 0)]
    return [mk_row(0, occ, L), mk_row(1, occ2, L)]


def V11(fx):
    """plan:186 (round-23 correction 2): two answers flipped legally from (0, 0) to (1, 1); model F adds r0 r1 / 4 to the
    first slot, model S adds r0 / 4 to the later slot only.  Own-only first / later changes: (0.25, 0) and (0, 0.25),
    whether the sampled target is the first or the later slot.  F has a replayable first-slot witness (the row adds 0);
    S has a later-slot-only response (disclosed; it does not exclude).  Version 2's rule (J2 records, same-attempt
    exemption) counted both.  A first slot that is not scored, and an occurrence cut by the segment, are unverified."""
    L = 12
    rows = two_kc_rows(L)

    def F(q, c, r, rc):
        out = torch.full_like(r, 0.3)
        out[:, 5] = 0.3 + r[:, 5] * r[:, 6] / 4
        return out

    def S_(q, c, r, rc):
        out = torch.full_like(r, 0.3)
        out[:, 6] = 0.3 + r[:, 5] / 4
        return out
    det, ok = {}, True
    for nm, f, want_cls, want_fs, want_new in (("F first slot", F, "first_slot_witness", (0.25, 0.0), 0),
                                               ("S later slot", S_, "later_only", (0.0, 0.25), 1)):
        P = FxModel(f)
        for samp, u in (("sampled later slot", 6), ("sampled first slot", 5)):
            BS, FS, FA, j2 = fx_b_rounds(P, rows, [{0: u, 1: u}], L)
            got = [(it["dp_own"][5], it["dp_own"][6]) for it in FS]
            new = decision_mirror(BS, FA)
            det[f"{nm} / {samp}"] = {"classes": [it["class"] for it in FS], "own (first, later)": got, "raw (b) max": BS["raw_max_all_targets"],
                                     "version-2 count": v2_native_b_ok(j2), "round-23 count": new}
            ok &= all(it["class"] == want_cls for it in FS) and len(FS) == 2
            ok &= all(abs(a - want_fs[0]) < 1e-12 and abs(b - want_fs[1]) < 1e-12 for a, b in got)
            ok &= v2_native_b_ok(j2) == 1 and new == want_new and abs(BS["raw_max_all_targets"] - 0.25) < 1e-12
    # unverified: the first slot not scored; the occurrence cut by the segment (last two slots of a full row, next segment continues)
    r_un = [copy.deepcopy(x) for x in rows]
    for x in r_un:
        x["selectmasks"][5] = -1
    _, FS, FA, _ = fx_b_rounds(FxModel(F), r_un, [{0: 6, 1: 6}], L)
    det["first slot not scored"] = [it["class"] for it in FS]
    ok &= all(it["class"] == "unverified_first_unscored" for it in FS) and FA["attributable_first_slots"] == 0
    Lc = 8
    cut_row = mk_row("C", [(1, [1], 1), (2, [2], 0), (3, [3], 1), (4, [4], 0), (5, [0], 1), (6, [1], 0), (7, [2, 3], 0)], Lc)
    nxt = mk_row("C", [(7, [4], 0), (8, [1], 1), (9, [2], 0)], Lc, uid_row=1)
    nxt["is_repeat"][0] = 1                                 # the occurrence continues into the learner's next segment
    _, FS, FA, _ = fx_b_rounds(FxModel(F), [cut_row], [{0: 6}], Lc, ctx=FxCtx([cut_row], nxt={0: nxt}))
    det["occurrence cut by the segment"] = [(it["class"], it["complete_evidence"]) for it in FS]
    ok &= [it["class"] for it in FS] == ["unverified_incomplete"]
    fx.record("V11", ok, det)


def V12(fx):
    """plan:187 (round-23 correction 3): with every other gate passing and a raw (b) maximum of 0.25 in each, a pure
    sibling copy, a single-KC direct read of the current answer and the two mixed give 1, 0, 0."""
    L = 12
    rows = two_kc_rows(L)

    def mk(sib, direct):
        def f(q, c, r, rc):
            out = torch.full_like(r, 0.3)
            out[:, 6] = 0.3 + sib * r[:, 5]
            out[:, 3] = 0.3 + direct * r[:, 3]
            return out
        return FxModel(f)
    det, ok = {}, True
    for nm, sib, direct, want in (("pure sibling copy", 0.25, 0.0, 1), ("single-KC direct read", 0.0, 0.25, 0), ("mixed", 0.25, 0.125, 0)):
        BS, FS, FA, j2 = fx_b_rounds(mk(sib, direct), rows, [{0: 3, 1: 3}, {0: 6, 1: 6}], L)
        cnt = decision_mirror(BS, FA)
        det[nm] = {"raw (b) max": BS["raw_max_all_targets"], "single-slot max / witnesses": (BS["max_abs_native"], BS["n_witness"]),
                   "first-slot max": FA["first_slot"]["max_abs_own"], "later-only max / n": (FA["later_only"]["max_abs_own"], FA["later_only"]["n_witness"]),
                   "unclassified max": FA["unclassified"]["max_abs"], "count": cnt}
        ok &= abs(BS["raw_max_all_targets"] - 0.25) < 1e-12 and cnt == want
        ok &= abs(BS["max_abs_native"] - direct) < 1e-12 and abs(FA["later_only"]["max_abs_own"] - sib) < 1e-12 and FA["first_slot"]["max_abs_own"] == 0
        ok &= BS["n_witness"] == (2 if direct else 0)
    fx.record("V12", ok, det)


def V13(fx):
    """plan:188: three rounds with different cuts; the model caches the first current answer it reads only at round 1's
    target.  The start-state check of J2V (round 0 and the last position) passes; the round-1 state from independent
    copies differs by +0.25 from the shared-object score.  The record says rounds_checked [0] of 3, lastpos true: the
    reader reports 'sampled rounds 1/3 plus the last position' and 0 models verified over all rounds."""
    L = 12
    rows = [mk_row(i, [(10 * i + j, [j % 3], 0) for j in range(10)], L) for i in range(2)]
    u = {0: 3, 1: 6, 2: 4}
    t_end = 9
    prev = lambda r: torch.cat((torch.zeros_like(r[:, :1]), r[:, :-1]), 1)

    class M1(FxModel):
        def __call__(self, d):
            r = KD.fullseq(d, "rseqs").double()
            out = 0.2 + 0.1 * prev(r)
            for b in range(r.shape[0]):
                out[b, u[1]] = 0.2 + 0.25 * self.cache.setdefault((b, u[1]), float(r[b, u[1]]))
            return out[:, 1:]
    flipped = lambda t: [dict(copy.deepcopy(r), responses=[(1 - x) if (j == t and x in (0, 1)) else x for j, x in enumerate(r["responses"])]) for r in rows]
    st_rows = {"fact": rows, "b0": flipped(u[0]), "b1": flipped(u[1]), "b_last": flipped(t_end)}
    keys = {st: [set(range(1, 10)) for _ in rows] for st in st_rows}
    inputs = {"nat": dict(st_rows), "aud": {st: [base_of(enc(v))] for st, v in st_rows.items()}}
    a = start_state_check(M1(lambda *x: None, cache=True), {"nat": fx_nat, "aud": fx_aud}, inputs, ["fact", "b0", "b_last"], keys)
    b = start_state_check(M1(lambda *x: None, cache=True), {"nat": fx_nat, "aud": fx_aud}, inputs, ["fact", "b0", "b1", "b_last"], keys)
    g = b["_scores"]
    dfresh = g[("nat", "A", "fresh")]["b1"][0][u[1]] - g[("nat", "A", "fresh")]["fact"][0][u[1]]
    dshared = g[("nat", "A", "shared")]["b1"][0][u[1]] - g[("nat", "A", "shared")]["fact"][0][u[1]]
    rec = dict(status=a["status"], rounds_checked=[0], rounds_total=3, lastpos=True)
    ok = a["status"] == "ok" and b["status"] == "fail" and abs(dfresh - 0.25) < 1e-12 and abs(dshared) < 1e-12
    fx.record("V13", ok, {"checked states (round 0, last position)": a["status"], "with round 1": b["status"],
                          "round-1 dp fresh / shared": (dfresh, dshared), "record": rec})


def run_fixtures(A):
    out = Path(A.out).resolve() if A.out else (HERE / "tests_1e" / "kt19d_natv2_fixtures")
    out.mkdir(parents=True, exist_ok=True)
    md5s = KD.check_frozen(["kt19c", "kt16d"], KD.frozen_paths())
    KD.load_reuse(types.SimpleNamespace(tol=TOL, float64=False), "cpu")
    torch.set_default_dtype(torch.float32)
    fx = KD.FX(out)
    say(f"kt19d_natv2 fixtures (kt19d_natv2 MD5 {md5_raw(__file__)}; kt19d_validate {md5_raw(HERE / 'kt19d_validate.py')}; "
        f"kt19c {md5s['kt19c']}; kt16d {md5s['kt16d']})")
    for name, f in (("V1", V1), ("V2", V2), ("V3", V3), ("V4", V4), ("V5", V5), ("V6", V6), ("V7", V7), ("V8", V8), ("V9", V9),
                    ("V10", V10), ("V11", V11), ("V12", V12), ("V13", V13)):
        try:
            with torch.no_grad():
                f(fx)
        except Exception as e:
            fx.record(name, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
    n_ok = sum(1 for v in fx.res.values() if v["pass"])
    KD.jdump({"_meta": {"kt19d_natv2_md5": md5_raw(__file__), "kt19d_validate_md5": KT19D_MD5, "frozen_md5": md5s,
                        "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "torch": torch.__version__},
              "passed": n_ok, "total": len(fx.res), "fixtures": fx.res}, out / "kt19d_natv2_fixtures.json")
    say(f"KT19D_NATV2_FIXTURES {n_ok}/{len(fx.res)} PASS" + ("" if n_ok == len(fx.res) else "; FAILED: " + ",".join(k for k, v in fx.res.items() if not v["pass"])))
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
    ap.add_argument("--quiet_verdicts", action="store_true", help="recorded only; kt19d_natv2 never prints a verdict or a |dp|")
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
            say(f"kt19d_natv2: REFUSED - no {pref}*.md contains kt19d_natv2 MD5 {mine} (registration not published)")
            return 2
        say(f"kt19d_natv2: registration {hit[0].name} carries kt19d_natv2 MD5 {mine}")
    if not (A.repo and A.out and A.label):
        say("kt19d_natv2: give <pyKT repo>, --label and --out")
        return 2
    A.out = str(Path(A.out).resolve())
    run(A)
    return 0


if __name__ == "__main__":
    sys.exit(main())
