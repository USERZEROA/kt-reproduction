"""This study, addendum 1e part 2: the g4e reading with the outputs of J2V version 3 (study/kt19d_natv3.py) bound in, under the
rules of reading code version 4 (study/p2_stats3e_v4.py: N_nat decision table v2 with the item-by-item reconciliation of
J2's (b) crossings, plan:197; effective coverage, plan:193; own coverage by type, plan:201-202; cross-run count or 'the
strict-suffix evidence is J2's only', plan:200; early-position cross table, plan:196/199).  p2_stats3e_v3.py and
p2_stats3e_v4.py are imported unchanged after their MD5 checks.  Replaces p2_stats3e_j2v3.py, which bound J2V version 2
and which no reading used.  The asset binding of GKT's graph and DIMKT's difficulty tables (plan:190) is that of
j2v3: the same two records, MD5-fixed below (exit 4 on a mismatch), every bound asset hashed again at reading time.

Binding of the J2V outputs (names and tasks only, before anything is opened; the manifest principle of p2_stats3e):
p2_results/kt19d_natv3/<dataset>/<label>_natv3_init0.json for the 14 library splits (AS2009 and NIPS34 x g1, g1s, g1g,
g2x, g3, g4, dt), each produced by one finished task 0059_p2_1e_j2v3_<dataset>_<label> in wq/done whose command matches;
an unrecognised entry in that folder: exit 3; a blocked slot (duplicate, alias, wrong task, unfinished or missing task):
exit 6; a missing file: exit 5 (--allow_missing only after the coordinator's written decision: the rows of a missing
split then add 0 to N_nat).  Outputs of J2V versions 1 and 2 (p2_results/kt19d_natv, kt19d_natv2) are outside the
binding: never listed or opened.  In full mode, after a 'j2v3_meta' line in the access ledger, only the leading "_meta"
of each bound file is decoded and checked (script, kt19d_natv3 MD5, dataset, models, part, conditions, arguments; exit 6
on a mismatch); then p2_stats3e_v3's main runs with the version-4 rules installed, and inside its g4e step, after its own
gates, full_start and leading-field checks, the J2V records are loaded into NATV_RECORDS (one 'j2v3_read' line) and the
asset records into ASSET_EVIDENCE (one 'asset_binding' line).

python -I study/p2_stats3e_j2v4.py --group g4e --names_only
python -I study/p2_stats3e_j2v4.py --group g4e --require_registration <ROOT>/ours/prereg/prereg_addendum1e_part2_
(all other arguments are those of p2_stats3e_v3.py and are passed on)
"""
import argparse
import hashlib
import json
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
FROZEN = {"p2_stats3e_v3.py": "68ce2d82298903f3813325d00ec024af", "kt19d_validate.py": "3354a55926153a5e8c100fb58d2d8220",
          "p2_stats3e_v4.py": "78228eba5f9d73dcadfeeb57e6484a53", "kt19d_natv3.py": "ae039ff57b7dc65b0e1b067c2a8aa676"}
J2V_LABELS = ("g1", "g1s", "g1g", "g2x", "g3", "g4", "dt")
J2V_DS = ("assist2009", "nips_task34")
TASK_PREFIX = "0059_p2_1e_j2v3_"
REG_PREFIX_PART2 = "ours/prereg/prereg_addendum1e_part2_"
# plan:190 asset binding records (path relative to this file's folder, MD5), as in p2_stats3e_j2v3
ASSET_BINDING = {"assist2009": ("tests_1e/asset_binding/asset_binding_assist2009.json", "3b5a3680f6c7dce499b17b1a3d57b024"),
                 "nips_task34": ("tests_1e/asset_binding/asset_binding_nips_task34.json", "e30df32c99de8c968d454f2a8c93419c")}


def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


def sha256_raw(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def asset_evidence():
    """plan:190: (model, dataset) -> {"bound", "basis"} from the MD5-fixed binding records; the assets are hashed again."""
    ev, info = {}, {}
    for ds, (rel, want) in ASSET_BINDING.items():
        p = HERE / rel if not os.path.isabs(rel) else Path(rel)
        got = md5_raw(p) if p.exists() else "missing"
        if got != want:
            return None, f"{rel}: MD5 {got} is not the registered {want}"
        rec = json.loads(p.read_text(encoding="utf-8"))
        files = {"gkt": [rec["gkt"]["asset"]],
                 "dimkt": [rec["dimkt"]["tables"]["skills"], rec["dimkt"]["tables"]["questions"]] + [c["asset"] for c in rec["dimkt"]["caches"].values()]}
        for mdl in ("gkt", "dimkt"):
            now = {f["path"]: (sha256_raw(f["path"]) if os.path.exists(f["path"]) else "missing") for f in files[mdl]}
            same = all(now[f["path"]] == f["sha256"] for f in files[mdl])
            ok = bool(rec.get("bound", {}).get(mdl)) and same
            ev[(mdl, ds)] = {"bound": ok, "basis": (f"{rel}（MD5 {want}）：pyKT 生成器在同一划分与编号映射上重建一致；读取时资产 SHA-256 与记录相同" if ok else
                                                     f"{rel}：{'重建不一致' if not rec.get('bound', {}).get(mdl) else '资产 SHA-256 与记录不同'}")}
            info[f"{mdl}|{ds}"] = {"record_bound": bool(rec.get("bound", {}).get(mdl)), "assets_unchanged": same, "bound": ok,
                                   "files": {k: v == next(f["sha256"] for f in files[mdl] if f["path"] == k) for k, v in now.items()}}
    return ev, info


def ledger_line(path, step, me, extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\tg4e\t{step}\tp2_stats3e_j2v4.py {me}\tjob {os.environ.get('SLURM_JOB_ID', '')}\t{extra}\n")


def spec_j2v(E, S3):
    sp = E.Spec("g4e_j2v3")
    for ds in J2V_DS:
        for lab in J2V_LABELS:
            tok, ex = E.KD_LABELS[lab]
            mdl = E.models_of(lab, S3)

            def head(d, ds=ds, lab=lab, mdl=mdl):
                m = d.get("_meta")
                if not isinstance(m, dict):
                    return ["_meta absent"]
                pr = E.want_fields(m, {"script": "kt19d_natv3.py", "kt19d_natv3_md5": FROZEN["kt19d_natv3.py"], "kt19d_validate_md5": FROZEN["kt19d_validate.py"],
                                       "dataset": ds, "part": "natv3", "models": lambda v, w=mdl: sorted(v or []) == sorted(w), "conditions": ["init0", "init0_rerand"]}, "_meta.")
                a = m.get("args") if isinstance(m.get("args"), dict) else {}
                pr += E.want_fields(a, {"label": lab, "dataset": ds, "n_cuts": 3, "batch": 16, "val_fold": 0, "val_batches": 2, "quiet_verdicts": True}, "_meta.args.")
                fz = m.get("frozen_md5") if isinstance(m.get("frozen_md5"), dict) else {}
                pr += E.want_fields(fz, {k: v for k, v in E.KT19D_DEPS.items() if k != "keenkt"}, "_meta.frozen_md5.")
                return pr
            fl = {"--dataset": ds, "--models": tok, "--label": lab, "--out": f"../p2_results/kt19d_natv3/{ds}", "--quiet_verdicts": True,
                  "--require_registration": lambda v: isinstance(v, str) and v.endswith(REG_PREFIX_PART2)}
            if ex:
                fl["--exclude"] = ex
            sp.add(("kt19d_natv3", ds, lab), folder=f"p2_results/kt19d_natv3/{ds}", name=f"{lab}_natv3_init0.json", kind="kt19d_natv3",
                   task=f"{TASK_PREFIX}{ds}_{lab}", script="kt19d_natv3.py", pos=["../pykt-toolkit"], flags=fl, head=head, head_keys={"_meta"},
                   role="j2v_file", info={"models": mdl})

    def cls_ds(ds):
        def f(name, is_dir, rel):
            for k, s in sp.slots.items():
                if s["folder"] == rel and s["name"] == name and not is_dir:
                    return "slot", k
            return "unrec", None
        return f

    def cls_top(name, is_dir, rel):
        if is_dir and name in J2V_DS:
            return "descend", cls_ds(name)
        return "unrec", None
    sp.folders = [("p2_results/kt19d_natv3", cls_top)]
    return sp


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--group", default="g4e"); ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--names_only", action="store_true"); ap.add_argument("--require_registration", default="")
    ap.add_argument("--access_ledger", default=""); ap.add_argument("--allow_missing", action="store_true")
    A, _ = ap.parse_known_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if A.group != "g4e":
        print(f"[{A.group}] p2_stats3e_j2v4 reads g4e only; nothing opened", flush=True)
        return 2
    for f, want in FROZEN.items():
        got = md5_raw(HERE / f) if (HERE / f).exists() else "missing"
        if got != want:
            print(f"[g4e/J2V3] REFUSED: {f} MD5 {got} is not the registered {want}; nothing listed or opened", flush=True)
            return 4
    sys.path.insert(0, str(HERE))
    import p2_stats3e_v4 as V
    E = V.E
    import p2_stats3 as S3
    if Path(E.__file__).resolve() != (HERE / "p2_stats3e_v3.py").resolve() or Path(V.__file__).resolve() != (HERE / "p2_stats3e_v4.py").resolve():
        print("[g4e/J2V3] REFUSED: imported p2_stats3e_v3 / v4 is not the checked file", flush=True)
        return 4
    S2 = S3.S2
    me = md5_raw(__file__)
    kit = Path(A.kit).resolve()
    out = Path(A.out).resolve() if A.out else kit / "p2_results" / "p2_stats3e" / "g4e"
    led = Path(A.access_ledger) if A.access_ledger else kit / "logs" / "p2_access_ledger.tsv"
    if not A.names_only:
        pref = Path(A.require_registration) if A.require_registration else None
        cands = sorted(pref.parent.glob(pref.name + "*.md")) if pref is not None and pref.parent.is_dir() else []
        if not any(me in p.read_text(encoding="utf-8", errors="replace") for p in cands):
            print(f"[g4e/J2V3] REFUSED: no registration copy carries p2_stats3e_j2v4 MD5 {me} (1E-0-5); nothing opened", flush=True)
            return 2
    sp = spec_j2v(E, S3)
    B = E.bind(kit, sp)
    blocked = E.blocked_states(B)
    miss = [k for k, r in B["slots"].items() if r["state"] == "缺"]
    counts = {}
    for r in B["slots"].values():
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    out.mkdir(parents=True, exist_ok=True)
    doc = {"addendum": "1e part 2, 1E-G4-5a (J2V version 3)", "p2_stats3e_j2v4_md5": me, "states": counts,
           "slots": {"|".join(k): r for k, r in B["slots"].items()}, "unrecognised": B["unrecognised"], "result_files_opened": 0}
    with open(out / "binding_j2v3.json", "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
    print(f"[g4e/J2V3] names-only binding: {len(B['slots'])} slots; bound {counts.get('绑定', 0)}; missing {len(miss)}; unrecognised "
          f"{len(B['unrecognised'])}; blocked {len(blocked)}", flush=True)
    ledger_line(led, "j2v3_names_only", me, "result files opened 0")
    if A.names_only:
        V.install()
        try:
            return E.main(argv)
        finally:
            V.uninstall()
    if B["unrecognised"]:
        print(f"[g4e/J2V3] STOP: {len(B['unrecognised'])} unrecognised name(s) in p2_results/kt19d_natv3; nothing opened", flush=True)
        return 3
    if blocked:
        print(f"[g4e/J2V3] STOP: {len(blocked)} blocked J2V slot(s); nothing opened", flush=True)
        return 6
    if miss and not A.allow_missing:
        print(f"[g4e/J2V3] STOP: {len(miss)} missing J2V file(s); nothing opened", flush=True)
        return 5
    ledger_line(led, "j2v3_meta", me, "leading _meta fields only")
    mprob, n_meta = E.meta_check(kit, sp, B)
    if mprob:
        doc["leading_field_conflicts"] = {"|".join(k): v for k, v in mprob.items()}
        with open(out / "binding_j2v3.json", "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, ensure_ascii=False)
        print(f"[g4e/J2V3] STOP: {len(mprob)} J2V file(s) with a wrong code, configuration or arguments in their _meta; no record decoded", flush=True)
        return 6
    ev, ainfo = asset_evidence()
    if ev is None:
        print(f"[g4e/J2V3] REFUSED: asset binding record {ainfo}; no record decoded", flush=True)
        return 4
    V.install()
    v4_tables = E.g4e_tables
    loaded = {}

    def g4e_with_j2v(R, S2_, S3_, KD, sp_, B_):
        ledger_line(led, "j2v3_read", me, f"J2V files {sum(1 for r in B['slots'].values() if r['files'])}")
        for k, r in B["slots"].items():
            if not r["files"]:
                continue
            _, ds, lab = k
            d = S2.jload(kit / r["files"][0])
            for mdl in sp.slots[k]["info"]["models"]:
                ent = d.get(mdl)
                runs = ent.get("runs") if isinstance(ent, dict) else None
                if isinstance(runs, dict):
                    E.NATV_RECORDS[(mdl, ds)] = runs
                    loaded[f"{mdl}|{ds}"] = r["files"][0]
                else:
                    loaded[f"{mdl}|{ds}"] = f"no record in {r['files'][0]}"
        ledger_line(led, "asset_binding", me, "asset files hashed again: " + ",".join(f"{k}={v['bound']}" for k, v in ainfo.items()))
        E.ASSET_EVIDENCE.clear()
        E.ASSET_EVIDENCE.update(ev)
        out_ = v4_tables(R, S2_, S3_, KD, sp_, B_)
        T = R.res["tables"].get("g4e (addendum 1e part 2)", {})
        T["J2V_1E-G4-5a"] = {"p2_stats3e_j2v4_md5": me, "p2_stats3e_v4_md5": FROZEN["p2_stats3e_v4.py"], "kt19d_natv3_md5": FROZEN["kt19d_natv3.py"],
                             "binding_states": counts, "record_source": loaded, "missing_splits": ["|".join(k) for k in miss],
                             "rule": ("N_nat 另须 J2V 第 3 版记录证明编辑身份、行末事件上的单 KC (b) 覆盖（plan:169、185），并由判定表 v2（plan:187、197）判为计入；"
                                      "J2 原次 (b) 的越阈逐项对账；多 KC 题的可归属首槽与单槽目标按本人单改判读（plan:186、201）；缺记录的行对 N_nat 加 0")}
        T["asset_binding_plan190"] = {"records": {ds: {"path": rel, "md5": want} for ds, (rel, want) in ASSET_BINDING.items()}, "per_model": ainfo,
                                      "rule": "GKT 的图与 DIMKT 的难度表只有重建一致且读取时资产 SHA-256 与绑定记录相同才计入 N_up（1E-G4-6，plan:190）"}
        return out_
    E.g4e_tables = g4e_with_j2v
    E.NATV_RECORDS.clear()
    try:
        rc = E.main(argv)
    finally:
        E.g4e_tables = v4_tables
        V.uninstall()
        E.NATV_RECORDS.clear()
        E.ASSET_EVIDENCE.clear()
    return rc


if __name__ == "__main__":
    sys.exit(main())
