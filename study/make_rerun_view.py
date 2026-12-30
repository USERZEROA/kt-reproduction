"""This study, addendum 1f, RS (1F-RS-3): build a "rerun view" of the kit for one group, so that the frozen reading code
(p2_stats2 / p2_stats3 / p2_stats3d and the 1e / G5-erratum readers) reads the 12-12 reruns with no change of code:
  python -I study/make_rerun_view.py --group g1r [--kit .] [--out p2_results/p2_stats_rerun/g1r]
then e.g.  python -I study/p2_stats3.py --group g1r --kit p2_results/p2_stats_rerun/g1r/kit --out p2_results/p2_stats_rerun/g1r
The view <out>/kit/ mirrors the kit with symbolic links only (this script opens no result file; it lists names):
  * every top-level entry of the kit is a link to the original, except the folders on the path to the group's input
    folders, which are real folders whose other entries are again links to the originals;
  * in each of the group's input folders, file by file (recursively): a control file of the group (lr selection files,
    P2-05 / B selection files: generator outputs that were not rerun) links the original; diverged.json links
    p2_results/p2_stats_rerun/<group>/diverged_rerun.json when the coordinator has written one (R2-G1-9 applied to the
    reruns), and is left out otherwise; a file whose rerun twin exists (same relative path in the rerun folder) links
    the twin ("replaced"); any other file links the original ("not rerun"). Rerun files without an original are not
    linked (listed). Group-specific rules (G4cl: only the *_r1iso.json files of G4_keen_cloff are replaceable; the
    withdrawn G1 files there and everywhere stay originals and are never linked to a rerun) are in GROUPS.
  * <out>/view_manifest.json lists every link with its kind and the replaced / total count per folder (1F-RS-6 (4)).
Rerun folders: p2_results/<X> -> p2_results/repro_<X>; results_seed -> results_seed_repro; results_p2m7 ->
results_p2m7_repro; re-scored predictions of rerun checkpoints (J15) -> p2_results/rescore_rerun/<akt_kc|g5_que>.
Order (1F-RS-4): only after the group's registered reading is logged and addendum 1f part 2 is in effect.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

KIT_DEFAULT = Path(__file__).resolve().parent.parent
G1 = r"keenkt16c_.*_r1(\.json|_pred\.npz)$"          # withdrawn G1 (R1-G1X-0): never linked to a rerun
GROUPS = {   # group: list of (input folder, rerun folder, replaceable regex or None = any, control regexes)
    "g1r": [("p2_results/keenkt_g1r", "p2_results/repro_keenkt_g1r", None, [r"g1r_selection\.(json|txt)$"])],
    "g1p": [("p2_results/keenkt_g1p", "p2_results/repro_keenkt_g1p", None, [r"g1p_selection\.(json|txt)$"])],
    "cl0": [("p2_results/keenkt_g1r_cl0", "p2_results/repro_keenkt_g1r_cl0", None, [])],
    "keen_akt": [("p2_results/keenkt_g1r", "p2_results/repro_keenkt_g1r", None, [r"g1r_selection\.(json|txt)$"]),
                 ("p2_results/rescore_r2/akt_kc", "p2_results/rescore_rerun/akt_kc", r"_s(1|2)\.(npz|status\.json)$", [])],
    "g2": [("p2_results/finer_own", "p2_results/repro_finer_own", None, [])],
    "g2b": [("p2_results/finer_own", "p2_results/repro_finer_own", None, [])],
    "g3": [("p2_results/finer_seeds", "p2_results/repro_finer_seeds", None, [])],
    "g4": [("p2_results/audit_kt19c", "p2_results/repro_audit_kt19c", None, [])],
    "g4cl": [("p2_results/keenkt_cl", "p2_results/repro_keenkt_cl", r"_r1iso\.json$", [])],
    "kcdedup": [("p2_results/kcmask_dedup", "p2_results/repro_kcmask_dedup", None, [])],
    "g5": [("p2_results/rescore_r2/g5_que", "p2_results/rescore_rerun/g5_que", r"_qikt_f[0-4]_s(1|2)\.(npz|status\.json)$", []),
           ("results_seed/s1_pykt_default", "results_seed_repro/s1_pykt_default", None, []),
           ("results_seed/s2_pykt_default", "results_seed_repro/s2_pykt_default", None, [])],
    "p2m7d": [("results_p2m7", "results_p2m7_repro", None, [])],
    "p2m7b": [("results_p2m7", "results_p2m7_repro", None, []),
              ("p2_results/p2m7", "p2_results/repro_p2m7", None, [r"B_selection\.json$", r"selection"])],
    "g2d": [("p2_results/finer_own_dkt", "p2_results/repro_finer_own_dkt", None, []),
            ("p2_results/finer_own_s12", "p2_results/repro_finer_own_s12", None, [])],
}


def link(dst, target):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(target, dst, target_is_directory=Path(target).is_dir())


def build(kit, group, out):
    kit = Path(kit).resolve(); out = Path(out).resolve(); view = out / "kit"
    specs = GROUPS[group]
    inputs = [Path(s[0]) for s in specs]
    # folders that must be real in the view: every proper prefix of an input folder, and the input folders themselves
    real = {Path(*p.parts[:i]) for p in inputs for i in range(1, len(p.parts) + 1)}
    man = {"group": group, "kit": str(kit), "view": str(view), "folders": {}, "unlinked_rerun_only": [], "links": []}
    view.mkdir(parents=True, exist_ok=True)

    def mirror(rel):                          # rel: a real folder in the view; link its entries that are not real
        src = kit / rel
        for e in sorted(src.iterdir(), key=lambda p: p.name):
            r = rel / e.name
            if r in real:
                (view / r).mkdir(parents=True, exist_ok=True)
                if r not in inputs:
                    mirror(r)
            elif r not in inputs:
                link(view / r, e)
    for e in sorted(kit.iterdir(), key=lambda p: p.name):
        r = Path(e.name)
        if r in real:
            (view / r).mkdir(parents=True, exist_ok=True)
            if r not in inputs:
                mirror(r)
        else:
            link(view / r, e)
    dv = kit / "p2_results" / "p2_stats_rerun" / group / "diverged_rerun.json"
    for rel_in, rel_re, repl, ctrls in specs:
        src, rep = kit / rel_in, kit / rel_re
        st = {"input": rel_in, "rerun": rel_re, "files": 0, "replaced": 0, "not_rerun": 0, "control": 0,
              "diverged": "diverged_rerun.json" if dv.exists() else "none (no diverged_rerun.json)"}
        (view / rel_in).mkdir(parents=True, exist_ok=True)
        for p in sorted(src.rglob("*")) if src.is_dir() else []:
            if not p.is_file() and not p.is_symlink():
                continue
            r = p.relative_to(src); dst = view / rel_in / r
            if p.name == "diverged.json":
                if dv.exists():
                    link(dst, dv); man["links"].append({"path": str(Path(rel_in) / r), "kind": "diverged_rerun", "target": str(dv)})
                st["control"] += 1; continue
            st["files"] += 1
            twin = rep / r
            if any(re.search(c, p.name) for c in ctrls):
                kind, tgt = "control", p
            elif re.search(G1, p.name) or (repl is not None and not re.search(repl, p.name)):
                kind, tgt = "not_rerun", p
            elif twin.is_file():
                kind, tgt = "replaced", twin
            else:
                kind, tgt = "not_rerun", p
            st[kind] += 1
            link(dst, tgt); man["links"].append({"path": str(Path(rel_in) / r), "kind": kind, "target": str(tgt)})
        if rep.is_dir():
            for q in sorted(rep.rglob("*")):
                if q.is_file() and not (src / q.relative_to(rep)).exists():
                    man["unlinked_rerun_only"].append(str(Path(rel_re) / q.relative_to(rep)))
        man["folders"][rel_in] = st
    json.dump(man, open(out / "view_manifest.json", "w", encoding="utf-8"), indent=1)
    return man


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(GROUPS)); ap.add_argument("--kit", default=str(KIT_DEFAULT))
    ap.add_argument("--out", default="")
    A = ap.parse_args(argv)
    out = Path(A.out) if A.out else Path(A.kit) / "p2_results" / "p2_stats_rerun" / A.group
    man = build(A.kit, A.group, out)
    for k, st in man["folders"].items():
        print(f"[{A.group}] {k}: {st['replaced']} of {st['files']} files replaced by rerun twins, {st['not_rerun']} not rerun, "
              f"{st['control']} control; diverged: {st['diverged']}")
    print(f"RERUN_VIEW_DONE {A.group}: {man['view']} (manifest {Path(out) / 'view_manifest.json'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
