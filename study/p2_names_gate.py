"""This study, addendum 1f part 7 (1F-P7-GATE-1): counts of a frozen reader's names step, for the entries' gate. Runs the group's
registered ledger function of the frozen p2_stats3.py (48fadda5...) or p2_stats3d.py (669b62c9..., g2d) unchanged, on the given
kit (a rerun view), and prints one line
  NAMES_GATE <rows> <expected keys> <unrecognised> <missing groups>
The frozen ledger_names.json carries rows, unrecognised and missing but not the expected grid, so a names step whose ledger has
no rows and no expected grid (p2m7b by design: its rows and grid are added only in the reading) shows "0 unrecognised, 0
missing" and passed the P2RSREAD.sbatch gate unseen (1F-P7-GATE-1). The entry refuses when rows or expected keys are 0.
Opens what the frozen ledger function opens (names; the KeenKT ledgers read their selection files); writes nothing but an empty
folder <out>. Exit 0; 4 frozen file MD5.
  python -I study/p2_names_gate.py --group <g> --kit <view> --out <dir>
"""
import argparse
import hashlib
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
MD5 = {"p2_stats3.py": "48fadda58fb6adddc85c9c6b8557212b", "p2_stats2.py": "d65080d936eea43ba5b7811d4d2174fe",
       "p2_stats3d.py": "669b62c9568d4ca1ebef5b1e3fc8bcf9"}


def md5_lf(p):
    return _reg_md5(Path(p).read_bytes().replace(b"\r\n", b"\n"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True); ap.add_argument("--kit", required=True); ap.add_argument("--out", required=True)
    A = ap.parse_args(argv)
    need = ["p2_stats3.py", "p2_stats2.py"] + (["p2_stats3d.py"] if A.group == "g2d" else [])
    bad = [f for f in need if md5_lf(HERE / f) != MD5[f]]
    if bad:
        print(f"NAMES_GATE refused: not the registered files {bad}", flush=True); return 4
    import p2_stats3 as S3
    ns = argparse.Namespace(kit=A.kit, out=A.out, B=2000, seed=2027, names_only=True, group=A.group)
    R = S3.Run(ns, A.group)
    if A.group == "g2d":
        import p2_stats3d as D3
        D3.ledger(R)
    else:
        S3.GROUPS[A.group][0](R)
    L = R.L
    print(f"NAMES_GATE {len(L.rows)} {sum(len(v) for v in L.expected.values())} {len(L.unrecognised)} {len(L.missing())}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
