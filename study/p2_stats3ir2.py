"""IR-anchor reading with the published values of the versions of record (addendum 1f part 4, 1F-SP4-1/2).

Runs the registered study/p2_stats3ir.py unchanged (refuses unless its file MD5 is 4e12b7104cae0e64b88644b3d8cb970a)
and only replaces its published-value table:
  * primary (PUB): sparseKT SIGIR '23 Table 1 and AT-DKT WWW '23 Table 2, the versions of record. They differ from
    the arXiv values only for the two sparseKT variants (AS2015 soft 0.7379, topK 0.7501; NIPS34 soft 0.8033,
    topK 0.8043); SAKT, DKT and AT-DKT are identical in both versions;
  * alongside (PUB_ARXIV): the arXiv 2407.17097v1 / 2302.07942v1 values the original table held, reported next to
    the primary ones (gain rows: published_gain_arxiv; absolute rows: published_arxiv, band and shift).
Verdicts never use published values (1F-IRA-12), so every verdict, interval and Holm p equals p2_stats3ir.py on
the same inputs (fixture study/test_p2_stats3ir2.py).
python -I study/p2_stats3ir2.py [same arguments as p2_stats3ir.py]
"""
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
BASE = HERE / "p2_stats3ir.py"
BASE_MD5 = "4e12b7104cae0e64b88644b3d8cb970a"


def base_ok(path=BASE, md5=BASE_MD5):
    return _reg_md5(Path(path).read_bytes()) == md5


if not base_ok():
    print("p2_stats3ir.py is not the registered file (MD5 4e12b710...): refusing to run", flush=True)
    sys.exit(4)

sys.path.insert(0, str(HERE))
import p2_stats3 as S3  # noqa: E402
import p2_stats3ir as IR  # noqa: E402

PUB_ARXIV = dict(IR.PUB)
PUB_ARXIV_SRC = IR.PUB_SRC
RECORD = {("sparsekt_soft", "assist2015"): 0.7379, ("sparsekt_topk", "assist2015"): 0.7501,
          ("sparsekt_soft", "nips_task34"): 0.8033, ("sparsekt_topk", "nips_task34"): 0.8043}
PUB = dict(PUB_ARXIV)
PUB.update(RECORD)
PUB_SRC = ("versions of record: sparseKT SIGIR '23 (doi 10.1145/3539618.3592073) Table 1, AT-DKT WWW '23 "
           "(doi 10.1145/3543507.3583866) Table 2 (addendum 1f part 4); arXiv 2407.17097v1 / 2302.07942v1 values reported alongside")
GAIN_KEY = "gains (decision cells; Holm family = the gains judged here)"
ABS_KEY = "absolute values (described only; C3)"


def gain(pub, fam, ds):
    if fam == "sparsekt":
        return (pub[("sparsekt_soft", ds)] + pub[("sparsekt_topk", ds)]) / 2 - pub[("sakt", ds)]
    return pub[("atdkt", ds)] - pub[("dkt", ds)]


_read_ira = IR.read_ira


def read_ira2(R):
    _read_ira(R)                                    # registered reading, with IR.PUB = PUB (versions of record)
    t = R.res["tables"]
    for g in t[GAIN_KEY]:
        g["published_gain_arxiv"] = gain(PUB_ARXIV, g["family"], g["dataset"])
    for x in t[ABS_KEY]:
        p = PUB_ARXIV.get((x["arm"], x["dataset"]))
        ok = S3.band(p, x["mean"], x["seed_sd"], x["n"]) if p is not None else None
        x["published_arxiv"] = p
        x["band_arxiv (described)"] = None if ok is None else S3.LAB["within" if ok else "outside"]
        x["env_shift_arxiv (ours - published arXiv, described)"] = (x["mean"] - p) if (x["mean"] is not None and p is not None) else None
    t["published_source_arxiv"] = PUB_ARXIV_SRC
    R.res["p2_stats3ir2_md5"] = IR.md5_lf(Path(__file__))
    R.md[0] = "# This study, IR conference anchors (study/p2_stats3ir2.py over p2_stats3ir.py; versions of record; AUC x 100 unless noted)"
    R.md += ["", "## arXiv revision values, described next to the versions of record (addendum 1f part 4)", ""]
    for g in t[GAIN_KEY]:
        R.md.append(f"- {g['family']} {g['dataset']}: published gain, version of record {S3.fmt(g['published_gain'])}; "
                    f"arXiv revision {S3.fmt(g['published_gain_arxiv'])}")
    for x in t[ABS_KEY]:
        if x["published_arxiv"] is not None and x["published_arxiv"] != x["published"]:
            R.md.append(f"- {x['dataset']} {x['arm']}: arXiv revision {S3.fmt(x['published_arxiv'])}; {x['band_arxiv (described)']}; "
                        f"shift {S3.fmt(x['env_shift_arxiv (ours - published arXiv, described)'])}")


IR.PUB, IR.PUB_SRC, IR.read_ira = PUB, PUB_SRC, read_ira2


if __name__ == "__main__":
    sys.exit(IR.main(sys.argv[1:]))
