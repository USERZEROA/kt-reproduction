"""Repository checks, standard library only (CPU, a few seconds):

    python -I tests/test_repo.py                       # checks 1-6 on the shipped frozen_outputs/
    python -I tests/test_repo.py --src <originals>      # check 5 on the registered originals instead (their holder)

1. every table input listed in FROZEN.json has the recorded SHA-256;
2. the tree hashes in FROZEN.json equal the SHA-256 of the per-file lists in frozen/ (the stated method);
3. scripts/make_tables.py --check: the rebuilt tables equal the manuscript tables row for row;
4. the "48 missing" of results/audit/g4e/ledger.md: the 48 keys reported missing are exactly the 48 audit files
   present in the same ledger (role "audit_file"), and every one of them is bound in binding.json;
5. scripts/extract_summaries.py run on the frozen outputs (default: the public copies in frozen_outputs/, checked
   against frozen_outputs/MANIFEST.tsv) reproduces exactly the designated extraction subset byte for byte;
6. scripts/recompute_verdicts.py: 28 local labels, three gain families and the registered abstract counts
   recomputed from the frozen outputs agree with the frozen values.
"""
import argparse
import csv
import filecmp
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAIL.append(name)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def exact_paths(want, paths):
    got = set(paths)
    return sorted(want - got), sorted(got - want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "frozen_outputs"))
    A = ap.parse_args()
    frozen = json.loads((ROOT / "FROZEN.json").read_text(encoding="utf-8"))

    bad = [r for r, h in frozen["table_inputs"]["files"].items() if sha(ROOT / r) != h]
    check("1 table inputs match FROZEN.json", not bad, f"{len(frozen['table_inputs']['files'])} files; mismatched {bad}")
    bad = [r for r, h in frozen["results_files"].items() if sha(ROOT / r) != h]
    check("1b all result files match FROZEN.json", not bad, f"{len(frozen['results_files'])} files; mismatched {bad}")

    with (ROOT / "supplement/coverage.tsv").open(encoding="utf-8") as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    catalog = {row["path"]: row["sha256"] for row in records}
    tree = {p.relative_to(ROOT).as_posix() for p in (ROOT / "results").rglob("*") if p.is_file()}
    check("1c closed result inventory", len(catalog) == len(records) == 54 and
          catalog == frozen["results_files"] and set(catalog) == tree)
    expected = {row["path"] for row in records if row["category"] == "extracted"}
    check("1d extraction contract", len(expected) == 38)
    for name, t in frozen["source_trees"].items():
        if "file_list" not in t:
            continue
        lst = ROOT / t["file_list"]
        n = len(lst.read_text(encoding="utf-8").splitlines())
        check(f"2 tree hash of {name} = SHA-256 of {t['file_list']}", sha(lst) == t["tree_sha256"] and n == t["files"],
              f"{n} files")
        if "bundled_data" in t:
            d = t["bundled_data"]
            check(f"2 tree hash of {name} data", sha(ROOT / d["file_list"]) == d["tree_sha256"])

    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "make_tables.py"), "--check"],
                       capture_output=True, text=True, encoding="utf-8")
    last = [ln for ln in r.stdout.splitlines() if ln.startswith("rows compared")]
    check("3 make_tables.py --check", r.returncode == 0, last[0] if last else r.stdout[-300:] + r.stderr[-300:])

    g = ROOT / "results" / "audit" / "g4e"
    led = json.loads((g / "ledger.json").read_text(encoding="utf-8"))
    missing = set(next(iter(led["missing"].values())))
    present = {" | ".join([x["dataset"], x["model"], x["version"], x["budget"], x["fold"], x["seed"]])
               for x in led["rows"] if x["role"] == "audit_file"}
    files = {x["path"] for x in led["rows"] if x["role"] == "audit_file"}
    bind = json.loads((g / "binding.json").read_text(encoding="utf-8"))
    bound = {f for s in bind["slots"].values() if s["state"] == "绑定" for f in s["files"]}
    check("4 ledger 'missing 48' = the 48 audit files present", missing == present and len(missing) == 48,
          f"missing {len(missing)}, present {len(present)}")
    check("4 all 48 audit files bound in binding.json", files <= bound and len(bind["slots"]) == 125,
          f"slots {len(bind['slots'])}, bound files {len(bound)}")

    if True:
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "extract_summaries.py"), "--src", A.src,
                                "--out", td], capture_output=True, text=True, encoding="utf-8")
            diffs = []
            for p in Path(td).rglob("*"):
                if p.is_file():
                    q = ROOT / "results" / p.relative_to(td)
                    if not q.exists() or not filecmp.cmp(p, q, shallow=False):
                        diffs.append(str(p.relative_to(td)))
            got = {"results/" + p.relative_to(td).as_posix() for p in Path(td).rglob("*") if p.is_file()}
            missing, extra = exact_paths(expected, got)
            check("5 exact extraction subset", r.returncode == 0 and not (diffs or missing or extra),
                  f"{len(got)} files; missing {missing}; extra {extra}; differing {diffs}; {r.stderr[-200:]}")

    r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(ROOT / "scripts" / "recompute_verdicts.py")],
                       capture_output=True, text=True, encoding="utf-8")
    last = [ln for ln in r.stdout.splitlines() if ln.startswith("-- labels")]
    check("6 recompute_verdicts.py: labels, Holm families and abstract counts from the frozen outputs", r.returncode == 0,
          (last[0][3:] if last else "") + ("" if r.returncode == 0 else r.stdout[-600:] + r.stderr[-300:]))

    print(f"{'ALL PASSED' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
