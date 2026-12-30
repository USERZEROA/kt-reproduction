"""CPU, Python >=3.10, standard library. Checks the public post hoc layer and synthetic examples.
It does not recalculate historical predictions or bootstrap intervals.
"""
import csv
import hashlib
import itertools
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
import make_tables as tables
import recompute_verdicts as decisions
from test_repo import exact_paths


def require(test, explanation):
    if not test:
        raise ValueError(explanation)


def digest_tree(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*") if p.is_file()}


def replay():
    base = ROOT / "supplement/posthoc"
    lines = (base / "derived.sha256").read_text(encoding="utf8").splitlines()
    expected = {path: h for h, path in (line.split("  ", 1) for line in lines)}
    require(len(expected) == len(lines) == 16, "derived file list is incomplete or duplicated")
    require(digest_tree(base / "derived") == expected, "distributed derived files differ from their manifest")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-I", "-B", str(ROOT / "scripts/evidence.py"), "--out", tmp], check=True)
        require(digest_tree(Path(tmp)) == expected, "post hoc replay differs in paths or bytes")
    print("PASS  post hoc file set and hashes", len(expected))


def hierarchy():
    """Recount the historical hierarchy, conditional on supplied validation and asset evidence."""
    def read(name):
        with (ROOT / name).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    models = read("results/audit/models.csv")
    totals = read("results/audit/counts.csv")
    batch = read("supplement/posthoc/derived/batch.csv")
    key = lambda r: (r["dataset"], r["model"])
    marks = {key(r): r for r in batch}
    require(len(models) == len(batch) == len(marks) == 64 and {key(r) for r in models} == set(marks),
            "missing or duplicate model/dataset")
    require(len(totals) == 2 and {r["dataset"] for r in totals} == {d for d, _ in marks}, "datasets")
    for summary in totals:
        dataset = summary["dataset"]
        counts = dict.fromkeys(["N_G4", "N_val", "N_up", "N_nat", "effective_coverage"], 0)
        same = 0
        for row in (r for r in models if r["dataset"] == dataset):
            mark = marks[key(row)]
            g4 = row["registered_outcome"] == "pass"
            val = g4 and row["readout"] == "verified"
            upstream = val and row["asset"] in ("none", "upstream")
            native = upstream and row["native_check"] == "ok"
            require(mark["asset"] == row["asset"] and int(mark["N_nat"]) == native, "native evidence")
            require(int(mark["same_implementation"]) <= int(native), "strict flag outside native set")
            for k, flag in zip(("N_G4", "N_val", "N_up", "N_nat"), (g4, val, upstream, native)):
                require(int(row["in_" + k]) == flag, (key(row), k))
                counts[k] += flag
            same += int(mark["same_implementation"])
            counts["effective_coverage"] += int(row["effective_coverage_pass"])
        require(all(int(summary[k]) == count for k, count in counts.items()), "coverage totals")
        print("PASS  historical recount", dataset, counts, "same edit", same)


def public_layout_example():
    """Exercise command construction in a clean tree containing no trainer or data."""
    import shutil
    import ast
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        study = work / "study"
        study.mkdir()
        for name in ("p2m7_dn.py", "p2m7_released_cfg.json"):
            shutil.copyfile(ROOT / "study" / name, study / name)
        for arguments, folder, trainer in [
                (["released", "assist2009", "0", "rel"], "D_srel", "kt20b_pykt_baselines.py"),
                (["grid", "assist2009", "0", "1", "0.001", "0.1"], "B_s1_lr0.001_do0.1", "kt20_pykt_baselines.py")]:
            destination = work / folder / "assist2009_denoisekt_f0"
            cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(study / "p2m7_dn.py"),
                   *arguments, str(destination), "--dry"]
            proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, encoding="utf8", check=True)
            require(str(study.resolve() / trainer) in proc.stdout and (ROOT / "study" / trainer).is_file()
                    and not destination.exists(), "dry command does not resolve the public driver")
    for driver in ("p2ir_run.py", "p2rt_akt_run.py"):
        tree = ast.parse((ROOT / "study" / driver).read_text(encoding="utf8"))
        choices = [node.value for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "KT20" for t in node.targets)]
        require(len(choices) == 2 and isinstance(choices[1], ast.IfExp)
                and ast.unparse(choices[1].orelse) == "HERE / KT20.name", "public trainer fallback")
    print("PASS  dry configuration commands and static trainer locations")


def order_example():
    """A source anchor independent of the order of the manuscript snapshot."""
    anchor = float(tables.published()[("KeenKT", "AUC", "algebra2005")])
    record, = [r for r in tables.rows("keenkt/reproduction.csv")
               if r["config"] == "G1X" and r["dataset"] == "algebra2005"]
    mean = float(record["mean_auc"])
    sd = float(record["seed_sd"])
    signed = (anchor / 100 - mean) / sd
    require(anchor == 93.46 and abs(signed - float(record["published_minus_mean_in_sd"])) < 1e-10,
            "G1X signed SD gap")
    expected = f"AL05 {100*mean:.2f} vs {anchor:.2f} ({signed:.1f} SD, inside)"
    require(any(expected in row for row in tables.table_keen()), "G1X local and published order")
    print("PASS  local then published G1X values with signed gap")


def regression():
    require(exact_paths({"a", "b"}, ["b", "c"]) == (["a"], ["c"]), "both differences required")
    keys = [("sparsekt", "assist2015"), ("sparsekt", "nips_task34"), ("atdkt", "algebra2005"),
            ("atdkt", "bridge2algebra2006"), ("atdkt", "nips_task34")]
    raw = [0.01, 0.02, 0.08, 0.10, 0.75]
    adjusted = [0.05, 0.08, 0.24, 0.24, 0.75]
    model = [dict(family=f, dataset=d, boot={"p": p}, p_holm_erratum=q)
             for (f, d), p, q in zip(keys, raw, adjusted)]
    comparison = [dict(family=f, dataset=d, p_raw=0., p_holm_erratum=0.) for f, d in keys]
    source = "gains_erratum_version (Holm over five; four from the first reading)"
    streams = {source: model, "shared-substream version (erratum Holm)": comparison}
    p, q = decisions.ir_family(streams)
    require(p == raw and q == adjusted and all(abs(x-y) < 1e-12 for x, y in zip(decisions.holm(p), adjusted)),
            "wrong IR stream or Holm adjustment")
    for invalid in [model[:-1], model[:-1] + [model[0]]]:
        try:
            decisions.ir_family({source: invalid})
        except ValueError:
            continue
        raise ValueError("incomplete IR set accepted")

    def observations(*states):
        return {"toy": {"cells": dict(zip(("x@1", "x@0.01", "x@0.0001"), states))}}
    matrix = {"first": observations("D", "D", "M"), "second": observations("M", "NA", "NB")}
    require(tables.per_dataset(matrix, "first", "x") == (2, 3), "asymmetric control A")
    require(tables.per_dataset(matrix, "second", "x") == (0, 1), "asymmetric control B")
    print("PASS  missing/extra paths, distinct IR streams, duplicate IR row and asymmetric controls")


def paired_example():
    """Each learner supplies one positive and one negative. Event ids must match before pairing."""
    labels = {(u, e): e for u in range(3) for e in (0, 1)}
    first = dict(zip(labels, [.1, .7, .2, .6, .4, .9]))
    second = dict(reversed(list(zip(labels, [.6, .3, .5, .5, .7, .2]))))
    require(labels.keys() == first.keys() == second.keys(), "unequal events")

    def auc(keys, scores):
        pos = [scores[k] for k in keys if labels[k]]
        neg = [scores[k] for k in keys if not labels[k]]
        wins = sum((a > b) + .5 * (a == b) for a in pos for b in neg)
        return wins / (len(pos) * len(neg))

    def gap(users):
        keys = [(u, e) for u in users for e in (0, 1)]
        return auc(keys, first) - auc(keys, second)
    draws = sorted(gap(users) for users in itertools.product(range(3), repeat=3))
    ci = [draws[math.ceil(p * len(draws)) - 1] for p in (.025, .975)]
    label = decisions.gain_label(ci)
    require(len(draws) == 27 and ci == [.5, 1.] and label == "增益方向复现", "paired example")
    print("PASS  synthetic paired AUC gap", gap(range(3)), "exact cluster-bootstrap interval", ci,
          "positive direction")


def zero_example():
    """Test only the frequency transformation. This is independent of any upstream model."""
    try:
        math.floor(10 * math.log2(0))
    except ValueError:
        pass
    else:
        raise ValueError("unexpected finite unmodified zero index")
    for weights, expected in [([0., 0.], 0), ([0., 2.], 10), ([1., 1.], 10)]:
        adapted = weights.copy()
        if sum(weights) == 0:
            adapted[0] = 1.
        require(math.floor(10 * math.log2(sum(adapted))) == expected, "adapted embedding index")
        require(sum(weights) == 0 or adapted == weights, "supported weights changed")
    print("PASS  synthetic zero-frequency index only")


if __name__ == "__main__":
    replay()
    hierarchy()
    regression()
    order_example()
    public_layout_example()
    paired_example()
    zero_example()
