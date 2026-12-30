"""Run only the named synthetic CPU suites and report missing capabilities as skips."""
import csv
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def links_available():
    try:
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "src").mkdir()
            (base / "file").touch()
            (base / "dirlink").symlink_to(base / "src", target_is_directory=True)
            (base / "filelink").symlink_to(base / "file")
            return (base / "dirlink").is_dir() and (base / "filelink").is_file()
    except (OSError, NotImplementedError):
        return False


def main():
    with (ROOT / "supplement/reader_suites.tsv").open(encoding="utf8") as f:
        suites = list(csv.DictReader(f, delimiter="\t"))
    names = {r["file"] for r in suites}
    inventory = {p.relative_to(ROOT).as_posix() for p in (ROOT / "study").rglob("test_*.py")}
    if names != inventory or len(suites) != len(names):
        raise RuntimeError("unclassified or duplicate suite")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", WANDB_MODE="disabled", HF_HUB_OFFLINE="1")
    can_link = links_available()
    passed, skipped, failed = [], [], []
    for row in suites:
        rel = row["file"]
        path = (ROOT / rel).resolve()
        if ROOT / "study" not in path.parents or not path.name.startswith("test_"):
            raise RuntimeError("unsafe fixture path")
        reasons = []
        if "a5000" in path.name or row["mode"] == "archive":
            reasons.append("historical card and private scheduler only")
        if row["links"] == "yes" and not can_link:
            reasons.append("file and directory symlink permission required")
        for pkg in row["imports"].split():
            if importlib.util.find_spec(pkg) is None:
                reasons.append("unavailable dependency " + pkg)
        if row["pykt_tree"] == "yes" and not (ROOT / "pykt-toolkit/pykt").is_dir():
            reasons.append("pyKT source checkout required beside study/")
        if reasons:
            print("SKIP", rel, ", ".join(reasons), flush=True)
            skipped.append(rel)
            continue
        print("RUN ", rel, flush=True)
        try:
            r = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(path)], cwd=ROOT,
                               env=env, timeout=300, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except subprocess.TimeoutExpired:
            print("FAIL", rel, "timeout")
            failed.append(rel)
            continue
        if r.returncode:
            print("FAIL", rel, "exit", r.returncode)
            print(r.stdout[-1200:].decode("utf8", "replace"))
            failed.append(rel)
        else:
            print("PASS", rel, row["scope"])
            passed.append(rel)
    print("Reader suites", len(passed), "passed", len(skipped), "skipped", len(failed), "failed")
    return int(bool(failed) or not passed)


if __name__ == "__main__":
    sys.exit(main())
