"""This study, G5 erratum ERR-G5-11: the single --content_evidence file of the g5 reading, merged by a rule fixed before the
A5000 record exists:
  * the 30 DenoiseKT entries come from the CPU record of ERR-G5-10 (p2_g5_content_record.py);
  * the 30 QIKT entries come from the A5000 record of ERR-G5-11 (p2_g5_content_record_a5000.py).
Entries are copied verbatim; nothing is recomputed; nothing under p2_results/rescore_r2/g5_que is opened; no digest of
one record is compared with a digest of the other.  The CPU record's 30 QIKT entries are left out (only their number is
written).  The reader p2_stats3g5d.py (version 4) uses only the 'keys' map of the file.
Refused, nothing written (exit 4), when:
  * this file or the fixture is not the latest G5-CONTENT-MERGE entry of the stamped copy, or the CPU record's MD5 is not
    the one that entry pins;
  * the CPU record was not written by the ERR-G5-10 script (latest G5-CONTENT-RECORD entry), on device 'cpu', or the A5000
    record not by the wrapper of the latest G5-CONTENT-RECORD-A5000 entry (with the same inner script) on 'cuda' /
    NVIDIA RTX A5000;
  * a JSON object of either record repeats a key; either record lists a problem; a key lies outside the 60 registered
    keys; the CPU record lacks one of the 60 keys; the A5000 record lacks one of the 30 QIKT keys or carries any
    DenoiseKT key (a second source for a key);
  * an entry is not kind 'quantized' with p_grid 256 and p_margin 2e-5, or has fields other than the record's;
  * the provenance fields (checkpoint, ckpt_model_md5, record_file, record_line) of a QIKT key differ between the two
    records (the two runs did not score the same checkpoint).
Exit 2 when --out exists.  Deterministic: keys sorted, no time stamp, host or job inside the file; the same inputs and
arguments give the same bytes (LF line ends).  The MD5 of the merged file is printed and written to the access ledger.
python -I study/p2_g5_content_merge.py --kit . --erratum ours/prereg/<stamped copy> \
       [--a5000 p2_results/g5_content_record_a5000/content_record.json] \
       [--out p2_results/g5_content_record_merged/content_record_merged.json] [--access_ledger logs/p2_access_ledger.tsv]
(--cpu defaults to the path named in the G5-CONTENT-MERGE entry.)
"""
import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_g5_content_record_a5000 as W  # noqa: E402   (no torch at import; only constants and the entry parser)

FIXTURE = HERE / "tests_1e" / "test_p2_g5_content_record_a5000.py"
DN_DS = ("assist2009", "nips_task34", "ednet")
ALL_KEYS = [(ds, m, f, s) for ds in DN_DS for m in ("qikt", "denoisekt") for f in range(5) for s in (1, 2)]
DN_KEYS = [k for k in ALL_KEYS if k[1] == "denoisekt"]
ENTRY_FIELDS = {"kind", "n", "struct_sha256", "q_sha256", "ambiguous_idx", "p_grid", "p_margin", "rows_dropped", "checkpoint",
                "ckpt_model_md5", "record_file", "record_line"}
PROVENANCE = ("checkpoint", "ckpt_model_md5", "record_file", "record_line")
RX_REC = re.compile(r"^G5-CONTENT-RECORD \| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) [A-Z]{3} \| script (\S+) ([0-9a-f]{32}) "
                    r"\| fixture (\S+) ([0-9a-f]{32})\s*$")
RX_MERGE = re.compile(r"^G5-CONTENT-MERGE \| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) [A-Z]{3} \| script (\S+) ([0-9a-f]{32}) "
                      r"\| fixture (\S+) ([0-9a-f]{32}) \| cpu_record (\S+) ([0-9a-f]{32})\s*$")


class Refused(Exception):
    pass


def _no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise Refused(f"a JSON object repeats the key {k!r}")
        d[k] = v
    return d


def load_strict(p):
    return json.loads(Path(p).read_text(encoding="utf-8"), object_pairs_hook=_no_dup)


def rel(p, kit):
    q = Path(p).resolve()
    try:
        return q.relative_to(kit).as_posix()
    except ValueError:
        return q.as_posix()


def check_entries(keys, want, src):
    for k in sorted(keys):
        e = keys[k]
        if not isinstance(e, dict) or set(e) != ENTRY_FIELDS:
            raise Refused(f"{src} entry {k}: fields {sorted(e) if isinstance(e, dict) else type(e).__name__} are not the record's")
        if e["kind"] != "quantized" or e["p_grid"] != 256 or e["p_margin"] != 2e-5:
            raise Refused(f"{src} entry {k}: kind {e['kind']}, p_grid {e['p_grid']}, p_margin {e['p_margin']} (want quantized, 256, 2e-05)")
    got = set(keys)
    unknown = sorted(got - {W.key_str(x) for x in ALL_KEYS})
    if unknown:
        raise Refused(f"{src} has keys outside the 60 registered keys: {unknown}")
    miss = sorted({W.key_str(x) for x in want} - got)
    if miss:
        raise Refused(f"{src} lacks {len(miss)} key(s): {miss}")


def merge(kit, erratum, fixture, cpu_path, a5k_path):
    """(merged dict, notes); raises Refused."""
    text = Path(erratum).read_text(encoding="utf-8", errors="replace")
    mm, p1 = W.latest_entry(text, RX_MERGE, "G5-CONTENT-MERGE")
    mr, p2 = W.latest_entry(text, RX_REC, "G5-CONTENT-RECORD")
    ma, p3 = W.latest_entry(text, W.RX_ENTRY, "G5-CONTENT-RECORD-A5000")
    for p in (p1, p2, p3):
        if p:
            raise Refused(p)
    me, fx = W.md5_raw(__file__), W.md5_raw(fixture) if Path(fixture).is_file() else "missing"
    if (me, fx) != (mm.group(3), mm.group(5)):
        raise Refused(f"merge script {me} / fixture {fx} are not the effective G5-CONTENT-MERGE entry of {mm.group(1)} ({mm.group(3)} / {mm.group(5)})")
    if W.md5_raw(W.__file__) != ma.group(3):
        raise Refused(f"the wrapper module imported here ({W.md5_raw(W.__file__)}) is not the effective G5-CONTENT-RECORD-A5000 script {ma.group(3)}")
    cpu_path = Path(cpu_path) if cpu_path else Path(kit) / mm.group(6)
    for nm, p in (("CPU record", cpu_path), ("A5000 record", a5k_path)):
        if not Path(p).is_file():
            raise Refused(f"{nm} absent: {p}")
    cpu_md5, a5k_md5 = W.md5_raw(cpu_path), W.md5_raw(a5k_path)
    if cpu_md5 != mm.group(7):
        raise Refused(f"CPU record MD5 {cpu_md5} is not the one the G5-CONTENT-MERGE entry pins ({mm.group(7)})")
    cpu, a5k = load_strict(cpu_path), load_strict(a5k_path)
    if cpu.get("script_md5") != mr.group(3) or cpu.get("device") != "cpu" or cpu.get("p_grid") != 256 or cpu.get("p_margin") != 2e-5:
        raise Refused(f"CPU record: script_md5 {cpu.get('script_md5')} (want {mr.group(3)}), device {cpu.get('device')} (want cpu), "
                      f"p_grid {cpu.get('p_grid')}, p_margin {cpu.get('p_margin')}")
    gpu = (a5k.get("gpu") or {}).get("gpu_name")
    if (a5k.get("wrapper_md5") != ma.group(3) or a5k.get("script_md5") != mr.group(3) or a5k.get("inner_script_md5") != mr.group(3)
            or a5k.get("device") != "cuda" or gpu != W.GPU_NAME or a5k.get("p_grid") != 256 or a5k.get("p_margin") != 2e-5):
        raise Refused(f"A5000 record: wrapper_md5 {a5k.get('wrapper_md5')} (want {ma.group(3)}), script_md5 {a5k.get('script_md5')} (want "
                      f"{mr.group(3)}), device {a5k.get('device')}, gpu {gpu}, p_grid {a5k.get('p_grid')}, p_margin {a5k.get('p_margin')}")
    for nm, r in (("CPU record", cpu), ("A5000 record", a5k)):
        if r.get("problems"):
            raise Refused(f"{nm} lists problems for {sorted(r['problems'])}")
        if not isinstance(r.get("keys"), dict):
            raise Refused(f"{nm} has no keys map")
    dn_in_a5k = sorted(k for k in a5k["keys"] if k.split("|")[1:2] == ["denoisekt"])
    if dn_in_a5k:
        raise Refused(f"the A5000 record carries DenoiseKT key(s) {dn_in_a5k}: two sources for one key")
    check_entries(cpu["keys"], ALL_KEYS, "CPU record")
    check_entries(a5k["keys"], W.QIKT_KEYS, "A5000 record")
    if len(cpu["keys"]) != len(ALL_KEYS) or len(a5k["keys"]) != len(W.QIKT_KEYS):
        raise Refused(f"key counts {len(cpu['keys'])} / {len(a5k['keys'])} (want 60 / 30)")
    for key in W.QIKT_KEYS:
        k = W.key_str(key)
        diff = [f for f in PROVENANCE if cpu["keys"][k][f] != a5k["keys"][k][f]]
        if diff:
            raise Refused(f"{k}: provenance fields {diff} differ between the CPU and the A5000 record")
    keys, source = {}, {}
    for key in sorted(ALL_KEYS, key=W.key_str):
        k = W.key_str(key)
        src = "a5000" if key[1] == "qikt" else "cpu"
        keys[k] = copy.deepcopy((a5k if src == "a5000" else cpu)["keys"][k])
        source[k] = src
    kit = Path(kit).resolve()
    rec = {"source": "merged content record of the g5 reading (G5 erratum ERR-G5-11): DenoiseKT entries from the CPU record "
                     "(ERR-G5-10), QIKT entries from the NVIDIA RTX A5000 record (ERR-G5-11); entries copied verbatim",
           "script": "p2_g5_content_merge.py", "script_md5": me, "fixture_md5": fx, "entry_stamp": mm.group(1),
           "rule": {"denoisekt": "cpu", "qikt": "a5000"},
           "inputs": {"cpu": {"file": rel(cpu_path, kit), "md5": cpu_md5, "script_md5": cpu.get("script_md5"), "device": cpu.get("device")},
                      "a5000": {"file": rel(a5k_path, kit), "md5": a5k_md5, "wrapper_md5": a5k.get("wrapper_md5"),
                                "script_md5": a5k.get("script_md5"), "device": a5k.get("device"), "gpu_name": gpu}},
           "p_grid": 256, "p_margin": 2e-5, "left_out": {"cpu_record_qikt_entries": len(W.QIKT_KEYS)},
           "key_source": source, "keys": keys}
    return rec, {"cpu_md5": cpu_md5, "a5k_md5": a5k_md5, "me": me}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--erratum", required=True)
    ap.add_argument("--fixture", default=str(FIXTURE)); ap.add_argument("--cpu", default="")
    ap.add_argument("--a5000", default="p2_results/g5_content_record_a5000/content_record.json")
    ap.add_argument("--out", default="p2_results/g5_content_record_merged/content_record_merged.json")
    ap.add_argument("--access_ledger", default="")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    kit = Path(A.kit).resolve()
    res = lambda p: Path(p) if Path(p).is_absolute() else kit / p
    out = res(A.out)
    if out.exists() or out.is_symlink():
        print(f"REFUSED: {A.out} exists (one merged record only; the coordinator decides); nothing written", flush=True)
        return 2
    try:
        rec, notes = merge(kit, A.erratum, A.fixture, res(A.cpu) if A.cpu else "", res(A.a5000))
    except Refused as e:
        print(f"REFUSED: {e}; nothing written", flush=True)
        return 4
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    om = W.md5_raw(out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    if A.access_ledger:
        led = Path(A.access_ledger)
        led.parent.mkdir(parents=True, exist_ok=True)
        with open(led, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\tg5\tcontent_merge\tp2_g5_content_merge.py {notes['me']}\tjob "
                     f"{os.environ.get('SLURM_JOB_ID', '')}\tcpu record {notes['cpu_md5']}; a5000 record {notes['a5k_md5']}; merged md5 {om}; g5_que opened 0\n")
    print(f"P2_G5_CONTENT_MERGE_DONE: 60 keys (DenoiseKT 30 from the CPU record {notes['cpu_md5']}, QIKT 30 from the A5000 record "
          f"{notes['a5k_md5']}); {A.out} md5 {om} sha256 {sha}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
