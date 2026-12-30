"""Regenerate aggregate tables in a new private directory from authorized files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import json
import os
from align import DATA, ingest
from compare import summarize, save
from inference import check, compile_scan

def run(spec, destination, jobs):
    check(1<=jobs<=4, "choose one to four workers")
    os.umask(0o077)
    destination.mkdir(exist_ok=False)
    internal = destination/"private"
    internal.mkdir()
    output = destination/"tables"
    output.mkdir()
    lib = compile_scan(internal/"scan.so")
    coverage, native = [],[]
    for name in DATA:
        work = internal/name
        work.mkdir()
        rows, original = ingest(name,spec[name],work)
        coverage.extend(rows)
        native.extend(original)
    tables = {"alignment":coverage,"native":native}
    for name in DATA:
        for key,rows in summarize(name,internal/name,native,lib,jobs).items():
            tables.setdefault(key,[]).extend(rows)
    for k,rows in tables.items():
        save(output/(k+".csv"),rows)

if __name__=="__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("manifest",type=Path)
    cmd.add_argument("new_directory",type=Path)
    cmd.add_argument("--workers",type=int,default=1)
    args = cmd.parse_args()
    run(json.loads(args.manifest.read_bytes()),args.new_directory,args.workers)
