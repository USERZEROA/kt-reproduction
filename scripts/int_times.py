"""Write the whole-number times of pyKT's split files as integers.

pyKT's converters write some times as 778000.0, and its data loaders call int() on the text, which fails. This script
rewrites the columns timestamps and usetimes of the sequence files in one data directory. Nothing else changes, and
files without such values are left alone. Run it after pyKT's split.

python -I scripts/int_times.py <data directory of one dataset>
"""
import csv
import os
import re
import sys
from pathlib import Path

NAMES = ("train_valid_sequences.csv", "test_sequences.csv", "test_window_sequences.csv", "test_question_sequences.csv",
         "test_question_window_sequences.csv", "train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv",
         "test_window_sequences_quelevel.csv")
FLOAT = re.compile(r"(?<=\d)\.0(?=,|$)")


def rewrite(path):
    """True if the file was rewritten. The first 49 data rows decide whether it holds such values."""
    with open(path, encoding="utf8", newline="") as fh:
        head = next(csv.reader([fh.readline()]))
        cols = [i for i, c in enumerate(head) if c in ("timestamps", "usetimes")]
        rows = csv.reader(fh)
        if not any(FLOAT.search(row[i]) for _, row in zip(range(49), rows) for i in cols):
            return False
    part = path.with_name(path.name + ".part")
    with open(path, encoding="utf8", newline="") as fh, open(part, "w", encoding="utf8", newline="") as out:
        out.write(fh.readline())
        rows, writer = csv.reader(fh), csv.writer(out, lineterminator="\n")
        for row in rows:
            for i in cols:
                row[i] = FLOAT.sub("", row[i])
            writer.writerow(row)
    os.replace(part, path)
    return True


def main():
    csv.field_size_limit(2 ** 31 - 1)
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit(__doc__)
    found = [p for p in (Path(sys.argv[1]) / n for n in NAMES) if p.is_file()]
    if not found:
        sys.exit("no sequence files in " + sys.argv[1])
    for p in found:
        print("rewritten " if rewrite(p) else "unchanged ", p.name, flush=True)


if __name__ == "__main__":
    main()
