"""Count the records of FINER's bundled ASSISTments 2009 file that repeat the previous question under another skill.

FINER's file lists skills but no question ids. AKT's repository holds the same records with question ids. The script
matches the learners of the two copies and counts the repeats in FINER's own split. The copies number the skills
differently and sometimes list the skills of one question in another order, so a learner is matched by the sequence of
answers and by how often each skill occurs.

    python -I -B finer_rows.py <finer>/Data/assist2009 <akt>/data/assist2009_pid --out finer_rows.json

Standard library only; a few seconds. A few learners with short histories cannot be told apart in this way. If their
counts differ, the output gives the smallest and the largest possible total.
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

FINER = {"test": ["assist2009_test.csv"], "train_valid": ["assist2009_train1.csv", "assist2009_valid1.csv"]}
AKT = ["assist2009_pid_test1.csv", "assist2009_pid_train1.csv", "assist2009_pid_valid1.csv"]


def ints(line):
    return tuple(int(float(x)) for x in line.strip().strip(",").split(",") if x)


def blocks(path, size):
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) % size == 0, path
    return [[ints(x) for x in lines[i:i + size]] for i in range(0, len(lines), size)]


def key(skills, answers):
    return answers, tuple(sorted(Counter(skills).values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("finer", type=Path)
    ap.add_argument("akt", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    repeats, total, same = defaultdict(list), 0, 0
    for name in AKT:
        for _, question, skill, answer in blocks(a.akt / name, 4):
            at = [t for t in range(1, len(question)) if question[t] == question[t - 1] and skill[t] != skill[t - 1]]
            repeats[key(skill, answer)].append(len(at))
            total += len(at)
            same += sum(answer[t] == answer[t - 1] for t in at)

    split = {part: [key(s, r) for name in names for _, s, r in blocks(a.finer / name, 3)] for part, names in FINER.items()}
    seen = Counter(k for keys in split.values() for k in keys)
    out = {"inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [a.finer / n for ns in FINER.values() for n in ns] + [a.akt / n for n in AKT]},
           "learners": sum(seen.values()), "records": sum(n * len(k[0]) for k, n in seen.items()),
           "same_learners_in_both_copies": seen == Counter({k: len(v) for k, v in repeats.items()}),
           "repeats": total, "repeats_with_the_same_answer": same}
    for part, keys in split.items():
        need, low, high = Counter(keys), 0, 0
        for k, n in need.items():
            v = sorted(repeats[k])
            low, high = low + sum(v[:n]), high + sum(v[-n:])
        records = sum(len(k[0]) for k in keys)
        out[part] = {"learners": len(keys), "records": records, "repeats": [low, high],
                     "share_percent": [round(100 * low / records, 2), round(100 * high / records, 2)]}
    text = json.dumps(out, indent=2) + "\n"
    print(text, end="")
    if a.out:
        a.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
