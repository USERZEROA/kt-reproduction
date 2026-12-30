"""Recompute the post hoc values that the paper gives in its text but not in a table.

    python -I -B supplement/siblings/text_values.py            # print them with their sources
    python -I -B supplement/siblings/text_values.py --check    # also compare them with the printed values

Standard library only. All inputs are files of this package. finer_rows.json comes from finer_rows.py, which needs the
public files of FINER and AKT.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(x for x in f if not x.startswith("#")))


def main():
    out = []
    count = json.loads((HERE / "finer_rows.json").read_text(encoding="utf-8"))
    out.append(("Section 3, FINER: test records that repeat the previous question under another skill (%)",
                [f"{x:.1f}" for x in count["test"]["share_percent"]], ["15.8", "15.8"], "finer_rows.json"))
    out.append(("Section 3, FINER: repeats with the same answer as the record before them",
                [str(count["repeats_with_the_same_answer"] == count["repeats"])], ["True"], "finer_rows.json"))

    table = rows(HERE / "published_question_level.csv")
    gap = max(abs(float(r["finer_table_i"]) - float(r["pykt_question_level"])) for r in table)
    out.append(("Section 5.1: largest difference between FINER's baselines and pyKT's question-level values (points)",
                [f"{gap:.2f}"], ["0.08"], "published_question_level.csv"))

    reading = json.loads((ROOT / "frozen_outputs/p2_stats3x/g1x/result.json").read_text(encoding="utf-8"))["tables"]
    repaired = {r["dataset"]: r["fully_causal"] for r in reading["OC_original_minus_causal"]}
    akt = {r["dataset"]: r for r in rows(ROOT / "results/unit/kcmask.csv") if r["model"] == "akt"}
    margins = [100 * (repaired[d] - float(akt[d]["kc_all"])) for d in ("algebra2005", "bridge2algebra2006", "nips_task34")]
    source = "frozen_outputs/p2_stats3x/g1x/result.json, results/unit/kcmask.csv"
    out.append(("Section 5.2: repaired KeenKT minus AKT, all concept rows, Algebra, Bridge, NIPS34 (points)",
                [f"{x:+.2f}" for x in margins], ["+1.03", "-0.45", "-0.12"], source))
    split = reading["described (1F-G1X-11)"]["AL2005_sibling_split"]["summary"]["causal_zp|non_sibling (first KC slot)"]
    out.append(("Section 5.2: the same on Algebra without siblings (points)",
                [f"{100 * (split['mean'] - float(akt['algebra2005']['kc_no_sibling'])):+.2f}"], ["+2.47"], source))

    third = [r for r in rows(ROOT / "refs_evidence/24_finer_table3.csv") if r["table"] == "III" and r["method"] == "FINER"]
    low = min(float(r["value"]) for r in third if r["dataset"] in ("Assist12", "Assist15", "Algebra08", "Junyi"))
    out.append(("Section 5.2: smallest value of FINER's Table III on Assist12, Assist15, Algebra08 and Junyi (at least 98%)",
                [str(low >= 98), f"{low:.2f}"], ["True", "98.07"], "refs_evidence/24_finer_table3.csv"))

    bad = 0
    for name, got, printed, source in out:
        ok = got == printed
        bad += not ok
        print(("PASS " if ok else "FAIL ") + name + ": " + ", ".join(got) + f"  [{source}]")
    if "--check" in sys.argv[1:] and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
