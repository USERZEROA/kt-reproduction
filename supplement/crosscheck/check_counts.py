"""Cross-check the displayed counts and recover seed SDs from matched scores."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, variance
import argparse, csv, io, json, math, re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def require(ok, detail):
    if not ok:
        raise ValueError(detail)

def table(name):
    with (HERE.parent / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def recover():
    rows = table("draws/folds.csv")
    by_arm = defaultdict(dict)
    cells = defaultdict(list)
    for r in rows:
        if float(r["coefficient"]) == 0:
            continue
        key = (r["cell"], r["arm"])
        fold = int(r["fold"])
        values = [float(r[s + "_score"]) for s in ("first", "second", "third")]
        require(all(0 <= z <= 1 for z in values), key)
        require(abs(mean(values) - float(r["score_mean"])) <= 1e-12, key)
        require(fold not in by_arm[key], key)
        by_arm[key][fold] = values
        cells[key[0], fold].append((float(r["coefficient"]), mean(values), float(r["fold_difference"])))
    for key, parts in cells.items():
        require(sum(c for c, _, _ in parts) == 0, key)
        val = sum(c * a for c, a, _ in parts)
        require(all(abs(val - d) <= 1e-12 for _, _, d in parts), key)
    require(len(cells) == 90 and len(by_arm) == 38, "contrast inventory")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["cell", "arm", "folds", "slots", "paired_points", "pooled_seed_sd_points"])
    for (cell, arm), folds in sorted(by_arm.items()):
        require(set(folds) == set(range(5)), (cell, arm))
        score = 100 * mean(mean(x) for x in folds.values())
        sd = 100 * math.sqrt(mean(variance(x) for x in folds.values()))
        writer.writerow([cell, arm, len(folds), 3, f"{score:.9f}", f"{sd:.9f}"])
    return buf.getvalue().encode()

def counts():
    counts, = table("crosscheck/derived/counts.csv")
    docs = json.loads((ROOT/"frozen_outputs/p2_abstract_counts/abstract_counts.json").read_bytes())
    original = {x["macro"]:x["value"] for x in table("../results/abstract_counts/macros.csv")}
    require(len(original) == 7 and all(counts[k] == v for k,v in original.items()), "historic counts")
    ref = dict(original)
    for k,v in dict(StudySame="same",StudyOpp="opposite",StudyGainN="direction_n",
                    StudyTargets="targets",RevAbsoluteTargets="targets",RevWithinTenth="tolerance_01",
                    RevWithinHalf="tolerance_05",RevWithinOne="tolerance_10").items():
        ref[k] = counts[v]
    ref["RevAbsoluteCells"] = str(len(table("crosscheck/derived/targets.csv")))
    ref["StudyDcells"] = str(sum(x["id"].startswith("D-") for x in table("crosscheck/derived/ledger.csv")))
    for k,field in [("StudyNativeN","N_nat"),("StudyVal","N_val"),("StudyRegistered","N_G4"),
                    ("StudyUp","N_up"),("StudyEffective","effective_coverage")]:
        ref[k] = str(docs["audit"][field][0])
    audit = table("../results/audit/counts.csv")
    require(len(audit) == 2 and len({x["audited"] for x in audit}) == 1, "audit strata")
    ref["StudyAuditedN"] = audit[0]["audited"]
    den = table("denoise/contrasts.csv")
    freq = Counter(x["paired_status"] for x in den)
    for k,field in [("StudyDdirect","direct"),("StudyDreuse","same_fits"),("StudyDmissing","unavailable")]:
        ref[k] = str(freq[field])
    ref["StudyDall"] = str(len(den))
    ref["StudyNoWin"] = str(sum(int(x["n"]) - int(x["window_direct"]) for x in table("denoise/coverage.csv")))
    draws = [x for x in table("draws/distributions.csv") if x["stream"]=="original"]
    ref["DrawCheckCells"] = str(len(draws))
    ref["StudyFinite"] = format(sum(int(x["finite"]) for x in draws), ",")
    return ref

def check():
    ref = counts()
    def read_macros(text):
        pairs = [(k,v) for k,v in re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}$", text, re.M) if k in ref]
        require(len(pairs) == len(ref) and dict(pairs) == ref,
                ("macro mismatch", [(k, v, dict(pairs).get(k)) for k,v in ref.items() if dict(pairs).get(k) != v]))
    read_macros((HERE/"display.tex").read_text(encoding="utf-8"))
    require(recover() == (HERE/"paired_seed_sd.csv").read_bytes(), "paired seed SDs")
    print("Checked",len(ref),"displayed counts and 38 arm records for 18 matched contrasts.")
    print("Training variation uses three seed slots per fold and the paired event supports.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    check()
