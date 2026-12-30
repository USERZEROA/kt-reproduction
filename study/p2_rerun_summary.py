"""This study, addendum 1f, RS (1F-RS-5..8, 1F-RS-10): per headline judgement, the registered label L (original runs,
registered reading code) against the exploratory label L' (the same reading code on the rerun view of
study/make_rerun_view.py), signed margins m and m', and the writing rule of 1F-RS-6. Registered labels are never changed;
original and rerun are never pooled.
  python -I study/p2_rerun_summary.py --group g1r [--kit .] [--orig <result.json>] [--rerun <result.json>] [--out DIR]
defaults: --orig p2_results/p2_stats3/<group>/result.json (p2_stats3d for g2d), --rerun and --out
p2_results/p2_stats_rerun/<group>/ (result.json there, view_manifest.json from make_rerun_view.py).
Margins (1F-RS-6 table; same unit as the statistic, positive = the registered side):
  band (+-2 seed SD)               m = 2 SD - |paper - mean|
  reads future (sec. 4.5 halves)   m = min(gap - 3 SD, CI lower bound)
  interval labels                  direction reproduced: lower bound; opposite: -upper; undistinguished: min(-lower, upper)
                                   (the CI is first turned to the published direction)
  model states (G4, kt19b)         no margin; any condition state that differs gives L' != L
Writing rule: (1) L' != L -> "登记标签为 L；用同一命令和种子的一次重跑给出 L'", counted 0, per-run |dAUC| listed;
(2) L' = L and |m| <= 2 |m' - m| -> "该判定对 GPU 非确定性敏感（余量 |m|，重跑位移 |m' - m|）"; (3) L' = L and
|m| > 2 |m' - m| -> "在一次同命令重跑中保持"; (4) only part of the arm's runs replaced -> "部分重跑（k/n 格替换）",
k = 0 -> "不可复核". Also (KeenKT groups): per-run differences of the A, B and validation AUC keys between each
original JSON and its rerun twin, the run-to-run SD sigma_r = SD(d) / sqrt(2) per (dataset, version) next to the
registered seed SD (1F-RS-8), and for g1r the names of the two AS2015 original cells at the selected lr with the largest
|dA| (p2_results/p2_stats_rerun/g1r/rsd_cells.txt, names only; group RSD).
Output: <out>/rerun_summary.json and rerun_summary.md; stdout: counts and a completion line only.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

KIT_DEFAULT = Path(__file__).resolve().parent.parent
DIR_REPRO = "增益方向复现"; DIR_NS = "未区分"; DIR_OPP = "方向相反"


# ------------------------------------------------------------------------------------------------ margins and rule
def m_band(paper, mean, sd):
    if None in (paper, mean, sd):
        return None
    return 2 * sd - abs(paper - mean)


def m_reads(gap, sd, lo):
    if None in (gap, sd, lo):
        return None
    return min(gap - 3 * sd, lo)


def interval_kind(label):
    s = str(label)
    if s.startswith("> 0") or s in (DIR_REPRO, "修复后仍高于 AKT"):
        return "dir"
    if s.startswith("< 0") or s in (DIR_OPP, "修复后低于 AKT"):
        return "opp"
    if s.startswith("区间含 0") or s in (DIR_NS, "修复后与 AKT 未区分"):
        return "ns"
    return None


def m_interval(label, ci, sign=1):
    if ci is None or ci[0] is None or ci[1] is None or not all(map(math.isfinite, ci)):
        return None
    lo, hi = (ci[0], ci[1]) if sign > 0 else (-ci[1], -ci[0])
    k = interval_kind(label)
    return lo if k == "dir" else (-hi if k == "opp" else (min(-lo, hi) if k == "ns" else None))


def rule(L, L2, m, m2, k=None, n=None):
    """1F-RS-6 writing rule; returns (case, text)."""
    part = ""
    if k is not None and n is not None:
        if k == 0:
            return "4", "不可复核（重跑覆盖 0/{n}）".format(n=n)
        if k < n:
            part = f"；部分重跑（{k}/{n} 格替换）"
    if L2 is None:
        return "4", "不可复核（重跑视图上没有该判定）" + part
    if L2 != L:
        return "1", f"登记标签为 {L}；用同一命令和种子的一次重跑给出 {L2}" + part
    if m is None or m2 is None:
        return "3", "在一次同命令重跑中保持（该判据没有余量定义）" + part
    shift = abs(m2 - m)
    if abs(m) <= 2 * shift:
        return "2", f"该判定对 GPU 非确定性敏感（余量 {abs(m):.4g}，重跑位移 {shift:.4g}）" + part
    return "3", "在一次同命令重跑中保持" + part


# ------------------------------------------------------------------------------------------------ extractors
def ex_keen(T):
    out = []
    for r in T.get("V_reproduction", []):
        out.append({"id": f"V|{r['dataset']}", "dataset": r["dataset"], "label": r.get("verdict"),
                    "margin": m_band(r.get("paper"), r.get("mean_A_original"), r.get("seed_sd")), "kind": "band"})
    for r in T.get("AB_reads_future", []):
        b = r.get("boot") or {}
        out.append({"id": f"AB|{r['dataset']}", "dataset": r["dataset"], "label": str(r.get("verdict")).split("（G1P")[0],
                    "margin": m_reads(r.get("gap_3x5"), r.get("seed_sd_A"), (b.get("ci") or [None])[0]), "kind": "reads"})
    for r in T.get("OC_original_minus_causal", []):
        b = r.get("boot") or {}
        out.append({"id": f"OC|{r['dataset']}", "dataset": r["dataset"], "label": r.get("direction"),
                    "margin": m_interval(r.get("direction"), b.get("ci")), "kind": "interval"})
    return out


def ex_keen_akt(T):
    out = []
    for r in T.get("keen_vs_akt", []):
        for k, bk in (("original", "boot_original_minus_akt"), ("causal", "boot_causal_minus_akt")):
            b = r.get(bk) or {}
            lab = r.get(f"verdict_{k}")
            out.append({"id": f"KAKT_{k}|{r['dataset']}", "dataset": r["dataset"], "label": lab,
                        "margin": m_interval(lab, b.get("ci")), "kind": "interval"})
    return out


def ex_g5(T):
    out = []
    for r in T.get("tabD_gains", []):
        b = r.get("boot_plain") or {}
        sign = 1 if (r.get("published_gain") or 0) >= 0 else -1
        out.append({"id": f"tabD|{r['dataset']}|{r['baseline']}", "dataset": r["dataset"], "label": r.get("verdict"),
                    "margin": m_interval(r.get("verdict"), b.get("ci"), sign), "kind": "interval"})
    return out


def ex_generic(T, prefix=""):
    """Rows with a verdict / label / status string; no margin (label comparison only)."""
    out = []
    for name, rows in T.items():
        if not isinstance(rows, list):
            continue
        for i, r in enumerate(rows):
            if not isinstance(r, dict):
                continue
            ident = "|".join(str(r[k]) for k in ("dataset", "model", "baseline", "version", "metric", "arm") if k in r) or str(i)
            for k, v in r.items():
                if (k.startswith("verdict") or k in ("label", "status")) and isinstance(v, str):
                    out.append({"id": f"{prefix}{name}|{ident}|{k}", "dataset": r.get("dataset"), "label": v, "margin": None,
                                "kind": "label"})
    return out


EXTRACT = {"g1r": ex_keen, "g1p": ex_keen, "keen_akt": ex_keen_akt, "g5": ex_g5}


# ------------------------------------------------------------------------------------------------ per-run differences
RX_K16D = re.compile(r"keenkt16d_(assist2009|assist2015|algebra2005|bridge2algebra2006|nips_task34)_f([0-4])_s(\d+)_(\w+?)_inclusive_zp_"
                     r"lr([0-9.e-]+)_(original|causal)(_r1\w*)\.json$")
AKEYS = {"original": ("A_test_auc_as_reported", "auc_no_future", "valid_auc"), "causal": ("A_test_auc", "auc_no_future", "valid_auc")}


def per_run(manifest):
    """|d| per replaced KeenKT result JSON (original vs rerun twin); signed d kept for sigma_r."""
    rows = []
    for l in manifest.get("links", []):
        if l["kind"] != "replaced" or not l["path"].endswith(".json"):
            continue
        m = RX_K16D.search(Path(l["path"]).name)
        if not m:
            continue
        orig = Path(manifest["kit"]) / l["path"]
        try:
            a, b = json.load(open(orig, encoding="utf-8")), json.load(open(l["target"], encoding="utf-8"))
        except (OSError, ValueError):
            continue
        blk = "original" if m.group(6) == "original" else "causal_se"
        row = {"dataset": m.group(1), "fold": int(m.group(2)), "seed": int(m.group(3)), "lr": m.group(5), "version": m.group(6),
               "file": Path(l["path"]).name}
        for k in AKEYS[m.group(6)]:
            x, y = (a.get(blk) or {}).get(k), (b.get(blk) or {}).get(k)
            row[f"d_{k}"] = (y - x) if isinstance(x, (int, float)) and isinstance(y, (int, float)) else None
        rows.append(row)
    return rows


def sigma_r(rows, T):
    out = []
    sd_reg = {r["dataset"]: r.get("seed_sd") for r in T.get("V_reproduction", [])}
    for key in sorted({(r["dataset"], r["version"]) for r in rows}):
        key_a = "d_A_test_auc_as_reported" if key[1] == "original" else "d_A_test_auc"
        d = np.array([r[key_a] for r in rows if (r["dataset"], r["version"]) == key and r.get(key_a) is not None], float)
        s = float(np.std(d, ddof=1) / math.sqrt(2)) if len(d) >= 2 else None
        reg = sd_reg.get(key[0]) if key[1] == "original" else None
        out.append({"dataset": key[0], "version": key[1], "n_pairs": int(len(d)), "sigma_r": s,
                    "max_abs_d": float(np.max(np.abs(d))) if len(d) else None, "registered_seed_sd_original": reg,
                    "sigma_r_ge_half_seed_sd (1F-RS-8 trigger)": (s >= 0.5 * reg) if (s is not None and reg) else None})
    return out


def coverage(manifest, dataset):
    """(k, n) of replaced result files for a dataset (by file name) over the group's input folders."""
    ls = [l for l in manifest.get("links", []) if l["kind"] in ("replaced", "not_rerun") and (dataset is None or dataset in Path(l["path"]).name)
          and (l["path"].endswith(".json") or l["path"].endswith(".npz") or l["path"].endswith(".jsonl"))]
    return sum(l["kind"] == "replaced" for l in ls), len(ls)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True); ap.add_argument("--kit", default=str(KIT_DEFAULT))
    ap.add_argument("--orig", default=""); ap.add_argument("--rerun", default=""); ap.add_argument("--out", default="")
    A = ap.parse_args(argv)
    kit = Path(A.kit).resolve()
    out = Path(A.out) if A.out else kit / "p2_results" / "p2_stats_rerun" / A.group
    out.mkdir(parents=True, exist_ok=True)
    orig = Path(A.orig) if A.orig else kit / "p2_results" / ("p2_stats3d" if A.group == "g2d" else "p2_stats3") / A.group / "result.json"
    rer = Path(A.rerun) if A.rerun else out / "result.json"
    T0 = json.load(open(orig, encoding="utf-8"))["tables"]
    T1 = json.load(open(rer, encoding="utf-8"))["tables"] if rer.exists() else {}
    man = json.load(open(out / "view_manifest.json", encoding="utf-8")) if (out / "view_manifest.json").exists() else {}
    ex = EXTRACT.get(A.group, ex_generic)
    J0 = {j["id"]: j for j in ex(T0)}; J1 = {j["id"]: j for j in ex(T1)}
    rows = []
    for jid, j in J0.items():
        j1 = J1.get(jid)
        k, n = coverage(man, j.get("dataset")) if man else (None, None)
        case, text = rule(j["label"], j1["label"] if j1 else None, j["margin"], j1["margin"] if j1 else None, k, n)
        rows.append({"id": jid, "L": j["label"], "L_rerun": j1["label"] if j1 else None, "m": j["margin"],
                     "m_rerun": j1["margin"] if j1 else None, "kind": j["kind"], "replaced_k": k, "files_n": n,
                     "case": case, "text": text, "counted_in_summary": case != "1" and not text.startswith("不可复核")})
    res = {"group": A.group, "orig": str(orig), "rerun": str(rer), "judgements": rows}
    if A.group in ("g1r", "g1p", "cl0") and man:
        pr = per_run(man)
        res["per_run_differences"] = pr
        res["sigma_r (1F-RS-8)"] = sigma_r(pr, T0)
        if "selection" in T1:
            res["selection_on_rerun_stage1 (1F-RS-7)"] = T1["selection"].get("stage1_check")
        if A.group == "g1r":
            sel = {}
            sf = kit / "p2_results" / "keenkt_g1r" / "g1r_selection.txt"
            if sf.exists():
                for line in sf.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        ds, v, lr = line.split(); sel[(ds, v)] = lr
            cand = [r for r in pr if r["dataset"] == "assist2015" and r["version"] == "original" and r["lr"] == sel.get(("assist2015", "original"))
                    and r.get("d_A_test_auc_as_reported") is not None]
            cand.sort(key=lambda r: (-abs(r["d_A_test_auc_as_reported"]), r["fold"], r["seed"]))
            (out / "rsd_cells.txt").write_text("".join(f"assist2015 original {r['lr']} {r['fold']} {r['seed']}\n" for r in cand[:2]), encoding="utf-8")
            res["rsd_cells (names only)"] = [(r["fold"], r["seed"]) for r in cand[:2]]
    json.dump(res, open(out / "rerun_summary.json", "w", encoding="utf-8"), indent=1, default=str)
    md = [f"# Rerun summary, group {A.group} (1F-RS-6; registered labels unchanged)", ""]
    md += [f"- {r['id']}: L = {r['L']}; L' = {r['L_rerun']}; m = {r['m']}; m' = {r['m_rerun']}; case ({r['case']}) {r['text']}" for r in rows]
    open(out / "rerun_summary.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"P2_RERUN_SUMMARY_DONE {A.group}: {len(rows)} judgements; cases " +
          json.dumps({c: sum(r['case'] == c for r in rows) for c in "1234"}) + f"; outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
