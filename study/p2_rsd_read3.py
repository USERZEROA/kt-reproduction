"""This study, addendum 1f part 3, 1F-RSD-C7 (12-13): the reading of group RSD, version 3.  Replaces study/p2_rsd_read2.py
(6ea645cc15f5ec10015a23f80773993b), which stays unchanged and was never run on real RSD outputs; version 2's state
comparison (state_compare) is imported from it after an MD5 check, everything else is written here.
Plan of record: plan_p2.md:610, :611 (rounds 15, 16) and :666, :667 (rounds 23, 24; the C7 rows).
Validation and training traces only (no RSD run opens the test file).
  python -I study/p2_rsd_read3.py [--kit .] [--out p2_results/p2_rsd]
Inputs (unchanged from version 2): p2_results/rsd/<cell>_det1/ and _det2/; KeenKT cells keenkt_assist2015_original_f<f>_s<s>
(kt16d_s3 JSON, det_record.json); AKT control akt_assist2015_f0_s1 (run.log; checkpoint folder
pykt-toolkit/examples/ckpt_rsd/akt_assist2015_f0_s1_det<k>/; det_record.json).

Per pair, three pieces of evidence are kept apart (plan:666):
  selected state       KeenKT: s3.handoff.handoff_state_hash equal / different / absent;
                       AKT: the loaded states tensor by tensor (version 2's state_compare): 相等 / 不同 / 状态未核.
  per-epoch metrics    the registered fields only: training loss and validation AUC of every epoch, at the precision
                       they were recorded (KeenKT: s3.epochs valid_auc and loss_mean, train_monitor loss_mean when the
                       epoch record has none; AKT: the run.log strings).  Equal / different.
  first observed metric difference: the first epoch at which a registered metric differs, with the size of the
                       validation-AUC and training-loss differences there.
Classification (C7):
  已证相同  selected state equal AND every registered per-epoch metric equal.  The sentence attributes agreement to
            these fields only ('选中模型状态逐位相同，各轮训练损失和验证 AUC 在记录精度下一致'); agreement of the whole
            training trajectory would need per-state evidence (plan:667).
  已证不同  selected state different, or a registered metric different.  First differing epoch from the metrics; when the
            states differ and the kept metrics all agree, the start of the divergence is '未观测'.
  未核      the state cannot be read (e.g. AKT '状态未核') and the metrics agree, or a run is missing.  The number of
            identical pairs is never obtained by subtraction.
The main-text sentence is generated from the three counts in every outcome; it names no cause (no kernel, GPU or
non-deterministic operator; the 12-12 cause stays 'not verified'; the setting effect is not tested).
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

# Public copy: file-hash guards go through _reg_md5. For a file whose SHA-256 is that of a
# public copy listed in study/MANIFEST.tsv it returns the MD5 of the registered original (column original_md5), so the
# registered guards below accept the listed copies unchanged and still refuse any other change; for every other file
# it returns the plain MD5. The manifest is found next to the script (or through STUDY_MANIFEST for temporary copies).
def _reg_md5(b):
    import hashlib as _h, os as _o
    from pathlib import Path as _P
    if not hasattr(_reg_md5, "m"):
        _reg_md5.m = {}
        for c in [_o.environ.get("STUDY_MANIFEST", "")] + [str(q / "MANIFEST.tsv") for q in _P(__file__).resolve().parents]:
            if c and _P(c).is_file() and _P(c).read_text(encoding="utf-8").startswith("file\trole\toriginal_md5"):
                _o.environ["STUDY_MANIFEST"] = c
                for ln in _P(c).read_text(encoding="utf-8").splitlines()[1:]:
                    f = ln.split("\t")
                    _reg_md5.m[f[3]] = f[2]
                break
    return _reg_md5.m.get(_h.sha256(b).hexdigest(), _h.md5(b).hexdigest())


_reg_md5(b"")

HERE = Path(__file__).resolve().parent
READ2_MD5 = "6ea645cc15f5ec10015a23f80773993b"     # registered value (addendum 1f part 3, 1F-RSD-C2); the public copy is accepted through study/MANIFEST.tsv
RX_EPOCH = re.compile(r"^Epoch: (\d+), validauc: ([^,]+), validacc: [^,]+, best epoch: (\d+), best auc: [^,]+, train loss: ([^,]+),")
DEF_SAME = "选中模型状态逐位相同，各轮训练损失和验证 AUC 在记录精度下一致"
NO_CAUSE = "12-12 历史分歧的原因未核"
NOT_TESTED = ("设置效应未测：须对固定的格、设备、软件、初值与批序各做普通模式与确定性模式各两次配对；具体内核的历史归因还须有能联系原分歧的算子重放或追踪"
              "（plan:610）")
TRAJ = "整条训练轨迹的一致性未由本读取证明（另须逐状态证据，plan:667）"
HEADER = ["配对", "选中状态", "逐轮指标（训练损失、验证 AUC，记录精度）", "首个已观测指标差（轮次；验证 AUC 差、训练损失差）", "分类"]
CLASS_HEADER = f"分类：已证相同 = {DEF_SAME}；已证不同 = 选中状态不同或某轮登记指标不同；未核 = 状态不可读而指标相同，或缺运行"


def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


def keen_evidence(d1, d2):
    def load(d):
        f = sorted(d.glob("keenkt16d_*_original_rsd.json"))
        return json.load(open(f[0], encoding="utf-8")) if f else None
    a, b = load(d1), load(d2)
    if not (a and b):
        return None

    def series(x):
        s3 = x["original"]["s3"]
        mon = {m.get("epoch"): m for m in x["original"].get("train_monitor", [])}
        out = []
        for e in s3["epochs"]:
            loss = e.get("loss_mean", (mon.get(e.get("epoch")) or {}).get("loss_mean"))
            out.append((e.get("epoch"), e.get("valid_auc"), loss))
        h = (s3.get("handoff") or {}).get("handoff_state_hash")
        return out, h
    (ea, ha), (eb, hb) = series(a), series(b)
    state = "不可读" if (ha is None or hb is None) else ("相同" if ha == hb else "不同")
    return {"state": state, "state_detail": "s3.handoff.handoff_state_hash", "epochs": (ea, eb)}


def akt_evidence(kit, d1, d2, cell, state_compare):
    def epochs(d):
        p = d / "run.log"
        if not p.exists():
            return None
        return [(int(m.group(1)), m.group(2).strip(), m.group(4).strip())
                for m in (RX_EPOCH.match(x) for x in open(p, encoding="utf-8", errors="replace")) if m]

    def ck(k):
        fs = sorted((kit / "pykt-toolkit" / "examples" / "ckpt_rsd" / f"{cell}_det{k}").rglob("qid_model.ckpt"))
        return fs[-1] if fs else None
    ea, eb = epochs(d1), epochs(d2)
    pa, pb = ck(1), ck(2)
    if not (ea and eb):
        return None
    if pa and pb:
        st = state_compare(pa, pb)
        ha, hb = hashlib.sha256(pa.read_bytes()).hexdigest(), hashlib.sha256(pb.read_bytes()).hexdigest()
        pkg = "封装差异（文件哈希不同而张量相同）" if (ha != hb and st["state"] == "相等") else ""
    else:
        st, ha, hb, pkg = {"state": "状态未核", "reason": "checkpoint missing"}, None, None, ""
    state = {"相等": "相同", "不同": "不同"}.get(st["state"], "不可读")
    return {"state": state, "state_detail": st, "file_sha256_equal": (ha == hb) if ha else None, "packaging_note": pkg,
            "epochs": (ea, eb)}


def first_metric_diff(ea, eb):
    """First epoch (1-based position) where a registered metric differs; None when all equal."""
    n = min(len(ea), len(eb))
    for i in range(n):
        if ea[i][1] != eb[i][1] or ea[i][2] != eb[i][2]:
            return i + 1
    return n + 1 if len(ea) != len(eb) else None


def num_diff(x, y):
    try:
        return abs(float(x) - float(y))
    except (TypeError, ValueError):
        return None


def classify(ev):
    """(class, row) of one pair from its evidence (None evidence = a run is missing)."""
    if ev is None:
        return "未核", {"selected_state": "缺运行", "per_epoch_metrics": "缺运行", "first_observed_metric_difference": None,
                      "class": "未核", "reason": "缺运行或缺逐轮记录"}
    ea, eb = ev["epochs"]
    first = first_metric_diff(ea, eb)
    metrics_equal = first is None
    row = {"selected_state": ev["state"], "per_epoch_metrics": "相同" if metrics_equal else "不同", "epochs": [len(ea), len(eb)]}
    if not metrics_equal:
        i = first - 1
        row["first_observed_metric_difference"] = {"epoch": first,
                                                   "abs_valid_auc_diff": num_diff(ea[i][1], eb[i][1]) if i < min(len(ea), len(eb)) else None,
                                                   "abs_train_loss_diff": num_diff(ea[i][2], eb[i][2]) if i < min(len(ea), len(eb)) else None}
    else:
        row["first_observed_metric_difference"] = None
    if ev["state"] == "相同" and metrics_equal:
        c = "已证相同"
    elif ev["state"] == "不同" or not metrics_equal:
        c = "已证不同"
        row["divergence_start"] = f"第 {first} 轮（指标见证）" if not metrics_equal else "未观测"
    else:
        c = "未核"
        row["reason"] = "选中状态不可读，逐轮指标相同"
    row["class"] = c
    for k in ("state_detail", "file_sha256_equal", "packaging_note"):
        if k in ev:
            row[k] = ev[k]
    return c, row


def sentence(rows):
    """The registered main-text sentence (1F-RSD-C7), generated from the three pair counts in every outcome."""
    n = len(rows)
    a = sum(r["class"] == "已证相同" for r in rows)
    b_rows = [r for r in rows if r["class"] == "已证不同"]
    c = sum(r["class"] == "未核" for r in rows)
    if b_rows:
        parts = [(f"{r['pair']} 首次在第 {r['first_observed_metric_difference']['epoch']} 轮出现指标差异" if r.get("first_observed_metric_difference")
                  else f"{r['pair']} 分歧起始轮次未观测") for r in b_rows]
        bpart = f"{len(b_rows)} 对已证不同（{'；'.join(parts)}）"
    else:
        bpart = "0 对已证不同"
    return f"在确定性开关下重跑的 {n} 对中，{a} 对已证相同（{DEF_SAME}），{bpart}，{c} 对未核；{NO_CAUSE}。"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    got = md5_raw(HERE / "p2_rsd_read2.py") if (HERE / "p2_rsd_read2.py").exists() else "missing"
    if got != READ2_MD5:
        print(f"p2_rsd_read2.py MD5 {got} is not the registered {READ2_MD5}: refusing to run (nothing opened)", flush=True)
        return 4
    sys.path.insert(0, str(HERE))
    import p2_rsd_read2 as R2
    if Path(R2.__file__).resolve() != (HERE / "p2_rsd_read2.py").resolve():
        print("imported p2_rsd_read2 is not the checked file: refusing to run", flush=True)
        return 4
    kit = Path(A.kit).resolve(); root = kit / "p2_results" / "rsd"
    out = Path(A.out) if A.out else kit / "p2_results" / "p2_rsd"; out.mkdir(parents=True, exist_ok=True)
    cells = sorted({p.name.rsplit("_det", 1)[0] for p in root.iterdir() if p.is_dir() and re.search(r"_det[12]$", p.name)}) if root.is_dir() else []
    rs = kit / "p2_results" / "p2_stats_rerun" / "g1r" / "rerun_summary.json"
    rer = json.load(open(rs, encoding="utf-8")).get("per_run_differences", []) if rs.exists() else []
    sel = kit / "p2_results" / "p2_stats_rerun" / "g1r" / "rsd_cells.txt"
    rows, gpus, det, warns, setup = [], set(), [], {}, []
    for c in cells:
        d1, d2 = root / f"{c}_det1", root / f"{c}_det2"
        for d in (d1, d2):
            r = d / "det_record.json"
            if r.exists():
                x = json.load(open(r, encoding="utf-8")); gpus.add(x.get("gpu")); det.append(bool(x.get("deterministic")) and bool(x.get("deterministic_algorithms")))
                for k, v in (x.get("warnings") or {}).items():
                    warns[k] = warns.get(k, 0) + v
                setup.append({"run": d.name, **{k: v for k, v in x.items() if k != "warnings" and not isinstance(v, (dict, list))}})
        ev = akt_evidence(kit, d1, d2, c, R2.state_compare) if c.startswith("akt_") else keen_evidence(d1, d2)
        _, row = classify(ev)
        row = {"pair": c, **row}
        m = re.match(r"keenkt_assist2015_original_f(\d)_s(\d+)$", c)
        if m:
            tw = [x for x in rer if x["dataset"] == "assist2015" and x["version"] == "original" and x["fold"] == int(m.group(1)) and x["seed"] == int(m.group(2))]
            row["gap_12_12 (described)"] = {"abs_d_A": abs(tw[0]["d_A_test_auc_as_reported"]) if tw and tw[0].get("d_A_test_auc_as_reported") is not None else None,
                                            "abs_d_valid_auc": abs(tw[0]["d_valid_auc"]) if tw and tw[0].get("d_valid_auc") is not None else None}
        rows.append(row)
    counts = {k: sum(r["class"] == k for r in rows) for k in ("已证相同", "已证不同", "未核")}
    res = {"rule": "补充 1f 第三部分 1F-RSD-C7（plan:666、667；取代 1F-RSD-4 的结论写法）", "definition_of_identical": DEF_SAME,
           "table_header": HEADER, "class_header": CLASS_HEADER, "pairs": rows, "counts": counts, "n_pairs": len(rows),
           "cell_choice": {"rsd_cells.txt": sel.read_text(encoding="utf-8").split() if sel.exists() else None,
                           "rule": "1F-RSD-2：G1R AS2015 原版选定 lr 下 |A 原跑 − A 重跑| 最大的 2 格（或协调者以 RSD_CELLS 给出并在查看记录写明依据），"
                                   "加按名固定的 AKT AS2015 第 0 折种子 1"},
           "one_card_type": len(gpus - {None}) == 1, "gpus": sorted(g for g in gpus if g), "switch_on_in_every_run": bool(det) and all(det),
           "run_settings (det_record.json)": setup, "warn_only_warnings": warns,
           "sentence (1F-RSD-C7)": sentence(rows), "trajectory": TRAJ, "not_tested": NOT_TESTED,
           "placement": "repository + one sentence in the main text (1F-RSD-C3, C7)", "p2_rsd_read3_md5": md5_raw(__file__)}
    json.dump(res, open(out / "result.json", "w", encoding="utf-8"), indent=1, default=str, ensure_ascii=False)
    md = ["# RSD (1F-RSD-C7)", "", "| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    for r in rows:
        fd = r.get("first_observed_metric_difference")
        fds = (f"第 {fd['epoch']} 轮；{fd['abs_valid_auc_diff']}；{fd['abs_train_loss_diff']}" if fd else ("未观测" if r.get("divergence_start") == "未观测" else "—"))
        md.append(f"| {r['pair']} | {r['selected_state']} | {r['per_epoch_metrics']} | {fds} | {r['class']} |")
    md += ["", CLASS_HEADER, "", res["sentence (1F-RSD-C7)"], "", TRAJ, "", NOT_TESTED]
    open(out / "result.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"P2_RSD_READ3_DONE: {len(rows)} pairs classified (counts and sentence in result.json / result.md only); outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
