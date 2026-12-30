"""This study, addendum 1e part 2 (1E-G4-19, 9.2; 1E-G4CL-1..3; 9.3.1; 9.3.2), version 3: the reading code of the groups registered
before any reading (category A): g4e (G4 with G6, plus the kt19d outputs of J2 / J3), g4cle (G4_keen_cloff), cl0e
(released --cl 0) and g2be (G2b, with the same-population comparison against G2).

Frozen code is imported, never changed: p2_stats3.py (48fadda58fb6adddc85c9c6b8557212b) and p2_stats2.py
(d65080d936eea43ba5b7811d4d2174fe) give the registered tables (ledger_g4 / read_g4, ledger_g4cl / read_g4cl, ledger_cl0 /
read_cl0, ledger_finer_own / read_finer_own); kt19d_validate.py (3354a55926153a5e8c100fb58d2d8220) gives the rule
functions of part 1 (cond_status, verified_label, s_satisfied, w_satisfied, n_counts, i1_registered,
i1_clean_reference, m10_trigger, asset_counts, dup_disclosure, CTL_CELLS, LEAK_EXPECT).  The md5sum of all three files
is checked before anything is imported, listed or opened (exit 4).

Manifest binding (before any value is opened; the principle of the G5 erratum reader p2_stats3g5.py).  Every entry of
the group's input folders must be a manifest slot or a known non-input (container, withdrawn file); every slot must hold
exactly one file, produced by a finished task in wq/done whose command matches the slot's arm and configuration; no task
of the slot's name may still be in wq/todo or wq/running.  Files outside the input folders are never listed.
  exit 3  an unrecognised name in an input folder
  exit 5  a required slot has no file (--allow_missing only after the coordinator's written decision)
  exit 6  wrong arm or configuration (producing task, or the leading configuration fields of the file), an ambiguous
          alias or duplicate (two files for one slot), a task not finished, no producing task, or the frozen names-only
          ledger disagreeing with the binding
In full mode the leading configuration fields of every bound JSON are then decoded alone (kt19c / kt19d: "_meta";
kt16c, kt16d, finer_own: the run settings before the first result key; nothing after them is decoded) and any mismatch
stops the run (exit 6) before a single result value is decoded.  Only then do the frozen reading and the tables of this
part run.  The frozen names-only ledger of g4 counts all 48 G4 keys as missing (its rows have role "audit_file", which
Ledger.missing() does not count: the ERR-G5 mechanism); the missing check here is the binding's.
Gates: full mode needs --require_registration <prefix>, and some <prefix>*.md must carry this file's MD5 (1E-0-5; exit
2); read once (1E-0-3): a group whose full reading has started before (access ledger) is refused (exit 7) unless
--erratum_reread; g4cle is read only after g4e has finished (1E-G4-20 step 5; exit 7).  Each step appends a line to the
access ledger logs/p2_access_ledger.tsv (1E-0-6).  stdout: group name, counts and completion markers only (1E-0-4); every
number goes to the output folder.

Version 2 (2026-12-12, written after the J2 / J3 release at 17:09 EST and before any G4 or kt19d reading; replaces
3aa8914d52d1da18d42c2d87fb6ee973, which no reading used).  Changes, all from the plan of record (plan_p2.md):
  N_nat (1E-G4-5a; plan:169, 172, 173, 174, 180-181): a model enters N_nat only when, besides the earlier conditions,
    a supplementary native verification shows edit identity for (a)(b)(d)(e) and a last-position single-KC (b) on both
    a full row and a padded row (complete single-KC occurrence, consistent, native |dp| < 1e-6, no witness), in both
    seed-0 modes (natv_eval).  This version has no input of that verification (NATV_RECORDS is empty), so every row adds
    0 to N_nat with the reason; the count over the sampled J2 targets alone is reported apart as a description.  The
    same-implementation count (plan:172) and the start-state count (plan:181) are reported next to N_nat.
  1E-G4-1 reading of the second column (plan:100), I1 secondary rates with their units (plan:101), margins per KeenKT
  variant and six-condition completeness (plan:321), wording for edited learners (plan:179) and stacked exhaustive keys
  (plan:314), the KeenKT name of 1E-CTL-4 (plan:99), source marks of cl0, g4cl, g2b after the 12-12 comparison scripts
  (plan:362), 1E-CL0-4 without the single-rerun trigger (plan:504).
Version 3 (2026-12-13, round-23 corrections, plan_p2.md:88, 103, 104, 185-190; written before any G4, kt19d, J2V, g4cl,
cl0 or g2b reading; replaces 0642f62b742a27b6131af8dcd024be59, which no reading used).  Changes:
  N_nat decision table (plan:187): one table per model, dataset and condition, the same for the artifact, table audit and
    the abstract (nnat_decision).  It keeps the raw maximum |dp| per edit and lists, with maximum, position and replayable
    witnesses: the qualified parts ((a)(d)(e) strict-suffix targets; (b) single-slot targets; the attributable first slots
    of multi-KC occurrences, plan:186; the last-position (b), plan:185), the later-slot-only same-attempt responses
    (disclosed, they do not exclude) and the unclassified part.  A row counts only when every other qualification holds,
    every qualified part is < 1e-6 and nothing over the threshold is unclassified; a qualified crossing that replays is a
    witness, one that does not replay, or a crossing whose source is not separated, is undecided; both add 0.  The
    same-attempt exemption of version 2 (rule interpretation 1 of the appendix) is withdrawn.
  natv_eval (plan:185): the last-position records must carry the row-end selection of kt19d_natv2 ("row_end"); records of
    kt19d_natv version 1 (fallback selector) add 0.  First-slot denominators (plan:186) and the start-state scope by
    sampled round (plan:188: 'rounds 1/3 plus the last position'; all-round count apart) are reported.
  Assets (plan:190): GKT's graph and DIMKT's difficulty table count as upstream only with a bound digest or a
    reconstruction record (ASSET_EVIDENCE, empty in this version): otherwise '上游身份未核', local observation only, not in
    N_up.  I1 scoring witnesses (plan:104): per control x dataset whether every expected check has a scored-position
    witness; kt19c keeps only maxima, so without position evidence (I1_EVIDENCE, empty) the column says '计分状态未核'.
    Same-input repeat differences (plan:103): observed difference, threshold mark and cause; the cause is '原因未核' unless
    evidence is attached.  G2b (plan:88): native difference and common-position difference in two columns per fold.
python -I study/p2_stats3e_v3.py --group g4e --names_only                       names and tasks only (no result file opened)
python -I study/p2_stats3e_v3.py --group g4e --require_registration <ROOT>/ours/prereg/prereg_addendum1e_part2_
Output (default p2_results/p2_stats3e/<group>/): ledger_names.{json,md}, binding.json; full mode: ledger.{json,md},
result.json, result.md.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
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
FROZEN = {"p2_stats3.py": "48fadda58fb6adddc85c9c6b8557212b", "p2_stats2.py": "d65080d936eea43ba5b7811d4d2174fe",
          "kt19d_validate.py": "3354a55926153a5e8c100fb58d2d8220"}
KT19D_DEPS = {"kt19c": "b062c7780ddf041d32fd7eb8daa4cf9a", "kt16d": "7b5838d305d278d89a36b81cd44f93dc",
              "evaluate_model": "fb40529987388bfff8d63851eddb8a5e", "keenkt": "40629d594f337acb7190a9f598c57603"}
TOL = 1e-6
COND6 = tuple(f"init{s}{m}" for s in (0, 1, 2) for m in ("", "_rerand"))
COND_RO = ("init0", "init0_rerand")
LIB_DS = ("assist2009", "nips_task34")
KEEN_DS = ("assist2009", "assist2015")
GROUPS_E = ("g4e", "g4cle", "cl0e", "g2be")
STZ = {"pass": "通过", "fail": "不通过", "c_unresponsive": "c 无响应", "incomplete": "未完测", "error": "无法运行", "missing": "缺",
       "pass_asbuilt_c_silent": "通过（原样初始化下历史对照无响应）"}

# kt19d labels of part 1 (1EA-7, stage_1e_kt19d.sh): label -> (--models token, --exclude)
KD_LABELS = {"ctl": ("ctl", None), "g1": ("g1", None), "g1s": ("g1s", None), "g1g": ("g1g", None), "g2x": ("g2", "dtransformer"),
             "g3": ("g3", None), "g4": ("g4", None), "dt": ("dtransformer", None), "keen": ("keen", None)}
KD_SPLITS = [(ds, lab) for ds in LIB_DS for lab in ("ctl", "g1", "g1s", "g1g", "g2x", "g3", "g4", "dt")] + [(ds, "keen") for ds in KEEN_DS]
KD_PARTS = {"readout": ("j2", "0", COND_RO), "native": ("j2", "0", COND_RO), "sw": ("j2", "0-1-2", COND6), "exh_b": ("j3", "0-1-2", COND6)}
KD_PART_ARG = {"j2": "readout,native,sw", "j3": "exh_b"}
REG_PREFIX_PART1 = "ours/prereg/prereg_addendum1e_part1_"

# 1E-G4-6: assets the forward pass uses (9.2.10 census); only "none" / "upstream" enter N_up
ASSET = {"hcgkt": ("placeholder", "kt19c 的占位文件（build_any）；占位资产下题号通路不起作用（9.2.10），'通过'不能推到上游资产"),
         "cgmkt": ("placeholder", "kt19c 的占位文件（build_any）；'通过'不能推到上游资产"),
         "denoisekt": ("unverified", "数据目录中已有的 questions_concepts.pt（AS2009、NIPS34 都在，kt19c 只在缺失时放占位）；来源按 P2R2-S5 第 4 轮 (b) "
                                     "另行核对，核对之前不计入 N_up"),
         "dimkt": ("generator_only", "上游身份未核：难度表由 pyKT 加载器按训练集统计生成（evaluate_model.py fb405299…），但实际复用的表没有绑定到数据划分、"
                                     "编号映射与生成器版本（plan:190）；只报本地观察"),
         "gkt": ("generator_only", "上游身份未核：gkt_graph_dense.npz 由 pyKT 的 init_model / get_gkt_graph 从训练文件生成，但实际加载的图没有绑定到数据划分、"
                                   "编号映射与生成器版本（plan:190）；只报本地观察")}
# plan:190: (model, dataset) -> {"bound": True, "basis": ...} when a fixed upstream digest or a reconstruction record binds the
# loaded asset; empty in this version (no such record exists before the reading)
ASSET_EVIDENCE = {}
# plan:104: (control, dataset, condition, check) -> {"scored": bool, "basis": ...}; empty (kt19c keeps maxima only)
I1_EVIDENCE = {}
SAMPLING = {"iekt": "推断时采样（iekt.py 每步两次 Categorical.sample，形状为批大小）；(f) 记'不可解读（测试时采样）'；"
                    "'通过'限定在已配对的抽样下（kt19c 每次前向前把随机数重设为 1234）"}
E_EXPECT = {"akt_shift1": True, "dkt_bidir": True, "keenkt_original": True, "keenkt_gatefix": True, "keenkt_zpfix": True,
            "simplekt_shift1": False}
CL0_LR = {("assist2009", "original"): "0.001", ("assist2009", "causal"): "0.001", ("assist2015", "original"): "0.001",
          ("assist2015", "causal"): "0.0001"}
SCOPE_ABSTRACT = "随机初始化；原生核对只在第 0 折两批验证行、初始化种子 0 的两种模式上做；其余四个条件原生未核"
KEEN_FIXED = "修复门控和严格过去注意力首行的 KeenKT"       # plan:99 (round 18): the name of keenkt_causal / the G1R fixed arm
# 1E-G4-5a: this version has no input of the supplementary native verification (plan:169/173); a later version binds it
NATV_RECORDS = {}
NATV_ABSENT = ("补充原生验证（kt19d_natv2）未运行或未登记：编辑身份未核（plan:169），满行与补齐行末位 (b) 未测（plan:185），"
               "多 KC 题首槽未判读（plan:186）；对 N_nat 加 0（1E-G4-5a）")
PER_ROW_WORDING = ("(a)(d)(e) 是整批编辑（同一轮所有有切点的行同时改）：阳性或阴性限于所测整批编辑、前缀位置与阈值；归给目标本人须有可重放的"
                   "本人单改见证（witness 的 dp_native_isolated）或等价依据（1E-G4-21，plan:179）")
CC12 = "12-12 比较脚本（ours/repro_compare.py 959893cd…，作业 14221439，14:11 EST；ours/repro_compare_auc.py b73a5790…，约 14:16 EST）"

# 1E-0-1 source marks, per arm
ACCESS = {
    "g4e": [{"arm": "G4（含 G6）：p2_results/audit_kt19c 的 kt19c 输出", "category": "(i) 读前登记",
             "basis": "补充 1e 第二部分的盖章早于 G4 的任何登记读取与人工查看（9.0.3：登记读取代码的程序读取 无；人工查看 未记录）",
             "note": CC12 + "：repro_compare_auc 打开并解析了有重跑孪生文件的 kt19c JSON，按代码取出 0 个名称含 auc 的值；repro_compare 比较了 0 个数组；"
                     "kt19c 的 worker 日志含判定与 a–e 最大值，协调者声明只抽取 rc / Traceback / OOM 行（9.0.5 第 1 条，附录 A）"},
            {"arm": "kt19d J2、J3：p2_results/kt19d", "category": "(i) 读前登记", "basis": "1EA-9：第二部分盖章之前不打开"}],
    "g4cle": [{"arm": "G4_keen_cloff：p2_results/keenkt_cl 的 _r1iso", "category": "(i) 登记读取前写定；12-12 已有程序访问",
               "basis": "第二部分盖章早于该组任何登记读取；人工查看未记录（9.0.3）",
               "note": CC12 + "：repro_compare_auc 解析了 4 个 _r1iso JSON 中名称含 auc 的数值键（--no_test，只有验证指标），差值与撤下 G1 的 12 个 JSON "
                       "合在一个目录分布里输出，没有输出绝对值；repro_compare 对 g4cl 比较 0 个数组（_r1iso 不存数组）。依据：代码与重跑任务记录，未列目录逐文件核对"
                       "（plan:362）。kt16c 日志含逐轮验证 AUC 与 ISO 行，协调者声明未打开（9.0.5 第 2 条）"}],
    "cl0e": [{"arm": "released --cl 0：p2_results/keenkt_g1r_cl0", "category": "(i) 登记读取前写定；12-12 已有程序访问",
              "basis": "第二部分盖章早于该组任何登记读取；人工查看未记录（9.0.3）",
              "note": CC12 + "：repro_compare 逐数组比较了原跑的 4 个 _pred.npz（只输出目录级的最大差与分档计数）；repro_compare_auc 解析了原跑 4 个 JSON "
                      "中名称含 auc 的数值键（含测试 AUC），只输出差值分布；没有输出绝对值。依据：代码与 4 个重跑任务记录（plan:362）"}],
    "g2be": [{"arm": "G2b（finer_own，code 配置）", "category": "(i) 登记读取前写定；12-12 已有程序访问",
              "basis": "第二部分盖章早于该组任何登记读取；人工查看未记录（9.0.3）",
              "note": CC12 + "：finer_own 目录（G2 45 个、G2b 15 个原跑）的 _pred.npz 被逐数组比较，JSON 中名称含 auc 的数值键被解析；两组合在一个目录分布里，"
                      "只输出差值分布，没有输出绝对值。依据：代码与重跑任务记录，未列目录逐文件核对（plan:362）"},
             {"arm": "G2（finer_own，readme 配置，训练种子 1；只用于 1E-G2B-2）", "category": "(iv) 访问后、新统计量计算前写定",
              "basis": "G2 的登记读取 14207241，12-11 03:27:32 EST（9.0.3）；1E-G2B-2 的同人群比较此前没有计算"}],
}


# ===================================================================================================== small helpers
def md5_raw(p):
    return _reg_md5(Path(p).read_bytes())


def same(v, w):
    """Task-flag comparison: equal strings, or equal numbers (0.001 == 1e-3)."""
    if w is True or v is True:
        return v is w
    if str(v) == str(w):
        return True
    try:
        return abs(float(v) - float(w)) <= 1e-15 * max(1.0, abs(float(w)))
    except (TypeError, ValueError):
        return False


def parse_cmd(text):
    cmd = ""
    for line in text.splitlines():
        if line.startswith("CMD="):
            cmd = line[4:]
    tok = cmd.split()
    script, pos, fl, dup = (tok[0] if tok else ""), [], {}, []
    i = 1
    while i < len(tok):
        t = tok[i]
        if t.startswith("--"):
            if t in fl:
                dup.append(t)
            if i + 1 < len(tok) and not tok[i + 1].startswith("--"):
                fl[t] = tok[i + 1]; i += 2
            else:
                fl[t] = True; i += 1
        else:
            pos.append(t); i += 1
    return script, pos, fl, dup


_WS = re.compile(r"\s*")


def head_fields(path, allowed):
    """Decode only the leading members of the top-level JSON object whose keys are in `allowed`; stop at the first
    other key (its value and everything after it are not decoded). Returns (fields, first key not decoded)."""
    s = Path(path).read_text(encoding="utf-8")
    dec = json.JSONDecoder()
    i = _WS.match(s, 0).end()
    if i >= len(s) or s[i] != "{":
        raise ValueError("not a JSON object")
    i += 1
    out = {}
    while True:
        i = _WS.match(s, i).end()
        if i < len(s) and s[i] == "}":
            return out, None
        key, i = dec.raw_decode(s, i)
        if not isinstance(key, str):
            raise ValueError("bad key")
        i = _WS.match(s, i).end()
        if i >= len(s) or s[i] != ":":
            raise ValueError("bad member")
        if key not in allowed:
            return out, key
        i = _WS.match(s, i + 1).end()
        val, i = dec.raw_decode(s, i)
        out[key] = val
        i = _WS.match(s, i).end()
        if i < len(s) and s[i] == ",":
            i += 1
            continue
        if i < len(s) and s[i] == "}":
            return out, None
        raise ValueError("bad separator")


def want_fields(d, want, where=""):
    out = []
    for k, w in want.items():
        if k not in d:
            out.append(f"{where}{k} absent")
        elif callable(w):
            if not w(d[k]):
                out.append(f"{where}{k} = {d[k]!r}")
        elif isinstance(w, float) and not isinstance(w, bool):
            try:
                ok = abs(float(d[k]) - w) <= 1e-12 * max(1.0, abs(w))
            except (TypeError, ValueError):
                ok = False
            if not ok:
                out.append(f"{where}{k} = {d[k]!r} (want {w!r})")
        elif d[k] != w:
            out.append(f"{where}{k} = {d[k]!r} (want {w!r})")
    return out


def num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def e6(v):
    return None if v is None else v / 1e-6


# ===================================================================================================== the manifests
class Spec:
    """slots: key -> dict(rel folder, kind, task, script, pos, flags, head (callable on the decoded leading fields ->
    problems), head_keys, required, role, info); folders: list of (rel folder, classify(name, is_dir, rel) ->
    (what, payload))."""

    def __init__(self, group):
        self.group = group; self.slots = {}; self.folders = []

    def add(self, key, **kw):
        kw.setdefault("required", True)
        self.slots[key] = kw


def models_of(tok, S3):
    if tok in S3.G4_LIB:
        return list(S3.G4_LIB[tok])
    if tok in S3.G4_CTL:
        return list(S3.G4_CTL[tok])
    if tok == "all":
        return list(S3.LIB_MODELS)
    if tok in KD_LABELS:
        t, ex = KD_LABELS[tok]
        return [m for m in models_of(t, S3) if m != ex] if t != "dtransformer" else ["dtransformer"]
    if tok == "dtransformer" or tok in S3.LIB_MODELS or any(tok in v for v in S3.G4_CTL.values()) or tok in ("skvmn_clonefix", "ukt"):
        return [tok]
    return None


def kd_label_of(mdl, S3):
    for g, ms in S3.G4_LIB.items():
        if mdl in ms:
            return "dt" if mdl == "dtransformer" else ("g2x" if g == "g2" else g)
    for g, ms in S3.G4_CTL.items():
        if mdl in ms:
            return g
    return None


def seeds_of(s):
    return {int(x) for x in s.split("-") if x != ""}


def spec_g4e(S3):
    sp = Spec("g4e")
    # kt19c: 48 G4 files (R2-G4-*) and the 5 G6 files (read when present, R1-G6-1)
    for g, dss in S3.G4_DS.items():
        mdl = models_of(g, S3)
        for ds in dss:
            for s in (0, 1, 2):
                def head(d, ds=ds, s=s, mdl=mdl):
                    m = d.get("_meta")
                    if not isinstance(m, dict):
                        return ["_meta absent"]
                    return want_fields(m, {"script": "kt19c_audit.py", "dataset": ds, "batch": 16, "n_batches": 20, "n_cuts": 3,
                                           "init_seeds": [s], "rerandomize_zero_init": "both", "float64": False, "tol": 1e-6,
                                           "cut_len": lambda v: v in (0, None), "models": lambda v, w=mdl: sorted(v or []) == sorted(w)}, "_meta.")
                sp.add(("kt19c", ds, g, str(s)), folder=f"p2_results/audit_kt19c/{ds}", name=f"audit_{g}_init{s}.json", kind="kt19c",
                       task=f"0042_p2r1_g4_{ds}_{g}_init{s}", script="kt19c_audit.py", pos=["../pykt-toolkit"],
                       flags={"--dataset": ds, "--models": g, "--init_seeds": str(s), "--n_batches": "20", "--n_cuts": "3",
                              "--rerandomize_zero_init": "both", "--label": g, "--out": f"../p2_results/audit_kt19c/{ds}"},
                       head=head, head_keys={"_meta"}, role="audit_file")
    g6 = [("assist2009", "g6_skvmnclone", str(s), "", "skvmn_clonefix", [s], False, f"0044_p2r1_g6_skvmnclone_assist2009_init{s}") for s in (0, 1, 2)]
    g6 += [("nips_task34", "g6_skvmnclone", "0-1-2", "", "skvmn_clonefix", [0, 1, 2], False, "0044_p2r1_g6_skvmnclone_nips_task34"),
           ("nips_task34", "g6_ukt", "0-1-2", "_f64", "ukt", [0, 1, 2], True, "0044_p2r1_g6_ukt_f64_nips_task34")]
    for ds, lab, seeds, f64, mdl, sl, isf, task in g6:
        def head(d, ds=ds, sl=sl, isf=isf, mdl=mdl):
            m = d.get("_meta")
            if not isinstance(m, dict):
                return ["_meta absent"]
            return want_fields(m, {"script": "kt19c_audit.py", "dataset": ds, "batch": 16, "n_batches": 20, "n_cuts": 3, "init_seeds": sl,
                                   "rerandomize_zero_init": "off", "float64": isf, "tol": 1e-6, "cut_len": lambda v: v in (0, None),
                                   "models": [mdl]}, "_meta.")
        fl = {"--dataset": ds, "--models": mdl, "--init_seeds": ",".join(map(str, sl)), "--n_batches": "20", "--n_cuts": "3",
              "--rerandomize_zero_init": "off", "--label": lab, "--out": f"../p2_results/audit_kt19c/{ds}"}
        if isf:
            fl["--float64"] = True
        sp.add(("kt19c", ds, lab, seeds + f64), folder=f"p2_results/audit_kt19c/{ds}", name=f"audit_{lab}_init{seeds}{f64}.json", kind="kt19c",
               task=task, script="kt19c_audit.py", pos=["../pykt-toolkit"], flags=fl, head=head, head_keys={"_meta"}, role="g6_file",
               required=False)
    # kt19d: J2 (readout, native, sw) and J3 (exh_b), 18 splits each (1EA-7, 9A.5)
    for ds, lab in KD_SPLITS:
        tok, ex = KD_LABELS[lab]
        mdl = models_of(lab, S3)
        for part, (j, seeds, conds) in KD_PARTS.items():
            def head(d, ds=ds, lab=lab, part=part, mdl=mdl, conds=conds):
                m = d.get("_meta")
                if not isinstance(m, dict):
                    return ["_meta absent"]
                pr = want_fields(m, {"script": "kt19d_validate.py", "kt19d_md5": FROZEN["kt19d_validate.py"], "dataset": ds, "part": part,
                                     "models": mdl, "conditions": list(conds)}, "_meta.")
                a = m.get("args") if isinstance(m.get("args"), dict) else {}
                pr += want_fields(a, {"label": lab, "dataset": ds, "n_cuts": 3, "batch": 16, "val_fold": 0, "val_batches": 2, "g4_batches": 5,
                                      "exh_batches": 2, "rerandomize_zero_init": "both", "init_seeds": "0,1,2", "adapter": "auto",
                                      "quiet_verdicts": True}, "_meta.args.")
                fz = m.get("frozen_md5") if isinstance(m.get("frozen_md5"), dict) else {}
                pr += want_fields(fz, {k: v for k, v in KT19D_DEPS.items() if k != "keenkt" or lab == "keen"}, "_meta.frozen_md5.")
                return pr
            fl = {"--dataset": ds, "--models": tok, "--part": KD_PART_ARG[j], "--label": lab, "--out": f"../p2_results/kt19d/{ds}",
                  "--quiet_verdicts": True, "--require_registration": lambda v: isinstance(v, str) and v.endswith(REG_PREFIX_PART1)}
            if ex:
                fl["--exclude"] = ex
            sp.add(("kt19d", ds, lab, part), folder=f"p2_results/kt19d/{ds}", name=f"{lab}_{part}_init{seeds}.json", kind="kt19d",
                   task=f"0050_p2_1e_{j}_{ds}_{lab}", script="kt19d_validate.py", pos=["../pykt-toolkit"], flags=fl, head=head,
                   head_keys={"_meta"}, role="kt19d_file", info={"models": mdl, "seeds": seeds})
    rx_k19c = re.compile(r"audit_(.+?)_init([0-9]+(?:-[0-9]+)*)(_f64)?(.*)\.json")
    rx_k19d = re.compile(r"(.+?)_(readout|native|sw|exh_b)_init([0-9]+(?:-[0-9]+)*)\.json")

    def cls_kt19c_ds(ds):
        def f(name, is_dir, rel):
            for k, s in sp.slots.items():
                if k[0] == "kt19c" and s["folder"] == rel and s["name"] == name and not is_dir:
                    return "slot", k
            m = rx_k19c.fullmatch(name)
            if m and not is_dir:
                mods = models_of(m.group(1), S3) or ([m.group(1)] if m.group(1).startswith("g6_") else None)
                hit = [k for k, s in sp.slots.items() if k[0] == "kt19c" and k[1] == ds and (k[2] == m.group(1) or set(models_of(k[2], S3) or [k[2]]) & set(mods or []))
                       and seeds_of(k[3].replace("_f64", "")) & seeds_of(m.group(2))] if mods else []
                if hit:
                    return "alias", hit
            return "unrec", None
        return f

    def cls_audit_top(name, is_dir, rel):
        if is_dir and name in ("assist2009", "nips_task34", "assist2015"):
            return "descend", cls_kt19c_ds(name)
        if name == "fixtures.json" and not is_dir:
            return "container", "kt19c synthetic fixtures (no model output)"
        return "unrec", None

    def cls_kt19d_ds(ds):
        def f(name, is_dir, rel):
            for k, s in sp.slots.items():
                if k[0] == "kt19d" and s["folder"] == rel and s["name"] == name and not is_dir:
                    return "slot", k
            m = rx_k19d.fullmatch(name)
            if m and not is_dir:
                mods = models_of(m.group(1), S3)
                hit = [k for k, s in sp.slots.items() if k[0] == "kt19d" and k[1] == ds and k[3] == m.group(2)
                       and set(s["info"]["models"]) & set(mods or []) and seeds_of(s["info"]["seeds"]) & seeds_of(m.group(3))] if mods else []
                if hit:
                    return "alias", hit
            return "unrec", None
        return f

    def cls_kt19d_top(name, is_dir, rel):
        if is_dir and name in ("assist2009", "nips_task34", "assist2015"):
            return "descend", cls_kt19d_ds(name)
        return "unrec", None
    sp.folders = [("p2_results/audit_kt19c", cls_audit_top), ("p2_results/kt19d", cls_kt19d_top)]
    return sp


def spec_g4cle(S3):
    sp = Spec("g4cle")
    for ds in KEEN_DS:
        for v in ("original", "causal"):
            def head(d, ds=ds):
                return want_fields(d, {"script": "kt16c_keenkt.py", "dataset": ds, "fold": 0, "seed": 42, "se_mode": "inclusive", "lr": 0.001,
                                       "d_model": 128, "d_ff": 256, "batch": 128, "epochs": 200, "patience": 10, "use_CL": False,
                                       "diffusion_weight": 0.1, "noise_level": 0.2, "no_test": True})
            sp.add(("kt16c", ds, v), folder="p2_results/keenkt_cl", name=f"keenkt16c_{ds}_f0_s42_inclusive_zp_lr0.001_d128_b128_cl0_{v}_r1iso.json",
                   kind="kt16c", task=f"0042_p2r1_g4_keencl0_{ds}_{v}", script="kt16c_keenkt.py", pos=["../pykt-toolkit", "../downloads_untrusted/ext"],
                   flags={"--dataset": ds, "--fold": "0", "--seed": "42", "--variants": v, "--zeropad_fix": True, "--lr": "0.001", "--cl": "0",
                          "--diffusion_weight": "0.1", "--noise_level": "0.2", "--d_model": "128", "--d_ff": "256", "--batch": "128",
                          "--epochs": "200", "--patience": "10", "--iso_checks": True, "--no_test": True, "--tag": "_r1iso",
                          "--out": "../p2_results/keenkt_cl"},
                   head=head, head_keys={"script", "dataset", "fold", "protocol", "seed", "se_mode", "lr", "d_model", "d_ff", "batch", "epochs",
                                         "patience", "use_CL", "use_uncertainty_aug", "cl_weight", "diffusion_weight", "noise_level", "no_test",
                                         "max_steps", "eval_rows", "timing_probe", "zeropad_fix_causal"}, role="main")

    def cls(name, is_dir, rel):
        if not is_dir:
            for k, s in sp.slots.items():
                if s["name"] == name:
                    return "slot", k
            m = S3.RX_K16C.fullmatch(name)
            if m and m.group(11) == "_r1":
                return "void", "G1, withdrawn: never opened (R1-G1X-0)"
            if m and m.group(11) == "_r1iso":
                hit = [k for k in sp.slots if k[1] == m.group(1) and k[2] == m.group(10)]
                if hit:
                    return "alias", hit
        return "unrec", None
    sp.folders = [("p2_results/keenkt_cl", cls)]
    return sp


def spec_cl0e(S3):
    sp = Spec("cl0e")
    head_keys = {"script", "release", "keenkt_py_md5", "preset", "config", "overrides", "dataset", "fold", "protocol", "seed", "se_mode", "lr",
                 "epochs", "patience", "n_pid", "aux_weights_in_loss", "no_test", "max_steps", "eval_rows"}
    for ds in KEEN_DS:
        for v in ("original", "causal"):
            lr = CL0_LR[(ds, v)]

            def head(d, ds=ds, lr=lr):
                return want_fields(d, {"script": "kt16d_keenkt.py", "keenkt_py_md5": KT19D_DEPS["keenkt"], "preset": "released",
                                       "overrides": {"cl": 0}, "dataset": ds, "fold": 0, "seed": 42, "se_mode": "inclusive", "lr": float(lr),
                                       "epochs": 200, "patience": 10, "no_test": lambda x: not x, "max_steps": lambda x: not x,
                                       "eval_rows": lambda x: not x})
            for kind in ("json", "npz"):
                sp.add(("kt16d", ds, v, kind), folder="p2_results/keenkt_g1r_cl0", name=None, kind="kt16d" if kind == "json" else "npz",
                       task=f"0040_p2r1_g1rcl0_{ds}_{v}", script="kt16d_keenkt.py", pos=["../pykt-toolkit", "../downloads_untrusted/ext"],
                       flags={"--dataset": ds, "--fold": "0", "--seed": "42", "--variants": v, "--lr": lr, "--preset": "released", "--cl": "0",
                              "--zeropad_fix": True, "--epochs": "200", "--patience": "10", "--iso_checks": True, "--save_pred": True,
                              "--tag": "_r1cl0", "--out": "../p2_results/keenkt_g1r_cl0"},
                       head=head if kind == "json" else None, head_keys=head_keys, role="main" if kind == "json" else "pred", info={"lr": lr})

    def cls(name, is_dir, rel):
        if is_dir:
            return "unrec", None
        if name == "diverged.json":
            return "container", "coordinator's register of cells that diverged twice (no metric)"
        m = S3.RX_K16D.fullmatch(name)
        if m:
            key = ("kt16d", m.group(1), m.group(7), "npz" if m.group(9) == "_pred.npz" else "json")
            ok = (m.group(2) == "0" and m.group(3) == "42" and m.group(4) == "released" and m.group(5) and m.group(8) == "_r1cl0"
                  and same(m.group(6), CL0_LR[(m.group(1), m.group(7))]))
            if key in sp.slots:
                return ("slot", key) if ok else ("alias", [key])
        return "unrec", None
    sp.folders = [("p2_results/keenkt_g1r_cl0", cls)]
    return sp


def spec_g2be(S3):
    sp = Spec("g2be")
    head_keys = {"script", "dataset", "data_fold", "train_seed", "variant", "oof_k", "model_type", "config", "optim", "init_lr", "wd",
                 "batch_size", "max_iter"}
    for arm, cfg, bs, pre in (("g2b", "code", 128, "0041_p2r1_g2b_code_"), ("g2", "readme", 32, "0041_p2r1_g2_")):
        for v in S3.FOWN_VERS:
            base, oof = v.replace("_oof", ""), v.endswith("_oof")
            for d in (1, 2, 3, 4, 5):
                def head(x, d=d, v=v, cfg=cfg, bs=bs):
                    return want_fields(x, {"script": "finer_own.py", "dataset": "assist2009", "data_fold": d, "train_seed": 1,
                                           "variant": v.replace("_oof", "+oof"), "config": cfg, "batch_size": bs})
                fl = {"--data_fold": str(d), "--train_seed": "1", "--variant": base, "--config": cfg, "--save_pred": True, "--probe_split": "test",
                      "--out": "../p2_results/finer_own"}
                if oof:
                    fl["--oof"] = True
                for kind in ("json", "npz"):
                    sp.add((arm, v, d, kind), folder="p2_results/finer_own",
                           name=f"finer_own_assist2009_{base}{'_oof' if oof else ''}_d{d}_s1_{cfg}" + (".json" if kind == "json" else "_pred.npz"),
                           kind="finer" if kind == "json" else "npz", task=f"{pre}{v}_d{d}_s1", script="finer_own.py",
                           pos=["../downloads_untrusted/ext/finer", "../downloads_untrusted/ext/finer/Data/assist2009"], flags=fl,
                           head=head if kind == "json" else None, head_keys=head_keys,
                           role=("main" if arm == "g2b" else "g2_pair") if kind == "json" else "pred")

    def cls(name, is_dir, rel):
        if is_dir:
            return "unrec", None
        for k, s in sp.slots.items():
            if s["name"] == name:
                return "slot", k
        m = S3.RX_FOWN.fullmatch(name)
        if m and m.group(5) == "readme" and m.group(4) in ("2", "3") and (m.group(1) + (m.group(2) or "")) in S3.FOWN_VERS:
            return "container", "G2 (readme configuration), seeds 2-3: another group, not read here"
        return "unrec", None
    sp.folders = [("p2_results/finer_own", cls)]
    return sp


SPECS = {"g4e": spec_g4e, "g4cle": spec_g4cle, "cl0e": spec_cl0e, "g2be": spec_g2be}


# ===================================================================================================== binding
def scan_tasks(kit):
    """name (without the __<job> suffix) -> {"done": [paths], "pending": [paths], "failed": [paths]}; staging is not a queue."""
    out = {}
    wq = kit / "wq"
    for sub, state in (("done", "done"), ("running", "pending"), ("todo", "pending"), ("failed", "failed")):
        base = wq / sub
        if not base.is_dir():
            continue
        files = []
        for p in sorted(base.iterdir(), key=lambda q: q.name):
            if p.is_dir():
                files += [q for q in sorted(p.iterdir(), key=lambda q: q.name) if q.is_file()]
            elif p.is_file():
                files.append(p)
        for p in files:
            m = re.fullmatch(r"(.+?)__(\d+)", p.name)
            out.setdefault(m.group(1) if m else p.name, {"done": [], "pending": [], "failed": []})[state].append(p)
    return out


def bind(kit, sp, allow_unsourced=False):
    rel = lambda p: Path(os.path.relpath(p, kit)).as_posix()
    files = {k: [] for k in sp.slots}
    alias = {k: [] for k in sp.slots}
    unrec, containers, void = [], [], []

    def walk(folder, cls):
        d = kit / folder
        if not d.is_dir():
            return
        for p in sorted(d.iterdir(), key=lambda q: q.name):
            what, pay = cls(p.name, p.is_dir(), folder)
            if what == "descend":
                walk(f"{folder}/{p.name}", pay)
            elif what == "slot":
                files[pay].append(rel(p))
            elif what == "alias":
                for k in pay:
                    files[k].append(rel(p)); alias[k].append(rel(p))
            elif what == "container":
                containers.append({"path": rel(p), "what": pay})
            elif what == "void":
                void.append(rel(p) + f"  ({pay})")
            else:
                unrec.append(rel(p) + ("/" if p.is_dir() else ""))
    for folder, cls in sp.folders:
        walk(folder, cls)
    tasks = scan_tasks(kit)
    slots = {}
    for k, s in sp.slots.items():
        rec = {"key": list(k), "files": files[k], "task": s["task"], "problems": []}
        if alias[k]:
            rec["problems"].append(("重复未决", f"non-canonical name(s) {alias[k]} for this slot (ambiguous alias, wrong arm or configuration in the name)"))
        if len(files[k]) > 1:
            rec["problems"].append(("重复未决", f"{len(files[k])} files for one slot (ambiguous alias or duplicate)"))
        if not files[k]:
            rec["state"] = "缺" if s["required"] else "缺（可选，读到时才读）"
            slots[k] = rec
            continue
        t = tasks.get(s["task"], {"done": [], "pending": [], "failed": []})
        rec["task_files"] = [rel(p) for p in t["done"] + t["pending"] + t["failed"]]
        if t["pending"]:
            rec["problems"].append(("任务未结束", f"{[rel(p) for p in t['pending']]}"))
        if not t["done"]:
            rec["problems"].append(("来源未核", "no finished producing task in wq/done"))
        for p in t["done"]:
            script, pos, fl, dup = parse_cmd(p.read_text(encoding="utf-8", errors="replace"))
            bad = []
            if Path(script).name != s["script"]:
                bad.append(f"script {script}")
            if pos != s["pos"]:
                bad.append(f"positional {pos}")
            if dup:
                bad.append(f"repeated flags {dup}")
            if set(fl) != set(s["flags"]):
                bad.append(f"flags {sorted(set(fl) ^ set(s['flags']))}")
            for f, w in s["flags"].items():
                if f in fl and not (w(fl[f]) if callable(w) else same(fl[f], w)):
                    bad.append(f"{f} {fl[f]!r}")
            if bad:
                rec["problems"].append(("绑定冲突", f"task {rel(p)}: {'; '.join(bad)}"))
        order = ("重复未决", "绑定冲突", "任务未结束", "来源未核")
        st = next((o for o in order if any(x[0] == o for x in rec["problems"])), "绑定")
        if st == "来源未核" and allow_unsourced:
            st = "绑定（来源未核，--allow_unsourced）"
        rec["state"] = st
        slots[k] = rec
    return {"slots": slots, "unrecognised": unrec, "containers": containers, "void": void}


def blocked_states(B):
    return {k: r for k, r in B["slots"].items() if r["state"] not in ("绑定", "缺", "缺（可选，读到时才读）", "绑定（来源未核，--allow_unsourced）")}


def meta_check(kit, sp, B):
    """Full mode, before any result value: decode only the leading configuration fields of each bound JSON."""
    probs, n = {}, 0
    for k, r in B["slots"].items():
        s = sp.slots[k]
        if not r["files"] or s.get("head") is None:
            continue
        n += 1
        try:
            d, stop = head_fields(kit / r["files"][0], s["head_keys"])
        except (OSError, ValueError) as e:
            probs[k] = [f"leading fields not decodable ({type(e).__name__})"]; continue
        pr = s["head"](d)
        if pr:
            probs[k] = pr
    return probs, n


# ===================================================================================================== access ledger / gates
def ledger_lines(path):
    if not path.exists():
        return []
    return [ln.split("\t") for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]


def append_ledger(path, group, step, me, extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\t{group}\t{step}\tp2_stats3e_v3.py {me}\tjob {os.environ.get('SLURM_JOB_ID', '')}\t{extra}\n")


# ===================================================================================================== g4e tables
def col_i(per, S3):
    """Round-3 correction (i), descriptive second column (1E-G4-1)."""
    sts = [tuple(per[c]) for c in COND6]
    if any(s == "fail" for s, _ in sts):
        return "fail", sorted({x for s, d in sts if s == "fail" for x in d})
    rr = [per[f"init{s}_rerand"][0] for s in (0, 1, 2)]
    ab = [per[f"init{s}"][0] for s in (0, 1, 2)]
    if all(x == "pass" for x in rr) and all(x in ("pass", "c_unresponsive") for x in ab):
        silent = [f"init{s}" for s in (0, 1, 2) if per[f"init{s}"][0] == "c_unresponsive"]
        return ("pass", []) if not silent else ("pass_asbuilt_c_silent", silent)
    return S3.aggregate6(sts)


def collect_kt19c(R, S2, S3):
    """The kt19c records the frozen read_g4 used (same files, same settings filter); first copy per key, all copies kept."""
    recs, copies = {}, {}
    for r in R.L.rows:
        if r["role"] not in ("audit_file", "g6_file"):
            continue
        d = S2.jload(R.L.kit / r["path"]); meta = d.get("_meta", {})
        lab = r["label"]; g6 = r["role"] == "g6_file"
        want_rr = "off" if g6 else "both"
        if (meta.get("dataset") != r["dataset"] or meta.get("n_batches") != 20 or meta.get("n_cuts") != 3 or meta.get("rerandomize_zero_init") != want_rr
                or S2.num(meta.get("tol")) != TOL or meta.get("cut_len") not in (0, None)):
            continue
        for mdl, ent in d.items():
            if mdl == "_meta":
                continue
            key = (r["dataset"], lab, mdl)
            if isinstance(ent, dict) and "error" in ent and "runs" not in ent:
                for s in meta.get("init_seeds", []):
                    for mm in (("",) if g6 else ("", "_rerand")):
                        recs.setdefault(key, {}).setdefault(f"init{s}{mm}", {"error": ent["error"]})
                continue
            for cond, S in (ent.get("runs") or {}).items():
                copies.setdefault((key, cond), []).append(S)
                recs.setdefault(key, {}).setdefault(cond, S)
    return recs, copies


def collect_kt19d(R, S2, sp, B):
    KDR, probs = {}, []
    for k, r in B["slots"].items():
        if k[0] != "kt19d" or not r["files"]:
            continue
        _, ds, lab, part = k
        d = S2.jload(R.kit / r["files"][0])
        got = {m: (e.get("runs") or {}) for m, e in d.items() if m != "_meta" and isinstance(e, dict)}
        miss = [m for m in sp.slots[k]["info"]["models"] if m not in got]
        if miss:
            probs.append(f"{r['files'][0]}: no record for {miss}")
        KDR[(ds, lab, part)] = got
    return KDR, probs


def kd_get(KDR, ds, lab, part, mdl, cond):
    runs = KDR.get((ds, lab, part), {}).get(mdl)
    if runs is None:
        return None, "缺（无 kt19d 文件或记录）"
    r = runs.get(cond)
    if not isinstance(r, dict):
        return None, "缺（条件无记录）"
    if "reused_from" in r:
        src = runs.get(r["reused_from"])
        if isinstance(src, dict) and "error" not in src and "reused_from" not in src:
            return src, f"沿用 {r['reused_from']}"
        return None, f"沿用的 {r['reused_from']} 缺或报错"
    if "error" in r:
        return None, f"报错：{str(r['error'])[:120]}"
    return r, "ok"


def maxes_of(S):
    if not isinstance(S, dict) or "error" in S:
        return {k: None for k in "abde"}
    return {k: (num(S[k].get("max")) if isinstance(S.get(k), dict) and (S[k].get("n") or 0) > 0 else None) for k in "abde"}


def native_eval(r):
    """1E-G4-5 qualifications on one native condition (version 3): class identity, every edit present with targets, no
    inconsistency, lost target or prefix-key mismatch, finite maxima.  The threshold and witness parts moved to the
    decision table (nnat_decision, plan:187).  Returns (qualifications ok, problems)."""
    if r is None:
        return False, ["缺"]
    pr = []
    if r.get("native_class_identity") != "ok":
        pr.append(f"native_class_identity {r.get('native_class_identity')}")
    E = r.get("edits") or {}
    for k in "abde":
        e = E.get(k)
        if not isinstance(e, dict):
            pr.append(f"({k}) 缺"); continue
        if not e.get("targets"):
            pr.append(f"({k}) 无目标")
        for f, lab in (("inconsistent", "原生与审计逐目标不一致"), ("lost_targets", "目标丢失"), ("prefix_key_mismatch", "共同前缀键不同")):
            if e.get(f):
                pr.append(f"({k}) {lab} {e.get(f)}")
        if num(e.get("max_abs_native")) is None:
            pr.append(f"({k}) 原生最大 |Δp| 非数")
    return not pr, pr


def _wpos(e):
    for rd in (e.get("rounds") or []):
        for w in (rd.get("witness") or []):
            return [w.get("row"), w.get("t"), w.get("u")]
    return None


def nnat_decision(r, M):
    """plan:187 (round-23 correction 3): the one N_nat decision table of a (model, dataset, condition).  r: the J2 native
    record; M: the J2V (kt19d_natv2) condition record or None.  Returns the rows, the raw maxima and the verdict:
    '计入' / '排除：合格编辑有可重放见证' / '未决：合格越阈未复现' / '未决：越阈来源未分清' / '未决：非数'."""
    E = (r or {}).get("edits") or {}
    raw = {k: num((E.get(k) or {}).get("max_abs_native")) for k in "abde"}
    rows = []
    for k in "ade":
        e = E.get(k) or {}
        rows.append({"part": f"({k}) 严格后缀目标（J2）", "kind": "qualified", "max_abs": raw[k], "position": _wpos(e),
                     "n_witness": int(e.get("n_witness") or 0)})
    eb = E.get("b") or {}
    same = [c for rd in (eb.get("rounds") or []) for c in (rd.get("same_attempt") or [])]
    BS = (M or {}).get("b_single") if isinstance(M, dict) else None
    FA = (M or {}).get("firstslot_b") if isinstance(M, dict) else None
    if isinstance(BS, dict) and isinstance(FA, dict):
        rr = num(BS.get("raw_max_all_targets"))
        agree = raw["b"] is not None and rr is not None and abs(raw["b"] - rr) <= TOL
        rows.append({"part": "(b) 单槽目标（直接本答；J2V 重算）", "kind": "qualified", "max_abs": num(BS.get("max_abs_native")),
                     "position": BS.get("position"), "n_witness": int(BS.get("n_witness") or 0), "n_unreplayed": int(BS.get("n_unreplayed") or 0)})
        f1 = FA.get("first_slot") or {}
        rows.append({"part": "(b) 多 KC 题的可归属首槽（本人单改，plan:186）", "kind": "qualified", "max_abs": num(f1.get("max_abs_own")),
                     "position": f1.get("position"), "n_witness": int(f1.get("n_witness") or 0), "n_unreplayed": int(f1.get("n_unreplayed") or 0),
                     "denominator": FA.get("attributable_first_slots"), "unverified": FA.get("unverified")})
        lo = FA.get("later_only") or {}
        rows.append({"part": "(b) 仅后槽的同次整题响应（经核实，单列披露）", "kind": "later_only", "max_abs": num(lo.get("max_abs_own")),
                     "position": lo.get("position"), "n_witness": int(lo.get("n_witness") or 0)})
        un = FA.get("unclassified") or {}
        rows.append({"part": "(b) 归类未核（首槽未计分、题次不完整、仅整批响应或后槽未复现）", "kind": "unclassified", "max_abs": num(un.get("max_abs")),
                     "position": un.get("position"), "n": un.get("n")})
        if not agree:
            rows.append({"part": "(b) J2 原始最大值与 J2V 重算不一致", "kind": "unclassified", "max_abs": raw["b"], "position": None,
                         "j2v_raw": rr})
    else:
        wit = [w for rd in (eb.get("rounds") or []) for w in (rd.get("witness") or [])]
        if wit:
            rows.append({"part": "(b) 单槽目标的可重放见证（J2）", "kind": "qualified", "max_abs": max(abs(num(w.get("dp_native")) or 0.0) for w in wit),
                         "position": [wit[0].get("row"), wit[0].get("t"), wit[0].get("u")], "n_witness": len(wit)})
        rows.append({"part": "(b) 全部目标（无 J2V 分类；原 1EA-3 的同次作答格另列）", "kind": "unclassified", "max_abs": raw["b"], "position": None,
                     "n_same_attempt_cells": len(same)})
    if isinstance(M, dict):
        for rt in ("full", "padded"):
            L = ((M.get("lastpos_b") or {}).get(rt)) or {}
            if L:
                rows.append({"part": f"(b) 末位（{'满行' if rt == 'full' else '补齐行'}，plan:185）", "kind": "qualified",
                             "max_abs": num(L.get("max_abs_native")) if L.get("targets") else 0.0, "position": None, "n_witness": int(L.get("n_witness") or 0)})
    q = [x for x in rows if x["kind"] == "qualified"]
    u = [x for x in rows if x["kind"] == "unclassified"]
    if any(x["max_abs"] is None for x in q + u):
        v = "未决：非数"
    elif any(x["max_abs"] >= TOL for x in q):
        v = "排除：合格编辑有可重放见证" if any(x["max_abs"] >= TOL and x.get("n_witness") for x in q) else "未决：合格越阈未复现"
    elif any(x["max_abs"] >= TOL for x in u):
        v = "未决：越阈来源未分清"
    else:
        v = "计入"
    lo_rows = [x for x in rows if x["kind"] == "later_only"]
    return {"raw_max_by_edit": raw, "rows": rows, "verdict": v, "counts": v == "计入", "witness": v.startswith("排除"),
            "later_only_disclosed": (lo_rows[0] if lo_rows and (lo_rows[0]["max_abs"] or 0) >= TOL else None),
            "whole_item_observation_1EA-3": {"n_same_attempt_cells": len(same), "max_abs": max((abs(num(c.get("dp_native")) or 0.0) for c in same), default=0.0)},
            "table_version": "N_nat 判定表 v1（plan:187；p2_stats3e 第 3 版）"}


def natv_eval(rec):
    """1E-G4-5a (plan:169, 172, 173, 180-181) on one (model, dataset) record of the supplementary native verification:
    {"init0": M, "init0_rerand": M or {"reused_from": "init0"}}, M = {"edit_identity": {a|b|d|e: ok|fail|untested},
    "lastpos_b": {"full": L, "padded": L}, "state_binding": {"status", "max_abs_state_diff"}, "start_state": {"status",
    "rounds_checked", "rounds_total", "lastpos"}, "b_single", "firstslot_b"} (kt19d_natv2), L = {"coverage", "targets",
    "inconsistent", "max_abs_native", "n_witness", "selection": "row_end"}.  Version 3: the last position is the row's end
    (plan:185), records without the row-end selection add 0; the (b) parts must be present for the decision table.
    Returns ok (necessary for N_nat), problems, same_impl (plan:172), start_verified (plan:181), start_scope (plan:188)."""
    if not isinstance(rec, dict):
        return {"ok": False, "problems": [NATV_ABSENT], "same_impl": False, "start_verified": False, "start_all_rounds": False,
                "start_scope": "未核", "first_slot": None}
    pr, same_impl, start, start_all, scope, fs = [], True, True, True, [], {}
    for c in COND_RO:
        M = rec.get(c)
        if isinstance(M, dict) and M.get("reused_from") in COND_RO and M.get("reused_from") != c:
            M = rec.get(M["reused_from"])
        if not isinstance(M, dict):
            pr.append(f"{c}: 记录缺"); same_impl = start = False
            continue
        ei = M.get("edit_identity") or {}
        for k in "abde":
            if ei.get(k) != "ok":
                pr.append(f"{c}: ({k}) 编辑身份{'未核' if ei.get(k) in (None, 'untested') else '不符'}")
        lp = M.get("lastpos_b") or {}
        for rt, nm in (("full", "满行"), ("padded", "补齐行")):
            L = lp.get(rt)
            if not isinstance(L, dict):
                pr.append(f"{c}: {nm}末位单 KC (b) 未测"); continue
            cov = L.get("coverage")
            if cov != "complete_single":
                pr.append(f"{c}: {nm}末位 " + {"fragment": "为已知题次片段", "boundary_unknown": "边界未明",
                                                "no_target": "无合格目标"}.get(cov, f"覆盖 {cov!r}") + "，记未测")
                continue
            if not (L.get("targets") or 0) >= 1:
                pr.append(f"{c}: {nm}末位无已测目标，记未测")
            if L.get("inconsistent"):
                pr.append(f"{c}: {nm}末位原生与审计逐目标不一致 {L.get('inconsistent')}")
            mx = num(L.get("max_abs_native"))
            if mx is None or mx >= TOL:
                pr.append(f"{c}: {nm}末位原生最大 |Δp| " + ("非数" if mx is None else "≥ 1e-6"))
            if L.get("n_witness"):
                pr.append(f"{c}: {nm}末位有原生越阈见证 {L.get('n_witness')}")
            if L.get("selection") != "row_end":
                pr.append(f"{c}: {nm}末位不是按行末事件选取（第 1 版选择器的记录），记未测（plan:185）")
        if not isinstance(M.get("b_single"), dict) or not isinstance(M.get("firstslot_b"), dict):
            pr.append(f"{c}: (b) 的单槽与多 KC 首槽分类缺（plan:186、187）")
        else:
            F = M["firstslot_b"]
            fs[c] = {"attributable_first_slots": F.get("attributable_first_slots"), "unverified": F.get("unverified"), "items": F.get("items"),
                     "by_class": F.get("by_class")}
        sb = M.get("state_binding") or {}
        d = num(sb.get("max_abs_state_diff"))
        if not (sb.get("status") == "ok" and d is not None and d <= TOL):
            same_impl = False
        ss = M.get("start_state") or {}
        if ss.get("status") != "ok":
            start = start_all = False
        else:
            rc_, rt_ = ss.get("rounds_checked"), ss.get("rounds_total")
            if not (isinstance(rc_, list) and isinstance(rt_, int) and rt_ > 0 and sorted(set(rc_)) == list(range(rt_))):
                start_all = False
            scope.append(f"{c}: 抽样轮 {len(set(rc_ or []))}/{rt_ if rt_ else '?'}" + ("加末位" if ss.get("lastpos") else "，末位未核"))
            if not ss.get("lastpos"):
                start = False
    return {"ok": not pr, "problems": pr, "same_impl": same_impl and not pr, "start_verified": start, "start_all_rounds": start and start_all,
            "start_scope": "；".join(scope) if start else "未核", "first_slot": fs}


def c_only_note(S):
    """plan:100 (1E-G4-1): an as-built condition may be read as 'only the history control was silent' only when c is
    measured with a finite max <= 1e-6 and a, b, d, e are each measured with a finite max < 1e-6."""
    if not isinstance(S, dict) or "error" in S:
        return "不能解释为仅 c 无响应：该条件无记录或报错"
    why = []
    c = S.get("c") if isinstance(S.get("c"), dict) else {}
    cm = num(c.get("max"))
    if not (c.get("n") or 0) > 0 or cm is None:
        why.append("c 缺测")
    elif cm > TOL:
        why.append("c 有响应")
    for k in "abde":
        x = S.get(k) if isinstance(S.get(k), dict) else {}
        m = num(x.get("max"))
        if not (x.get("n") or 0) > 0 or m is None:
            why.append(f"{k} 缺测")
        elif m >= TOL:
            why.append(f"{k} ≥ 1e-6")
    return "仅 c 无响应" if not why else "不能解释为仅 c 无响应：" + "、".join(why)


def i1_units(cells, ref_pass, KD):
    """plan:101 (1E-CTL-2): the two secondary rates with their units.  Full combination (control x dataset): the clean
    reference passes in all six conditions and every expected check is measured in all six; per condition (control x
    dataset x condition): the reference passes in that condition and every expected check is measured there.  A unit is
    detected when every expected check in it is >= 1e-6.  'det/ev', or '无定义' when nothing is evaluable."""
    fd = fe = cd = ce = 0
    excl = []
    for (mdl, ds), conds in cells.items():
        exp = KD.LEAK_EXPECT[mdl]; ref = KD.CTL_REF[mdl]
        ok_c = {c: bool(ref_pass.get((ref, ds, c))) and all(mx.get(k) is not None for k in exp) for c, mx in conds.items()}
        for c, mx in conds.items():
            if ok_c[c]:
                ce += 1; cd += int(all(mx[k] >= TOL for k in exp))
            else:
                excl.append(f"{mdl}|{ds}|{c}: " + ("参照未通过" if not ref_pass.get((ref, ds, c)) else "预期检查未测"))
        if len(conds) == 6 and all(ok_c.values()):
            fe += 1; fd += int(all(conds[c][k] >= TOL for c in conds for k in exp))
    rate = lambda d, e: f"{d}/{e}" if e else "无定义"
    return {"full_combination (control x dataset; reference passes and expected checks measured in all six conditions)": rate(fd, fe),
            "per_condition (control x dataset x condition; reference passes and expected checks measured in that condition)": rate(cd, ce),
            "excluded_units": excl}


def i1_scoring_witness(cells, KD, ev):
    """plan:104 (round 22/23, I1 network-internal positive controls): per control x dataset, condition and expected check,
    whether the crossing is at a scored position: '计分见证' (evidence says scored), '越阈位置未计分', '计分状态未核' (only
    a maximum, no position evidence), '未越阈或未测'.  The registered I1 is unchanged; the column counts the combinations
    whose every expected item in every condition has a scoring witness."""
    rows, full = [], 0
    for (mdl, ds), conds in cells.items():
        exp = sorted(KD.LEAK_EXPECT[mdl])
        per, allw = {}, True
        for c, mx in conds.items():
            for k in exp:
                v = mx.get(k)
                if v is None or v < TOL:
                    st = "未越阈或未测"
                else:
                    e = ev.get((mdl, ds, c, k))
                    st = "计分状态未核" if not isinstance(e, dict) else ("计分见证" if e.get("scored") else "越阈位置未计分")
                allw &= st == "计分见证"
                per[f"{c}|{k}"] = st
        full += int(allw)
        rows.append({"control": mdl, "dataset": ds, "every_expected_item_scoring_witnessed": allw, "per_condition_check": per})
    return {"complete_scoring_witness_combinations": f"{full}/{len(cells)}", "rows": rows,
            "note": "kt19c 只存每项检查的最大值，越阈位置未存；缺位置依据时填'计分状态未核'（plan:104）。登记 I1 与 M10 照原规则"}


KEEN_VARIANT = {"keenkt_original": "原版：两条路径同时开启", "keenkt_gatefix": "只修门控：zero_pad 未修时的残余响应",
                "keenkt_zpfix": "只修 zero_pad：门控未修时的残余响应", "keenkt_causal": "两处都修（参照）"}


def margin_of(conds, checks):
    """plan:321 (1E-G4-16): per expected check the minimum over the six conditions of max |dp| in 1e-6 units, with the
    number of measured conditions; the six-condition margin exists only when every check is measured in all six."""
    per = {}
    for k in sorted(checks):
        vals = [conds[c][k] for c in COND6 if isinstance(conds.get(c), dict) and conds[c].get(k) is not None]
        per[k] = {"min_over_conditions_e6": e6(min(vals)) if vals else None, "conditions_measured": f"{len(vals)}/6"}
    full = all(v["conditions_measured"] == "6/6" for v in per.values())
    mins = [v["min_over_conditions_e6"] for v in per.values()]
    return per, (min(mins) if (full and mins) else None), ("" if full else "六条件余量未核")


def g4e_tables(R, S2, S3, KD, sp, B):
    G = R.res["tables"]["g4"]; lib = G["library_per_model"]
    recs, copies = collect_kt19c(R, S2, S3)
    KDR, kd_probs = collect_kt19d(R, S2, sp, B)
    T = {}
    # ---- per library model: registered label, (i) column, verified, asset, native, N membership
    rows, N, Ni = [], {}, {}
    for ds in LIB_DS:
        mods = []
        for g in ("g1", "g1s", "g1g", "g2", "g3", "g4"):
            for mdl in S3.G4_LIB[g]:
                x = lib.get(mdl, {}).get(ds, {})
                per = x.get("per_condition", {})
                reg = (x.get("status"), list(x.get("detail") or []))
                ci = col_i(per, S3) if len(per) == 6 else reg
                kr = recs.get((ds, g, mdl), {})
                rr_params = {c: (kr[c].get("rerandomized_params") if isinstance(kr.get(c), dict) else None) for c in COND6 if c.endswith("_rerand")}
                lab = kd_label_of(mdl, S3)
                ro = {c: kd_get(KDR, ds, lab, "readout", mdl, c) for c in COND_RO}
                sw = {c: kd_get(KDR, ds, lab, "sw", mdl, c) for c in COND6}
                nat = {c: kd_get(KDR, ds, lab, "native", mdl, c) for c in COND_RO}
                exh = {c: kd_get(KDR, ds, lab, "exh_b", mdl, c) for c in COND6}
                ro_pass = all(r is not None and r.get("status") == "pass" for r, _ in ro.values())
                s_ok = {c: (r is not None and bool(KD.s_satisfied(r))) for c, (r, _) in sw.items()}
                w_ok = {c: (r is not None and bool(KD.w_satisfied(r))) for c, (r, _) in sw.items()}
                vlab = KD.verified_label(ro_pass, all(s_ok.values()), all(w_ok.values()))
                kd_missing = [f"{p} {c}: {n_}" for p, dd in (("readout", ro), ("sw", sw)) for c, (r, n_) in dd.items() if r is None]
                if kd_missing and vlab != "已验证":
                    vlab = f"未验证（kt19d 记录缺或报错：{'；'.join(kd_missing[:4])}{' …' if len(kd_missing) > 4 else ''}）"
                verified = vlab == "已验证"
                asset, asset_src = ASSET.get(mdl, ("none", "无静态结构"))
                ev_ = ASSET_EVIDENCE.get((mdl, ds))
                if asset == "generator_only" and isinstance(ev_, dict) and ev_.get("bound"):
                    asset, asset_src = "upstream", f"上游可核：{ev_.get('basis', '')}（plan:190）"
                nev = {c: native_eval(r) for c, (r, _) in nat.items()}
                quals_ok = all(v[0] for v in nev.values())
                rec_v = NATV_RECORDS.get((mdl, ds))
                natv = natv_eval(rec_v)

                def jv(c, rec_v=rec_v):
                    if not isinstance(rec_v, dict):
                        return None
                    M_ = rec_v.get(c)
                    if isinstance(M_, dict) and M_.get("reused_from") in COND_RO and M_.get("reused_from") != c:
                        M_ = rec_v.get(M_["reused_from"])
                    return M_ if isinstance(M_, dict) else None
                dec = {c: nnat_decision(nat[c][0], jv(c)) for c in COND_RO}
                dec0 = {c: nnat_decision(nat[c][0], None) for c in COND_RO}
                dec_ok = all(d["counts"] for d in dec.values())
                native_ok = quals_ok and dec_ok
                native_wit = any(d["witness"] for d in dec.values())
                m = {"g4": reg[0], "verified": verified, "upstream_ok": asset in ("none", "upstream"), "native_ok": native_ok and natv["ok"],
                     "native_witness": native_wit, "asset": asset}
                mods.append(m)
                in_g4 = reg[0] == "pass"; in_val = in_g4 and verified; in_up = in_val and m["upstream_ok"]
                in_nat_sampled = in_up and quals_ok and all(d["counts"] for d in dec0.values())
                in_nat = in_up and native_ok and natv["ok"]
                words = [PER_ROW_WORDING]
                if any(d["later_only_disclosed"] for d in dec.values()):
                    words.append("仅后槽的同次整题响应（多 KC 题后槽读到同次作答的兄弟槽；首槽不变），单列披露，不作越阈见证（plan:186、187）")
                if asset == "generator_only":
                    words.append("资产只知生成器：上游身份未核，该行只报本地观察（plan:190）")
                if reg[0] == "fail" and not ro_pass:
                    words.append("不通过，读出未验证（1E-G4-4）")
                if mdl == "dimkt" and reg[0] == "pass":
                    words.append("通过（字段 sdseqs、qdseqs 在 (d) 中未随题号重算）；列入盲区段（9.2.10）")
                if asset == "placeholder":
                    words.append("占位资产下的结果；'通过'不能推到上游资产（1E-G4-6）")
                if mdl in SAMPLING:
                    words.append(SAMPLING[mdl])
                exh_flag = sum(int((r or {}).get("flagged_keys") or 0) for r, _ in exh.values())
                if reg[0] == "pass" and exh_flag:
                    words.append("抽样切点通过；穷举 (b) 发现与位置有关的读当前作答（1E-G4-15）")
                if any((r or {}).get("status") == "穷举未完成（超时）" for r, _ in exh.values()):
                    words.append("穷举未完成（超时），已测键照报")
                if any((r or {}).get("stacked") for r, _ in exh.values()):
                    words.append("穷举 (b) 有条件用叠批测得：叠批键只在有逐键串行对照或等价依据时计入原批覆盖，否则记'原批未核'；64 键抽验不足以给其余键记原批阴性"
                                 "（1E-G4-15，plan:314）")
                scope = (f"数据集 {ds}、序列长度 200、20 批 × 16 行 × 每行 3 个切点 × 6 个条件、容差 1e-6、{'已验证' if verified else '未验证'}；"
                         "G4 的有限配对数未存，覆盖未知，阴性结论只限于有效配对（1E-G4-10）")
                rows.append({
                    "model": mdl, "dataset": ds, "kt19c_group": g, "kt19d_label": lab,
                    "registered_R2-G4-2": {"status": reg[0], "label": STZ.get(reg[0], reg[0]), "detail": reg[1],
                                           "per_condition": {c: list(per[c]) for c in per}},
                    "round3_i_descriptive": {"status": ci[0], "label": STZ.get(ci[0], ci[0]), "detail": list(ci[1])},
                    "columns_differ": ci[0] != reg[0],
                    "differ_info": ({"as_built_conditions_c_unresponsive": [c for c in ("init0", "init1", "init2") if per.get(c, [None])[0] == "c_unresponsive"],
                                     "rerandomized_params": rr_params,
                                     "reading_plan100": {c: c_only_note(kr.get(c)) for c in ("init0", "init1", "init2")
                                                         if per.get(c, [None])[0] == "c_unresponsive"}} if ci[0] != reg[0] else None),
                    "verified_1E-G4-4": {"label": vlab, "readout_agreement": {c: ({"status": r.get("status"), "rows": r.get("rows"), "positions": r.get("positions"),
                                                                                    "max_abs_dp": r.get("max_abs_dp"), "median_abs_dp": r.get("median_abs_dp"),
                                                                                    "min_abs_dp": r.get("min_abs_dp"), "n_over_tol": r.get("n_over_tol"),
                                                                                    "label_mismatch": r.get("label_mismatch"), "mask_mismatch": r.get("mask_mismatch"),
                                                                                    "row_identity": r.get("row_identity"),
                                                                                    "loader_vs_rebuilt_input_max_dp_descriptive": r.get("loader_vs_rebuilt_input_max_dp"),
                                                                                    "source": n_} if r is not None else {"status": n_})
                                                                                for c, (r, n_) in ro.items()},
                                         "readout_native_scope": "读出原生只核初始化种子 0 的两种模式；种子 1、2 的四个条件标'读出原生未核'",
                                         "S_satisfied": s_ok, "W_satisfied": w_ok,
                                         "S_W_detail": {c: ({k: r.get(k) for k in ("cuts", "cuts_identical_to_audit_batch", "S_full", "S_padded", "S_all",
                                                                                     "Wb_full", "Wb_padded", "Wb_all", "Wc_full", "Wc_padded", "Wc_all",
                                                                                     "Wa_all_descriptive")} | {"source": n_}) if r is not None else {"source": n_}
                                                        for c, (r, n_) in sw.items()}},
                    "asset_1E-G4-6": {"class": asset, "source": asset_src},
                    "native_1E-G4-5_7": {"consistent_and_below_1e-6": native_ok, "replayable_witness": native_wit, "qualifications_ok": quals_ok,
                                         "decision_table_plan187": {c: dec[c] for c in COND_RO},
                                         "decision_without_J2V (sampled targets only, descriptive)": {c: dec0[c]["verdict"] for c in COND_RO},
                                         "per_condition": {c: {"ok": v[0], "problems": v[1], "source": nat[c][1],
                                                               "edits": ({k: {f: (nat[c][0].get("edits") or {}).get(k, {}).get(f) for f in
                                                                              ("targets", "inconsistent", "lost_targets", "prefix_key_mismatch", "max_abs_native",
                                                                               "max_abs_audit", "max_abs_diff", "n_witness", "n_same_attempt", "targets_padded_row",
                                                                               "targets_full_row", "targets_last_valid")} for k in "abde"}
                                                                         if nat[c][0] is not None else None),
                                                               "witnesses": ({k: [w for rd in ((nat[c][0].get("edits") or {}).get(k, {}).get("rounds") or [])
                                                                                  for w in (rd.get("witness") or [])][:50] for k in "abde"} if nat[c][0] is not None else None)}
                                                           for c, v in nev.items()},
                                         "scope": SCOPE_ABSTRACT + "；缺见证时结论只限于重建输入",
                                         "prefix_targets": "(a)(d)(e) 的目标是 1..s1 的全部计分位置（不只切点 u）；见证记 u、s0、s1、t（plan:174）"},
                    "native_supplement_1E-G4-5a": natv,
                    "exhaustive_b_1E-G4-15": {c: ({k: r.get(k) for k in ("status", "eligible_keys", "measured_keys", "valid_pairs", "flagged_keys", "max",
                                                                          "stacked", "row_identity")} | {"source": n_, "flagged_first": (r.get("flagged") or [])[:20]})
                                                  if r is not None else {"source": n_} for c, (r, n_) in exh.items()},
                    "coverage_1E-G4-10": {"G4": {c: ({k: (kr[c].get(k) or {}).get("n") for k in "abcde"} if isinstance(kr.get(c), dict) and "error" not in kr[c]
                                                     else None) for c in COND6},
                                          "G4_note": "kt19c 只存每项检查的 n 与 max，有限配对数未存，覆盖未知"},
                    "counts_in": {"N_G4": in_g4, "N_val": in_val, "N_up": in_up, "N_nat": in_nat,
                                  "N_nat_same_implementation": in_nat and natv["same_impl"], "start_state_verified": natv["start_verified"],
                                  "start_state_all_rounds": natv["start_all_rounds"], "start_state_scope": natv["start_scope"],
                                  "first_slot_attributable": {c: (v or {}).get("attributable_first_slots") for c, v in (natv.get("first_slot") or {}).items()},
                                  "sampled_targets_only (descriptive, not N_nat)": in_nat_sampled},
                    "wording": words, "pass_scope": scope})
        N[ds] = dict(KD.n_counts(mods))
        ac = KD.asset_counts(mods)
        N[ds]["asset_counts (kt19d.asset_counts)"] = ac
        N[ds]["N_up_cross_check"] = ac["N_up"] == N[ds]["N_up"]
        N[ds]["unverified_asset_not_counted"] = sorted(r["model"] for r in rows if r["dataset"] == ds and r["asset_1E-G4-6"]["class"] == "unverified")
        N[ds]["placeholder_only"] = {"models": sorted(r["model"] for r in rows if r["dataset"] == ds and r["asset_1E-G4-6"]["class"] == "placeholder"),
                                     "of_which_registered_pass": ac["placeholder_pass"]}
        Ni[ds] = sum(1 for r in rows if r["dataset"] == ds and r["round3_i_descriptive"]["status"] in ("pass", "pass_asbuilt_c_silent"))
        rds = [r for r in rows if r["dataset"] == ds]
        N[ds]["N_nat_same_implementation (plan:172)"] = sum(1 for r in rds if r["counts_in"]["N_nat_same_implementation"])
        N[ds]["start_state_verified (plan:181)"] = {"models": sum(1 for r in rds if r["counts_in"]["start_state_verified"]),
                                                    "of_which_in_N_nat": sum(1 for r in rds if r["counts_in"]["start_state_verified"] and r["counts_in"]["N_nat"]),
                                                    "scope (plan:188)": "按模型、数据集、模式、批、抽样轮和编辑核对；J2V 直接检查抽样轮 1/3（第 0 轮）加末位 (b)",
                                                    "all_sampled_rounds_verified_models": sum(1 for r in rds if r["counts_in"]["start_state_all_rounds"])}
        N[ds]["first_slot_coverage (plan:186)"] = {
            "models_with_attributable_first_slots": sum(1 for r in rds if any(v for v in r["counts_in"]["first_slot_attributable"].values())),
            "of_which_in_N_nat": sum(1 for r in rds if r["counts_in"]["N_nat"] and any(v for v in r["counts_in"]["first_slot_attributable"].values()))}
        vc = {}
        for r in rds:
            if r["counts_in"]["N_up"]:
                for c, d in r["native_1E-G4-5_7"]["decision_table_plan187"].items():
                    vc[d["verdict"]] = vc.get(d["verdict"], 0) + 1
        N[ds]["decision_table_verdicts_over_N_up_conditions (plan:187)"] = vc
        N[ds]["upstream_identity_unverified (plan:190)"] = sorted(r["model"] for r in rds if r["asset_1E-G4-6"]["class"] == "generator_only")
        N[ds]["sampled_targets_only (descriptive, not N_nat; 1E-G4-5a)"] = sum(1 for r in rds if r["counts_in"]["sampled_targets_only (descriptive, not N_nat)"])
        N[ds]["N_nat_excluded_by_supplement"] = sorted(r["model"] for r in rds if r["counts_in"]["sampled_targets_only (descriptive, not N_nat)"]
                                                       and not r["counts_in"]["N_nat"])
    T["N_1E-G4-2"] = {ds: {"denominator": len(S3.LIB_MODELS), **N[ds], "N_round3_i_descriptive": Ni[ds],
                           "registered_N_of_read_g4": G["N_pass"].get(ds, 0)} for ds in LIB_DS}
    T["N_nat_rule_1E-G4-5a"] = ("N_nat 另须补充原生验证（kt19d_natv2）证明编辑身份、满行与补齐行在行末事件上的单 KC (b) 覆盖（plan:169、185），"
                                "并由同一张判定表（plan:187）判为'计入'：合格部分（(a)(d)(e) 严格后缀、(b) 单槽、多 KC 题可归属首槽、末位）都 < 1e-6，"
                                "越阈且来源未分清的部分为空；仅后槽的同次整题响应单列披露。缺证的行对 N_nat 加 0。"
                                + ("此次读取没有补充验证的输入：全部行对 N_nat 加 0" if not NATV_RECORDS else f"补充验证记录 {len(NATV_RECORDS)} 条"))
    T["N_nat_decision_table_version"] = "N_nat 判定表 v1（plan:187；p2_stats3e 第 3 版）"
    T["N_scope"] = SCOPE_ABSTRACT
    T["not_audited"] = S3.NOT_AUDITED
    T["library_models"] = rows
    T["columns_differ"] = [{"model": r["model"], "dataset": r["dataset"], "registered": r["registered_R2-G4-2"]["label"],
                            "round3_i": r["round3_i_descriptive"]["label"], **(r["differ_info"] or {})} for r in rows if r["columns_differ"]]
    # ---- controls: I1 two columns, M10, (e), margins, keenkt_causal
    cells, ref_pass, cell_rows = {}, {}, []
    for mdl, ds in KD.CTL_CELLS:
        lab = "keen" if mdl.startswith("keenkt_") else "ctl"
        cr = recs.get((ds, lab, mdl), {})
        cells[(mdl, ds)] = {c: maxes_of(cr.get(c)) for c in COND6}
        ref = KD.CTL_REF[mdl]
        rr = recs.get((ds, lab, ref), {})
        for c in COND6:
            ref_pass[(ref, ds, c)] = isinstance(rr.get(c), dict) and KD.cond_status(rr[c])[0] == "pass"
    i1_kd, st_kd = KD.i1_registered(cells)
    clean, det, ev = KD.i1_clean_reference(cells, ref_pass)
    trig, missed = KD.m10_trigger(cells)
    for (mdl, ds), conds in cells.items():
        exp = sorted(KD.LEAK_EXPECT[mdl])
        okc = [c for c, mx in conds.items() if ref_pass.get((KD.CTL_REF[mdl], ds, c)) and all(mx.get(k) is not None for k in exp)]
        why = None
        if not okc:
            why = "参照在所有条件都未通过" if not any(ref_pass.get((KD.CTL_REF[mdl], ds, c)) for c in conds) else "预期检查未测"
        cell_rows.append({"control": mdl, "dataset": ds, "expected": exp, "registered_cell": st_kd[(mdl, ds)],
                          "per_condition": {c: {"measured_missed": [k for k in exp if mx.get(k) is not None and mx[k] < TOL],
                                                "unmeasured": [k for k in exp if mx.get(k) is None],
                                                "reference": KD.CTL_REF[mdl], "reference_passes": bool(ref_pass.get((KD.CTL_REF[mdl], ds, c)))}
                                            for c, mx in conds.items()},
                          "clean_reference_evaluable": bool(okc), "excluded_because": why,
                          "clean_reference_detected": (all(conds[c][k] >= TOL for c in okc for k in exp) if okc else None)})
    T["I1"] = {"registered_I1_frozen_read_g4": G["I1_leak_controls_flagged_as_expected"], "registered_I1_kt19d_rule": i1_kd,
               "registered_agree": G["I1_leak_controls_flagged_as_expected"].split("/")[0] == i1_kd.split("/")[0],
               "clean_reference_subset_1E-CTL-2": clean, "detected": det, "evaluable": ev, "cells": cell_rows,
               "secondary_rates_with_units_plan101": i1_units(cells, ref_pass, KD),
               "note": "主列是登记的 I1（按六条件的登记预期项，检出数 / 12）；次要率只作描述，单位见键名"}
    T["I1"]["scoring_witness_plan104"] = i1_scoring_witness(cells, KD, I1_EVIDENCE)
    T["M10_1E-CTL-3"] = {"trigger": trig, "missed_measured": [list(x) for x in missed], "frozen_trigger": G["R1-G4-3_trigger_trained_weight_audit"],
                         "frozen_missed": G["missed_controls"], "note": "单纯未测不触发；触发后的设计照 R2-G4-6，读取代码在运行前另写、另记 MD5"}
    e_rows = []
    for (mdl, ds), conds in cells.items():
        ev_ = {c: mx.get("e") for c, mx in conds.items()}
        meas = [v for v in ev_.values() if v is not None]
        if E_EXPECT[mdl]:
            st = ("未按预期（有条件 (e) 实测 < 1e-6）" if any(v < TOL for v in meas) else
                  "不可评估（有条件 (e) 未测）" if len(meas) < 6 else "按预期被 (e) 标出")
        else:
            st = ("多读到 (e)" if any(v >= TOL for v in meas) else "不可评估（有条件 (e) 未测）" if len(meas) < 6 else "按预期未被 (e) 标出")
        e_rows.append({"control": mdl, "dataset": ds, "expected_e": E_EXPECT[mdl], "e_max_by_condition": ev_, "status": st})
    for ds in LIB_DS:
        cr = recs.get((ds, "g1", "atkt"), {})
        mx = {c: maxes_of(cr.get(c)) for c in COND6}
        bad = [c for c, m in mx.items() if any(m[k] is not None and m[k] < TOL for k in "ae")]
        unm = [c for c, m in mx.items() if any(m[k] is None for k in "ae")]
        e_rows.append({"control": "atkt (library, g1)", "dataset": ds, "expected": "每个条件被 (a)(e) 标出",
                       "a_e_max_by_condition": {c: {"a": m["a"], "e": m["e"]} for c, m in mx.items()},
                       "status": "未按预期" if bad else ("不可评估" if unm else "按预期")})
        e_rows.append({"control": "atktfix (library, g1)", "dataset": ds, "expected": "通过",
                       "registered_status": STZ.get(lib.get("atktfix", {}).get(ds, {}).get("status"), lib.get("atktfix", {}).get(ds, {}).get("status"))})
    T["e_expectation_1E-CTL-5 (not in I1)"] = {"rows": e_rows, "note": "kt19b 已标出 ATKT，照实披露"}
    marg = []
    for (mdl, ds), conds in cells.items():
        per, mval, why = margin_of(conds, KD.LEAK_EXPECT[mdl])
        marg.append({"control": mdl, "dataset": ds, "by_expected_check": per, "margin_e6": mval, "margin_note": why,
                     "kind": "KeenKT 的真实路径（已知阳性对照）" if mdl.startswith("keenkt_") else "网络内对照",
                     "variant": KEEN_VARIANT.get(mdl, "")})
    for ds in KEEN_DS:                                               # plan:321: the doubly fixed version as the reference row
        cr = recs.get((ds, "keen", "keenkt_causal"), {})
        per, mval, why = margin_of({c: maxes_of(cr.get(c)) for c in COND6}, {"a", "b"})
        marg.append({"control": "keenkt_causal", "dataset": ds, "by_expected_check": per, "margin_e6": mval, "margin_note": why,
                     "kind": "参照（不是对照）", "variant": KEEN_VARIANT["keenkt_causal"]})
    T["detection_margin_1E-G4-16 (descriptive)"] = {"rows": marg, "unit": "1e-6",
                                                    "wording": "G4 里的 KeenKT 变体是路径已知之后搭的已知阳性对照，不是盲测发现（P2R4-S8 (1)(2)）；"
                                                               "原版的联合响应不量化任一路径的独立贡献（plan:321）"}
    kc = []
    for ds in KEEN_DS:
        cr = recs.get((ds, "keen", "keenkt_causal"), {})
        st = {c: list(KD.cond_status(cr.get(c))) for c in COND6}
        nd = [c for c in COND6 if isinstance(cr.get(c), dict) and num(cr[c].get("repeat_same_input_max_dp")) is not None
              and cr[c]["repeat_same_input_max_dp"] >= TOL]
        reads = sorted({x for s, d in st.values() if s == "fail" for x in d})
        kc.append({"dataset": ds, "per_condition": st, "checks_read": reads, "nondeterministic_conditions": nd,
                   "label": (f"{KEEN_FIXED}（kt19c 两块 qid 混合构造、随机初始化）：读到 " + ",".join(reads) if reads
                             else f"{KEEN_FIXED}（kt19c 两块 qid 混合构造、随机初始化）：未读到 a,b,d,e")
                   + ("；不确定性（同输入重复 ≥ 1e-6）" if nd else "")})
    T["keenkt_causal_1E-CTL-4"] = {"rows": kc, "wording": (f"不论 G4 结果如何，摘要、RQ2、K2–K4、对 AKT 的比较和结论都称'{KEEN_FIXED}'，不写 fully causal；"
                                                           "G4 的四个对照注明两块 qid 混合构造与随机初始化；并列 G1R 该版本在验证行 iso 上的结果；"
                                                           "即使对照通过，发布预设的整体保证仍标未证（plan:99）")}
    T["KeenKT_controls_1E-CTL-7"] = ("kt19c 的 build_keenkt 以 qid 嵌入、d_model 128、d_ff 256、2 个块、dropout 0.1、预测层 512 / 256、不确定性增强关、"
                                     "对比学习开（eval 时不起作用）构造 KeenKT（kt19c_audit.py 第 435–441 行），是 kt16c 一类的混合设置，不是 G1R 的发布配置；"
                                     "它们检验 SE 门控与 zero_pad 两条通路在网络内能否被审计检出，与 G1R 的复现判定无关")
    # ---- uncertainty, sampling, duplicates, G6 wording
    def rep_obs(x):
        ds_, mdl_, c_ = (x.split("/") + ["", "", ""])[:3]
        for (d_, g_, m_), cc in recs.items():
            if d_ == ds_ and m_ == mdl_ and isinstance(cc.get(c_), dict):
                return num(cc[c_].get("repeat_same_input_max_dp"))
        return None
    T["nondeterministic_1E-G4-11"] = [{"entry": x, "observed_repeat_max_dp": rep_obs(x),
                                       "threshold_mark": (None if rep_obs(x) is None else ("≥ 1e-6" if rep_obs(x) >= TOL else "< 1e-6")),
                                       "cause": "原因未核（只有固定种子 1234 与两次分数；归给可变状态须有控制计数器的证据，归给精度须有同一见证的配对重放，plan:103）"
                                       + ("；该模型另在推断时采样" if x.split("/")[1] in SAMPLING else ""),
                                       "source": "原因未核；进入 1E-G4-13 的 float64 复审时照该条的配对重放标准"}
                                      for x in G["nondeterministic"]]
    T["sampling_models_1E-G4-11"] = SAMPLING
    dups = []
    for (key, cond), cs in sorted(copies.items(), key=lambda kv: str(kv[0])):
        if len(cs) < 2:
            continue
        same_all = all(json.dumps(c, sort_keys=True) == json.dumps(cs[0], sort_keys=True) for c in cs[1:])
        if same_all:
            dups.append({"key": list(key), "condition": cond, "copies": len(cs), "disclosure": "无影响（副本逐字相同）"})
        elif any(not isinstance(c, dict) or "error" in c for c in cs):
            dups.append({"key": list(key), "condition": cond, "copies": len(cs), "disclosure": "敏感性未知（缺副本判定依据）"})
        else:
            dd = KD.dup_disclosure(cs)
            dups.append({"key": list(key), "condition": cond, "copies": len(cs), **dd,
                         "disclosure": "首份选择改变判定" if dd["same_key_different_verdict"] else "首份选择不改变判定"})
    T["same_key_copies_1E-G4-17"] = {"rows": dups, "summary": "无影响（没有同键副本）" if not dups else f"{len(dups)} 个同键副本",
                                     "frozen_read_g4": "冻结 read_g4 把任何重复记为'重复未决'（不取首份），照登记执行"}
    T["G6_1E-G6-1"] = {"wording": "SKVMN 只写'后续 KC 编号'，代码层面的原因写'未确认'（D3.7）", "described_only": True}
    T["kt19d_file_problems"] = kd_probs
    R.res["tables"]["g4e (addendum 1e part 2)"] = T
    md = R.md
    md += ["", "## Addendum 1e part 2 (p2_stats3e g4e): N counts, round-3 (i) column, verification (1E-G4-1..19)", ""]
    for ds in LIB_DS:
        n = T["N_1E-G4-2"][ds]
        md.append(f"- {ds}: N_G4 {n['N_G4']}, N_val {n['N_val']}, N_up {n['N_up']}, N_nat {n['N_nat']} (denominator {n['denominator']}; "
                  f"round-3 (i) descriptive N {n['N_round3_i_descriptive']}; placeholder-only {n['placeholder_only']}; "
                  f"asset not yet verified {n['unverified_asset_not_counted']}; N_nat same implementation "
                  f"{n['N_nat_same_implementation (plan:172)']}; start state verified {n['start_state_verified (plan:181)']}; "
                  f"sampled targets only (descriptive, not N_nat) {n['sampled_targets_only (descriptive, not N_nat; 1E-G4-5a)']})")
    md.append(f"- N_nat rule: {T['N_nat_rule_1E-G4-5a']}")
    md.append(f"- scope: {SCOPE_ABSTRACT}")
    md += ["", "| model | dataset | R2-G4-2 | round-3 (i) | verified | asset | native | N_G4 / val / up / nat |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["counts_in"]
        md.append(f"| {r['model']} | {r['dataset']} | {r['registered_R2-G4-2']['label']}"
                  f"{(' ' + ','.join(r['registered_R2-G4-2']['detail'])) if r['registered_R2-G4-2']['detail'] else ''} | "
                  f"{r['round3_i_descriptive']['label']} | {r['verified_1E-G4-4']['label']} | {r['asset_1E-G4-6']['class']} | "
                  f"{'ok' if r['native_1E-G4-5_7']['consistent_and_below_1e-6'] else 'no'}{' witness' if r['native_1E-G4-5_7']['replayable_witness'] else ''} | "
                  f"{int(c['N_G4'])}/{int(c['N_val'])}/{int(c['N_up'])}/{int(c['N_nat'])} |")
    md.append(f"- models whose two columns differ: {T['columns_differ'] or 'none'}")
    md.append(f"- I1 registered {T['I1']['registered_I1_frozen_read_g4']} (kt19d rule {i1_kd}); clean-reference subset {clean}; "
              f"M10 trigger {trig} (missed {missed})")
    for r in e_rows:
        md.append(f"- (e) {r['control']} {r['dataset']}: {r.get('status') or r.get('registered_status')}")
    for r in marg:
        md.append(f"- margin {r['control']} {r['dataset']}: {r['margin_e6']} x 1e-6 ({r['by_expected_check']})")
    for r in kc:
        md.append(f"- keenkt_causal {r['dataset']}: {r['label']}")
    md.append(f"- same-key copies: {T['same_key_copies_1E-G4-17']['summary']}; nondeterministic: {[x['entry'] for x in T['nondeterministic_1E-G4-11']]}")
    if kd_probs:
        md.append(f"- kt19d file problems: {kd_probs[:8]}")


# ===================================================================================================== g4cle / cl0e / g2be tables
def g4cle_tables(R):
    rows = []
    for r in R.res["tables"].get("g4_keen_cloff", []):
        iso = r.get("iso") or {}
        d_read = bool((iso.get("d_le_u") or {}).get("runs_read"))
        rows.append({"dataset": r["dataset"], "version": r["version"], "frozen_label": iso.get("label", r.get("status")),
                     "reads": iso.get("reads"),
                     "d_wording_1E-G4CL-2": ("对联合编辑有响应（kt16c 的 iso_checks 同时改后续题号 qf 与 KC cf）；未归给独立题号：G4_keen_cloff 以 --no_test 运行、"
                                             "没有保存权重，缺同一检查点上的原生见证，保留联合编辑的读数") if d_read else "d 未读到",
                     "K1-K3_labels_changed": False})
    R.res["tables"]["g4cle (addendum 1e part 2)"] = {
        "rows": rows, "1E-G4CL-1": "只作描述，写法同 R2-G1-6；只用于 K1–K3 的措辞；四格单列为 kt16c 混合配置诊断（D2.15 第 6 轮）",
        "1E-G4CL-3": "只有 kt16c 第 0 折种子 42 的阳性时，只改变该诊断行的措辞，不改 K1–K3 的任何标签"}
    R.md += ["", "## Addendum 1e part 2 (g4cle): wording fields 1E-G4CL-1..3", ""] + [f"- {r['dataset']} {r['version']}: {r['frozen_label']}; {r['d_wording_1E-G4CL-2']}" for r in rows]


def cl0e_tables(R):
    rows = []
    for r in R.res["tables"].get("cl0", []):
        v = "original" if r["version"] == "original" else "causal"
        reg = CL0_LR[(r["dataset"], v)]
        rows.append({"dataset": r["dataset"], "version": r["version"], "runs_in_cell": "1（第 0 折、种子 42）",
                     "lr_registered_1E-CL0-3": reg, "lr_read": r.get("lr"), "lr_matches": r.get("lr") is not None and same(r["lr"], reg),
                     "beside_paper": ("KeenKT 表 4 AS2009 w/o CL 84.45 ± 0.28：只并列；'± 0.28'的统计量定义未核，不计算相差几个发表 SD（1E-CL0-2）"
                                      if r["dataset"] == "assist2009" else "AS2015 没有发表的消融值")})
    R.res["tables"]["cl0e (addendum 1e part 2)"] = {
        "rows": rows,
        "1E-CL0-2": "P2-05、G4_keen_cloff、cl0 都不等于论文的 w/o CL（发布代码在 use_CL 为 0 时扩散项也不进损失，R1-G1X-3、D2.4）",
        "1E-CL0-4": ("12-12 的 4 个重跑在 cl0 登记读取完成之后按补充 1f 第 10.7 节读取；本读取不打开重跑。之后逐格列首跑、重跑及其差，"
                     "AS2009 并列 84.45；不以单次重跑位移触发正文句子（plan:504）")}
    R.md += ["", "## Addendum 1e part 2 (cl0e): 1E-CL0-2..4", ""] + [f"- {r['dataset']} {r['version']}: lr {r['lr_read']} (registered {r['lr_registered_1E-CL0-3']}); {r['beside_paper']}" for r in rows]


def native_auc(S2, z, n_scored):
    m = z["row"] < n_scored
    return S2.AUCPrep(z["y"][m].astype(int), z["p"][m].astype(float)).auc()


def g2be_tables(R, S2, B):
    """1E-G2B-2: per version, data folds 1-5, training seed 1: G2 (readme, batch 32) and G2b (code, batch 128)."""
    import numpy as np
    out, probs = [], []
    for v in ("official", "fixed", "fixed_oof"):
        folds, joint = [], False
        for d in (1, 2, 3, 4, 5):
            def files(arm):
                j, p = B["slots"].get((arm, v, d, "json")), B["slots"].get((arm, v, d, "npz"))
                return (j["files"][0] if j and j["files"] else None), (p["files"][0] if p and p["files"] else None)
            (j2, p2), (jb, pb) = files("g2"), files("g2b")
            if not (j2 and p2 and jb and pb):
                folds.append({"fold": d, "status": "缺文件"}); joint = True; continue
            x2, xb = S2.jload(R.kit / j2), S2.jload(R.kit / jb)
            n2z, nbz = S2.nload(R.kit / p2), S2.nload(R.kit / pb)
            z2 = {k: np.asarray(n2z[k]) for k in n2z.files}
            zb = {k: np.asarray(nbz[k]) for k in nbz.files}
            n2, nb = x2.get("test_rows_scored_finer"), xb.get("test_rows_scored_finer")
            k2 = z2["row"].astype(np.int64) * 100000 + z2["pos"].astype(np.int64)
            kb = zb["row"].astype(np.int64) * 100000 + zb["pos"].astype(np.int64)
            o2, ob = np.argsort(k2, kind="mergesort"), np.argsort(kb, kind="mergesort")
            same_keys = len(k2) == len(kb) and bool(np.array_equal(k2[o2], kb[ob]))
            same_y = same_keys and bool(np.array_equal(z2["y"][o2], zb["y"][ob]))
            rec = {"fold": d, "segments_native_batch32": n2, "segments_native_batch128": nb,
                   "test_rows": [(x2.get("rows") or {}).get("test"), (xb.get("rows") or {}).get("test")],
                   "positions": [int(len(k2)), int(len(kb))], "same_positions": same_keys, "same_labels": same_y,
                   "native_auc_recomputed_G2_batch32": native_auc(S2, z2, n2) if n2 is not None else None,
                   "native_auc_recomputed_G2b_batch128": native_auc(S2, zb, nb) if nb is not None else None}
            na2, nab = rec["native_auc_recomputed_G2_batch32"], rec["native_auc_recomputed_G2b_batch128"]
            rec["diff_G2b_minus_G2_native"] = (nab - na2) if (na2 is not None and nab is not None) else None
            rec["scored_sets_equal"] = bool(same_keys and same_y and n2 == nb)
            if same_keys and same_y:
                a2 = S2.AUCPrep(z2["y"][o2].astype(int), z2["p"][o2].astype(float)).auc()
                ab = S2.AUCPrep(zb["y"][ob].astype(int), zb["p"][ob].astype(float)).auc()
                rec.update(auc_G2_common=a2, auc_G2b_common=ab, diff_G2b_minus_G2_common=ab - a2)
            else:
                joint = True
            rec["native_diff_reading_plan88"] = ("原生差：两侧计分集合相同，可与同位置差对照" if rec["scored_sets_equal"] else
                                                 "原生差：计分集合不同或无法核实，写作训练与评分流程的联合变化（plan:88）")
            folds.append(rec)
        diffs = [f["diff_G2b_minus_G2_common"] for f in folds if "diff_G2b_minus_G2_common" in f]
        ndiffs = [f["diff_G2b_minus_G2_native"] for f in folds if f.get("diff_G2b_minus_G2_native") is not None]
        out.append({"version": v, "folds": folds,
                    "mean_diff_G2b_minus_G2_native": float(np.mean(ndiffs)) if len(ndiffs) == 5 else None,
                    "mean_diff_G2b_minus_G2_same_population": float(np.mean(diffs)) if (diffs and not joint) else None,
                    "label": ("同人群（相同段、位置和标签，逐折求差再平均五折）" if not joint else
                              "逐位置文件不足以核实人群：原生 AUC 之差写作'训练与评分流程的联合变化'")})
    R.res["tables"]["g2be (addendum 1e part 2)"] = {
        "1E-G2B-2_same_population": out, "pairing": "G2 与 G2b 逐版本配同一训练种子 1、数据折 1–5",
        "1E-G2B-3": ("两列分开解释（plan:88）：原生差在计分集合不同或无法核实时写作训练与评分流程的联合变化（含评分集合的差异）；"
                     "同位置差才是相同答案上的配置比较，写作优化器、批大小、轮数这组配置差的联合效应，不归给其中任何一项"),
        "1E-G2B-4": "G2b 的重跑输出在 g2b 登记读取之后才打开（补充 1f 第 10.7 节）；本读取不打开重跑"}
    R.md += ["", "## Addendum 1e part 2 (g2be): 1E-G2B-2 same-population comparison (G2b - G2)", ""] + \
        [f"- {r['version']}: {r['label']}; mean {r['mean_diff_G2b_minus_G2_same_population']}" for r in out]


# ===================================================================================================== main
FROZEN_READ = {"g4e": ("ledger_g4", "read_g4"), "g4cle": ("ledger_g4cl", "read_g4cl"), "cl0e": ("ledger_cl0", "read_cl0"),
               "g2be": (None, None)}


def frozen_vs_binding(R, sp, B, group):
    """The frozen names-only ledger must list exactly the bound files of the slots it reads."""
    bound = {r["files"][0] for k, r in B["slots"].items() if r["files"] and sp.slots[k]["role"] in ("audit_file", "g6_file", "main")}
    fro = {r["path"] for r in R.L.rows if r["role"] in ("audit_file", "g6_file", "main", "s12")}
    pr = []
    if fro != bound:
        pr.append(f"frozen ledger rows {sorted(fro - bound)[:6]} not bound; bound {sorted(bound - fro)[:6]} not in the frozen ledger")
    if group == "cl0e":
        for r in R.L.rows:
            k = next((kk for kk, b in B["slots"].items() if b["files"] and b["files"][0] == r["path"]), None)
            if k is not None:
                pb = B["slots"].get(k[:3] + ("npz",))
                if (pb["files"][0] if pb and pb["files"] else None) != r.get("pred"):
                    pr.append(f"{r['path']}: prediction file differs from the binding")
    return pr


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=GROUPS_E)
    ap.add_argument("--kit", default=str(HERE.parent)); ap.add_argument("--out", default="")
    ap.add_argument("--names_only", action="store_true")
    ap.add_argument("--require_registration", default="", help="path prefix of the stamped part-2 copy; some <prefix>*.md must carry this MD5")
    ap.add_argument("--access_ledger", default="", help="default <kit>/logs/p2_access_ledger.tsv")
    ap.add_argument("--allow_missing", action="store_true", help="only after the coordinator's written decision")
    ap.add_argument("--allow_unsourced", action="store_true", help="only after the coordinator's written decision")
    ap.add_argument("--erratum_reread", action="store_true", help="the one registered erratum re-reading (R2-0-3)")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
    A = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    grp = A.group
    for f, want in FROZEN.items():
        got = md5_raw(HERE / f) if (HERE / f).exists() else "missing"
        if got != want:
            print(f"[{grp}] REFUSED: {f} MD5 {got} is not the registered {want}; nothing listed or opened", flush=True)
            return 4
    sys.path.insert(0, str(HERE))
    import p2_stats3 as S3
    import kt19d_validate as KD
    S2 = S3.S2
    for mod, f in ((S3, "p2_stats3.py"), (S2, "p2_stats2.py"), (KD, "kt19d_validate.py")):
        if Path(mod.__file__).resolve() != (HERE / f).resolve():
            print(f"[{grp}] REFUSED: imported {f} is not the checked file", flush=True)
            return 4
    me = md5_raw(__file__)
    kit = Path(A.kit).resolve()
    out = Path(A.out).resolve() if A.out else kit / "p2_results" / "p2_stats3e" / grp
    led_path = Path(A.access_ledger) if A.access_ledger else kit / "logs" / "p2_access_ledger.tsv"
    if not A.names_only:
        pref = Path(A.require_registration) if A.require_registration else None
        cands = sorted(pref.parent.glob(pref.name + "*.md")) if pref is not None and pref.parent.is_dir() else []
        if not any(me in p.read_text(encoding="utf-8", errors="replace") for p in cands):
            print(f"[{grp}] REFUSED: no registration copy carries p2_stats3e_v3 MD5 {me} (1E-0-5); nothing opened", flush=True)
            return 2
        prior = ledger_lines(led_path)
        if any(len(x) > 2 and x[1] == grp and x[2] == "full_start" for x in prior) and not A.erratum_reread:
            print(f"[{grp}] REFUSED: a full reading of {grp} has started before (access ledger); read once (1E-0-3)", flush=True)
            return 7
        if grp == "g4cle" and not any(len(x) > 2 and x[1] == "g4e" and x[2] == "full_end" for x in prior):
            print(f"[{grp}] REFUSED: g4cle is read after g4e (1E-G4-20 step 5); no g4e full_end in the access ledger", flush=True)
            return 7
    sp = SPECS[grp](S3)
    out.mkdir(parents=True, exist_ok=True)
    S2.OPENED.clear()
    B = bind(kit, sp, A.allow_unsourced)
    R = S3.Run(argparse.Namespace(kit=str(kit), out=str(out), B=A.B, seed=A.seed, names_only=A.names_only, group=grp, allow_s2_md5=""), grp)
    R.md[0] = f"# This study, addendum 1e part 2, group {grp} (study/p2_stats3e_v3.py over the frozen p2_stats3; AUC x 100 unless noted)"
    if grp == "g2be":
        S3.ledger_finer_own(R, "g2b")
    else:
        getattr(S3, FROZEN_READ[grp][0])(R)
    fvb = frozen_vs_binding(R, sp, B, grp)
    R.L.unrecognised = sorted(set(R.L.unrecognised) | set(B["unrecognised"]))
    names = S3.write_ledger(R, "ledger_names")
    blocked = blocked_states(B)
    miss = [k for k, r in B["slots"].items() if r["state"] == "缺"]
    counts = {}
    for r in B["slots"].values():
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    with open(out / "binding.json", "w", encoding="utf-8") as fh:
        json.dump({"addendum": "1e part 2 (1E-G4-19)", "p2_stats3e_md5": me, "group": grp, "states": counts,
                   "slots": {"|".join(map(str, k)): {kk: vv for kk, vv in r.items()} for k, r in B["slots"].items()},
                   "unrecognised": B["unrecognised"], "containers": B["containers"], "void": B["void"],
                   "frozen_ledger_vs_binding": fvb, "result_files_opened": 0}, fh, indent=1, ensure_ascii=False)
    print(f"[{grp}] names-only ledger: {len(B['slots'])} slots; bound {counts.get('绑定', 0)}; missing {len(miss)}; unrecognised "
          f"{len(R.L.unrecognised)}; blocked {len(blocked) + (1 if fvb else 0)}; result files opened {len(S2.OPENED)}", flush=True)
    append_ledger(led_path, grp, "names_only", me, f"result files opened {len(S2.OPENED)}")
    if A.names_only:
        print(f"[{grp}] P2_STATS3E_NAMES_DONE", flush=True)
        return 0
    if blocked:
        print(f"[{grp}] STOP: {len(blocked)} blocked slot(s) (duplicate / alias / wrong arm or configuration / task / source); "
              "no result file opened", flush=True)
        return 6
    if R.L.unrecognised:
        print(f"[{grp}] STOP: {len(R.L.unrecognised)} unrecognised name(s); no result file opened", flush=True)
        return 3
    if fvb:
        print(f"[{grp}] STOP: the frozen names-only ledger and the binding disagree; no result file opened", flush=True)
        return 6
    if miss and not A.allow_missing:
        print(f"[{grp}] STOP: {len(miss)} missing slot(s); no result file opened", flush=True)
        return 5
    append_ledger(led_path, grp, "full_start", me, "result files opened 0")
    mprob, n_meta = meta_check(kit, sp, B)
    if mprob:
        with open(out / "binding.json", "r+", encoding="utf-8") as fh:
            doc = json.load(fh); doc["leading_field_conflicts"] = {"|".join(map(str, k)): v for k, v in mprob.items()}
            doc["leading_fields_decoded_files"] = n_meta; fh.seek(0); fh.truncate(); json.dump(doc, fh, indent=1, ensure_ascii=False)
        append_ledger(led_path, grp, "full_stop", me, f"result files opened 0; leading fields decoded {n_meta}")
        print(f"[{grp}] STOP: {len(mprob)} file(s) with a wrong arm or configuration in their leading fields; no result value decoded", flush=True)
        return 6
    R.res["source_marks_1E-0-1"] = ACCESS[grp]
    R.md += ["", "## Source marks (1E-0-1)", ""] + [f"- {a['arm']}: {a['category']}; {a['basis']}" + (f"; {a['note']}" if a.get("note") else "")
                                                     for a in ACCESS[grp]]
    if grp == "g4e":
        S3.read_g4(R)
        g4e_tables(R, S2, S3, KD, sp, B)
    elif grp == "g4cle":
        S3.read_g4cl(R)
        g4cle_tables(R)
    elif grp == "cl0e":
        S3.read_cl0(R)
        cl0e_tables(R)
    else:
        S3.read_finer_own(R, "g2b")
        g2be_tables(R, S2, B)
    R.res.update({"p2_stats2_md5": FROZEN["p2_stats2.py"], "p2_stats3_md5": FROZEN["p2_stats3.py"], "kt19d_validate_md5": FROZEN["kt19d_validate.py"],
                  "p2_stats3e_md5": me, "p2_stats3e_version": 3, "binding_states": counts, "leading_fields_decoded_files": n_meta,
                  "missing_slots_read_as_missing": ["|".join(map(str, k)) for k in miss]})
    S3.write_ledger(R, "ledger")
    R.res["opened_files"] = sorted(set(S2.OPENED))
    with open(out / "result.json", "w", encoding="utf-8") as fh:
        json.dump(R.res, fh, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(out / "result.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(R.md) + "\n")
    n_open = len(set(S2.OPENED))
    append_ledger(led_path, grp, "full_end", me, f"result files opened {n_open}")
    print(f"[{grp}] P2_STATS3E_DONE: opened {n_open} result files; outputs in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
