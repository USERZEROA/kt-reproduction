"""P2-08 follow-up (EdNet's remaining KC-vs-question gap): a KC-level TEST file in which every multi-KC question keeps
only its first KC row (is_repeat = 1 positions removed from the sequence and the row re-padded). The input history then
carries each past answer once, as at question level, and no sibling row exists to be scored. Train / valid files are
unchanged (the checkpoints are only re-scored). Writes pyKT data dir <ds>_kcdedup and a data_config entry.
python -I make_kcdedup.py <pyKT repo> <dataset>"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

repo = Path(sys.argv[1]); ds = sys.argv[2]
cfgp = repo / "configs" / "data_config.json"; cfg = json.load(open(cfgp))
src = repo / "data" / ds; dst = repo / "data" / f"{ds}_kcdedup"; dst.mkdir(exist_ok=True)
for f in src.iterdir():
    if f.is_file() and f.suffix != ".pkl":
        shutil.copy2(f, dst / f.name)
df = pd.read_csv(src / cfg[ds]["test_file"])
cols = [c for c in ["questions", "concepts", "responses", "selectmasks", "is_repeat", "timestamps", "usetimes"] if c in df.columns]
rows = []
for _, r in df.iterrows():
    seqs = {c: str(r[c]).split(",") for c in cols}
    L = len(seqs["responses"]); keep = [i for i in range(L) if seqs["is_repeat"][i] != "1"]
    out = r.copy()
    for c in cols:
        v = [seqs[c][i] for i in keep]
        out[c] = ",".join(v + ["-1"] * (L - len(v)))
    rows.append(out)
new = pd.DataFrame(rows)
new.to_csv(dst / cfg[ds]["test_file"], index=False)
e = dict(cfg[ds]); e["dpath"] = f"../data/{ds}_kcdedup"
if f"{ds}_kcdedup" not in cfg:
    shutil.copy2(cfgp, str(cfgp) + f".bak_before_{ds}_kcdedup")
cfg[f"{ds}_kcdedup"] = e; json.dump(cfg, open(cfgp, "w"), indent=4)
print("rows", len(new), "positions before", int((df["responses"].str.split(",").map(lambda x: sum(v != "-1" for v in x))).sum()),
      "after", int((new["responses"].str.split(",").map(lambda x: sum(v != "-1" for v in x))).sum()), "KCDEDUP_DONE")
