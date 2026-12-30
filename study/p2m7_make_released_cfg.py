"""P2M7 / D: turn the DenoiseKT authors' released per-fold configurations into study/p2m7_released_cfg.json.

Source: github.com/cuiying-111/DenoiseKT, commit 2499805f3e789dab20be2f70086d9c07cc712609 (2025-11-24, "Parameter"; the
commit adds only this file), file `Parameter` (git blob ba1a16af7328e1239b8876fef460885c2b4dee5f, 29310 bytes, MD5
9c63e08a1e62ca251154caac1b031adc). Read as plain text with `gh api ... -H "Accept: application/vnd.github.raw"`; the
copy lives in downloads_untrusted/ext/denoisekt_2499805/ and is only parsed here as data (json.loads per line).

Layout of the file: line 1 "fold", then per dataset a header line "<NAME>:" followed by five lines "<fold>  <json>",
each json being a saved pyKT config.json (train_config, model_config, data_config, params). The three datasets of
This study are ASSIST2009 (lines 3-7), NIPS34 (9-13) and EdNet (21-25); XES3G5M (15-19) is not used.

Kept per (dataset, fold): the model hyperparameters the pyKT train script has flags for (dropout, dropout1, bf,
final_fc_dim, final_fc_dim2, d_model, d_ff, num_attn_heads, n_blocks, learning_rate), the seed in params, and the
train_config (batch_size, num_epochs, optimizer, seq_len). The script refuses to write if the file hash differs, if a
dataset/fold is missing, if model_config and params disagree, or if num_q / num_c / max_concepts / maxlen /
input_type differ from our pyKT data_config.json (so the configuration loads as-is on our data and splits).

python -I study/p2m7_make_released_cfg.py <Parameter file> <pyKT data_config.json> <out json>     (cwd: kit root)
"""
import hashlib
import json
import re
import sys

src, dcfg_path, out = sys.argv[1:4]
raw = open(src, "rb").read()
MD5 = "9c63e08a1e62ca251154caac1b031adc"
BLOB = "ba1a16af7328e1239b8876fef460885c2b4dee5f"
md5 = hashlib.md5(raw).hexdigest()
blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
if md5 != MD5 or blob != BLOB:
    sys.exit(f"Parameter file hash differs: md5 {md5}, git blob {blob}")
NAMES = {"ASSIST2009": "assist2009", "NIPS34": "nips_task34", "EdNet": "ednet"}
HP = ("dropout", "dropout1", "bf", "final_fc_dim", "final_fc_dim2", "d_model", "d_ff", "num_attn_heads", "n_blocks",
      "learning_rate")
TRAIN = ("batch_size", "num_epochs", "optimizer", "seq_len")
ours = json.load(open(dcfg_path, encoding="utf8"))
cfg, cur = {}, None
for ln, line in enumerate(raw.decode("utf8").splitlines(), 1):
    s = line.strip()
    m = re.fullmatch(r"([A-Za-z0-9]+):", s)
    if m:
        cur = m.group(1)
        continue
    m = re.fullmatch(r"(\d)\s+(\{.*\})", s)
    if not m or cur not in NAMES:
        continue
    fold, d = int(m.group(1)), json.loads(m.group(2))
    mc, pa, tc, dc = d["model_config"], d["params"], d["train_config"], d["data_config"]
    if pa["fold"] != fold:
        sys.exit(f"line {ln}: params.fold {pa['fold']} != {fold}")
    for k in HP:
        if mc[k] != pa[k]:
            sys.exit(f"line {ln}: model_config[{k}] {mc[k]} != params[{k}] {pa[k]}")
    ds = NAMES[cur]
    for k in ("num_q", "num_c", "max_concepts", "maxlen", "input_type", "min_seq_len"):
        if dc[k] != ours[ds][k]:
            sys.exit(f"line {ln}: data_config[{k}] {dc[k]} != ours {ours[ds][k]} for {ds}")
    if pa["emb_type"] != "qid":
        sys.exit(f"line {ln}: emb_type {pa['emb_type']}")
    cfg.setdefault(ds, {})[str(fold)] = {"line": ln, "seed": pa["seed"], "hp": {k: mc[k] for k in HP},
                                         "train_config": {k: tc[k] for k in TRAIN}}
for ds in NAMES.values():
    if sorted(cfg.get(ds, {})) != ["0", "1", "2", "3", "4"]:
        sys.exit(f"{ds}: folds {sorted(cfg.get(ds, {}))}")
doc = {"source": {"repo": "github.com/cuiying-111/DenoiseKT", "commit": "2499805f3e789dab20be2f70086d9c07cc712609",
                  "path": "Parameter", "git_blob": BLOB, "md5": MD5, "bytes": len(raw),
                  "dataset_names": {v: k for k, v in NAMES.items()}},
       "note": "per-fold configurations as released; hp = pyKT wandb_denoisekt_train.py flags; train_config.batch_size "
               "is passed with kt20b --set_param (the train script has no flag); seed = params.seed of that fold",
       "configs": cfg}
with open(out, "w", encoding="utf8") as fh:
    json.dump(doc, fh, indent=1, sort_keys=True)
    fh.write("\n")
print(f"wrote {out}: " + ", ".join(f"{ds} {len(v)} folds" for ds, v in cfg.items()))
