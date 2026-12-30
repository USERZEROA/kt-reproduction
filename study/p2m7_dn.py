"""This study, P2M7: one DenoiseKT run (pyKT) for the work queue, which passes its command line without a shell (no quoted
--train_args). cwd: ours/ (as the wq worker). Two forms:

  released <dataset> <fold> <seed> <out_dir> [--max_epochs N]
      D: the authors' released configuration of that (dataset, fold), from study/p2m7_released_cfg.json (DenoiseKT
      commit 2499805, file Parameter). All ten model hyperparameters go to wandb_denoisekt_train.py as flags; the
      released batch_size (64) goes through study/kt20b_pykt_baselines.py --set_param. <seed> is a number, or "rel" for
      the seed recorded in the released configuration of that fold (42 or 3407).
  grid <dataset> <fold> <seed> <lr> <dropout> <out_dir> [--max_epochs N]
      B: the registered tuning pipeline, unchanged: kt20_pykt_baselines.py with --seed / --learning_rate / --dropout
      only; every other setting stays at the wandb_denoisekt_train.py defaults and pyKT's kt_config.json (batch 256),
      exactly as in results_tune/ and results_seed/.

<out_dir> is the run's own folder, <root>/<group>/<dataset>_denoisekt_f<fold>; the group folder name must be
D_s<rel|seed> (released) or B_s<seed>_lr<lr>_do<dropout> (grid, numbers written with %g), so that kt20's checkpoint folder
(ckpt_kt20/<group>_<dataset>_denoisekt_f<fold>) is unique to the run and results can be found by name.
--max_epochs is for smoke tests only (kt20's own option); with it the group folder must carry the prefix smoke_, so a
smoke run never shares a checkpoint folder or a result file with a full run. --dry prints the command and exits.
Scripts are addressed from this file's location (kit/study/), the same kt20_pykt_baselines.py and pykt-toolkit as the
registered runs; <out_dir> is relative to the cwd (ours/), like the registered dn_* jobs' ../results_seed/...."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
DATASETS = ("assist2009", "nips_task34", "ednet")
HP_FLAGS = ("dropout", "dropout1", "bf", "final_fc_dim", "final_fc_dim2", "d_model", "d_ff", "num_attn_heads", "n_blocks",
            "learning_rate")


def die(msg):
    print(f"p2m7_dn: {msg}", flush=True)
    sys.exit(2)


argv = sys.argv[1:]
dry = "--dry" in argv            # print the kt20 / kt20b command and exit (checks only)
if dry:
    argv.remove("--dry")
max_epochs = []
if "--max_epochs" in argv:
    i = argv.index("--max_epochs")
    max_epochs = ["--max_epochs", str(int(argv[i + 1]))]
    del argv[i:i + 2]
if not argv or argv[0] not in ("released", "grid"):
    die(__doc__)
form = argv[0]
if (form == "released" and len(argv) != 5) or (form == "grid" and len(argv) != 7):
    die(f"wrong number of arguments for {form}: {argv}")
ds, fold = argv[1], int(argv[2])
if ds not in DATASETS or fold not in range(5):
    die(f"dataset / fold not in the P2M7 design: {ds} {fold}")
out = Path(argv[-1])
if out.name != f"{ds}_denoisekt_f{fold}":
    die(f"out_dir must end in {ds}_denoisekt_f{fold}, got {out}")
pre = "smoke_" if max_epochs else ""

if form == "released":
    doc = json.load(open(HERE / "p2m7_released_cfg.json", encoding="utf8"))
    if doc["source"]["commit"] != "2499805f3e789dab20be2f70086d9c07cc712609" or doc["source"]["md5"] != "9c63e08a1e62ca251154caac1b031adc":
        die("p2m7_released_cfg.json does not come from DenoiseKT commit 2499805 / Parameter MD5 9c63e08a...")
    c = doc["configs"][ds][str(fold)]
    seed = c["seed"] if argv[3] == "rel" else int(argv[3])
    if out.parent.name != f"{pre}D_s{argv[3]}":
        die(f"group folder must be {pre}D_s{argv[3]}, got {out.parent.name}")
    targs = [f"--seed {seed}"] + [f"--{k} {c['hp'][k]:g}" if isinstance(c["hp"][k], float) else f"--{k} {c['hp'][k]}" for k in HP_FLAGS]
    cmd = [sys.executable, "-I", "-X", "utf8", str(HERE / "kt20b_pykt_baselines.py"), str(KIT / "pykt-toolkit"), "--datasets", ds,
           "--models", "denoisekt", "--folds", str(fold), "--parallel", "1", "--out", str(out), "--train_args", " ".join(targs),
           "--set_param", f"batch_size={int(c['train_config']['batch_size'])}"] + max_epochs
    print(f"p2m7_dn released {ds} fold {fold}: Parameter line {c['line']}, released seed {c['seed']}, run seed {seed}", flush=True)
else:
    seed, lr, do = int(argv[3]), float(argv[4]), float(argv[5])
    grid_lr, grid_do = (1e-3, 2e-3, 1e-4), (0.1, 0.2, 0.3, 0.4, 0.5)
    if lr not in grid_lr or do not in grid_do:
        die(f"lr {lr} / dropout {do} not in the paper's grid {grid_lr} x {grid_do}")
    if out.parent.name != f"{pre}B_s{seed}_lr{lr:g}_do{do:g}":
        die(f"group folder must be {pre}B_s{seed}_lr{lr:g}_do{do:g}, got {out.parent.name}")
    kt20 = KIT / "kt20_pykt_baselines.py"
    kt20 = kt20 if kt20.exists() else HERE / kt20.name  # public layout: trainer in study/ (cluster: kit root)
    cmd = [sys.executable, "-I", "-X", "utf8", str(kt20), str(KIT / "pykt-toolkit"), "--datasets", ds,
           "--models", "denoisekt", "--folds", str(fold), "--parallel", "1", "--out", str(out),
           "--train_args", f"--seed {seed} --learning_rate {lr:g} --dropout {do:g}"] + max_epochs
print(" ".join(cmd), flush=True)
if dry:
    sys.exit(0)
sys.exit(subprocess.run(cmd).returncode)
