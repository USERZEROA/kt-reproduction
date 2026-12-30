"""Run one pyKT baseline fold with a given seed through kt20_pykt_baselines.py, without shell quoting (the work queue
passes its command line without a shell). python -I study/kt20_seed.py <dataset> <model> <fold> <seed> <out dir>   (cwd: ours/)"""
import subprocess
import sys
ds, m, f, s, out = sys.argv[1:6]
cmd = [sys.executable, "-I", "-X", "utf8", "../kt20_pykt_baselines.py", "../pykt-toolkit", "--datasets", ds, "--models", m,
       "--folds", f, "--parallel", "1", "--out", out, "--train_args", f"--seed {s}"]
print(" ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd).returncode)
