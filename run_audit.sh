#!/usr/bin/env bash
# Perturbations only. No N_up or N_nat inference. Use --allow-placeholders only in a private scratch tree.
# Default: missing graph inputs are errors. The JSON records filenames, sources and digests.
# Prefix audit of pyKT models (paper, Section 4).
#
#   ./run_audit.sh <pykt-toolkit dir> [--models all|<group>|m1,m2,...] [--datasets assist2009,nips_task34]
#                  [--out results_local/audit] [--inject] [--fixtures]
#
# <pykt-toolkit dir>  a pyKT 0.0.38 source tree (upstream commit ccbaf37b plus patches/pykt_ccbaf37b.diff) whose
#                     data/<dataset>/ folders were prepared with pyKT's own preprocessing (data are not shipped).
# --models            model names or groups of study/kt19c_audit.py (ctl, keen, g1, g1s, g1g, g2, g3, g4, enh, all);
#                     default "all" = the 32 audited library models (cdfkt also needs the mamba_ssm package).
#                     The group "keen" needs KeenKT's released code (commit 911e4e46): pass its parent folder with
#                     KEENKT_DIR=<folder containing keenkt/>.
# --datasets          default assist2009,nips_task34 (the paper's audit).
# --inject            also run the injected faults (positive controls) of the paper: six forms at logit strengths
#                     1, 1e-2, 1e-4 and 1e-6 on the eight backbones, one batch per dataset (study/kt19b_audit.py).
#                     (In the paper's run IEKT and QIKT were audited in a second invocation of the same script, whose
#                     output replaces theirs in the first; the registered reader study/p2_stats2.py reads both.)
# --fixtures          CPU-only self-test of the audit on synthetic predictors (no pyKT needed), then exit.
#
# Setting of the paper (defaults of study/kt19c_audit.py): random initialisation, eval mode, 20 batches of 16 test
# sequences, 3 random cuts per sequence, initialisation seeds 0,1,2, each once as built and once with all-zero
# parameter tensors re-randomised (6 conditions), tolerance 1e-6. One JSON per dataset and group is written to --out;
# a model passes on a dataset if, in all six conditions, check (c) responds and (a), (b), (d), (e) stay below 1e-6.
# The registered counts of the paper (N_G4, N_val, N_up, N_nat) were read from these files by the registered reading
# code (study/p2_stats3e_v4.py, study/p2_stats3e_j2v4.py) together with the native validation of study/kt19d_*.py;
# results/audit/models.csv lists the per-model outcome.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
command -v "$PY" > /dev/null || PY=python3

if [ "${1:-}" = "--fixtures" ]; then
  export CUDA_VISIBLE_DEVICES=""
  exec "$PY" -I "$HERE/study/kt19c_audit.py" --fixtures --out "$HERE/results_local/fixtures"
fi
[ $# -ge 1 ] || { sed -n '2,15p' "$0"; exit 2; }
REPO="$(cd "$1" && pwd)"; shift
ASSET_ARGS=()
MODELS=all; DATASETS=assist2009,nips_task34; OUT="$HERE/results_local/audit"; INJECT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --models) MODELS="$2"; shift 2;;
    --datasets) DATASETS="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --allow-placeholders) ASSET_ARGS=(--allow-placeholders); shift;;
    --inject) INJECT=1; shift;;
    --fixtures) export CUDA_VISIBLE_DEVICES=""
  exec "$PY" -I "$HERE/study/kt19c_audit.py" --fixtures --out "$HERE/results_local/fixtures";;
    *) echo "unknown option $1"; exit 2;;
  esac
done
[ -f "$REPO/setup.py" ] && grep -q '0.0.38' "$REPO/setup.py" || echo "warning: $REPO does not look like pyKT 0.0.38"

INJECTED=akt,simplekt,sparsekt,dkt,sakt,dtransformer,iekt,qikt     # the eight backbones of the injected faults
KEEN=()
[ -n "${KEENKT_DIR:-}" ] && KEEN=(--keenkt_dir "$KEENKT_DIR")
IFS=, read -r -a DSS <<< "$DATASETS"
for ds in "${DSS[@]}"; do
  [ -f "$REPO/data/$ds/test_sequences.csv" ] || { echo "no $REPO/data/$ds/test_sequences.csv: prepare $ds with pyKT first"; exit 2; }
done
for ds in "${DSS[@]}"; do
  mkdir -p "$OUT/$ds"
  "$PY" -I "$HERE/study/kt19c_audit.py" "$REPO" --dataset "$ds" --models "$MODELS" --label "$(echo "$MODELS" | tr ',' '_')" \
        --n_batches 20 --batch 16 --n_cuts 3 --init_seeds 0,1,2 --rerandomize_zero_init both --tol 1e-6 \
        "${KEEN[@]}" "${ASSET_ARGS[@]}" --out "$OUT/$ds"
  if [ "$INJECT" = 1 ]; then
    mkdir -p "$OUT/positive_controls"; rm -f "$OUT/positive_controls/positive_controls_$ds.json"
    "$PY" -I "$HERE/study/kt19b_audit.py" "$REPO" --dataset "$ds" --models "$INJECTED" \
          --inject label_in_input,one_step_ahead,future_mean,sequence_mean,off_by_one,table_side \
          --eps 1,0.01,0.0001,0.000001 --out "$OUT/positive_controls"
  fi
done
echo "audit outputs in $OUT"

# Both scripts store the error of a model and go on to the next one. List such models here and end with code 1.
[ "$INJECT" = 1 ] || INJECTED=""
"$PY" -I - "$OUT" "$(echo "$MODELS" | tr ',' '_')" "$INJECTED" "${DSS[@]}" << 'END'
import json, sys
from pathlib import Path
out, label, injected, bad = Path(sys.argv[1]), sys.argv[2], [m for m in sys.argv[3].split(",") if m], []
read = lambda f: json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
for ds in sys.argv[4:]:
    prefix = read(out / ds / f"audit_{label}_init0-1-2.json"); faults = read(out / "positive_controls" / f"positive_controls_{ds}.json")
    bad += [f"{m} on {ds}" for m, r in prefix.items() if m != "_meta" and (r.get("error") or r.get("n_errors"))]
    bad += [f"{m} with injected faults on {ds}" for m in injected if "injected" not in faults.get(m, {})]
print("models with errors: " + (", ".join(bad) or "none")); sys.exit(1 if bad else 0)
END
