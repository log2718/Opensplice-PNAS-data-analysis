#!/bin/bash
#SBATCH --job-name=infer_fnbm_v4
#SBATCH --account=torch_pr_352_courant
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
# ^ GENERIC, not gpu:l40s:1 -- a typed gres is rejected outright on any
#   partition without that GPU model.
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
# ^ THE POINT OF THIS SCRIPT. infer.py one-hots the whole split in one go
#   (160,000 x 113 x 4 for upstream) and was OOM-killed on the login node,
#   which caps at a few GB. The model itself is 258 KB.
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/infer_fnbm_v4_%x_%A_%a.out
#SBATCH --error=logs/infer_fnbm_v4_%x_%A_%a.err
#SBATCH --array=0-5%1
#
# Per-sequence test-split predictions from v4 best.pt checkpoints, for the
# predicted-vs-actual density figure (F1) and its per-sweep-cell grid.
# Neither train.py nor score_fnbm_run.py ever wrote these -- they only
# produce the three numbers in test_metrics.csv.
#
#     mkdir -p logs
#     sbatch upstream_exon/slurm/infer_fnbm_v4.sbatch          # all tasks
#     sbatch --array=0,1 upstream_exon/slurm/infer_fnbm_v4.sbatch   # just F1
#
# Tasks, in the order the sweep grid wants them:
#   0  fnbm_o1_b1_v4_c5f128   upstream, 1e-5 / 128   <- the winner
#   1  fnbm_o1_syn70_v4       middle,   1e-4 /  64
#   2  fnbm_o1_b1_v4          upstream, 1e-4 /  64   <- sweep baseline
#   3  fnbm_o1_b1_v4_c5       upstream, 1e-5 /  64
#   4  fnbm_o1_b1_v4_f128     upstream, 1e-4 / 128
#   5  fnbm_o1_b1_v4_s1       upstream, 1e-4 /  64, seed 1
#
# Tasks 0-1 are the two F1 panels; 2-5 fill the 2x2 sweep grid and the seed
# replicate. Resumable: a task whose test_pred.csv already exists exits in
# seconds, so re-running after adding seeds costs nothing for finished cells.

set -euo pipefail

REPO=${REPO:-/scratch/yl12316/Opensplice-PNAS-data-analysis}
FNBM_REPO=${FNBM_REPO:-/scratch/yl12316/factorized-model-iterations}
OUT_DIR=${OUT_DIR:-/scratch/yl12316/results/upstream-exon-fnbm}
PYTHON_BIN=${PYTHON_BIN:-/scratch/yl12316/envs/fnbm/bin/python}
BATCH=${BATCH:-1024}
# Triton fast paths OFF by default, exactly as train_fnbm_v4.sbatch does.
NO_TRITON=${NO_TRITON:-1}

# One entry per task id. Upstream unless the name says syn70.
RUNS=(fnbm_o1_b1_v4_c5f128
      fnbm_o1_syn70_v4
      fnbm_o1_b1_v4
      fnbm_o1_b1_v4_c5
      fnbm_o1_b1_v4_f128
      fnbm_o1_b1_v4_s1)

TASK=${SLURM_ARRAY_TASK_ID:-0}
RUN_NAME=${RUNS[$TASK]:-}
[[ -n "$RUN_NAME" ]] || { echo "FATAL: no run for array task $TASK" >&2; exit 1; }

if [[ "$RUN_NAME" == *syn70* ]]; then
    DATA_DIR=/scratch/yl12316/data/fnbm_middle_500k
    WANT_N=80000
else
    DATA_DIR=/scratch/yl12316/data/fnbm_upstream_1m
    WANT_N=160000
fi

# A run that was never trained is SKIPPED, not fatal: the sweep seeds may not
# all exist yet, and one missing cell must not fail the whole array.
if [[ ! -f "$OUT_DIR/$RUN_NAME/best.pt" ]]; then
    echo "SKIP: $OUT_DIR/$RUN_NAME/best.pt does not exist (run not trained yet)"
    exit 0
fi

RUN_DIR="$OUT_DIR/$RUN_NAME"
DEST="$REPO/outputs/upstream_exon/sweep/$RUN_NAME"
RAW="$RUN_DIR/test_pred.csv"

cd "$REPO"
mkdir -p logs "$DEST"

for p in "$FNBM_REPO/infer.py" "$DATA_DIR/test.csv" \
         "$DATA_DIR/export_meta.json" \
         "$REPO/upstream_exon/fnbm/infer_reference_kernels.py"; do
    [[ -e "$p" ]] || { echo "FATAL: missing $p" >&2; exit 1; }
done

echo "host=$(hostname)  task=${SLURM_ARRAY_TASK_ID:-0}  run=$RUN_NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [[ -f "$DEST/test_pred.csv" ]]; then
    echo "already done -> $DEST/test_pred.csv"
    exit 0
fi

# --- inference -------------------------------------------------------------
if [[ -f "$RAW" ]]; then
    echo "--- raw predictions already present, skipping infer.py ---"
else
    echo "--- infer.py: $RUN_DIR on $DATA_DIR/test.csv  (NO_TRITON=$NO_TRITON) ---"
    if [[ "$NO_TRITON" == "1" ]]; then
        # Triton's first kernel launch JIT-compiles cuda_utils.so with gcc,
        # which needs Python.h. python3.12-devel is NOT installed on Torch
        # compute nodes, so that compile dies. The reference PyTorch path is
        # also what TRAINING used (train_fnbm_v4.sbatch defaults NO_TRITON=1),
        # so this is the same arithmetic the checkpoint was fitted with.
        srun "$PYTHON_BIN" "$REPO/upstream_exon/fnbm/infer_reference_kernels.py" \
            "$FNBM_REPO" "$RUN_DIR" \
            --csv "$DATA_DIR/test.csv" --batch_size "$BATCH" --output "$RAW"
    else
        cd "$FNBM_REPO"
        srun "$PYTHON_BIN" infer.py "$RUN_DIR" \
            --csv "$DATA_DIR/test.csv" --batch_size "$BATCH" --output "$RAW"
        cd "$REPO"
    fi
fi

# --- trim + verify ---------------------------------------------------------
# Keep only the two numeric columns: the sequence column would make this ~18 MB
# of git for upstream, and the figure never needs it. The run's own test_loss
# must come back out of these columns, or this is not the checkpoint, the split
# or the unit convention that produced the reported metric.
WANT_N="$WANT_N" "$PYTHON_BIN" - "$RAW" "$DEST/test_pred.csv" \
        "$RUN_DIR/test_metrics.csv" <<'PY'
import os, sys, csv
import numpy as np, pandas as pd

raw, dest, tmcsv = sys.argv[1], sys.argv[2], sys.argv[3]
d = pd.read_csv(raw)
for c in ("logit_average", "pred_0"):
    if c not in d.columns:
        sys.exit(f"FATAL: column {c!r} missing; got {list(d.columns)}")

y = d["logit_average"].to_numpy(dtype=float)
p = d["pred_0"].to_numpy(dtype=float)
mse = float(((p - y) ** 2).mean())
r2 = 1.0 - mse / y.var()
r = float(np.corrcoef(y, p)[0, 1])
print(f"n={len(d):,}  standardized MSE {mse:.6f}  R2 {r2:+.4f}  r {r:+.4f}")

want = int(os.environ["WANT_N"])
if len(d) != want:
    print(f"WARNING: {len(d)} rows, expected {want}", file=sys.stderr)

with open(tmcsv, newline="") as f:
    tm = next(csv.DictReader(f))
reported = float(tm["test_loss"])
diff = abs(mse - reported)
print(f"run reported test_loss {reported:.6f}  (diff {diff:.2e})")
if diff > 2e-3:
    sys.exit(f"FATAL: recomputed MSE {mse:.6f} != reported {reported:.6f}. "
             f"Refusing to write a predictions file that disagrees with the "
             f"metric the report quotes.")

d[["logit_average", "pred_0"]].to_csv(dest, index=False)
print(f"wrote {dest}")
PY

cp "$DATA_DIR/export_meta.json" "$DEST/export_meta.json"
echo "done -> $DEST  (test_pred.csv + export_meta.json)"
echo
echo "now commit, from $REPO:"
echo "    git add outputs/upstream_exon/sweep/$RUN_NAME"
