#!/bin/bash
#SBATCH --job-name=rds0-smoke
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --exclude=b03,b07,b14,b15,b24,b25,b26,b27,b28,b30,b31
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --chdir=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01
#SBATCH --output=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01/logs/%x-%j.out
# Usage: CODE_ID=<full 40-character commit SHA> sbatch --export=ALL jobs/smoke.sbatch
# Runs the four smoke units (seed 61999: status and timing only, no metric) one after another
# on one GPU, then applies the fixed seed-count rule once (OUT/seed_decision.json).
source jobs/common.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" "$CODE/scripts/rdesign_stage0_run.py" run --config "$CONFIG" --upstream "$UPSTREAM" \
  --upstream-tar "$UPSTREAM_TAR" --output "$OUT" --smoke --code-id "$CODE_ID"
run_rc=$?
decide_rc=1
if [ "$run_rc" -eq 0 ]; then
  "$PY" "$CODE/scripts/rdesign_stage0_run.py" decide-seeds --config "$CONFIG" --output "$OUT"
  decide_rc=$?
fi
echo "smoke rc=$run_rc decide rc=$decide_rc"
[ "$run_rc" -eq 0 ] && [ "$decide_rc" -eq 0 ]
