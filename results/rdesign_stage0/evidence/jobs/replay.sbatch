#!/bin/bash
#SBATCH --job-name=rds0-replay
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --exclude=b03,b07,b14,b15,b24,b25,b26,b27,b28,b30,b31
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --chdir=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01
#SBATCH --output=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01/logs/%x-%j.out
# Usage: CODE_ID=<full 40-character commit SHA> sbatch --export=ALL jobs/replay.sbatch
# The V1 line-59 admission replay (parts A-D); writes OUT/replay/ once.
source jobs/common.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" "$CODE/scripts/rdesign_stage0_replay.py" --config "$CONFIG" --upstream "$UPSTREAM" \
  --upstream-tar "$UPSTREAM_TAR" --output "$OUT" --code-id "$CODE_ID"
