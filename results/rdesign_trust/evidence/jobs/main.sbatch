#!/bin/bash
#SBATCH --job-name=rdtr-main
#SBATCH --partition=24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --chdir=/mnt/nfs/colossal/sanghack/projects/obsrct-rdesign-trust-20261207-r01
#SBATCH --output=/mnt/nfs/colossal/sanghack/projects/obsrct-rdesign-trust-20261207-r01/logs/%x-%A_%a.out
#SBATCH --comment=guide:lab-guide-20261115
# Usage: CODE_ID=<full 40-character commit SHA> N_TASKS=<n> sbatch --export=ALL \
#   --array=0-<n-1>%<m> [--time=HH:MM:SS, set from the smoke timing] jobs/main.sbatch
# Lab limits: every array task is a job, and the user's pending plus running jobs stay at 20
# or fewer, so N_TASKS is at most 20 minus the jobs already queued. Each task takes one GPU
# and 4 logical CPUs; the per-server CPU caps (compact 16, comfortable 20) bound concurrency.
# Array task i takes units i, i+n, i+2n, ... of the decided (mechanism x seed) list and splits
# them over PER_GPU (default 4) concurrent workers on one GPU, one CPU thread each. Units that
# already have a record are skipped, so a rerun fills in only missing units. A rerun uses the
# same N_TASKS and is submitted only after the earlier array has left the queue, so no unit is
# ever assigned to two running workers.
source jobs/common.sh
PER=${PER_GPU:-4}
: "${N_TASKS:?set N_TASKS}"
if [ "$SLURM_ARRAY_TASK_ID" -ge "$N_TASKS" ] || [ "${SLURM_ARRAY_TASK_MAX:-0}" -ge "$N_TASKS" ]; then
  echo "array indices must lie in 0..N_TASKS-1 (N_TASKS=$N_TASKS)"; exit 2
fi
[ -f "$OUT/seed_decision.json" ] || { echo "no seed decision: run the smoke gate first"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pids=()
for k in $(seq 0 $(( PER - 1 ))); do
  "$PY" "$CODE/scripts/rdesign_trust_run.py" run --config "$CONFIG" --upstream "$UPSTREAM" \
    --upstream-tar "$UPSTREAM_TAR" --output "$OUT" --seed-decision "$OUT/seed_decision.json" \
    --task-index "$SLURM_ARRAY_TASK_ID" --n-tasks "$N_TASKS" --worker "$k" --n-workers "$PER" \
    --code-id "$CODE_ID" >> "$RUN/logs/main-task$SLURM_ARRAY_TASK_ID-worker$k.log" 2>&1 &
  pids+=($!)
done
rc=0
for n in "${!pids[@]}"; do wait "${pids[$n]}" || { echo "worker $n failed"; rc=1; }; done
nvidia-smi --query-gpu=memory.used --format=csv,noheader || true
exit $rc
