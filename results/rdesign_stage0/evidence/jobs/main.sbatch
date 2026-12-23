#!/bin/bash
#SBATCH --job-name=rds0-main
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --exclude=b03,b07,b14,b15,b24,b25,b26,b27,b28,b30,b31
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --chdir=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01
#SBATCH --output=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01/logs/%x-%A_%a.out
# Usage: CODE_ID=<full 40-character commit SHA> N_TASKS=<n> sbatch --export=ALL \
#   --array=0-<n-1>%4 --time=HH:MM:SS jobs/main.sbatch
# Array task i takes units i, i+n, i+2n, ... of the decided (mechanism x seed) list and splits
# them over PER_GPU (default 2) concurrent workers on one GPU, one CPU thread each. Units that
# already have a record are skipped, so a rerun fills in only missing units. A rerun uses the
# same N_TASKS and is submitted only after the earlier array has left the queue, so no unit is
# ever assigned to two running workers.
source jobs/common.sh
PER=${PER_GPU:-2}
: "${N_TASKS:?set N_TASKS}"
if [ "$SLURM_ARRAY_TASK_ID" -ge "$N_TASKS" ] || [ "${SLURM_ARRAY_TASK_MAX:-0}" -ge "$N_TASKS" ]; then
  echo "array indices must lie in 0..N_TASKS-1 (N_TASKS=$N_TASKS)"; exit 2
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pids=()
for k in $(seq 0 $(( PER - 1 ))); do
  "$PY" "$CODE/scripts/rdesign_stage0_run.py" run --config "$CONFIG" --upstream "$UPSTREAM" \
    --upstream-tar "$UPSTREAM_TAR" --output "$OUT" --seed-decision "$OUT/seed_decision.json" \
    --task-index "$SLURM_ARRAY_TASK_ID" --n-tasks "$N_TASKS" --worker "$k" --n-workers "$PER" \
    --code-id "$CODE_ID" >> "$RUN/logs/main-task$SLURM_ARRAY_TASK_ID-worker$k.log" 2>&1 &
  pids+=($!)
done
rc=0
for n in "${!pids[@]}"; do wait "${pids[$n]}" || { echo "worker $n failed"; rc=1; }; done
nvidia-smi --query-gpu=memory.used --format=csv,noheader || true
exit $rc
