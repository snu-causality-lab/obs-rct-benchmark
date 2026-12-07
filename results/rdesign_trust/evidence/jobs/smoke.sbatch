#!/bin/bash
#SBATCH --job-name=rdtr-smoke
#SBATCH --partition=24gb
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --chdir=/mnt/nfs/colossal/sanghack/projects/obsrct-rdesign-trust-20261207-r01
#SBATCH --output=/mnt/nfs/colossal/sanghack/projects/obsrct-rdesign-trust-20261207-r01/logs/%x-%j.out
#SBATCH --comment=guide:lab-guide-20261115
# Usage: CODE_ID=<full 40-character commit SHA> sbatch --export=ALL jobs/smoke.sbatch
# At seed 62999, one after another on one GPU: the trust-model admission and L1 (written once to
# OUT/admission/), the 20 smoke trajectories (status and timing only), then the fixed seed-count
# rule once (OUT/seed_decision.json, or OUT/smoke/gate_blocked.json when the gate blocks).
# A rerun keeps an existing admission record and skips complete smoke units.
source jobs/common.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
adm_rc=0
if [ ! -f "$OUT/admission/admission.json" ]; then
  "$PY" "$CODE/scripts/rdesign_trust_admission.py" --config "$CONFIG" --upstream "$UPSTREAM" \
    --upstream-tar "$UPSTREAM_TAR" --output "$OUT" --code-id "$CODE_ID"
  adm_rc=$?
fi
run_rc=1
if [ "$adm_rc" -eq 0 ]; then
  "$PY" "$CODE/scripts/rdesign_trust_run.py" run --config "$CONFIG" --upstream "$UPSTREAM" \
    --upstream-tar "$UPSTREAM_TAR" --output "$OUT" --smoke --code-id "$CODE_ID"
  run_rc=$?
fi
decide_rc=1
if [ "$run_rc" -eq 0 ]; then
  "$PY" "$CODE/scripts/rdesign_trust_run.py" decide-seeds --config "$CONFIG" --output "$OUT"
  decide_rc=$?
fi
echo "admission rc=$adm_rc smoke rc=$run_rc decide rc=$decide_rc"
[ "$adm_rc" -eq 0 ] && [ "$run_rc" -eq 0 ] && [ "$decide_rc" -eq 0 ]
