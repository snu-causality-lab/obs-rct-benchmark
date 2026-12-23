#!/bin/bash
#SBATCH --job-name=rds0-analyze
#SBATCH --partition=P2
#SBATCH --exclude=b03,b07,b14,b15,b24,b25,b26,b27,b28,b30,b31
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --chdir=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01
#SBATCH --output=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01/logs/%x-%j.out
# Usage: CODE_ID=<full 40-character commit SHA> sbatch --export=ALL jobs/analyze.sbatch
# The analyzer, then the independent checker (OUT/analysis/verification.json). No GPU.
source jobs/common.sh
set -e
cd "$CODE"
sha256sum scripts/analyze_rdesign_stage0.py scripts/verify_rdesign_stage0.py "$CONFIG"
"$PY" scripts/analyze_rdesign_stage0.py --config "$CONFIG" --run "$OUT" \
  --admission "$OUT/replay/admission.json"
"$PY" scripts/verify_rdesign_stage0.py --config "$CONFIG" --run "$OUT" --code-id "$CODE_ID"
echo STAGE0_ANALYSIS_VERIFIED
