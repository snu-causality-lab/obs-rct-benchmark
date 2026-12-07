#!/bin/bash
#SBATCH --job-name=rdtr-analyze
#SBATCH --partition=24gb
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --chdir=/mnt/nfs/colossal/sanghack/projects/obsrct-rdesign-trust-20261207-r01
#SBATCH --output=/mnt/nfs/colossal/sanghack/projects/obsrct-rdesign-trust-20261207-r01/logs/%x-%j.out
#SBATCH --comment=guide:lab-guide-20261115
# Usage: CODE_ID=<full 40-character commit SHA> sbatch --export=ALL jobs/analyze.sbatch
# The analyzer (OUT/analysis/, sealed results in OUT/analysis/sealed/ while V1's temperature is
# unbound), then the independent checker (OUT/analysis/verification.json). No GPU.
source jobs/common.sh
set -e
cd "$CODE"
sha256sum scripts/analyze_rdesign_trust.py scripts/verify_rdesign_trust.py "$CONFIG"
"$PY" scripts/analyze_rdesign_trust.py --config "$CONFIG" --run "$OUT" --upstream "$UPSTREAM"
"$PY" scripts/verify_rdesign_trust.py --config "$CONFIG" --run "$OUT" --upstream "$UPSTREAM" \
  --upstream-tar "$UPSTREAM_TAR" --code-id "$CODE_ID"
echo TRUST_ANALYSIS_VERIFIED
