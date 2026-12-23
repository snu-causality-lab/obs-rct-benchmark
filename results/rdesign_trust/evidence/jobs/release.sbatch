#!/bin/bash
#SBATCH --job-name=rdtr-release
#SBATCH --partition=24gb
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --chdir=<lab-projects>/obsrct-rdesign-trust-20261207-r01
#SBATCH --output=<lab-projects>/obsrct-rdesign-trust-20261207-r01/logs/%x-%j.out
#SBATCH --comment=guide:lab-guide-20261115
# Usage: CODE_ID=<frozen commit SHA> RELEASE_ID=<release commit SHA> sbatch --export=ALL jobs/release.sbatch
# Seal release (docs/RDESIGN_TRUST.md, Sequencing with V1). The frozen snapshot's analyzer and
# checker run on the same records with the release commit's config, whose only change is the
# [v1] temperature_commit value; the checker is given the records' code id. No GPU.
source jobs/common.sh
set -e
[[ "${RELEASE_ID:-}" =~ ^[0-9a-f]{40}$ ]] || { echo "RELEASE_ID must be a full 40-character commit SHA"; exit 2; }
REL=$RUN/code/$RELEASE_ID SNAP=$RUN/code/code-$RELEASE_ID.tar
[ "$(git get-tar-commit-id < "$SNAP")" = "$RELEASE_ID" ] || { echo "snapshot is not $RELEASE_ID"; exit 2; }
if [ ! -d "$REL" ]; then  # extract beside the target, then move into place
  tmp=$(mktemp -d "$RUN/code/.extract-XXXXXX"); tar -xf "$SNAP" -C "$tmp"; mv "$tmp" "$REL"
fi
RELEASE_CONFIG=$REL/configs/rdesign_trust.toml
# The eight bound scripts are byte-identical in both snapshots, and the two configs differ only
# in the one temperature_commit line.
for s in rdesign_trust_run.py rdesign_trust_models.py rdesign_trust_admission.py \
         analyze_rdesign_trust.py verify_rdesign_trust.py rdesign_upstream.py \
         rdesign_stage0_run.py rdesign_stage0_replay.py; do
  cmp "$CODE/scripts/$s" "$REL/scripts/$s"
done
diff <(sed -E 's/^temperature_commit = "[0-9a-f]{40}"$/temperature_commit = ""/' "$RELEASE_CONFIG") "$CONFIG"
grep -E '^temperature_commit = "[0-9a-f]{40}"$' "$RELEASE_CONFIG"
echo "release snapshot checks: ok"
# The sealed-run analysis (job 135393) is renamed, not changed: the analyzer refuses to lift the
# seal while OUT/analysis/sealed exists. SHA256SUMS.retained lists it under out/analysis/.
KEPT=$OUT/analysis-135393-sealed
if [ -d "$OUT/analysis/sealed" ] && [ ! -e "$KEPT" ]; then
  mv "$OUT/analysis" "$KEPT"
  printf '%s\n' "$(date '+%F %T %Z'), job ${SLURM_JOB_ID:-?}: out/analysis (analysis and checker job 135393, sealed while V1's R-Design temperature was unbound) was renamed, unchanged, to out/analysis-135393-sealed/ before the seal-release rerun with config commit $RELEASE_ID. SHA256SUMS.retained lists those files under out/analysis/." >> "$RUN/NOTE-seal-release.txt"
fi
[ ! -e "$OUT/analysis" ] || { echo "$OUT/analysis exists; it must be absent before the release"; exit 2; }
grep '  out/analysis/' SHA256SUMS.retained | sed 's#  out/analysis/#  out/analysis-135393-sealed/#' | sha256sum -c --quiet
echo "kept sealed-run analysis matches SHA256SUMS.retained: $(grep -c '  out/analysis/' SHA256SUMS.retained) files"
cd "$CODE"
sha256sum scripts/analyze_rdesign_trust.py scripts/verify_rdesign_trust.py "$CONFIG" "$RELEASE_CONFIG"
"$PY" scripts/analyze_rdesign_trust.py --config "$RELEASE_CONFIG" --run "$OUT" --upstream "$UPSTREAM"
"$PY" scripts/verify_rdesign_trust.py --config "$RELEASE_CONFIG" --run "$OUT" --upstream "$UPSTREAM" \
  --upstream-tar "$UPSTREAM_TAR" --code-id "$CODE_ID"
echo TRUST_RELEASE_VERIFIED
