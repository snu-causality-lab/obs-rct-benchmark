# Sourced by every R-Design trust (Step 2) job (docs/RDESIGN_TRUST.md). Absolute shared paths only.
# Needs CODE_ID: the full 40-character commit SHA whose snapshot is $RUN/code/$CODE_ID.
set -uo pipefail
[[ "${CODE_ID:-}" =~ ^[0-9a-f]{40}$ ]] || { echo "CODE_ID must be a full 40-character commit SHA"; exit 2; }
W=/mnt/nfs/colossal/sanghack/projects   # the lab cluster's NFS (docs/RDESIGN_TRUST.md)
export RUN=$W/obsrct-rdesign-trust-20261207-r01
export INPUTS=$W/rdesign-trust-inputs-20261207   # pinned upstream archive, pip wheel, checkpoint
export CODE=$RUN/code/$CODE_ID
export PY=$RUN/env/bin/python CONFIG=$CODE/configs/rdesign_trust.toml OUT=$RUN/out
export UPSTREAM=$RUN/upstream UPSTREAM_TAR=$RUN/upstream.tar
# Run-local caches and state only. TabPFN loads the one pinned checkpoint offline, without
# telemetry, and keeps its state file inside the run directory.
export XDG_CACHE_HOME=$RUN/cache PIP_CACHE_DIR=$RUN/cache/pip HF_HOME=$RUN/cache/huggingface
export MPLCONFIGDIR=$RUN/cache/matplotlib TMPDIR=$RUN/tmp PYTHONNOUSERSITE=1
export TABPFN_MODEL_CACHE_DIR=$RUN/tabpfn-weights TABPFN_STATE_DIR=$RUN/cache/tabpfn-state
export HF_HUB_OFFLINE=1 TABPFN_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export PYTHONPATH="$CODE/src:$CODE/scripts"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" "$MPLCONFIGDIR" "$TABPFN_STATE_DIR" "$OUT"
