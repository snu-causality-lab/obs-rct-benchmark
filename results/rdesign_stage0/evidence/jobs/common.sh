# Sourced by every R-Design Stage-0 job (docs/RDESIGN_STAGE0.md). Absolute shared paths only.
# Needs CODE_ID: the full 40-character commit SHA whose snapshot is $RUN/code/$CODE_ID.
set -uo pipefail
[[ "${CODE_ID:-}" =~ ^[0-9a-f]{40}$ ]] || { echo "CODE_ID must be a full 40-character commit SHA"; exit 2; }
W=/shared/s2/lab05/sanghack/work
export RUN=$W/obsrct-rdesign-stage0-20261206-r01
export CODE=$RUN/code/$CODE_ID
export PY=$RUN/env/bin/python CONFIG=$CODE/configs/rdesign_stage0.toml OUT=$RUN/out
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
