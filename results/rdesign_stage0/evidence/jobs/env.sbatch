#!/bin/bash
#SBATCH --job-name=rds0-env
#SBATCH --partition=P2
#SBATCH --exclude=b03,b07,b14,b15,b24,b25,b26,b27,b28,b30,b31
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --chdir=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01
#SBATCH --output=/shared/s2/lab05/sanghack/work/obsrct-rdesign-stage0-20261206-r01/logs/%x-%j.out
# Usage: CODE_ID=<full 40-character commit SHA> sbatch --export=ALL jobs/env.sbatch
# The transfer creates $RUN/code/code-<commit>.tar (git archive), $RUN/jobs and $RUN/logs.
# Extracts the code snapshot and the pinned upstream archive, builds the environment from the
# authors' requirements.txt pins, copies the pinned TabPFN-2.5 checkpoint into the run-local
# cache, and runs the tests. No GPU is requested. Every step is safe to rerun.
source jobs/common.sh
set -e
hostname
PIP_WHEEL=$W/tabpfn-env-20261114/pip-26.3-py3-none-any.whl
UPSTREAM_SOURCE=$W/obsrct-rdesign-round1-20261126-r01/upstream.tar
CHECKPOINT=tabpfn-v2.5-regressor-v2.5_default.ckpt

# Code snapshot: the archive must carry CODE_ID, and the submitted jobs must be its own.
SNAPSHOT=$RUN/code/code-$CODE_ID.tar
[ "$(git get-tar-commit-id < "$SNAPSHOT")" = "$CODE_ID" ] || {
  echo "$SNAPSHOT does not carry commit $CODE_ID"; exit 1; }
if [ ! -d "$CODE" ]; then  # extract beside the target, then move into place
  tmp=$(mktemp -d "$RUN/code/.extract-XXXXXX"); tar -xf "$SNAPSHOT" -C "$tmp"; mv "$tmp" "$CODE"
fi
for f in jobs/*; do cmp "$f" "$CODE/results/rdesign_stage0/evidence/jobs/$(basename "$f")"; done

# Authors' code at the pinned commit (the archive written for the 2026-11-26 round-1 check).
[ -f "$UPSTREAM_TAR" ] || { cp "$UPSTREAM_SOURCE" "$UPSTREAM_TAR.partial"; mv "$UPSTREAM_TAR.partial" "$UPSTREAM_TAR"; }
echo "3109eca1892bc3b62dfc6cd3351b44fe26e59a2c5aae7c8c00adef1fba78673a  $UPSTREAM_TAR" | sha256sum -c -
[ "$(git get-tar-commit-id < "$UPSTREAM_TAR")" = 4a65a15d4d5a4751bb136ffd9835587ef58e1159 ]
if [ ! -d "$UPSTREAM" ]; then  # the archive's prefix is upstream/
  tmp=$(mktemp -d "$RUN/.extract-XXXXXX"); tar -xf "$UPSTREAM_TAR" -C "$tmp"; mv "$tmp/upstream" "$UPSTREAM"
fi

# The pinned TabPFN-2.5 regressor checkpoint, alone in the run-local model cache.
mkdir -p "$TABPFN_MODEL_CACHE_DIR"
if [ ! -f "$TABPFN_MODEL_CACHE_DIR/$CHECKPOINT" ]; then
  cp "$W/tabpfn-weights/$CHECKPOINT" "$TABPFN_MODEL_CACHE_DIR/$CHECKPOINT.partial"
  mv "$TABPFN_MODEL_CACHE_DIR/$CHECKPOINT.partial" "$TABPFN_MODEL_CACHE_DIR/$CHECKPOINT"
fi
echo "6e0308b7e5f3a8325b798b96d986b2b282c3608b1cda6e2991425a2a261d40b8  $TABPFN_MODEL_CACHE_DIR/$CHECKPOINT" | sha256sum -c -

# Environment: system Python 3.12, pip from the verified wheel, upstream requirements.txt pins
# for every package the loaded classes import, plus pytest. GPy loads its matplotlib plotting
# backend on import; the authors' environment gets matplotlib through its seaborn==0.13.2 pin.
# A venv left without pip by an interrupted run gets pip on the rerun.
/usr/bin/python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
echo "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13  $PIP_WHEEL" | sha256sum -c -
[ -x "$PY" ] || /usr/bin/python3 -m venv --without-pip "$RUN/env"
"$PY" -m pip --version > /dev/null 2>&1 || \
  "$PY" "$PIP_WHEEL/pip" install --disable-pip-version-check --no-index "$PIP_WHEEL"
"$PY" -m pip install --disable-pip-version-check --only-binary=:all: \
  --extra-index-url https://download.pytorch.org/whl/cu121 \
  torch==2.3.1+cu121 numpy==1.26.4 scipy==1.12.0 pandas==2.2.3 scikit-learn==1.7.2 \
  GPy==1.13.2 paramz==0.9.6 gpytorch==1.14 tabpfn==6.0.5 PyYAML==6.0.2 "setuptools<70" \
  seaborn==0.13.2 pytest==8.4.2
"$PY" -m pip check || echo "PIP_CHECK_REPORTED_CONFLICTS"
"$PY" -m pip freeze --all > "$RUN/environment-freeze.txt"
"$PY" --version

# Imports and identities, then the tests.
"$PY" - <<'EOF'
import inspect, json, os, sys
import torch
from GPy.inference.latent_function_inference.exact_gaussian_inference import (
    ExactGaussianInference)
import rdesign_upstream as ru
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.version.cuda == "12.1", torch.version.cuda
# The replay's recomputed covariance assumes GPy's 1e-8 jitter on the training diagonal.
assert "variance+1e-8" in inspect.getsource(ExactGaussianInference.inference).replace(" ", "")
print(json.dumps(ru.package_versions()))
print(json.dumps(ru.verify_source(os.environ["UPSTREAM"], os.environ["UPSTREAM_TAR"])["commit"]))
print(json.dumps(ru.verify_tabpfn_cache()))
up = ru.load_upstream(os.environ["UPSTREAM"])
print("loaded", sorted(k for k in vars(up) if not k.startswith("_")))
EOF
cd "$CODE"
"$PY" -m pytest -q -p no:cacheprovider tests/test_rdesign_stage0.py tests/test_dgps.py 2>&1 | tail -5
[ "${PIPESTATUS[0]}" -eq 0 ]
echo STAGE0_ENV_OK
