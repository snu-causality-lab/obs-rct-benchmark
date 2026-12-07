#!/bin/bash
#SBATCH --job-name=rdtr-env
#SBATCH --partition=24gb
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --chdir=/mnt/nfs/colossal/sanghack/projects/obsrct-rdesign-trust-20261207-r01
#SBATCH --output=/mnt/nfs/colossal/sanghack/projects/obsrct-rdesign-trust-20261207-r01/logs/%x-%j.out
#SBATCH --comment=guide:lab-guide-20261115
# Usage: CODE_ID=<full 40-character commit SHA> sbatch --export=ALL jobs/env.sbatch
# The transfer creates $RUN/code/code-<commit>.tar (git archive), $RUN/jobs and $RUN/logs.
# Extracts the code snapshot and the pinned upstream archive, builds the environment with
# Stage 0's pins and asserts that it freezes identically, copies the pinned TabPFN-2.5
# checkpoint into the run-local cache, and runs the tests. No GPU. Every step is safe to rerun.
source jobs/common.sh
set -e
hostname
PIP_WHEEL=$INPUTS/pip-26.3-py3-none-any.whl
UPSTREAM_SOURCE=$INPUTS/upstream.tar
CHECKPOINT=tabpfn-v2.5-regressor-v2.5_default.ckpt

# Code snapshot: the archive must carry CODE_ID, and the submitted jobs must be its own.
SNAPSHOT=$RUN/code/code-$CODE_ID.tar
[ "$(git get-tar-commit-id < "$SNAPSHOT")" = "$CODE_ID" ] || {
  echo "$SNAPSHOT does not carry commit $CODE_ID"; exit 1; }
if [ ! -d "$CODE" ]; then  # extract beside the target, then move into place
  tmp=$(mktemp -d "$RUN/code/.extract-XXXXXX"); tar -xf "$SNAPSHOT" -C "$tmp"; mv "$tmp" "$CODE"
fi
for f in jobs/*; do cmp "$f" "$CODE/results/rdesign_trust/evidence/jobs/$(basename "$f")"; done

# Authors' code at the pinned commit (the archive Stage 0 used).
[ -f "$UPSTREAM_TAR" ] || { cp "$UPSTREAM_SOURCE" "$UPSTREAM_TAR.partial"; mv "$UPSTREAM_TAR.partial" "$UPSTREAM_TAR"; }
echo "3109eca1892bc3b62dfc6cd3351b44fe26e59a2c5aae7c8c00adef1fba78673a  $UPSTREAM_TAR" | sha256sum -c -
[ "$(git get-tar-commit-id < "$UPSTREAM_TAR")" = 4a65a15d4d5a4751bb136ffd9835587ef58e1159 ]
if [ ! -d "$UPSTREAM" ]; then  # the archive's prefix is upstream/
  tmp=$(mktemp -d "$RUN/.extract-XXXXXX"); tar -xf "$UPSTREAM_TAR" -C "$tmp"; mv "$tmp/upstream" "$UPSTREAM"
fi

# The pinned TabPFN-2.5 regressor checkpoint, alone in the run-local model cache.
mkdir -p "$TABPFN_MODEL_CACHE_DIR"
if [ ! -f "$TABPFN_MODEL_CACHE_DIR/$CHECKPOINT" ]; then
  cp "$INPUTS/tabpfn-weights/$CHECKPOINT" "$TABPFN_MODEL_CACHE_DIR/$CHECKPOINT.partial"
  mv "$TABPFN_MODEL_CACHE_DIR/$CHECKPOINT.partial" "$TABPFN_MODEL_CACHE_DIR/$CHECKPOINT"
fi
echo "6e0308b7e5f3a8325b798b96d986b2b282c3608b1cda6e2991425a2a261d40b8  $TABPFN_MODEL_CACHE_DIR/$CHECKPOINT" | sha256sum -c -

# Environment: Stage 0's (system Python 3.12, pip from the verified wheel, the authors'
# requirements.txt pins for every package the loaded classes import, matplotlib through the
# seaborn pin, pytest), rebuilt on the lab cluster. The protocol requires it unchanged: the
# freeze must equal Stage 0's except the pip line, which names the wheel's local path.
# The lab nodes' /usr/bin/python3 is 3.14; 3.12 is /usr/bin/python3.12 (no ensurepip on compact).
/usr/bin/python3.12 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
echo "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13  $PIP_WHEEL" | sha256sum -c -
[ -x "$PY" ] || /usr/bin/python3.12 -m venv --without-pip "$RUN/env"
"$PY" -m pip --version > /dev/null 2>&1 || \
  "$PY" "$PIP_WHEEL/pip" install --disable-pip-version-check --no-index "$PIP_WHEEL"
STAGE0_FREEZE=$CODE/results/rdesign_stage0/evidence/environment-freeze-3c909a4.txt
grep -v '^pip @ ' "$STAGE0_FREEZE" > "$RUN/constraints-stage0.txt"   # every other version pinned
"$PY" -m pip install --disable-pip-version-check --only-binary=:all: \
  -c "$RUN/constraints-stage0.txt" --extra-index-url https://download.pytorch.org/whl/cu121 \
  torch==2.3.1+cu121 numpy==1.26.4 scipy==1.12.0 pandas==2.2.3 scikit-learn==1.7.2 \
  GPy==1.13.2 paramz==0.9.6 gpytorch==1.14 tabpfn==6.0.5 PyYAML==6.0.2 "setuptools<70" \
  seaborn==0.13.2 pytest==8.4.2
"$PY" -m pip check || echo "PIP_CHECK_REPORTED_CONFLICTS"
"$PY" -m pip freeze --all > "$RUN/environment-freeze.txt"
PIP_LINE="#sha256=f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13"
diff <(grep -v '^pip @ ' "$RUN/environment-freeze.txt") "$RUN/constraints-stage0.txt"
grep -qx "pip @ file://$PIP_WHEEL$PIP_LINE" "$RUN/environment-freeze.txt"
grep -qx "pip @ file://[^#]*/pip-26.3-py3-none-any.whl$PIP_LINE" "$STAGE0_FREEZE"
[ "$(grep -c '^pip @ ' "$RUN/environment-freeze.txt")" = 1 ]
"$PY" --version

# Imports and identities, then the tests.
"$PY" - <<'PYEOF'
import inspect, json, os, sys
import torch
from GPy.inference.latent_function_inference.exact_gaussian_inference import (
    ExactGaussianInference)
import rdesign_upstream as ru
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.version.cuda == "12.1", torch.version.cuda
# The trust models and both checkers assume GPy's 1e-8 jitter on the training diagonal.
assert "variance+1e-8" in inspect.getsource(ExactGaussianInference.inference).replace(" ", "")
print(json.dumps(ru.package_versions()))
print(json.dumps(ru.verify_source(os.environ["UPSTREAM"], os.environ["UPSTREAM_TAR"])["commit"]))
print(json.dumps(ru.verify_tabpfn_cache()))
up = ru.load_upstream(os.environ["UPSTREAM"])
print("loaded", sorted(k for k in vars(up) if not k.startswith("_")))
PYEOF
cd "$CODE"
"$PY" -m pytest -q -p no:cacheprovider tests/test_rdesign_trust_models.py \
  tests/test_rdesign_trust_analysis.py tests/test_rdesign_trust_verifier.py \
  tests/test_rdesign_stage0.py tests/test_dgps.py 2>&1 | tail -5
[ "${PIPESTATUS[0]}" -eq 0 ]
echo TRUST_ENV_OK
