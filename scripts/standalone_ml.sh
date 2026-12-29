#!/bin/sh
set -eu
project_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "$project_root/data/standalone-ml"
# The independent image is built from ml/Dockerfile.
exec docker run --rm --pull=never --network none \
  -e PYTHONPATH=/ml -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
  -v "$project_root/ml:/ml:ro" \
  -v "$project_root/data:/project-data:ro" \
  -v "$project_root/data/standalone-ml:/work" \
  "${SIMPLAY_ML_IMAGE:-simplay-standalone-ml:local}" "$@"
