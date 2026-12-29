#!/bin/sh
set -eu
project_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
run_name=$(date -u +run-%Y%m%dT%H%M%SZ)
mkdir -p "$project_root/data/local-tests/automated-cleanup"
exec docker run --rm --pull=never --network none \
  -e PYTHONPATH=/app -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
  -v "$project_root/backend/app:/app/app:ro" \
  -v "$project_root/data:/data:ro" \
  -v "$project_root/data/local-tests/automated-cleanup:/cleanup" \
  myproducer-poc-backend python -m app.hum_cleanup_training \
  --manifest /data/local-tests/automated-training/expanded-manifest.json \
  --data-root /data --output "/cleanup/$run_name" "$@"
