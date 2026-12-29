#!/bin/sh
set -eu
project_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
run_name=$(date -u +attack-run-%Y%m%dT%H%M%SZ)
exec docker run --rm --pull=never --network none \
  -e PYTHONPATH=/app -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
  -v "$project_root/backend/app:/app/app:ro" \
  -v "$project_root/data:/data:ro" \
  -v "$project_root/data/local-tests/automated-training:/training" \
  myproducer-poc-backend python -m app.hum_attack_training \
  --baseline /training/decoder-interval-run-2/report.json --data-root /data \
  --output "/training/$run_name" "$@"
