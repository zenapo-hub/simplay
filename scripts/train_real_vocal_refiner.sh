#!/bin/sh
set -eu
project_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "$project_root/data/local-tests/real-vocal-refiner"
exec docker run --rm --pull=never --network none \
  -e PYTHONPATH=/app -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
  -v "$project_root/backend/app:/app/app:ro" \
  -v "$project_root/data:/data:ro" \
  -v "$project_root/data/local-tests/real-vocal-refiner:/refiner" \
  myproducer-poc-backend python -m app.hum_refiner_training \
  --data-root /data --output /refiner/run-1 "$@"
