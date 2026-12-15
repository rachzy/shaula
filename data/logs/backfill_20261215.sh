#!/bin/bash
# Fang 2026-12-15 backfill: phase curve, secondary limit, offset error on every folder.
# Resumable (each folder keeps .eb_phase_curve_done). Usage: bash data/logs/backfill_20261215.sh WORKERS
W=${1:-2}
cd "$(dirname "$0")/../.."
for d in tess-train-20261110 tess-recall-20261128 tess-precision-20261213; do
  uv run python -m shaula.scripts.refresh_features data/extracted/$d --eb-phase-curve --workers $W
done
for d in tess-recall-20261128-ffi tess-precision-20261213-ffi; do
  uv run python -m shaula.scripts.refresh_features data/extracted/$d --eb-phase-curve --workers $W --author TESS-SPOC
done
uv run python -m shaula.scripts.refresh_features data/extracted --eb-phase-curve --workers $W
echo BACKFILL DONE
