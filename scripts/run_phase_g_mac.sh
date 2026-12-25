#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
export HF_DEACTIVATE_ASYNC_LOAD=1
OUT=results/evaluation/phase_g
LOG=artifacts/runs/phase_g.log
FACTORS=(1.0 0.25 0.5 2.0 4.0)
mkdir -p "$OUT" "$(dirname "$LOG")"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" | tee -a "$LOG"; }

for factor in "${FACTORS[@]}"; do
    p="$OUT/recipe_$factor"
    log "start recipe, factor $factor"
    caffeinate -i "$PYTHON" scripts/make_demos.py --config configs/sweep.yaml --task-set clinc150_test --tasks 50 --scale down_proj_output --factors "$factor" --output "$p.jsonl"
    "$PYTHON" scripts/select_by_support.py "$p.jsonl" "${p}_select.jsonl"
    log "start locality, factor $factor"
    caffeinate -i "$PYTHON" scripts/locality.py --config configs/locality_sweep.yaml --method "factor_$factor" --output "$OUT/locality_$factor.jsonl"
    log "done factor $factor"
done

selects=()
localities=()
for factor in "${FACTORS[@]}"; do
    selects+=("factor_$factor=$OUT/recipe_${factor}_select.jsonl")
    localities+=("factor_$factor=$OUT/locality_$factor.jsonl")
done
"$PYTHON" scripts/compare_methods.py "${selects[@]}" --output results/analysis/phase_g_sweep.json
"$PYTHON" scripts/compare_locality.py "${localities[@]}" --output results/analysis/phase_g_locality.json
log "all phase G runs finished"
