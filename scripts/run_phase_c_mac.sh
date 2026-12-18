#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
export HF_DEACTIVATE_ASYNC_LOAD=1
OUT=results/evaluation/phase_c
LOG=artifacts/runs/phase_c.log
mkdir -p "$OUT" "$(dirname "$LOG")"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" | tee -a "$LOG"; }

for scale in layer_output down_proj_output; do
    log "start gemma scripted recipe, $scale"
    caffeinate -i "$PYTHON" scripts/make_demos.py --agent-config configs/agent_gemma.yaml --task-set clinc150_meta_test --tasks 20 --scale "$scale" --output "$OUT/gemma_scripted_$scale.jsonl"
    "$PYTHON" scripts/select_by_support.py "$OUT/gemma_scripted_$scale.jsonl" "$OUT/gemma_scripted_${scale}_select.jsonl"
    log "done gemma scripted recipe, $scale"
done

"$PYTHON" scripts/compare_methods.py \
    "layer_output=$OUT/gemma_scripted_layer_output.jsonl" \
    "layer_output_select=$OUT/gemma_scripted_layer_output_select.jsonl" \
    "down_proj_output=$OUT/gemma_scripted_down_proj_output.jsonl" \
    "down_proj_output_select=$OUT/gemma_scripted_down_proj_output_select.jsonl" \
    --output results/analysis/phase_c_gemma_scale.json
log "all phase C runs finished"
