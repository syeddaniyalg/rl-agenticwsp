#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
export HF_DEACTIVATE_ASYNC_LOAD=1
OUT=results/evaluation/phase_h
D=results/evaluation/phase_d
LOG=artifacts/runs/phase_h2_gemma.log
mkdir -p "$OUT" "$(dirname "$LOG")"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" | tee -a "$LOG"; }

for shrink in 0.75 0.25; do
    log "start gemma locality, GRPO editor shrunk by $shrink"
    caffeinate -i "$PYTHON" scripts/locality.py --config configs/locality_gemma.yaml --method grpo_down_proj --shrink "$shrink" --output "$OUT/gemma_grpo_down_proj_shrink$shrink.jsonl"
    log "done gemma locality, GRPO editor shrunk by $shrink"
done

EDITORS=(
    "editor=$D/gemma_grpo_down_proj.jsonl"
    "shrink_0.75=$OUT/gemma_grpo_down_proj_shrink0.75.jsonl"
    "shrink_0.5=$OUT/gemma_grpo_down_proj_half.jsonl"
    "shrink_0.25=$OUT/gemma_grpo_down_proj_shrink0.25.jsonl"
)
"$PYTHON" scripts/compare_locality.py "${EDITORS[@]}" --output results/analysis/phase_h2_gemma_shrinks.json
"$PYTHON" scripts/compare_locality.py "lora_all=$D/gemma_lora_all.jsonl" "${EDITORS[@]}" --output results/analysis/phase_h2_gemma_shrinks_vs_lora.json
log "all phase H2 gemma runs finished"
