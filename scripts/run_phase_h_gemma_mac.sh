#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
export HF_DEACTIVATE_ASYNC_LOAD=1
OUT=results/evaluation/phase_h
D=results/evaluation/phase_d
LOG=artifacts/runs/phase_h_gemma.log
mkdir -p "$OUT" "$(dirname "$LOG")"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" | tee -a "$LOG"; }

log "start gemma locality, GRPO editor at half size"
caffeinate -i "$PYTHON" scripts/locality.py --config configs/locality_gemma.yaml --method grpo_down_proj --shrink 0.5 --output "$OUT/gemma_grpo_down_proj_half.jsonl"
"$PYTHON" scripts/compare_locality.py \
    "editor_half=$OUT/gemma_grpo_down_proj_half.jsonl" \
    "editor=$D/gemma_grpo_down_proj.jsonl" \
    "lora_all=$D/gemma_lora_all.jsonl" \
    --output results/analysis/phase_h_gemma_locality.json
log "all phase H gemma runs finished"
