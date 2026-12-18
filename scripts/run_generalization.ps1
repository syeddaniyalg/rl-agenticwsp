param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/generalization.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

$steps = @(
    @{ Name = "trec warm-up editor"; Args = @("scripts/baseline_rollouts.py", "--task-set", "trec_test", "--tasks", "20", "--sessions", "4", "--adapter", "artifacts/warmup/adapter", "--output", "results/evaluation/trec_warmup.jsonl") },
    @{ Name = "trec GRPO editor"; Args = @("scripts/baseline_rollouts.py", "--task-set", "trec_test", "--tasks", "20", "--sessions", "4", "--adapter", "artifacts/runs/grpo/checkpoints/last/adapter", "--output", "results/evaluation/trec_grpo.jsonl") },
    @{ Name = "trec LoRA evaluation"; Args = @("scripts/reference_lora.py", "--task-set", "trec_test", "--tasks", "20", "--output", "results/evaluation/trec_reference_lora.jsonl") },
    @{ Name = "trec comparison"; Args = @("scripts/compare_methods.py", "warmup=results/evaluation/trec_warmup.jsonl", "grpo=results/evaluation/trec_grpo.jsonl", "lora=results/evaluation/trec_reference_lora.jsonl", "--output", "results/evaluation/trec_comparison.json") },
    @{ Name = "ag_news warm-up editor"; Args = @("scripts/baseline_rollouts.py", "--task-set", "ag_news_test", "--tasks", "20", "--sessions", "4", "--adapter", "artifacts/warmup/adapter", "--output", "results/evaluation/ag_news_warmup.jsonl") },
    @{ Name = "ag_news GRPO editor"; Args = @("scripts/baseline_rollouts.py", "--task-set", "ag_news_test", "--tasks", "20", "--sessions", "4", "--adapter", "artifacts/runs/grpo/checkpoints/last/adapter", "--output", "results/evaluation/ag_news_grpo.jsonl") },
    @{ Name = "ag_news LoRA evaluation"; Args = @("scripts/reference_lora.py", "--task-set", "ag_news_test", "--tasks", "20", "--output", "results/evaluation/ag_news_reference_lora.jsonl") },
    @{ Name = "ag_news comparison"; Args = @("scripts/compare_methods.py", "warmup=results/evaluation/ag_news_warmup.jsonl", "grpo=results/evaluation/ag_news_grpo.jsonl", "lora=results/evaluation/ag_news_reference_lora.jsonl", "--output", "results/evaluation/ag_news_comparison.json") }
)

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "generalization"
