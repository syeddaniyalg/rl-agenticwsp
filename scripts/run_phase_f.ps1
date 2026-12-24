param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_f.log"
$out = "results/evaluation/phase_f"
$phaseB = "results/evaluation/phase_b"
$grpo = "artifacts/runs/grpo_down_proj/checkpoints/last/adapter"
$warmup = "artifacts/warmup_down_proj/adapter"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

$sets = @(
    @{ Label = "trec"; TaskSet = "trec_test" },
    @{ Label = "ag_news"; TaskSet = "ag_news_test" }
)

$steps = @()
foreach ($set in $sets) {
    $p = "$out/$($set.Label)_"
    $b = "$phaseB/$($set.Label)_"
    $common = @("--task-set", $set.TaskSet, "--tasks", "50", "--sessions", "4")
    $steps += @(
        @{ Name = "$($set.Label) GRPO editor"; Args = @("scripts/baseline_rollouts.py") + $common + @("--adapter", $grpo, "--output", "${p}grpo_down_proj.jsonl") },
        @{ Name = "$($set.Label) warm-up editor"; Args = @("scripts/baseline_rollouts.py") + $common + @("--adapter", $warmup, "--output", "${p}warmup_down_proj.jsonl") },
        @{ Name = "$($set.Label) selections, GRPO editor"; Args = @("scripts/select_by_support.py", "${p}grpo_down_proj.jsonl", "${p}grpo_down_proj_select.jsonl") },
        @{ Name = "$($set.Label) selections, warm-up editor"; Args = @("scripts/select_by_support.py", "${p}warmup_down_proj.jsonl", "${p}warmup_down_proj_select.jsonl") },
        @{ Name = "$($set.Label) comparison"; Args = @("scripts/compare_methods.py", "grpo_down_proj=${p}grpo_down_proj.jsonl", "warmup_down_proj=${p}warmup_down_proj.jsonl", "grpo_down_proj_select=${p}grpo_down_proj_select.jsonl", "warmup_down_proj_select=${p}warmup_down_proj_select.jsonl", "grpo_old=${b}grpo.jsonl", "grpo_old_select=${b}grpo_select.jsonl", "scripted_select=${b}scripted_select.jsonl", "scripted_select4=${b}scripted_select4.jsonl", "icl=${b}icl.jsonl", "lora_24=${b}reference_lora.jsonl", "lora_layer18=${b}reference_lora_layer18.jsonl", "--output", "results/analysis/phase_f_$($set.Label).json") }
    )
}

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase F"
