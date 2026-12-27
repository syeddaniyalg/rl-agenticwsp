param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_h2_gemma.log"
$out = "results/evaluation/phase_h"
$phaseD = "results/evaluation/phase_d"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

$shrinks = @("0.75", "0.25")
$steps = @()
foreach ($shrink in $shrinks) {
    $steps += @{ Name = "gemma locality, GRPO editor shrunk by $shrink"; Args = @("scripts/locality.py", "--config", "configs/locality_gemma.yaml", "--method", "grpo_down_proj", "--shrink", $shrink, "--output", "$out/gemma_grpo_down_proj_shrink$shrink.jsonl") }
}
$editors = @("editor=$phaseD/gemma_grpo_down_proj.jsonl", "shrink_0.75=$out/gemma_grpo_down_proj_shrink0.75.jsonl", "shrink_0.5=$out/gemma_grpo_down_proj_half.jsonl", "shrink_0.25=$out/gemma_grpo_down_proj_shrink0.25.jsonl")
$steps += @(
    @{ Name = "gemma comparison against the full edit"; Args = @("scripts/compare_locality.py") + $editors + @("--output", "results/analysis/phase_h2_gemma_shrinks.json") },
    @{ Name = "gemma comparison against LoRA"; Args = @("scripts/compare_locality.py", "lora_all=$phaseD/gemma_lora_all.jsonl") + $editors + @("--output", "results/analysis/phase_h2_gemma_shrinks_vs_lora.json") }
)

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase H2 gemma"
