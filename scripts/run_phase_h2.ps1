param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_h2.log"
$out = "results/evaluation/phase_h"
$phaseD = "results/evaluation/phase_d"
$phaseILog = "artifacts/runs/phase_i.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

. "$PSScriptRoot\run_steps.ps1"

function Test-PhaseIRunning {
    (Test-Path $phaseILog) -and -not ((Get-Content $phaseILog -Tail 1) -match "all phase I runs finished|stopped:")
}

if (Test-PhaseIRunning) {
    Write-Log "waiting for phase I to finish"
    while (Test-PhaseIRunning) { Start-Sleep -Seconds 300 }
}

$shrinks = @("0.75", "0.25")
$steps = @()
foreach ($shrink in $shrinks) {
    $steps += @{ Name = "locality, GRPO editor shrunk by $shrink"; Args = @("scripts/locality.py", "--method", "grpo_down_proj", "--shrink", $shrink, "--output", "$out/clinc_grpo_down_proj_shrink$shrink.jsonl") }
}
$editors = @("editor=$phaseD/clinc_grpo_down_proj.jsonl", "shrink_0.75=$out/clinc_grpo_down_proj_shrink0.75.jsonl", "shrink_0.5=$out/clinc_grpo_down_proj_half.jsonl", "shrink_0.25=$out/clinc_grpo_down_proj_shrink0.25.jsonl")
$loras = @("lora_24=$phaseD/clinc_lora_24.jsonl", "lora_layer18=$phaseD/clinc_lora_layer18.jsonl")
$steps += @(
    @{ Name = "comparison against the full edit"; Args = @("scripts/compare_locality.py") + $editors + @("--output", "results/analysis/phase_h2_shrinks.json") },
    @{ Name = "comparison against LoRA"; Args = @("scripts/compare_locality.py", $loras[1]) + $editors + @($loras[0], "--output", "results/analysis/phase_h2_shrinks_vs_lora.json") }
)

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

Invoke-Steps $steps "phase H2"
