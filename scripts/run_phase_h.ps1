param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_h.log"
$out = "results/evaluation/phase_h"
$phaseD = "results/evaluation/phase_d"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

$steps = @(
    @{ Name = "locality, GRPO editor at half size"; Args = @("scripts/locality.py", "--method", "grpo_down_proj", "--shrink", "0.5", "--output", "$out/clinc_grpo_down_proj_half.jsonl") },
    @{ Name = "locality comparison"; Args = @("scripts/compare_locality.py", "editor_half=$out/clinc_grpo_down_proj_half.jsonl", "editor=$phaseD/clinc_grpo_down_proj.jsonl", "recipe_half=results/evaluation/phase_g/locality_0.5.jsonl", "lora_24=$phaseD/clinc_lora_24.jsonl", "lora_layer18=$phaseD/clinc_lora_layer18.jsonl", "--output", "results/analysis/phase_h_locality.json") }
)

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase H"
