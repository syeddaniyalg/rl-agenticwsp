param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_d.log"
$out = "results/evaluation/phase_d"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

$methods = @("grpo_down_proj", "grpo", "scripted_select", "lora_24", "lora_layer18")

$steps = @()
foreach ($method in $methods) {
    $steps += @{ Name = "locality $method"; Args = @("scripts/locality.py", "--method", $method, "--output", "$out/clinc_$method.jsonl") }
}
$runs = $methods | ForEach-Object { "$_=$out/clinc_$_.jsonl" }
$steps += @{ Name = "locality comparison"; Args = @("scripts/compare_locality.py") + $runs + @("--output", "results/analysis/phase_d_locality.json") }

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase D"
