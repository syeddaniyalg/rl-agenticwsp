param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_g.log"
$out = "results/evaluation/phase_g"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

$factors = @("1.0", "0.25", "0.5", "2.0", "4.0")

$steps = @()
foreach ($factor in $factors) {
    $p = "$out/recipe_$factor"
    $steps += @(
        @{ Name = "recipe, factor $factor"; Args = @("scripts/make_demos.py", "--config", "configs/sweep.yaml", "--task-set", "clinc150_test", "--tasks", "50", "--scale", "down_proj_output", "--factors", $factor, "--output", "$p.jsonl") },
        @{ Name = "selection, factor $factor"; Args = @("scripts/select_by_support.py", "$p.jsonl", "${p}_select.jsonl") },
        @{ Name = "locality, factor $factor"; Args = @("scripts/locality.py", "--config", "configs/locality_sweep.yaml", "--method", "factor_$factor", "--output", "$out/locality_$factor.jsonl") }
    )
}
$selects = $factors | ForEach-Object { "factor_$_=$out/recipe_${_}_select.jsonl" }
$localities = $factors | ForEach-Object { "factor_$_=$out/locality_$_.jsonl" }
$steps += @(
    @{ Name = "accuracy comparison"; Args = @("scripts/compare_methods.py") + $selects + @("--output", "results/analysis/phase_g_sweep.json") },
    @{ Name = "locality comparison"; Args = @("scripts/compare_locality.py") + $localities + @("--output", "results/analysis/phase_g_locality.json") }
)

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase G"
