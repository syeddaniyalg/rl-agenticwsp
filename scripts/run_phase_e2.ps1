param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_e2.log"
$out = "results/evaluation/phase_e"
$phaseC = "results/evaluation/phase_c"
$source = "artifacts/runs/grpo_down_proj"
$run = "artifacts/runs/grpo_down_proj_120"
$previousLog = "artifacts/runs/phase_e.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

. "$PSScriptRoot\run_steps.ps1"

function Test-PhaseERunning {
    $ended = (Get-Content $previousLog -Tail 1) -match "all phase E runs finished|stopped:"
    $runner = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_phase_e\.ps1" }
    -not $ended -and $runner
}

if (Test-PhaseERunning) {
    Write-Log "waiting for phase E to finish"
    while (Test-PhaseERunning) { Start-Sleep -Seconds 60 }
}
Write-Log "phase E is not running, starting phase E2"

if (-not (Test-Path $run)) {
    Copy-Item -Recurse $source $run
}

$p = "$out/qwen50_"
$c = "$phaseC/qwen50_"
$steps = @(
    @{ Name = "GRPO to 120 steps"; Args = @("scripts/train_grpo.py", "--config", "configs/grpo_down_proj_120.yaml") },
    @{ Name = "qwen GRPO editor, 120 steps"; Args = @("scripts/baseline_rollouts.py", "--task-set", "clinc150_test", "--tasks", "50", "--sessions", "4", "--adapter", "$run/checkpoints/last/adapter", "--output", "${p}grpo120.jsonl") },
    @{ Name = "qwen selections, 120 steps"; Args = @("scripts/select_by_support.py", "${p}grpo120.jsonl", "${p}grpo120_select.jsonl") },
    @{ Name = "qwen comparison, 120 steps"; Args = @("scripts/compare_methods.py", "grpo120=${p}grpo120.jsonl", "grpo60=${c}grpo_down_proj.jsonl", "warmup=${c}warmup_down_proj.jsonl", "grpo120_select=${p}grpo120_select.jsonl", "grpo60_select=${c}grpo_down_proj_select.jsonl", "warmup_select=${c}warmup_down_proj_select.jsonl", "--output", "results/analysis/phase_e_qwen_grpo120.json") }
)

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

Invoke-Steps $steps "phase E2"
