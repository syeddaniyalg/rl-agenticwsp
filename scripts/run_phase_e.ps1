param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_e.log"
$out = "results/evaluation/phase_e"
$phaseC = "results/evaluation/phase_c"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

$seeds = @(43, 44)
$common = @("--task-set", "clinc150_test", "--tasks", "50", "--sessions", "4")

function Get-Adapters([int]$seed) {
    @{ grpo = "artifacts/runs/grpo_down_proj_seed$seed/checkpoints/last/adapter"; warmup = "artifacts/warmup_down_proj_seed$seed/adapter" }
}

function Get-EvaluationSteps([int]$seed, [string]$model, [string[]]$config) {
    $adapters = Get-Adapters $seed
    $p = "$out/${model}50_"
    @(
        @{ Name = "seed $seed $model GRPO editor"; Args = @("scripts/baseline_rollouts.py") + $config + $common + @("--adapter", $adapters.grpo, "--output", "${p}grpo_seed$seed.jsonl") },
        @{ Name = "seed $seed $model warm-up editor"; Args = @("scripts/baseline_rollouts.py") + $config + $common + @("--adapter", $adapters.warmup, "--output", "${p}warmup_seed$seed.jsonl") },
        @{ Name = "seed $seed $model selections, GRPO"; Args = @("scripts/select_by_support.py", "${p}grpo_seed$seed.jsonl", "${p}grpo_seed${seed}_select.jsonl") },
        @{ Name = "seed $seed $model selections, warm-up"; Args = @("scripts/select_by_support.py", "${p}warmup_seed$seed.jsonl", "${p}warmup_seed${seed}_select.jsonl") },
        @{ Name = "seed $seed $model comparison"; Args = @("scripts/compare_methods.py", "grpo=${p}grpo_seed$seed.jsonl", "warmup=${p}warmup_seed$seed.jsonl", "grpo_select=${p}grpo_seed${seed}_select.jsonl", "warmup_select=${p}warmup_seed${seed}_select.jsonl", "--output", "results/analysis/phase_e_${model}_seed$seed.json") }
    )
}

$steps = @()
foreach ($seed in $seeds) {
    $steps += @{ Name = "seed $seed warm-up"; Args = @("scripts/warmup.py", "--config", "configs/warmup_down_proj_seed$seed.yaml") }
    $steps += @{ Name = "seed $seed GRPO"; Args = @("scripts/train_grpo.py", "--config", "configs/grpo_down_proj_seed$seed.yaml") }
    $steps += Get-EvaluationSteps $seed "qwen" @()
}
foreach ($model in @("qwen", "gemma")) {
    $p = "$phaseC/${model}50_"
    $steps += @{ Name = "seed 42 $model selections, warm-up"; Args = @("scripts/select_by_support.py", "${p}warmup_down_proj.jsonl", "${p}warmup_down_proj_select.jsonl") }
    $steps += @{ Name = "seed 42 $model comparison"; Args = @("scripts/compare_methods.py", "grpo=${p}grpo_down_proj.jsonl", "warmup=${p}warmup_down_proj.jsonl", "grpo_select=${p}grpo_down_proj_select.jsonl", "warmup_select=${p}warmup_down_proj_select.jsonl", "--output", "results/analysis/phase_e_${model}_seed42.json") }
}
foreach ($seed in $seeds) {
    $steps += Get-EvaluationSteps $seed "gemma" @("--config", "configs/agent_gemma.yaml")
}

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase E"
