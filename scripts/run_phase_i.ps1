param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_i.log"
$out = "results/evaluation/phase_i"
$phaseC = "results/evaluation/phase_c"
$adapter = "artifacts/runs/grpo_accuracy/checkpoints/last/adapter"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

$p = "$out/qwen50_"
$c = "$phaseC/qwen50_"
$steps = @(
    @{ Name = "GRPO with accuracy reward"; Args = @("scripts/train_grpo.py", "--config", "configs/grpo_accuracy.yaml") },
    @{ Name = "qwen GRPO editor, accuracy reward"; Args = @("scripts/baseline_rollouts.py", "--task-set", "clinc150_test", "--tasks", "50", "--sessions", "4", "--adapter", $adapter, "--output", "${p}grpo_accuracy.jsonl") },
    @{ Name = "qwen selections, accuracy reward"; Args = @("scripts/select_by_support.py", "${p}grpo_accuracy.jsonl", "${p}grpo_accuracy_select.jsonl") },
    @{ Name = "qwen comparison, accuracy reward"; Args = @("scripts/compare_methods.py", "grpo_accuracy=${p}grpo_accuracy.jsonl", "grpo_loss=${c}grpo_down_proj.jsonl", "warmup=${c}warmup_down_proj.jsonl", "grpo_accuracy_select=${p}grpo_accuracy_select.jsonl", "grpo_loss_select=${c}grpo_down_proj_select.jsonl", "warmup_select=${c}warmup_down_proj_select.jsonl", "--output", "results/analysis/phase_i_accuracy_reward.json") }
)

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase I"
