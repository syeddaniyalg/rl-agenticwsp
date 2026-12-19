param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_c_pc.log"
$out = "results/evaluation/phase_c"
$phaseB = "results/evaluation/phase_b/clinc_"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

$warmup = "artifacts/warmup_down_proj/adapter"
$grpo = "artifacts/runs/grpo_down_proj/checkpoints/last/adapter"
$common = @("--task-set", "clinc150_test", "--tasks", "50", "--sessions", "4")

$gemmaBaselines = @()
foreach ($name in @("scripted_down_proj_output_select", "icl", "reference_lora")) {
    $path = "$out/gemma50_$name.jsonl"
    if (Test-Path $path) { $gemmaBaselines += "$name=$path" }
}

$steps = @(
    @{ Name = "demonstrations"; Args = @("scripts/make_demos.py", "--config", "configs/warmup_down_proj.yaml", "--tasks", "200", "--scale", "down_proj_output", "--output", "artifacts/warmup_down_proj/demos_layers14to21.jsonl") },
    @{ Name = "warm-up"; Args = @("scripts/warmup.py", "--config", "configs/warmup_down_proj.yaml") },
    @{ Name = "GRPO"; Args = @("scripts/train_grpo.py", "--config", "configs/grpo_down_proj.yaml") },
    @{ Name = "gemma GRPO editor"; Args = @("scripts/baseline_rollouts.py", "--config", "configs/agent_gemma.yaml") + $common + @("--adapter", $grpo, "--output", "$out/gemma50_grpo_down_proj.jsonl") },
    @{ Name = "qwen GRPO editor"; Args = @("scripts/baseline_rollouts.py") + $common + @("--adapter", $grpo, "--output", "$out/qwen50_grpo_down_proj.jsonl") },
    @{ Name = "gemma warm-up editor"; Args = @("scripts/baseline_rollouts.py", "--config", "configs/agent_gemma.yaml") + $common + @("--adapter", $warmup, "--output", "$out/gemma50_warmup_down_proj.jsonl") },
    @{ Name = "qwen warm-up editor"; Args = @("scripts/baseline_rollouts.py") + $common + @("--adapter", $warmup, "--output", "$out/qwen50_warmup_down_proj.jsonl") },
    @{ Name = "selections, gemma"; Args = @("scripts/select_by_support.py", "$out/gemma50_grpo_down_proj.jsonl", "$out/gemma50_grpo_down_proj_select.jsonl") },
    @{ Name = "selections, qwen"; Args = @("scripts/select_by_support.py", "$out/qwen50_grpo_down_proj.jsonl", "$out/qwen50_grpo_down_proj_select.jsonl") },
    @{ Name = "qwen comparison"; Args = @("scripts/compare_methods.py", "grpo_down_proj=$out/qwen50_grpo_down_proj.jsonl", "warmup_down_proj=$out/qwen50_warmup_down_proj.jsonl", "grpo_down_proj_select=$out/qwen50_grpo_down_proj_select.jsonl", "grpo=${phaseB}grpo.jsonl", "warmup=${phaseB}warmup.jsonl", "grpo_select=${phaseB}grpo_select.jsonl", "scripted_select=${phaseB}scripted_select.jsonl", "icl=${phaseB}icl.jsonl", "lora_24=${phaseB}reference_lora.jsonl", "--output", "results/analysis/phase_c_qwen_editor.json") },
    @{ Name = "gemma comparison"; Args = @("scripts/compare_methods.py", "grpo_down_proj=$out/gemma50_grpo_down_proj.jsonl", "warmup_down_proj=$out/gemma50_warmup_down_proj.jsonl", "grpo_down_proj_select=$out/gemma50_grpo_down_proj_select.jsonl") + $gemmaBaselines + @("--output", "results/analysis/phase_c_gemma_editor.json") }
)

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase C"
