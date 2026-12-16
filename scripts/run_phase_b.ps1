param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_b.log"
$out = "results/evaluation/phase_b"
New-Item -ItemType Directory -Force -Path (Split-Path $log), $out | Out-Null

$sets = @(
    @{ Label = "clinc"; TaskSet = "clinc150_test"; Prefix = "clinc_"; PhaseA = $null },
    @{ Label = "trec"; TaskSet = "trec_test"; Prefix = "trec_"; PhaseA = "trec_" },
    @{ Label = "ag_news"; TaskSet = "ag_news_test"; Prefix = "ag_news_"; PhaseA = "ag_news_" }
)
$methods = @("warmup", "grpo", "scripted", "icl", "reference_lora", "reference_lora_layer18")

foreach ($set in $sets) {
    if (-not $set.PhaseA) { continue }
    foreach ($method in $methods) {
        $target = "$out/$($set.Prefix)$method.jsonl"
        if (-not (Test-Path $target)) { Copy-Item "results/evaluation/$($set.PhaseA)$method.jsonl" $target }
    }
}

$steps = @()
foreach ($set in $sets) {
    $p = "$out/$($set.Prefix)"
    $common = @("--task-set", $set.TaskSet, "--tasks", "50")
    $steps += @(
        @{ Name = "$($set.Label) in-context learning"; Args = @("scripts/icl_baseline.py") + $common + @("--output", "${p}icl.jsonl") },
        @{ Name = "$($set.Label) scripted recipe"; Args = @("scripts/make_demos.py") + $common + @("--output", "${p}scripted.jsonl") },
        @{ Name = "$($set.Label) 24-layer LoRA"; Args = @("scripts/reference_lora.py") + $common + @("--output", "${p}reference_lora.jsonl") },
        @{ Name = "$($set.Label) layer-18 LoRA"; Args = @("scripts/reference_lora.py", "--config", "configs/reference_lora_layer18.yaml") + $common + @("--output", "${p}reference_lora_layer18.jsonl") },
        @{ Name = "$($set.Label) GRPO editor"; Args = @("scripts/baseline_rollouts.py") + $common + @("--sessions", "4", "--adapter", "artifacts/runs/grpo/checkpoints/last/adapter", "--output", "${p}grpo.jsonl") },
        @{ Name = "$($set.Label) warm-up editor"; Args = @("scripts/baseline_rollouts.py") + $common + @("--sessions", "4", "--adapter", "artifacts/warmup/adapter", "--output", "${p}warmup.jsonl") },
        @{ Name = "$($set.Label) selections"; Args = @("scripts/select_by_support.py", "${p}scripted.jsonl", "${p}scripted_select.jsonl") },
        @{ Name = "$($set.Label) selections, 4 layers"; Args = @("scripts/select_by_support.py", "${p}scripted.jsonl", "${p}scripted_select4.jsonl", "--layers", "14", "16", "18", "20") },
        @{ Name = "$($set.Label) selections, GRPO editor"; Args = @("scripts/select_by_support.py", "${p}grpo.jsonl", "${p}grpo_select.jsonl") },
        @{ Name = "$($set.Label) selections, warm-up editor"; Args = @("scripts/select_by_support.py", "${p}warmup.jsonl", "${p}warmup_select.jsonl") },
        @{ Name = "$($set.Label) phase B comparison"; Args = @("scripts/compare_methods.py", "grpo=${p}grpo.jsonl", "warmup=${p}warmup.jsonl", "scripted_all_layers=${p}scripted.jsonl", "scripted_select=${p}scripted_select.jsonl", "scripted_select4=${p}scripted_select4.jsonl", "grpo_select=${p}grpo_select.jsonl", "warmup_select=${p}warmup_select.jsonl", "icl=${p}icl.jsonl", "lora_24=${p}reference_lora.jsonl", "lora_layer18=${p}reference_lora_layer18.jsonl", "--output", "results/analysis/phase_b_$($set.Label).json") }
    )
}

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase B"
