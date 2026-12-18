param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 5,
    [int]$StallMinutes = 45,
    [string]$From = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/phase_a.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

$steps = @(
    @{ Name = "clinc in-context learning"; Args = @("scripts/icl_baseline.py", "--task-set", "clinc150_meta_test", "--tasks", "20", "--output", "results/evaluation/icl.jsonl") },
    @{ Name = "trec in-context learning"; Args = @("scripts/icl_baseline.py", "--task-set", "trec_test", "--tasks", "20", "--output", "results/evaluation/trec_icl.jsonl") },
    @{ Name = "ag_news in-context learning"; Args = @("scripts/icl_baseline.py", "--task-set", "ag_news_test", "--tasks", "20", "--output", "results/evaluation/ag_news_icl.jsonl") },
    @{ Name = "gemma in-context learning"; Args = @("scripts/icl_baseline.py", "--kernel-config", "configs/kernel_gemma.yaml", "--task-set", "clinc150_meta_test", "--tasks", "20", "--output", "results/evaluation/gemma_icl.jsonl") },
    @{ Name = "clinc scripted recipe"; Args = @("scripts/make_demos.py", "--task-set", "clinc150_meta_test", "--tasks", "20", "--output", "results/evaluation/scripted.jsonl") },
    @{ Name = "trec scripted recipe"; Args = @("scripts/make_demos.py", "--task-set", "trec_test", "--tasks", "20", "--output", "results/evaluation/trec_scripted.jsonl") },
    @{ Name = "ag_news scripted recipe"; Args = @("scripts/make_demos.py", "--task-set", "ag_news_test", "--tasks", "20", "--output", "results/evaluation/ag_news_scripted.jsonl") },
    @{ Name = "gemma scripted recipe"; Args = @("scripts/make_demos.py", "--agent-config", "configs/agent_gemma.yaml", "--task-set", "clinc150_meta_test", "--tasks", "20", "--output", "results/evaluation/gemma_scripted.jsonl") },
    @{ Name = "clinc scripted recipe, support-selected layer"; Args = @("scripts/select_by_support.py", "results/evaluation/scripted.jsonl", "results/evaluation/scripted_select.jsonl") },
    @{ Name = "trec scripted recipe, support-selected layer"; Args = @("scripts/select_by_support.py", "results/evaluation/trec_scripted.jsonl", "results/evaluation/trec_scripted_select.jsonl") },
    @{ Name = "ag_news scripted recipe, support-selected layer"; Args = @("scripts/select_by_support.py", "results/evaluation/ag_news_scripted.jsonl", "results/evaluation/ag_news_scripted_select.jsonl") },
    @{ Name = "gemma scripted recipe, support-selected layer"; Args = @("scripts/select_by_support.py", "results/evaluation/gemma_scripted.jsonl", "results/evaluation/gemma_scripted_select.jsonl") },
    @{ Name = "layer-18 LoRA search"; Args = @("scripts/reference_lora.py", "--config", "configs/reference_lora_layer18.yaml", "--search") },
    @{ Name = "clinc layer-18 LoRA"; Args = @("scripts/reference_lora.py", "--config", "configs/reference_lora_layer18.yaml", "--task-set", "clinc150_meta_test", "--tasks", "20", "--output", "results/evaluation/reference_lora_layer18.jsonl") },
    @{ Name = "trec layer-18 LoRA"; Args = @("scripts/reference_lora.py", "--config", "configs/reference_lora_layer18.yaml", "--task-set", "trec_test", "--tasks", "20", "--output", "results/evaluation/trec_reference_lora_layer18.jsonl") },
    @{ Name = "ag_news layer-18 LoRA"; Args = @("scripts/reference_lora.py", "--config", "configs/reference_lora_layer18.yaml", "--task-set", "ag_news_test", "--tasks", "20", "--output", "results/evaluation/ag_news_reference_lora_layer18.jsonl") },
    @{ Name = "clinc phase A comparison without untrained"; Args = @("scripts/compare_methods.py", "grpo=results/evaluation/grpo.jsonl", "warmup=results/evaluation/warmup.jsonl", "scripted_all_layers=results/evaluation/scripted.jsonl", "scripted_select=results/evaluation/scripted_select.jsonl", "icl=results/evaluation/icl.jsonl", "lora_24=results/evaluation/reference_lora.jsonl", "lora_layer18=results/evaluation/reference_lora_layer18.jsonl", "--output", "results/analysis/phase_a_clinc.json") },
    @{ Name = "trec phase A comparison without untrained"; Args = @("scripts/compare_methods.py", "grpo=results/evaluation/trec_grpo.jsonl", "warmup=results/evaluation/trec_warmup.jsonl", "scripted_all_layers=results/evaluation/trec_scripted.jsonl", "scripted_select=results/evaluation/trec_scripted_select.jsonl", "icl=results/evaluation/trec_icl.jsonl", "lora_24=results/evaluation/trec_reference_lora.jsonl", "lora_layer18=results/evaluation/trec_reference_lora_layer18.jsonl", "--output", "results/analysis/phase_a_trec.json") },
    @{ Name = "ag_news phase A comparison without untrained"; Args = @("scripts/compare_methods.py", "grpo=results/evaluation/ag_news_grpo.jsonl", "warmup=results/evaluation/ag_news_warmup.jsonl", "scripted_all_layers=results/evaluation/ag_news_scripted.jsonl", "scripted_select=results/evaluation/ag_news_scripted_select.jsonl", "icl=results/evaluation/ag_news_icl.jsonl", "lora_24=results/evaluation/ag_news_reference_lora.jsonl", "lora_layer18=results/evaluation/ag_news_reference_lora_layer18.jsonl", "--output", "results/analysis/phase_a_ag_news.json") },
    @{ Name = "gemma phase A comparison without untrained"; Args = @("scripts/compare_methods.py", "grpo=results/evaluation/gemma_grpo.jsonl", "warmup=results/evaluation/gemma_warmup.jsonl", "scripted_all_layers=results/evaluation/gemma_scripted.jsonl", "scripted_select=results/evaluation/gemma_scripted_select.jsonl", "icl=results/evaluation/gemma_icl.jsonl", "lora_24=results/evaluation/gemma_reference_lora.jsonl", "--output", "results/analysis/phase_a_gemma.json") },
    @{ Name = "clinc untrained editor"; Args = @("scripts/baseline_rollouts.py", "--task-set", "clinc150_meta_test", "--tasks", "20", "--sessions", "4", "--output", "results/evaluation/untrained.jsonl") },
    @{ Name = "trec untrained editor"; Args = @("scripts/baseline_rollouts.py", "--task-set", "trec_test", "--tasks", "20", "--sessions", "4", "--output", "results/evaluation/trec_untrained.jsonl") },
    @{ Name = "ag_news untrained editor"; Args = @("scripts/baseline_rollouts.py", "--task-set", "ag_news_test", "--tasks", "20", "--sessions", "4", "--output", "results/evaluation/ag_news_untrained.jsonl") },
    @{ Name = "clinc phase A comparison with untrained"; Args = @("scripts/compare_methods.py", "grpo=results/evaluation/grpo.jsonl", "warmup=results/evaluation/warmup.jsonl", "untrained=results/evaluation/untrained.jsonl", "scripted_all_layers=results/evaluation/scripted.jsonl", "scripted_select=results/evaluation/scripted_select.jsonl", "icl=results/evaluation/icl.jsonl", "lora_24=results/evaluation/reference_lora.jsonl", "lora_layer18=results/evaluation/reference_lora_layer18.jsonl", "--output", "results/analysis/phase_a_clinc.json") },
    @{ Name = "trec phase A comparison with untrained"; Args = @("scripts/compare_methods.py", "grpo=results/evaluation/trec_grpo.jsonl", "warmup=results/evaluation/trec_warmup.jsonl", "untrained=results/evaluation/trec_untrained.jsonl", "scripted_all_layers=results/evaluation/trec_scripted.jsonl", "scripted_select=results/evaluation/trec_scripted_select.jsonl", "icl=results/evaluation/trec_icl.jsonl", "lora_24=results/evaluation/trec_reference_lora.jsonl", "lora_layer18=results/evaluation/trec_reference_lora_layer18.jsonl", "--output", "results/analysis/phase_a_trec.json") },
    @{ Name = "ag_news phase A comparison with untrained"; Args = @("scripts/compare_methods.py", "grpo=results/evaluation/ag_news_grpo.jsonl", "warmup=results/evaluation/ag_news_warmup.jsonl", "untrained=results/evaluation/ag_news_untrained.jsonl", "scripted_all_layers=results/evaluation/ag_news_scripted.jsonl", "scripted_select=results/evaluation/ag_news_scripted_select.jsonl", "icl=results/evaluation/ag_news_icl.jsonl", "lora_24=results/evaluation/ag_news_reference_lora.jsonl", "lora_layer18=results/evaluation/ag_news_reference_lora_layer18.jsonl", "--output", "results/analysis/phase_a_ag_news.json") }
)

if ($From) {
    $start = [array]::FindIndex([object[]]$steps, [Predicate[object]]{ param($s) $s.Name -eq $From })
    if ($start -lt 0) { throw "no step named '$From'" }
    $steps = $steps[$start..($steps.Count - 1)]
}

. "$PSScriptRoot\run_steps.ps1"
Invoke-Steps $steps "phase A"
