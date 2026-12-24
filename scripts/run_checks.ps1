param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 2,
    [int]$StallMinutes = 45
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/checks.log"
$c = "results/evaluation/phase_c"
$e = "results/evaluation/phase_e"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

. "$PSScriptRoot\run_steps.ps1"

$steps = @()
foreach ($seed in 43, 44) {
    $steps += @{ Name = "gemma seed $seed against ICL and LoRA"; Args = @("scripts/compare_methods.py", "grpo=$e/gemma50_grpo_seed$seed.jsonl", "grpo_select=$e/gemma50_grpo_seed${seed}_select.jsonl", "icl=$c/gemma50_icl.jsonl", "lora_all=$c/gemma50_reference_lora.jsonl", "--output", "results/analysis/phase_e_gemma_seed${seed}_baselines.json") }
}

$runs = @()
foreach ($model in "qwen", "gemma") {
    $runs += "${model}_grpo_seed42=$c/${model}50_grpo_down_proj.jsonl", "${model}_warmup_seed42=$c/${model}50_warmup_down_proj.jsonl"
    foreach ($seed in 43, 44) {
        $runs += "${model}_grpo_seed$seed=$e/${model}50_grpo_seed$seed.jsonl", "${model}_warmup_seed$seed=$e/${model}50_warmup_seed$seed.jsonl"
    }
}
$runs += "qwen_grpo_120=$e/qwen50_grpo120.jsonl"
$steps += @{ Name = "behaviour of the down_proj editors"; Args = @("scripts/analyze_episodes.py") + $runs + @("--output", "results/analysis/episode_behaviour_down_proj.json") }

Invoke-Steps $steps "check"
