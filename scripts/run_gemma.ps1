param(
    [string]$Python = "D:\venvs\wsp\Scripts\python.exe",
    [int]$Attempts = 3
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "artifacts/runs/gemma.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

$steps = @(
    @{ Name = "kernel smoke test"; Args = @("scripts/smoke_kernel.py", "--config", "configs/kernel_gemma.yaml") },
    @{ Name = "warm-up editor"; Args = @("scripts/baseline_rollouts.py", "--config", "configs/agent_gemma.yaml", "--task-set", "clinc150_meta_test", "--tasks", "20", "--sessions", "4", "--adapter", "artifacts/warmup/adapter", "--output", "results/evaluation/gemma_warmup.jsonl") },
    @{ Name = "GRPO editor"; Args = @("scripts/baseline_rollouts.py", "--config", "configs/agent_gemma.yaml", "--task-set", "clinc150_meta_test", "--tasks", "20", "--sessions", "4", "--adapter", "artifacts/runs/grpo/checkpoints/last/adapter", "--output", "results/evaluation/gemma_grpo.jsonl") },
    @{ Name = "LoRA search"; Args = @("scripts/reference_lora.py", "--config", "configs/reference_lora_gemma.yaml", "--search") },
    @{ Name = "LoRA evaluation"; Args = @("scripts/reference_lora.py", "--config", "configs/reference_lora_gemma.yaml", "--output", "results/evaluation/gemma_reference_lora.jsonl") },
    @{ Name = "comparison"; Args = @("scripts/compare_methods.py", "warmup=results/evaluation/gemma_warmup.jsonl", "grpo=results/evaluation/gemma_grpo.jsonl", "lora=results/evaluation/gemma_reference_lora.jsonl", "--output", "results/evaluation/gemma_comparison.json") }
)

function Write-Log([string]$message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $message"
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

foreach ($step in $steps) {
    $finished = $false
    for ($attempt = 1; $attempt -le $Attempts -and -not $finished; $attempt++) {
        Write-Log "start $($step.Name) (attempt $attempt of $Attempts)"
        & $Python @($step.Args)
        if ($LASTEXITCODE -eq 0) {
            $finished = $true
            Write-Log "done $($step.Name)"
        } else {
            Write-Log "failed $($step.Name) with exit code $LASTEXITCODE"
        }
    }
    if (-not $finished) {
        Write-Log "stopped: $($step.Name) failed $Attempts times"
        exit 1
    }
}
Write-Log "all Gemma runs finished"
