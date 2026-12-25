$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$phaseF = "artifacts/runs/phase_f.log"

while ($true) {
    $last = Get-Content $phaseF -Tail 1
    if ($last -match "all phase F runs finished") { break }
    if ($last -match "stopped:") { throw "phase F stopped, phase G not started: $last" }
    Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  waiting for phase F: $last"
    Start-Sleep -Seconds 300
}

& "$PSScriptRoot\run_phase_g.ps1"
