function Write-Log([string]$message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $message"
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

function Get-OutputPath($arguments) {
    $index = [array]::IndexOf($arguments, "--output")
    if ($index -lt 0) { return $null }
    return $arguments[$index + 1]
}

function Get-LastChange([string]$path, [datetime]$since) {
    if ($path -and (Test-Path $path)) {
        $written = (Get-Item $path).LastWriteTime
        if ($written -gt $since) { return $written }
    }
    return $since
}

function Invoke-Watched($arguments) {
    $output = Get-OutputPath $arguments
    $quoted = $arguments | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    $process = Start-Process -FilePath $Python -ArgumentList $quoted -NoNewWindow -PassThru
    $null = $process.Handle
    $started = Get-Date
    while (-not $process.WaitForExit(60000)) {
        $idle = (Get-Date) - (Get-LastChange $output $started)
        if ($output -and $idle.TotalMinutes -ge $StallMinutes) {
            taskkill /T /F /PID $process.Id | Out-Null
            $process.WaitForExit()
            Write-Log "stalled: no new result in $StallMinutes minutes, stopped the step"
            return -2
        }
    }
    return $process.ExitCode
}

function Invoke-Steps($steps, [string]$label) {
    foreach ($step in $steps) {
        $finished = $false
        for ($attempt = 1; $attempt -le $Attempts -and -not $finished; $attempt++) {
            Write-Log "start $($step.Name) (attempt $attempt of $Attempts)"
            $code = Invoke-Watched $step.Args
            if ($code -eq 0) {
                $finished = $true
                Write-Log "done $($step.Name)"
            } else {
                Write-Log "failed $($step.Name) with exit code $code"
            }
        }
        if (-not $finished) {
            Write-Log "stopped: $($step.Name) failed $Attempts times"
            exit 1
        }
    }
    Write-Log "all $label runs finished"
}
