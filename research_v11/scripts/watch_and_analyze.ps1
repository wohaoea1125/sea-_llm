param(
    [string]$ProcessIds,
    [string[]]$RunDir,
    [int]$PollSeconds = 60
)

$ProcessId = @($ProcessIds -split ',' | ForEach-Object { [int]$_.Trim() })
$RunDir = @($RunDir | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python = 'D:\anaconda\python.exe'

while ($true) {
    foreach ($dir in $RunDir) {
        if (Test-Path $dir) {
            & $python (Join-Path $PSScriptRoot 'health_check.py') --run_dir (Resolve-Path $dir).Path | Out-Null
        }
    }
    $alive = @($ProcessId | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
    $status = [ordered]@{
        checked_at = (Get-Date).ToString('s')
        process_ids = $ProcessId
        alive_process_ids = $alive
        completed = ($alive.Count -eq 0)
    }
    $status | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'research_v11\runs\monitor_status.json') -Encoding UTF8
    if ($alive.Count -eq 0) { break }
    Start-Sleep -Seconds $PollSeconds
}

foreach ($dir in $RunDir) {
    $absolute = (Resolve-Path $dir).Path
    & $python (Join-Path $PSScriptRoot 'health_check.py') --run_dir $absolute | Out-Null
    $metrics = Join-Path $absolute 'metrics.json'
    & $python (Join-Path $root 'scripts\collect_metrics.py') --run_dir $absolute --output $metrics
    & $python (Join-Path $root 'scripts\plot_results.py') --run_dir $absolute --smooth_window 50
}

$done = [ordered]@{
    completed_at = (Get-Date).ToString('s')
    runs = $RunDir
    metrics_generated = $true
}
$done | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'research_v11\runs\postprocess.done.json') -Encoding UTF8
