# STEP 1 + STEP 2 (no training): evaluate existing low-level policies inside AssistEnv with the frozen
# high-level PPO of Lucia, changing only (a) the lookahead given to the network and (b) a DIAGNOSTIC
# hand-written angular speed gate. Same episodes (seeds 1000000+), full task, deterministic.
#   powershell -ExecutionPolicy Bypass -File experiments\waypoint_gate_experiment.ps1 [-Parallel 6] [-SkipCurr]
param([int]$Episodes = 100, [int]$Parallel = 6, [switch]$SkipCurr)

$python = (Resolve-Path ".venv\Scripts\python.exe").Path
$logs = "runs\waypoint_gate_logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONUNBUFFERED = "1"

$models = [ordered]@{}
if (-not $SkipCurr) { $models["curr_s3"] = (Resolve-Path "models\nav\curr_s3\final_model.zip").Path }
foreach ($s in 1, 2, 3) {
    $run = Get-ChildItem runs -Directory -Filter "bcppo_s${s}_*" | Sort-Object Name | Select-Object -Last 1
    $models["bcppo_s$s"] = "$($run.FullName)\final_model.zip"
}

$jobs = @()
foreach ($name in $models.Keys) {
    foreach ($look in 1.0, 0.7, 0.4) {
        foreach ($gate in $false, $true) {
            if ($look -eq 1.0 -and -not $gate) { continue }   # the original: already measured (assist_<name>_v2)
            $label = "${name}_la$look" + $(if ($gate) { "_gate" } else { "" })
            $arguments = @("-m", "housekeeper.scripts.diagnose_assist", "--label", "wg_$label",
                           "--nav-model", "`"$($models[$name])`"", "--episodes", $Episodes, "--lookahead", $look)
            if ($gate) { $arguments += "--angle-gate" }
            while (@($jobs | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep 5 }
            Write-Output "$(Get-Date -Format 'HH:mm:ss') start $label"
            $jobs += Start-Process $python -ArgumentList $arguments -PassThru -NoNewWindow `
                -RedirectStandardOutput "$logs\$label.log" -RedirectStandardError "$logs\$label.err"
        }
    }
}
$jobs | Wait-Process
Write-Output "$(Get-Date -Format 'HH:mm:ss') DONE"
