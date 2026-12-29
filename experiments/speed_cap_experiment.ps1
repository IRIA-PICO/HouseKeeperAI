# Last diagnostic (no training): cap the forward speed of the learned controllers at 0.45 m/s
# (the ScriptedController maximum), alone and together with lookahead 0.7.
param([int]$Episodes = 100, [int]$Parallel = 8)
$python = (Resolve-Path ".venv\Scripts\python.exe").Path
$logs = "runs\waypoint_gate_logs"
$env:PYTHONUNBUFFERED = "1"
$models = [ordered]@{ "curr_s3" = (Resolve-Path "models\nav\curr_s3\final_model.zip").Path }
foreach ($s in 1, 2, 3) {
    $run = Get-ChildItem runs -Directory -Filter "bcppo_s${s}_*" | Sort-Object Name | Select-Object -Last 1
    $models["bcppo_s$s"] = "$($run.FullName)\final_model.zip"
}
$jobs = @()
foreach ($name in $models.Keys) {
    foreach ($look in 1.0, 0.7) {
        $label = "${name}_cap045_la$look"
        $arguments = @("-m", "housekeeper.scripts.diagnose_assist", "--label", "wg_$label", "--nav-model", "`"$($models[$name])`"",
                       "--episodes", $Episodes, "--lookahead", $look, "--speed-cap", "0.45")
        while (@($jobs | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep 5 }
        $jobs += Start-Process $python -ArgumentList $arguments -PassThru -NoNewWindow -RedirectStandardOutput "$logs\$label.log" -RedirectStandardError "$logs\$label.err"
    }
}
$jobs | Wait-Process
